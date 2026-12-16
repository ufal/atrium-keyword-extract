"""
tests/test_llm_client_shared.py
================================
Tests for llm_client_shared.py — the torch-free front-end of the controlled kind, shared by
the service and the remote/lightweight-local backends (openrouter_client.py,
ollama_client.py). Came with llm-enrich's engine (atrium-digital-convert 31534d5,
atrium-keyword-extract#1).

These tests exist to catch exactly the failure mode the module's own docstring warns
about: the mechanics it duplicates from llm_utils.py (the quality filter, the context-window
builder, the JSON validation) are kept in sync BY HAND, and a parity drift between the two
copies would otherwise only surface as a silent behavioural difference between backends in
production. The prompt is no longer duplicated: the section "the prompt is the template's"
pins that it is the one llm_run.py sends.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import llm_client_shared as lcs
from llm_client_shared import (
    approx_token_count,
    build_document_schema,
    build_schema,
    get_context_window,
    load_config,
    read_input_rows,
    row_quality,
    run_document_level,
    run_line_level,
    should_process_line,
    validate_llm_output,
)

# ── load_config ──────────────────────────────────────────────────────────────


def test_load_config_parses_key_value_pairs(tmp_path):
    cfg_file = tmp_path / "test_config.txt"
    cfg_file.write_text(
        "# a comment\n\nMODEL_KEY=qwen-3.6-27b-it\nOPENROUTER_API_KEY = sk-or-abc \n",
        encoding="utf-8",
    )
    config = load_config(str(cfg_file))
    assert config["MODEL_KEY"] == "qwen-3.6-27b-it"
    # both key and value are stripped of surrounding whitespace
    assert config["OPENROUTER_API_KEY"] == "sk-or-abc"


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "does_not_exist.txt"))


# ── approx_token_count ───────────────────────────────────────────────────────


def test_approx_token_count_is_character_based():
    # _CHARS_PER_TOKEN_ESTIMATE = 4, floor division, minimum of 1
    assert approx_token_count("") == 1
    assert approx_token_count("ab") == 1
    assert approx_token_count("a" * 8) == 2
    assert approx_token_count("a" * 401) == 100


# ── should_process_line — parity target: llm_utils._should_process_line ────


def test_should_process_line_noise_rejection():
    should_proc, _ = should_process_line("Some text", "Empty", 0.30, True, 3, 8, 0.40)
    assert not should_proc

    should_proc, _ = should_process_line("Good length text", "Trash", 0.80, True, 3, 8, 0.40)
    assert not should_proc


def test_should_process_line_low_quality_score_forces_trash():
    # quality_score < 0.40 always downgrades categ to "Trash" regardless of the
    # original categ value, then Trash is always skipped.
    should_proc, reason = should_process_line(
        "Reasonably long text", "Text", 0.10, True, 3, 8, 0.40
    )
    assert not should_proc
    assert "Trash" in reason


def test_should_process_line_mid_quality_score_forces_noisy_but_keeps():
    # 0.40 <= quality_score < 0.70 downgrades to "Noisy", which is NOT in
    # _ALWAYS_SKIP_CATEG, so a long-enough line still passes.
    should_proc, _ = should_process_line(
        "Reasonably long text here", "Text", 0.55, True, 3, 8, 0.40
    )
    assert should_proc


def test_a_row_without_a_quality_score_is_not_trash():
    """P5.1 (#13): a missing score is "unknown", not 0.0 -- the quality bands do not apply,
    the length rules still do. A .teitok.xml input used to enrich zero lines."""
    should_proc, _ = should_process_line("A readable line", "", None, True, 3, 8, 0.40)
    assert should_proc
    should_proc, _ = should_process_line("ab", "", None, True, 3, 8, 0.40)
    assert not should_proc


def test_row_quality_reads_the_score_or_none():
    assert row_quality({"quality_score": "0.91"}) == 0.91
    assert row_quality({"quality_score": ""}) is None
    assert row_quality({}) is None
    assert row_quality({"quality_score": "n/a"}) is None


def test_teitok_rows_carry_no_quality_and_pass_the_filter(tmp_path):
    teitok = tmp_path / "doc.teitok.xml"
    teitok.write_text(
        '<TEI><text><body><pb n="1"/><div><s id="s-1" text="Výzkum proběhl v Praze.">'
        "<tok>Výzkum</tok></s></div></body></text></TEI>",
        encoding="utf-8",
    )
    rows = read_input_rows(teitok)
    assert rows and rows[0]["quality_score"] is None
    should_proc, reason = should_process_line(
        rows[0]["text"], rows[0]["categ"], row_quality(rows[0]), True, 3, 8, 0.40
    )
    assert should_proc, reason


def test_should_process_line_empty_text_always_rejected():
    should_proc, reason = should_process_line("", "Text", 0.95, True, 3, 8, 0.40)
    assert not should_proc
    assert reason == "empty text"


def test_should_process_line_non_text_respects_include_flag():
    should_proc, _ = should_process_line("012/345", "Non-text", 0.95, False, 3, 8, 0.40)
    assert not should_proc

    # Long enough + high enough alpha ratio + include_non_text=True -> passes
    should_proc, _ = should_process_line("archaeological find", "Non-text", 0.95, True, 3, 8, 0.40)
    assert should_proc


def test_should_process_line_non_text_alpha_ratio_gate():
    # "12345678" is 8 chars (meets min_char_non_text) but 0% alphabetic.
    should_proc, reason = should_process_line("12345678", "Non-text", 0.95, True, 3, 8, 0.40)
    assert not should_proc
    assert "alpha ratio" in reason


def test_should_process_line_unknown_categ_uses_min_char_count():
    should_proc, _ = should_process_line("ab", "", 0.95, True, 3, 8, 0.40)
    assert not should_proc

    should_proc, _ = should_process_line("abcd", "", 0.95, True, 3, 8, 0.40)
    assert should_proc


# ── get_context_window — parity target: llm_utils.get_context_window ───────


def test_get_context_window_wraps_target_line():
    rows = [
        {"text": "Line 1", "page_num": 1, "line_num": 1, "categ": ""},
        {"text": "Line 2", "page_num": 1, "line_num": 2, "categ": ""},
        {"text": "Line 3", "page_num": 1, "line_num": 3, "categ": ""},
    ]
    context = get_context_window(rows, center_idx=1, window=1)
    assert "<target_line> >>> [P1 L2] Line 2 </target_line>" in context
    assert "[P1 L1] Line 1" in context
    assert "[P1 L3] Line 3" in context


def test_get_context_window_excludes_other_pages():
    rows = [
        {"text": "Page 1 line", "page_num": 1, "line_num": 1, "categ": ""},
        {"text": "Page 2 target", "page_num": 2, "line_num": 1, "categ": ""},
        {"text": "Page 2 line 2", "page_num": 2, "line_num": 2, "categ": ""},
    ]
    context = get_context_window(rows, center_idx=1, window=2)
    assert "<target_line> >>> [P2 L1] Page 2 target </target_line>" in context
    # Row 0 is on a different page than the target and is not the target itself
    assert "Page 1 line" not in context


def test_get_context_window_skips_noise_neighbours():
    rows = [
        {"text": "Trash neighbour", "page_num": 1, "line_num": 1, "categ": "Trash"},
        {"text": "Target line", "page_num": 1, "line_num": 2, "categ": ""},
        {"text": "Clean neighbour", "page_num": 1, "line_num": 3, "categ": ""},
    ]
    context = get_context_window(rows, center_idx=1, window=1)
    assert "Trash neighbour" not in context
    assert "Clean neighbour" in context


# ── validate_llm_output — parity target: llm_utils.validate_llm_output ─────


class _DummyEnrichment:
    """Minimal stand-in mimicking the Pydantic models build_schema() produces."""

    def __init__(self, teater_category, confidence_score, extracted_keywords_cs):
        self.teater_category = teater_category
        self.confidence_score = confidence_score
        self.extracted_keywords_cs = extracted_keywords_cs

    def category_name(self):
        return self.teater_category

    def model_dump(self):
        return {
            "teater_category": self.teater_category,
            "confidence_score": self.confidence_score,
            "extracted_keywords_cs": self.extracted_keywords_cs,
        }

    @classmethod
    def model_validate_json(cls, data):
        d = json.loads(data)
        if d.get("confidence_score", 0) > 1.0:
            raise ValidationError.from_exception_data("DummyEnrichment", [])
        return cls(d["teater_category"], d["confidence_score"], d.get("extracted_keywords_cs", []))

    @classmethod
    def model_validate(cls, d):
        return cls(d["teater_category"], d["confidence_score"], d.get("extracted_keywords_cs", []))


def test_validate_llm_output_success():
    valid_json = (
        '{"teater_category": "kostel", "confidence_score": 0.95, "extracted_keywords_cs": ["Jan"]}'
    )
    result = validate_llm_output(valid_json, _DummyEnrichment, "doc1", 1, 1)
    assert result["teater_category"] == "kostel"
    assert result["confidence_score"] == 0.95


def test_validate_llm_output_fallback_clamps_confidence():
    # confidence_score=1.5 fails strict model_validate_json (per _DummyEnrichment's
    # simulated Field(le=1.0)); the fallback path clamps it into [0, 1].
    recoverable_json = (
        '{"teater_category": "kostel", "confidence_score": 1.5, "extracted_keywords_cs": ["x"]}'
    )
    result = validate_llm_output(recoverable_json, _DummyEnrichment, "doc1", 1, 1)
    assert result["confidence_score"] == 1.0


def test_validate_llm_output_meta_text_clears_keywords():
    meta_json = (
        '{"teater_category": "Nerelevantn\\u00ed (meta-text)", '
        '"confidence_score": 0.9, "extracted_keywords_cs": ["fake"]}'
    )
    result = validate_llm_output(meta_json, _DummyEnrichment, "doc1", 1, 1)
    assert result["extracted_keywords_cs"] == []


# ── build_schema / build_document_schema ────────────────────────────────────


def test_build_schema_rejects_empty_term_list():
    with pytest.raises(ValueError):
        build_schema([])


def test_build_schema_constrains_category_enum():
    Model = build_schema(["kostel", "Nerelevantn\u00ed (meta-text)"])
    instance = Model.model_validate(
        {
            "extracted_keywords_cs": ["z\u00e1klady"],
            "extracted_keywords_en": ["foundations"],
            "teater_category": "kostel",
            "confidence_score": 0.9,
        }
    )
    assert instance.category_name() == "kostel"
    with pytest.raises(ValidationError):
        Model.model_validate(
            {
                "extracted_keywords_cs": [],
                "extracted_keywords_en": [],
                "teater_category": "not_in_vocabulary",
                "confidence_score": 0.5,
            }
        )


def _line_reply(category):
    return {
        "extracted_keywords_cs": ["střep"],
        "extracted_keywords_en": ["sherd"],
        "teater_category": category,
        "confidence_score": 0.8,
    }


def test_build_schema_takes_either_case_of_the_first_letter():
    """A reply that began the category with a capital letter ("Artefakt") failed validation
    and its line was lost. llm_run.build_schema has taken both cases since 2026-10-13."""
    Model = build_schema(["artefakt", "Artemísion", "Nerelevantní (meta-text)"])
    assert Model.model_validate(_line_reply("Artefakt")).category_name() == "artefakt"
    assert Model.model_validate(_line_reply("artemísion")).category_name() == "Artemísion"
    reply = json.dumps(_line_reply("Artefakt"), ensure_ascii=False)
    assert Model.model_validate_json(reply).category_name() == "artefakt"
    meta = Model.model_validate(_line_reply("nerelevantní (meta-text)"))
    assert meta.category_name() == "Nerelevantní (meta-text)"
    with pytest.raises(ValidationError):
        Model.model_validate(_line_reply("ARTEFAKT"))


def test_the_local_runner_decodes_under_the_variants_too():
    """``variants_in_enum=True`` (llm_run.py): the model's answer is constrained while it is
    written, so a capital first letter must be a value it can finish, and it is recorded as the
    label. The default, the service's and the clients', keeps the label enum alone."""

    def _enum(model):
        schema = model.model_json_schema()
        (values,) = [d["enum"] for d in schema.get("$defs", {}).values() if "enum" in d]
        return values

    labels = ["artefakt", "Nerelevantní (meta-text)"]
    assert "Artefakt" not in _enum(build_schema(labels))
    local = build_schema(labels, variants_in_enum=True)
    assert "Artefakt" in _enum(local)
    assert local.model_validate(_line_reply("Artefakt")).category_name() == "artefakt"


def test_build_schema_sends_one_enum_value_per_label():
    """The variants are accepted after the reply, not offered: the schema the service sends
    to OpenRouter and Ollama is the label enum, not twice its size."""
    labels = ["artefakt", "Artemísion", "Nerelevantní (meta-text)"]
    enum_values = build_schema(labels).model_json_schema()["$defs"]["TermEnum"]["enum"]
    assert enum_values == labels


def test_build_schema_keeps_a_label_whose_other_spelling_is_another_label():
    Model = build_schema(["Slované", "slované", "10–20 km"])
    assert Model.model_validate(_line_reply("Slované")).category_name() == "Slované"
    assert Model.model_validate(_line_reply("slované")).category_name() == "slované"


# ── halves of composite labels (issue #2, Option 2) ──────────────────────────────

_COMPOSITE_LABELS = [
    "Nerelevantní (meta-text)",
    "jáma odpadní/jímka",
    "jámová kultura",
    "most/brod",
    "most",
]
_HALVES = {"jímka": "jáma odpadní/jímka", "jáma odpadní": "jáma odpadní/jímka", "brod": "most/brod"}


def test_build_schema_maps_a_half_back_to_its_composite():
    """`jímka` exists only as the second half of `jáma odpadní/jímka`; under the enum it was
    finished as `jámová kultura` (2026-10-16). Accepted halves are recorded as the label."""
    Model = build_schema(_COMPOSITE_LABELS, _HALVES)
    assert Model.model_validate(_line_reply("jímka")).category_name() == "jáma odpadní/jímka"
    assert Model.model_validate(_line_reply("Jímka")).category_name() == "jáma odpadní/jímka"
    assert Model.model_validate(_line_reply("brod")).category_name() == "most/brod"
    assert Model.model_validate(_line_reply("most")).category_name() == "most"
    # The schema the service sends stays the label enum.
    enum_values = Model.model_json_schema()["$defs"]["TermEnum"]["enum"]
    assert enum_values == _COMPOSITE_LABELS


def test_build_schema_without_halves_refuses_a_half():
    Model = build_schema(_COMPOSITE_LABELS)
    with pytest.raises(ValidationError):
        Model.model_validate(_line_reply("jímka"))


def test_a_half_never_shadows_a_label_nor_names_a_composite_not_offered():
    halves = {"most": "most/brod", "jímka": "jáma odpadní/jímka", "zásyp": "výplň/zásyp"}
    variants = lcs.composite_half_variants(_COMPOSITE_LABELS, halves)
    assert "most" not in variants
    assert "zásyp" not in variants
    assert variants["jímka"] == variants["Jímka"] == "jáma odpadní/jímka"
    assert lcs.offered_composite_halves(_COMPOSITE_LABELS, halves) == {
        "jímka": "jáma odpadní/jímka"
    }


def test_the_document_schema_resolves_a_half_to_its_composite():
    model = lcs.build_document_schema(_COMPOSITE_LABELS, _HALVES)
    item = {
        "locator": "a",
        "page": "1",
        "extracted_keywords_cs": ["jímka"],
        "extracted_keywords_en": ["cesspit"],
        "teater_category": "jímka",
        "confidence_score": 0.8,
    }
    validated, dropped = lcs._repair_document_response(json.dumps({"items": [item]}), model, "doc1")
    assert [i.category_name() for i in validated.items] == ["jáma odpadní/jímka"]
    assert dropped == []

    plain = lcs.build_document_schema(_COMPOSITE_LABELS)
    with pytest.raises(ValueError, match="'jímka' is not in the vocabulary"):
        lcs._repair_document_response(json.dumps({"items": [item]}), plain, "doc1")


def _write_halves_sheet(path, rows):
    import csv

    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["composite", "half", "auto_verdict", "verdict"])
        writer.writeheader()
        writer.writerows(rows)


def test_load_composite_halves_takes_the_reviewers_verdict_over_the_rule(tmp_path):
    sheet = tmp_path / "composite_halves.csv"
    _write_halves_sheet(
        sheet,
        [
            {
                "composite": "jáma odpadní/jímka",
                "half": "jímka",
                "auto_verdict": "accept",
                "verdict": "",
            },
            {
                "composite": "výplň/zásyp",
                "half": "výplň",
                "auto_verdict": "ambiguous",
                "verdict": "",
            },
            {
                "composite": "kultovní/sakrální objekt",
                "half": "kultovní",
                "auto_verdict": "fragment",
                "verdict": "accept",
            },
            {
                "composite": "most/brod",
                "half": "brod",
                "auto_verdict": "accept",
                "verdict": "fragment",
            },
            # One half accepted for two composites cannot map back: left out.
            {
                "composite": "a/objekt",
                "half": "objekt",
                "auto_verdict": "ambiguous",
                "verdict": "accept",
            },
            {
                "composite": "b/objekt",
                "half": "objekt",
                "auto_verdict": "ambiguous",
                "verdict": "accept",
            },
        ],
    )
    assert lcs.load_composite_halves(sheet) == {
        "jímka": "jáma odpadní/jímka",
        "kultovní": "kultovní/sakrální objekt",
    }
    assert lcs.load_composite_halves(tmp_path / "missing.csv") == {}


def test_accept_composite_halves_false_restores_the_label_enum(tmp_path):
    sheet = tmp_path / "composite_halves.csv"
    _write_halves_sheet(
        sheet,
        [
            {
                "composite": "jáma odpadní/jímka",
                "half": "jímka",
                "auto_verdict": "accept",
                "verdict": "",
            }
        ],
    )
    on = lcs.composite_halves_from_config({"COMPOSITE_HALVES_PATH": str(sheet)})
    assert on == {"jímka": "jáma odpadní/jímka"}
    off = {"ACCEPT_COMPOSITE_HALVES": "false", "COMPOSITE_HALVES_PATH": str(sheet)}
    assert lcs.composite_halves_from_config(off) == {}


def test_accept_composite_halves_refuses_a_missing_sheet(tmp_path):
    """On, but no sheet (an image built without it): stop and say how to fix it, never decode
    as before without a word."""
    config = {"COMPOSITE_HALVES_PATH": str(tmp_path / "missing.csv")}
    with pytest.raises(FileNotFoundError, match="ACCEPT_COMPOSITE_HALVES=false"):
        lcs.composite_halves_from_config(config)
    assert lcs.composite_halves_from_config({**config, "ACCEPT_COMPOSITE_HALVES": "false"}) == {}


def test_the_image_carries_every_data_file_the_controlled_kind_reads():
    """`.dockerignore` drops data_samples/ except the files it names. A configured path it
    drops leaves the api image without it: the vocabulary, or the halves sheet."""
    import prompt_template

    root = Path(__file__).resolve().parent.parent
    config = prompt_template.load_run_config(root / "llm_config.txt")
    lines = (root / ".dockerignore").read_text(encoding="utf-8").splitlines()
    kept = {line.strip()[1:] for line in lines if line.strip().startswith("!")}
    for key in ("VOCAB_PATH", "COMPOSITE_HALVES_PATH"):
        path = config[key]
        if path.startswith("data_samples/"):
            assert path in kept, f".dockerignore drops {key}={path}: add `!{path}`"


def test_the_shipped_config_offers_the_shipped_halves():
    import prompt_template

    config = prompt_template.load_run_config(
        Path(__file__).resolve().parent.parent / "llm_config.txt"
    )
    halves = lcs.composite_halves_from_config(config)
    assert halves.get("jímka") == "jáma odpadní/jímka"


def test_validate_llm_output_returns_the_vocabulary_spelling_with_its_ids():
    Model = build_schema(["Nerelevantní (meta-text)", "zámek", "zámek (sídlo elity)"])
    reply = json.dumps(_line_reply("Zámek (sídlo elity)"), ensure_ascii=False)
    record = {"enrichment": validate_llm_output(reply, Model, "doc1", 1, 1)}
    assert record["enrichment"]["teater_category"] == "zámek (sídlo elity)"
    lcs.attach_category_ids(
        [record],
        {"zámek (sídlo elity)": [{"source": "teater", "id": "1439"}]},
        {"zámek (sídlo elity)": "zámek"},
    )
    assert record["enrichment"]["teater_category"] == "zámek"
    assert record["enrichment"]["teater_category_ids"] == [{"source": "teater", "id": "1439"}]

    meta_reply = json.dumps(_line_reply("nerelevantní (meta-text)"), ensure_ascii=False)
    meta = validate_llm_output(meta_reply, Model, "doc1", 1, 2)
    assert meta["teater_category"] == "Nerelevantní (meta-text)"
    assert meta["extracted_keywords_cs"] == [] and meta["extracted_keywords_en"] == []


def test_llm_run_keeps_no_copy_of_the_shared_answer_logic():
    """The GPU path and the service accept the same spellings and answer the same schema
    (atrium-keyword-extract#2): llm_run takes both from this module. Read from its source, since
    importing llm_run needs torch."""
    import ast

    tree = ast.parse(
        (Path(__file__).resolve().parent.parent / "llm_run.py").read_text(encoding="utf-8")
    )
    aliases = {
        target.id: node.value.id
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert aliases.get("_first_letter_variants") == "first_letter_variants"
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "_first_letter_variants" not in functions
    calls = {
        node.func.id
        for name in ("build_schema", "_attach_category_ids")
        for node in ast.walk(functions[name])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert {"_shared_build_schema", "attach_category_ids"} <= calls
    assert not any(isinstance(node, ast.ClassDef) for node in ast.walk(functions["build_schema"]))


@pytest.mark.parametrize(
    "labels",
    [
        ["artefakt", "Artemísion", "Nerelevantní (meta-text)"],
        ["Slované", "slované", "10–20 km"],
        ["Abc", "aBc", "abc", "(polo)zemnice", "**suborál (paleoklimatologie)", ""],
        ["kostel", "kostel", "\u212aelvin", "Kelvin", "ßtraße"],
    ],
)
def test_a_first_letter_variant_is_its_label_with_the_other_case(labels):
    """Each variant differs from its label in the case of the first letter only, is no label
    itself, and a variant two labels would share is left out."""
    variants = lcs.first_letter_variants(labels)
    for variant, label in variants.items():
        assert label in labels and variant not in labels
        assert variant[1:] == label[1:] and variant[:1] == label[:1].swapcase()
    assert "Slované" not in variants and "slované" not in variants


def test_build_document_schema_defaults_to_empty_items():
    Model = build_document_schema(["kostel"])
    instance = Model.model_validate({})
    assert instance.items == []


def test_build_document_schema_exposes_optional_page():
    Model = build_document_schema(["kostel"])
    # page is optional (defaults to None) and accepts string labels
    item_fields = Model.model_fields["items"].annotation
    inst = Model.model_validate(
        {"items": [{"locator": "x", "teater_category": "kostel", "confidence_score": 0.5}]}
    )
    assert inst.items[0].page is None
    inst2 = Model.model_validate(
        {
            "items": [
                {"locator": "x", "page": "iv", "teater_category": "kostel", "confidence_score": 0.5}
            ]
        }
    )
    assert inst2.items[0].page == "iv"
    assert item_fields is not None  # schema built without error


# ── run_line_level / run_document_level — end-to-end with a fake chat_fn ───


def _fake_line_chat_fn(messages):
    return json.dumps(
        {
            "extracted_keywords_cs": ["z\u00e1klady"],
            "extracted_keywords_en": ["foundations"],
            "teater_category": "kostel",
            "confidence_score": 0.9,
        }
    )


def test_run_line_level_processes_csv(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "file_id,page_num,line_num,categ,quality_score,text\n"
        "doc1,1,1,Text,0.95,Vyzkum odhalil zaklady kostela.\n",
        encoding="utf-8",
    )
    Model = build_schema(["kostel"])
    results, stats = run_line_level(csv_path, _fake_line_chat_fn, "system prompt", Model)
    assert stats["processed"] == 1
    assert stats["skipped_error"] == 0
    assert results[0]["enrichment"]["teater_category"] == "kostel"


def test_run_line_level_aborts_after_consecutive_errors(tmp_path):
    csv_path = tmp_path / "sample.csv"
    rows = "\n".join(f"doc1,1,{i},Text,0.95,line number {i} text" for i in range(1, 4))
    csv_path.write_text(
        "file_id,page_num,line_num,categ,quality_score,text\n" + rows + "\n", encoding="utf-8"
    )

    def _broken_chat_fn(messages):
        raise RuntimeError("simulated backend failure")

    Model = build_schema(["kostel"])
    results, stats = run_line_level(
        csv_path, _broken_chat_fn, "system prompt", Model, max_consecutive_errors=2
    )
    assert results == []
    assert stats["aborted"] == 1
    assert stats["skipped_error"] == 2


def test_run_document_level_returns_located_items(tmp_path):
    doc_path = tmp_path / "sample.md"
    doc_path.write_text(
        "# doc1\n\n## Page 1\n\nVyzkum odhalil zaklady kostela.\n", encoding="utf-8"
    )

    def _fake_doc_chat_fn(messages):
        return json.dumps(
            {
                "items": [
                    {
                        "locator": "zaklady kostela",
                        "page": "1",
                        "extracted_keywords_cs": ["z\u00e1klady"],
                        "extracted_keywords_en": ["foundations"],
                        "teater_category": "kostel",
                        "confidence_score": 0.9,
                    }
                ]
            }
        )

    DocModel = build_document_schema(["kostel"])
    results, stats = run_document_level(doc_path, _fake_doc_chat_fn, "system prompt", DocModel)
    assert stats["processed"] == 1
    assert results[0]["locator"] == "zaklady kostela"
    assert results[0]["page"] == "1"  # surfaced at top level for [Source: \u2026, Page N]
    assert "page" not in results[0]["enrichment"]  # not duplicated inside enrichment
    assert results[0]["enrichment"]["teater_category"] == "kostel"


# ── the record as input (atrium-keyword-extract#1) ────────────────────────────
#
# The record after nlp-enrich is this stage's input. llm-enrich converted a record (and a PDF
# or DOCX) to Markdown with digital-convert's converter and read it in document mode; here the
# record's lines are read as line-mode rows, as the service reads them.

_RECORD = {
    "doc_id": "R1",
    "lines": [
        {
            "page": "iv",
            "line": 1,
            "text": "Výzkum odhalil základy kostela.",
            "categ": "Clear",
            "quality_score": 0.9,
        },
        {"page": "iv", "line": 2, "text": "mojibake ¤¤", "categ": "Trash"},
        {"page": "v", "line": 1, "text": "Sonda I.", "categ": "Clear"},
    ],
}


def test_a_records_lines_are_its_rows_with_the_page_label_kept():
    rows = lcs.record_rows(_RECORD)
    assert [(r["page_label"], r["line_num"], r["categ"]) for r in rows] == [
        ("iv", "1", "Clear"),
        ("iv", "2", "Trash"),
        ("v", "1", "Clear"),
    ]
    assert rows[0]["quality_score"] == 0.9 and rows[2]["quality_score"] is None


def test_a_record_file_is_read_as_rows(tmp_path):
    path = tmp_path / "R1.document.json"
    path.write_text(json.dumps(_RECORD, ensure_ascii=False), encoding="utf-8")
    assert read_input_rows(path) == lcs.record_rows(_RECORD)


def test_a_record_file_that_is_not_an_object_is_refused(tmp_path):
    path = tmp_path / "R1.document.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_input_rows(path)


def test_a_texts_non_empty_lines_are_one_page():
    rows = lcs.text_rows("První řádek.\n\n  Druhý řádek.  \n")
    assert [(r["page_label"], r["line_num"], r["text"]) for r in rows] == [
        ("1", "1", "První řádek."),
        ("1", "2", "Druhý řádek."),
    ]


def test_untrustworthy_lines_never_reach_the_model_nor_its_context():
    """The hub registry's untrustworthy category (Trash) is skipped like Empty, and left out of a
    neighbour's context. Since record schema 2.0 digital-convert's Garbage and Inverted are
    docproc line flags, never a record line's `categ` (atrium-project#84)."""
    for categ in ("Trash", "Empty"):
        ok, _ = should_process_line("Readable enough text", categ, None, True, 3, 8, 0.40)
        assert not ok, categ
    seen = []

    def chat(messages):
        seen.append(messages[1]["content"])
        return json.dumps(
            {
                "extracted_keywords_cs": [],
                "extracted_keywords_en": [],
                "teater_category": "kostel",
                "confidence_score": 0.5,
            }
        )

    results, stats = lcs.enrich_rows(
        lcs.record_rows(_RECORD), "R1", chat, "system prompt", build_schema(["kostel"])
    )
    assert stats["skipped_filter"] == 1 and len(results) == 2
    assert all("mojibake" not in content for content in seen)
    # The result cites the record's own page label, not an int coerced from it.
    assert [(r["page"], r["line"]) for r in results] == [("iv", 1), ("v", 1)]


def test_enrich_rows_collects_why_each_row_failed():
    def chat(_messages):
        raise RuntimeError("HTTP 401")

    errors: list = []
    results, stats = lcs.enrich_rows(
        lcs.record_rows(_RECORD), "R1", chat, "p", build_schema(["kostel"]), errors=errors
    )
    assert results == [] and stats["skipped_error"] == 2
    # A label that is not a number logs as page 0; the result would carry the label.
    assert errors == ["P0 L1: HTTP 401", "P0 L1: HTTP 401"]


# ── config quoting + vocabulary guards (2026-08-19) ──────────────────────────
#
# Regression tests for the e2e Stage 5 failure in ufal/atrium-project run
# 32208408456. The hub workflow wrote `VOCAB_PATH="/workspace/work/….json"`;
# load_config kept the quote characters, so the path could not exist,
# VocabularyManager auto-synced, and the resulting enum held one term. Every
# correct answer the model produced was then rejected as a validation error and
# the run exited 0 having enriched nothing.


class TestLoadConfigQuoting:
    """Quoted and bare values must parse identically — nlp-enrich's sibling
    parser has always stripped quotes, and the same hand writes both configs."""

    def _write(self, tmp_path, body):
        p = tmp_path / "cfg.txt"
        p.write_text(body, encoding="utf-8")
        return str(p)

    def test_double_quoted_value_is_unquoted(self, tmp_path):
        cfg = self._write(tmp_path, 'VOCAB_PATH="/workspace/work/union_nested.json"\n')
        assert lcs.load_config(cfg)["VOCAB_PATH"] == "/workspace/work/union_nested.json"

    def test_single_quoted_value_is_unquoted(self, tmp_path):
        cfg = self._write(tmp_path, "VOCAB_PATH='/a/b.json'\n")
        assert lcs.load_config(cfg)["VOCAB_PATH"] == "/a/b.json"

    def test_bare_value_is_untouched(self, tmp_path):
        cfg = self._write(tmp_path, "VOCAB_PATH=/a/b.json\n")
        assert lcs.load_config(cfg)["VOCAB_PATH"] == "/a/b.json"

    def test_inner_apostrophe_survives(self, tmp_path):
        """Only a matched OUTER pair is stripped."""
        cfg = self._write(tmp_path, "NOTE=it's fine\n")
        assert lcs.load_config(cfg)["NOTE"] == "it's fine"

    def test_unbalanced_quote_is_left_alone(self, tmp_path):
        cfg = self._write(tmp_path, 'ODD="unbalanced\n')
        assert lcs.load_config(cfg)["ODD"] == '"unbalanced'

    def test_empty_value_does_not_crash(self, tmp_path):
        cfg = self._write(tmp_path, "EMPTY=\n")
        assert lcs.load_config(cfg)["EMPTY"] == ""


class TestVocabularyReachedTheModel:
    """build_schema must refuse a term list carrying no real vocabulary."""

    def test_empty_term_list_is_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            lcs.build_schema([])

    def test_meta_only_term_list_is_rejected(self):
        """The exact shape run 32208408456 produced: the fixed administrative
        label and nothing else. Accepting it forces every line to that label."""
        with pytest.raises(ValueError, match="no terms beyond"):
            lcs.build_schema([lcs.META_TERM])

    def test_meta_only_is_rejected_for_document_schema_too(self):
        with pytest.raises(ValueError, match="no terms beyond"):
            lcs.build_document_schema([lcs.META_TERM])

    def test_one_real_term_alongside_meta_is_accepted(self):
        """The guard is exact, not a size threshold — one real term is a
        legitimate (if small) vocabulary and must still build."""
        model = lcs.build_schema([lcs.META_TERM, "sonda"])
        assert model is not None


# ── document-record input routing (2026-09-06) ───────────────────────────────
#
# Regression tests for atrium-project run 34039707673: a record's suffix is ".json", so
# a gate testing `Path.suffix` skipped it, the dispatch fell through to the CSV reader,
# csv.DictReader was handed a JSON file, and the run produced zero records, zero errors
# and no API call while exiting 0. A record is matched on its whole compound suffix, and
# here it is read through its lines (llm-enrich converted it to Markdown instead).


def _record(tmp_path, name="minimal.document.json"):
    p = tmp_path / name
    p.write_text(
        json.dumps(
            {
                "doc_id": "minimal",
                "source": {"origin": "digital-born-pdf"},
                "pages": [{"page": 1}],
                "lines": [{"page": 1, "line": 1, "text": "Náčrt sondy."}],
            }
        ),
        encoding="utf-8",
    )
    return p


class TestDocumentRecordInput:
    def test_a_record_is_recognised_by_its_compound_suffix(self, tmp_path):
        assert lcs.is_record_input(_record(tmp_path))
        assert lcs.has_reader(_record(tmp_path))

    def test_a_record_is_read_through_its_lines(self, tmp_path):
        rows = read_input_rows(_record(tmp_path))
        assert [r["text"] for r in rows] == ["Náčrt sondy."]

    def test_unrelated_json_is_not_treated_as_a_record(self, tmp_path):
        """Matching on ".json" rather than the compound suffix would sweep in every
        JSON file the pipeline is ever pointed at."""
        p = tmp_path / "junk.json"
        p.write_text("{}", encoding="utf-8")
        assert not lcs.is_record_input(p)
        assert not lcs.has_reader(p)

    def test_csv_is_read_as_csv(self, tmp_path):
        p = tmp_path / "doc.csv"
        p.write_text("page_num,line_num,text\n1,1,Sonda.\n", encoding="utf-8")
        assert read_input_rows(p) == [{"page_num": "1", "line_num": "1", "text": "Sonda."}]


@pytest.mark.parametrize(
    "name,readable",
    [
        ("a.csv", True),
        ("b.teitok.xml", True),
        ("c.md", True),
        ("d.txt", True),
        ("e.pdf", False),  # converted by atrium-digital-convert, not here
        ("f.docx", False),
        ("g.document.json", True),
        ("junk.json", False),
        ("notes.yaml", False),
        ("scan.png", False),
    ],
)
def test_has_reader_matrix(name, readable):
    """The dispatch has no else branch, so anything answering True here must be
    readable by one of them — and anything answering False is refused up front
    rather than silently enriching nothing."""
    assert lcs.has_reader(Path(name)) is readable


# ── outcome classification (atrium-project#49) ───────────────────────────────
#
# `processed == 0` is not one situation, it is three, and until #49 the record could not
# tell them apart: a model that was asked and located nothing, a model whose every call
# failed, and a document that never reached the model at all. `attempted` is the counter
# that splits the first from the third; `skipped_error`/`aborted` split out the second.


def test_document_level_counts_the_attempt_even_when_it_finds_nothing(tmp_path):
    doc_path = tmp_path / "empty_verdict.md"
    doc_path.write_text("# doc1\n\nBlock one, line one.\n", encoding="utf-8")

    DocModel = lcs.build_document_schema(["kostel"])
    results, stats = lcs.run_document_level(
        doc_path, lambda _m: json.dumps({"items": []}), "system prompt", DocModel
    )

    assert results == []
    assert stats["processed"] == 0
    assert stats["attempted"] == 1, "the model WAS consulted; only `attempted` records that"
    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_EMPTY
    assert lcs.contributes_document_record(results, stats) is True


def test_document_level_counts_the_attempt_even_when_the_call_raises(tmp_path):
    doc_path = tmp_path / "boom.md"
    doc_path.write_text("# doc1\n\nBlock one, line one.\n", encoding="utf-8")

    def _boom(_messages):
        raise RuntimeError("simulated backend failure")

    DocModel = lcs.build_document_schema(["kostel"])
    results, stats = lcs.run_document_level(doc_path, _boom, "system prompt", DocModel)

    assert stats["attempted"] == 1
    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_FAILED
    assert lcs.contributes_document_record(results, stats) is False


def test_line_level_never_asks_when_every_row_is_filtered_out(tmp_path):
    """A CSV whose rows all fail the quality filter is NOT an empty enrichment."""
    csv_path = tmp_path / "all_trash.csv"
    csv_path.write_text(
        "file_id,page_num,line_num,categ,quality_score,text\n"
        "doc1,1,1,Trash,0.01,x\n"
        "doc1,1,2,Trash,0.01,y\n",
        encoding="utf-8",
    )

    Model = lcs.build_schema(["kostel"])
    results, stats = lcs.run_line_level(csv_path, _fake_line_chat_fn, "system prompt", Model)

    assert results == []
    assert stats["attempted"] == 0
    assert stats["skipped_filter"] == 2
    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_NOT_ASKED
    assert lcs.contributes_document_record(results, stats) is False


def test_a_partial_success_is_a_failed_run():
    """D13 (atrium-project#84): one failed row fails the document, so no partial `enrichment`
    is written. Until #84 nine good rows and one error was a record worth writing."""
    results = [{"file_id": "doc1"}]
    stats = {"processed": 1, "skipped_filter": 0, "skipped_error": 1, "aborted": 0, "attempted": 2}

    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_FAILED
    assert lcs.contributes_document_record(results, stats) is False


def test_a_document_given_up_is_a_failed_run_whatever_it_answered():
    results = [{"file_id": "doc1"}]
    stats = {"processed": 1, "skipped_filter": 0, "skipped_error": 0, "aborted": 1, "attempted": 1}
    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_FAILED


def test_enrichment_block_of_an_empty_run_is_schema_valid(tmp_path):
    """The empty block has to survive Layer D, or writing it would trade one bug for another.

    write_document_record() is the repo's single write chokepoint and it RAISES on a record
    of its own that does not validate, so reaching a written file at all is the assertion;
    the explicit validate_document() below just says so out loud.
    """
    from atrium_document import load_document, validate_document

    assert lcs.enrichment_block("doc1", []) == {"items": []}

    path = lcs.write_document_record("doc1", [], tmp_path)
    assert path is not None, "an empty enrichment must still produce a record"

    record = load_document(str(path))
    validate_document(record)
    assert record["enrichment"] == {"items": []}
    assert "assembled" not in record


# ── repairing a non-conforming document reply (atrium-project run 34123820218) ──
#
# The digital smoke's first run against enrichable content got five items whose CONTENT
# was right — "sonda, valove teleso", "zlomky keramiky, rany stredovek" — and whose every
# field was the wrong type, so all five were thrown away and the document aborted. The
# request goes out as plain `json_object` (a 4712-value enum is too big for the
# json_schema variant on most providers), so the shape is enforced by the prompt, and the
# document-level prompt had no worked example at all.

#: gpt-4o-mini's actual reply from that run, reconstructed field for field from the
#: pydantic errors in the job log. Keeping it verbatim is the point: this is not an
#: invented edge case, it is what the model does.
_RUN_34123820218_REPLY = json.dumps(
    {
        "items": [
            {
                "locator": "Lokalita: hradiste u Horni Mezi",
                "page": 1,
                "extracted_keywords_cs": "hradiste, lokalita, Beroun",
                "extracted_keywords_en": "fortress, site, Beroun",
                "teater_category": "hradiště",
                "confidence_score": 0.9,
            },
            {
                "locator": "Sonda II odkryla cast",
                "page": 1,
                "extracted_keywords_cs": "sonda, valove teleso",
                "extracted_keywords_en": "probe, rampart structure",
                "teater_category": "sonda",
                "confidence_score": 0.85,
            },
        ]
    }
)

_TERMS = [lcs.META_TERM, "hradiště", "sonda"]


def test_strict_validation_really_does_reject_that_reply():
    """The premise. If this ever starts passing, the repair pass below is dead weight."""
    with pytest.raises(ValidationError):
        lcs.build_document_schema(_TERMS).model_validate_json(_RUN_34123820218_REPLY)


def test_repair_recovers_the_shape_the_model_actually_returns():
    model = lcs.build_document_schema(_TERMS)
    validated, dropped = lcs._repair_document_response(_RUN_34123820218_REPLY, model, "enrichable")

    assert dropped == []
    first, second = validated.items
    assert first.page == "1", "int page must become the string the schema documents"
    assert first.extracted_keywords_cs == ["hradiste", "lokalita", "Beroun"]
    assert first.extracted_keywords_en == ["fortress", "site", "Beroun"]
    assert second.category_name() == "sonda"


def test_repair_resolves_a_near_miss_category_but_never_invents_one():
    """Case and whitespace are recovered; a term the vocabulary does not contain is not.

    Mapping an unlisted category onto some "closest" listed one would put a claim in the
    record that no vocabulary supports — worse than dropping the item, because the record
    is what goes to FAIR catalogue export.
    """
    model = lcs.build_document_schema(_TERMS)
    reply = json.dumps(
        {
            "items": [
                {
                    "locator": "a",
                    "page": "1",
                    "extracted_keywords_cs": [],
                    "extracted_keywords_en": [],
                    "teater_category": "  SONDA  ",
                    "confidence_score": 0.5,
                },
                {
                    "locator": "b",
                    "page": "1",
                    "extracted_keywords_cs": [],
                    "extracted_keywords_en": [],
                    "teater_category": "a category nobody listed",
                    "confidence_score": 0.5,
                },
            ]
        }
    )

    validated, dropped = lcs._repair_document_response(reply, model, "doc1")

    assert [item.category_name() for item in validated.items] == ["sonda"]
    assert len(dropped) == 1
    assert "a category nobody listed" in dropped[0]


def test_repair_clamps_confidence_and_drops_a_non_numeric_one():
    model = lcs.build_document_schema(_TERMS)
    reply = json.dumps(
        {
            "items": [
                {
                    "locator": "a",
                    "page": None,
                    "extracted_keywords_cs": [],
                    "extracted_keywords_en": [],
                    "teater_category": "sonda",
                    "confidence_score": 1.4,
                },
                {
                    "locator": "b",
                    "page": None,
                    "extracted_keywords_cs": [],
                    "extracted_keywords_en": [],
                    "teater_category": "sonda",
                    "confidence_score": "very sure",
                },
            ]
        }
    )

    validated, dropped = lcs._repair_document_response(reply, model, "doc1")

    assert [item.confidence_score for item in validated.items] == [1.0]
    assert len(dropped) == 1 and "very sure" in dropped[0]


@pytest.mark.parametrize(
    "reply",
    ["not json at all", '{"no_items_key": 1}', '{"items": "a string"}'],
    ids=["unparseable", "no-items", "items-not-a-list"],
)
def test_repair_refuses_a_reply_that_is_not_merely_misshapen(reply):
    """Coercion is for formatting slips. A reply with no items array is a real failure and
    must reach run_document_level's error handler rather than becoming a silent empty."""
    model = lcs.build_document_schema(_TERMS)
    with pytest.raises((ValueError, json.JSONDecodeError)):
        lcs._repair_document_response(reply, model, "doc1")


def test_run_document_level_repairs_and_reports_it_in_stats(tmp_path):
    """End to end: the run that aborted in CI now completes and contributes."""
    doc_path = tmp_path / "enrichable.md"
    doc_path.write_text("# enrichable\n\n## Page 1\n\nSonda II.\n", encoding="utf-8")

    model = lcs.build_document_schema(_TERMS)
    results, stats = lcs.run_document_level(
        doc_path, lambda _m: _RUN_34123820218_REPLY, "system prompt", model
    )

    assert stats["aborted"] == 0 and stats["skipped_error"] == 0
    assert stats["processed"] == 2
    assert stats["repaired"] == 1 and stats["dropped_items"] == 0
    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_CONTRIBUTED
    assert results[0]["enrichment"]["extracted_keywords_en"] == ["fortress", "site", "Beroun"]


def test_a_repair_that_drops_an_item_fails_the_document(tmp_path):
    """D13: the items the repair recovered are not the reply's whole answer. The document used to be
    written without the dropped item, with `[dropped]` on stdout and `dropped_items` never read."""
    doc_path = tmp_path / "doc1.md"
    doc_path.write_text("# doc1\n\n## Page 1\n\nSonda II.\n", encoding="utf-8")
    item = {
        "locator": "Sonda II",
        "page": "1",
        "extracted_keywords_cs": ["sonda"],
        "extracted_keywords_en": ["trench"],
        "confidence_score": 0.9,
    }
    reply = json.dumps(
        {
            "items": [
                {**item, "teater_category": "sonda"},
                {**item, "teater_category": "a category nobody listed"},
            ]
        }
    )

    results, stats = lcs.run_document_level(
        doc_path, lambda _m: reply, "system prompt", lcs.build_document_schema(_TERMS)
    )

    assert stats["repaired"] == 1 and stats["dropped_items"] == 1
    assert stats["skipped_error"] == 1
    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_FAILED
    assert not lcs.contributes_document_record(results, stats)


def test_a_conforming_reply_does_not_go_through_the_repair_pass(tmp_path):
    """The fast path must stay untouched — `repaired` is absent when nothing was repaired."""
    doc_path = tmp_path / "clean.md"
    doc_path.write_text("# clean\n\n## Page 1\n\nSonda II.\n", encoding="utf-8")

    reply = json.dumps(
        {
            "items": [
                {
                    "locator": "Sonda II",
                    "page": "1",
                    "extracted_keywords_cs": ["sonda"],
                    "extracted_keywords_en": ["trench"],
                    "teater_category": "sonda",
                    "confidence_score": 0.9,
                }
            ]
        }
    )
    results, stats = lcs.run_document_level(
        doc_path, lambda _m: reply, "system prompt", lcs.build_document_schema(_TERMS)
    )

    assert stats["processed"] == 1
    assert "repaired" not in stats


def test_document_prompt_ships_a_worked_example_and_names_every_field():
    """The other half of the fix. The header used to say the four remaining fields had the
    "same meaning as the single-line task" — a task the document prompt never shows."""
    prompt, _terms = lcs.build_document_system_prompt(
        {"theme": {"a": {"cs": "sonda", "en": "trench"}}}, max_tokens=100_000
    )

    assert "EXAMPLE OF THE REQUIRED OUTPUT SHAPE" in prompt
    assert "same meaning as the single-line task" not in prompt
    assert "NEVER a single comma-separated string" in prompt
    assert '"page": "2"' in prompt, "the example must show page QUOTED"


# ── the category the model actually picks (atrium-project run 34125325468) ────
#
# Second live run against enrichable content, second distinct wrong answer. Every item
# came back as `teater_category: 'Artefact / druh předmětu'` — which is not an invented
# term at all: it is one of _render_vocab_prompt()'s OWN section headings, printed as
# `--- Artefact / druh předmětu ---` above the bullets it groups. The prompt showed the
# model two kinds of line and never said which kind was selectable.


def test_a_section_heading_is_never_resolved_to_a_term_and_says_why():
    """A heading names a whole section; picking any member of it would be a guess.

    The drop reason has to NAME the mistake, because the fix is in the prompt (which now
    says headings are not categories) and a bare "not in the vocabulary" would send the
    next reader looking at the vocabulary file instead.
    """
    model = lcs.build_document_schema([lcs.META_TERM, "sonda"])
    reply = json.dumps(
        {
            "items": [
                {
                    "locator": "Sonda II",
                    "page": 1,
                    "extracted_keywords_cs": ["sonda"],
                    "extracted_keywords_en": ["trench"],
                    "teater_category": "sonda",
                    "confidence_score": 0.9,
                },
                {
                    "locator": "x",
                    "page": 1,
                    "extracted_keywords_cs": [],
                    "extracted_keywords_en": [],
                    "teater_category": "Artefact / druh předmětu",
                    "confidence_score": 0.9,
                },
            ]
        }
    )

    validated, dropped = lcs._repair_document_response(reply, model, "enrichable")

    assert [item.category_name() for item in validated.items] == ["sonda"]
    assert len(dropped) == 1
    assert "SECTION HEADING" in dropped[0]


def test_a_whole_vocabulary_bullet_resolves_to_its_czech_term():
    """The vocabulary prints `- sonda (trench)`; a model that copies the bullet is close
    enough to recover, and the english gloss is not part of the term."""
    model = lcs.build_document_schema([lcs.META_TERM, "sonda"])
    reply = json.dumps(
        {
            "items": [
                {
                    "locator": "Sonda II",
                    "page": "1",
                    "extracted_keywords_cs": [],
                    "extracted_keywords_en": [],
                    "teater_category": "sonda (trench)",
                    "confidence_score": 0.9,
                }
            ]
        }
    )

    validated, dropped = lcs._repair_document_response(reply, model, "doc1")

    assert dropped == []
    assert validated.items[0].category_name() == "sonda"


def test_a_term_that_legitimately_ends_in_a_parenthetical_is_not_mangled():
    """The guard on the gloss-stripping step. Many real terms end in a parenthesised
    qualifier — META_TERM itself, 'atlantik (paleoklimatologie)' — and they must match
    before any stripping is attempted."""
    model = lcs.build_document_schema([lcs.META_TERM, "atlantik (paleoklimatologie)"])
    for term in (lcs.META_TERM, "atlantik (paleoklimatologie)"):
        reply = json.dumps(
            {
                "items": [
                    {
                        "locator": "x",
                        "page": "1",
                        "extracted_keywords_cs": [],
                        "extracted_keywords_en": [],
                        "teater_category": term,
                        "confidence_score": 1.0,
                    }
                ]
            }
        )
        validated, dropped = lcs._repair_document_response(reply, model, "doc1")
        assert dropped == []
        assert validated.items[0].category_name() == term


def test_a_reply_where_nothing_survives_aborts_rather_than_reporting_empty(tmp_path):
    """The vacuity guard, and the reason this is not "assert less".

    An `enrichment: {items: []}` block means "the model looked and there was nothing
    here". Emitting that when the model in fact found five passages we could not read
    would put a false verdict in the record AND turn the digital smoke green while it
    enriched nothing. So it becomes an inference error, which under atrium-project#49's
    contract means no document record and a non-zero exit — red, at the right step.
    """
    doc_path = tmp_path / "enrichable.md"
    doc_path.write_text("# enrichable\n\n## Page 1\n\nSonda II.\n", encoding="utf-8")

    reply = json.dumps(
        {
            "items": [
                {
                    "locator": f"item {i}",
                    "page": 1,
                    "extracted_keywords_cs": [],
                    "extracted_keywords_en": [],
                    "teater_category": "Artefact / druh předmětu",
                    "confidence_score": 0.9,
                }
                for i in range(5)
            ]
        }
    )
    model = lcs.build_document_schema([lcs.META_TERM, "sonda"])

    results, stats = lcs.run_document_level(doc_path, lambda _m: reply, "prompt", model)

    assert results == []
    assert stats["aborted"] == 1 and stats["skipped_error"] == 1
    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_FAILED
    assert lcs.contributes_document_record(results, stats) is False


def test_an_honestly_empty_reply_is_still_an_empty_verdict(tmp_path):
    """The other side of the guard: {"items": []} must NOT be swept up by it.

    That reply validates strictly, never reaches the repair pass, and stays
    OUTCOME_EMPTY — a stamped empty block, which is what the smoke's minimal.pdf case
    legitimately produces.
    """
    doc_path = tmp_path / "nothing.md"
    doc_path.write_text("# nothing\n\nBlock one, line one.\n", encoding="utf-8")
    model = lcs.build_document_schema([lcs.META_TERM, "sonda"])

    results, stats = lcs.run_document_level(
        doc_path, lambda _m: json.dumps({"items": []}), "prompt", model
    )

    assert results == [] and stats["aborted"] == 0 and stats["skipped_error"] == 0
    assert lcs.classify_outcome(results, stats) == lcs.OUTCOME_EMPTY
    assert lcs.contributes_document_record(results, stats) is True


def test_document_prompt_says_headings_are_not_categories():
    prompt, _terms = lcs.build_document_system_prompt(
        {"Artefact": {"a": {"cs": "sonda", "en": "trench", "sub": "druh předmětu"}}},
        max_tokens=100_000,
    )

    assert "SECTION HEADING and is NOT a category" in prompt
    assert "never return one" in prompt
    assert "'- sonda (trench)' the correct value is exactly 'sonda'" in prompt


# ── the prompt is the template's (atrium-keyword-extract#2) ──────────────────────────
#
# llm-enrich's copy of this module kept the prompt as a literal: the strict geographic
# guardrail after M11/M12 had relaxed it and reinstated the geographic terms, no PROMPT_*
# flag, no teater_category_ids, and a qualified homonym's bracket left on the label.

_SHIPPED_VOCAB = (
    Path(__file__).resolve().parent.parent / "data_samples" / "vocab" / "union_nested.json"
)
_SHIPPED_CONFIG = Path(__file__).resolve().parent.parent / "llm_config.txt"

_TOY = {
    "Feature": {
        "kostel": {
            "cs": "kostel",
            "en": "church",
            "sub": "objekt",
            "source": "amcr",
            "source_id": "HES-000021",
            "discarded_ids": [{"source": "teater", "id": "1333"}],
        },
        "GPS (navigační systém)": {
            "cs": "GPS (navigační systém)",
            "en": "GPS",
            "sub": "",
            "source": "teater",
            "source_id": "130",
        },
    },
    "Activity Area": {
        "zámek (sídlo elity)": {
            "cs": "zámek (sídlo elity)",
            "en": "châteaux",
            "sub": "sídlo elity",
            "source": "teater",
            "source_id": "1439",
            "bare_cs": "zámek",
        },
    },
    "Other": {"keywords": {"cs": ["Dánsko"], "en": ["Denmark"]}},
}


@pytest.mark.skipif(not _SHIPPED_VOCAB.is_file(), reason="no built vocabulary here")
def test_the_untruncated_prompt_is_the_one_llm_run_sends_and_the_committed_sheet_shows():
    """`prompt_template.render_full` is what prompts/prompt_full.txt holds and what
    llm_run.build_system_prompt sends when the vocabulary fits; this module must send the
    same bytes, or a reviewer reads one prompt and a deployment sends another."""
    import prompt_template
    from vocab_manager import VocabularyManager

    config = prompt_template.load_run_config(_SHIPPED_CONFIG)
    manager = VocabularyManager(vocab_path=str(_SHIPPED_VOCAB))
    data = manager.load(auto_sync=False)
    prompt, labels = lcs.build_system_prompt(
        data,
        max_tokens=10**9,
        excluded_themes=lcs.excluded_prompt_themes(manager),
        prompt_config=config,
    )
    assert prompt == prompt_template.render_full(config)
    assert labels[0] == lcs.META_TERM and len(labels) == lcs.count_vocab_terms(
        data, lcs.excluded_prompt_themes(manager)
    )
    assert lcs.prompt_contradictions(manager, config) == []


def test_the_prompt_flags_select_the_blocks():
    strict, _ = lcs.build_system_prompt(
        _TOY, 10**9, prompt_config={"PROMPT_GEO_GUARDRAIL": "strict"}
    )
    relaxed, _ = lcs.build_system_prompt(
        _TOY,
        10**9,
        prompt_config={"PROMPT_GEO_GUARDRAIL": "preference", "PROMPT_EXAMPLES": "false"},
    )
    assert "NEVER select a country name" in strict and "EXAMPLES:" in strict
    assert "NEVER select a country name" not in relaxed and "EXAMPLES:" not in relaxed
    assert "Select a geographic, ethnic or dynastic term only when" in relaxed


def test_the_vocabulary_layout_follows_prompt_vocab_grouping():
    sub, _ = lcs.build_system_prompt(_TOY, 10**9, prompt_config={})
    flat, labels = lcs.build_system_prompt(
        _TOY, 10**9, prompt_config={"PROMPT_VOCAB_GROUPING": "flat"}
    )
    assert "--- Feature / objekt ---" in sub and "--- Activity Area / sídlo elity ---" in sub
    assert "--- " not in flat and "- kostel (church)" in flat
    # "Other" is withheld unless taxonomy_config.json says otherwise; meta-text comes first.
    assert labels == [lcs.META_TERM, "kostel", "GPS (navigační systém)", "zámek (sídlo elity)"]


def test_the_document_prompt_offers_the_same_vocabulary_in_the_same_layout():
    prompt, labels = lcs.build_document_system_prompt(
        _TOY, 10**9, prompt_config={"PROMPT_VOCAB_GROUPING": "facet"}
    )
    assert "--- Feature ---" in prompt and "--- Feature / objekt ---" not in prompt
    assert labels == lcs.build_system_prompt(_TOY, 10**9)[1]


def test_truncation_keeps_the_priority_order_and_meta_text_first():
    full, labels = lcs.build_system_prompt(_TOY, 10**9)
    _, cut = lcs.build_system_prompt(_TOY, lcs.approx_token_count(full) - 1)
    assert cut == labels[: len(cut)] and len(cut) < len(labels) and cut[0] == lcs.META_TERM


def test_category_maps_cover_only_the_labels_offered():
    id_lookup, strip_map = lcs.category_maps(_TOY, [lcs.META_TERM, "kostel", "zámek (sídlo elity)"])
    assert id_lookup == {
        "kostel": [{"source": "amcr", "id": "HES-000021"}, {"source": "teater", "id": "1333"}],
        "zámek (sídlo elity)": [{"source": "teater", "id": "1439"}],
    }
    assert strip_map == {"zámek (sídlo elity)": "zámek"}
    # A term the budget left out was never offered: nothing may claim to back it.
    assert lcs.category_maps(_TOY, [lcs.META_TERM]) == ({}, {})


def test_attach_category_ids_strips_only_a_qualifier_the_build_added():
    id_lookup, strip_map = lcs.category_maps(_TOY, lcs.build_system_prompt(_TOY, 10**9)[1])
    results = [
        {"enrichment": {"teater_category": "zámek (sídlo elity)"}},
        {"enrichment": {"teater_category": "GPS (navigační systém)"}},
        {"enrichment": {"teater_category": lcs.META_TERM}},
        {"no": "enrichment"},
    ]
    lcs.attach_category_ids(results, id_lookup, strip_map, emit_ids=True)
    assert results[0]["enrichment"] == {
        "teater_category": "zámek",
        "teater_category_ids": [{"source": "teater", "id": "1439"}],
    }
    # A source label with brackets of its own keeps them.
    assert results[1]["enrichment"]["teater_category"] == "GPS (navigační systém)"
    assert results[1]["enrichment"]["teater_category_ids"] == [{"source": "teater", "id": "130"}]
    assert results[2]["enrichment"]["teater_category_ids"] == []

    quiet = [{"enrichment": {"teater_category": "zámek (sídlo elity)"}}]
    lcs.attach_category_ids(quiet, id_lookup, strip_map, emit_ids=False)
    assert quiet[0]["enrichment"] == {"teater_category": "zámek"}


def test_prompt_contradictions_reads_the_wording_the_config_selects():
    class _Manager:
        def __init__(self):
            self.seen = []

        def geo_guardrail_problems(self, prompt_source):
            self.seen.append(prompt_source)
            return ["contradiction"] if "NEVER select a country name" in prompt_source else []

    manager = _Manager()
    assert lcs.prompt_contradictions(manager, {"PROMPT_GEO_GUARDRAIL": "strict"}) == [
        "contradiction"
    ]
    assert lcs.prompt_contradictions(manager, {"PROMPT_GEO_GUARDRAIL": "preference"}) == []
    assert lcs.prompt_contradictions(manager, {"PROMPT_GEO_GUARDRAIL": "off"}) == []
    assert manager.seen[-1] == ""


def test_credentials_in_the_config_never_reach_the_paradata():
    config = {
        "OPENROUTER_API_KEY": "sk-secret",
        "HF_TOKEN": "hf_secret",
        "openrouter_api_key": "sk-lower",
        "OPENROUTER_MODEL": "openai/gpt-4o-mini",
        "PROMPT_GEO_GUARDRAIL": "preference",
        "MAX_NEW_TOKENS": "2048",
    }
    assert lcs.redact_secrets(config) == {
        "OPENROUTER_MODEL": "openai/gpt-4o-mini",
        "PROMPT_GEO_GUARDRAIL": "preference",
        "MAX_NEW_TOKENS": "2048",
    }


def test_the_paradata_config_holds_settings_only(tmp_path):
    """atrium-project#84 decision 1(c): a run's paradata `config` keeps the settings of llm_config.txt
    and none of its files or folders (they are input entries); credentials stay out, and a model id is
    kept as given."""
    config = {
        "INPUT_DIR": f"{tmp_path}/in/",
        "OUTPUT_DIR": "data_samples/out",
        "VOCAB_PATH": "/srv/vocab/union_nested.json",
        "paradata_dir": "../paradata",
        "PROMPT_TEMPLATE": "prompts/output_template.json",
        "COMPOSITE_HALVES_PATH": "",
        "HF_TOKEN": "hf_secret",
        "MODEL": "Qwen/Qwen2.5-7B-Instruct",
        "INCLUDE_NON_TEXT": "true",
    }
    assert lcs.paradata_config(config) == {
        "MODEL": "Qwen/Qwen2.5-7B-Instruct",
        "INCLUDE_NON_TEXT": "true",
    }


def test_the_files_a_run_reads_are_input_entries(tmp_path):
    """Decisions 1(c) and 2: the config file, the vocabulary with its sidecar, the prompt template and
    the composite halves are named by file name and SHA-512; the prompt's fingerprint is its template's
    entry, so no `prompt.sha512` (and no SHA-256) is left in llm_run's config."""
    config_file = tmp_path / "llm_config.txt"
    config_file.write_text("MODEL=x\n", encoding="utf-8")
    vocab = tmp_path / "union_nested.json"
    vocab.write_text("{}", encoding="utf-8")
    vocab.with_suffix(".meta.json").write_text("{}", encoding="utf-8")
    halves = tmp_path / "halves.csv"
    halves.write_text("half,label\n", encoding="utf-8")
    template = tmp_path / "template.txt"
    template.write_text("{instructions}", encoding="utf-8")
    config = {"PROMPT_TEMPLATE": str(template), "COMPOSITE_HALVES_PATH": str(halves)}
    files = lcs.run_input_files(config, str(vocab), config_file=str(config_file))
    assert [Path(f).name for f in files] == [
        "llm_config.txt",
        "union_nested.json",
        "union_nested.meta.json",
        "template.txt",
        "halves.csv",
    ]
    off = lcs.run_input_files({**config, "ACCEPT_COMPOSITE_HALVES": "false"}, str(vocab))
    assert "halves.csv" not in [Path(f).name for f in off]
    source = (Path(__file__).resolve().parent.parent / "llm_run.py").read_text(encoding="utf-8")
    assert '"sha512": prompt' not in source and "hashlib.sha256" not in source
    assert "logger.add_input_files(*run_input_files(" in source


# ── several terms a line (atrium-keyword-extract#2, 2026-12-04) ────────────────────────────

_MULTI_TERMS = ["kostel", "hradiště", "jáma odpadní/jímka", "Nerelevantní (meta-text)", "sonda"]
_MULTI_HALVES = {"jímka": "jáma odpadní/jímka"}


def _answer(**fields):
    base = {"extracted_keywords_cs": ["k"], "extracted_keywords_en": ["k"], "confidence_score": 0.8}
    return json.dumps({**base, **fields}, ensure_ascii=False)


def test_the_further_terms_are_required_of_a_decoder_and_capped():
    """A guided decoder must write the list; its length is TERMS_PER_LINE - 1. At one term a line
    the schema has no list at all."""
    schema = build_schema(_MULTI_TERMS, _MULTI_HALVES, 3).model_json_schema()
    assert "additional_categories" in schema["required"]
    assert schema["properties"]["additional_categories"]["maxItems"] == 2
    assert (
        "additional_categories"
        not in build_schema(_MULTI_TERMS, _MULTI_HALVES, 1).model_json_schema()["properties"]
    )


def test_a_reply_without_the_list_names_no_further_term():
    """json_object mode sends no schema: a reply that leaves the list out keeps its line."""
    out = validate_llm_output(
        _answer(teater_category="kostel"), build_schema(_MULTI_TERMS, _MULTI_HALVES, 3), "d", 1, 1
    )
    assert out["teater_category"] == "kostel" and out["additional_categories"] == []


def test_further_terms_take_the_vocabularys_spelling_and_drop_repeats_before_the_count():
    model = build_schema(_MULTI_TERMS, _MULTI_HALVES, 3)
    reply = _answer(
        teater_category="kostel",
        additional_categories=[
            "Hradiště",
            "kostel",
            "Nerelevantní (meta-text)",
            "hradiště",
            "jímka",
        ],
    )
    out = validate_llm_output(reply, model, "d", 1, 1)
    assert out["additional_categories"] == ["hradiště", "jáma odpadní/jímka"]


def test_more_distinct_further_terms_than_asked_for_fail_the_line():
    model = build_schema(_MULTI_TERMS, _MULTI_HALVES, 2)
    reply = _answer(teater_category="kostel", additional_categories=["hradiště", "sonda"])
    with pytest.raises(ValueError, match="Persistent validation error"):
        validate_llm_output(reply, model, "d", 1, 1)


def test_a_meta_text_line_keeps_no_keyword_and_no_further_term():
    model = build_schema(_MULTI_TERMS, _MULTI_HALVES, 3)
    reply = _answer(teater_category="Nerelevantní (meta-text)", additional_categories=["sonda"])
    out = validate_llm_output(reply, model, "d", 1, 1)
    assert out["additional_categories"] == [] and out["extracted_keywords_cs"] == []


def test_further_terms_get_their_records_in_order_and_the_same_concept_goes():
    """One id list per further term; a term standing for exactly an earlier term's records is that
    concept again and goes; two qualified labels of one spelling become one term with both records."""
    id_lookup = {
        "kostel": [{"source": "amcr", "id": "HES-1"}],
        "chrám": [{"source": "amcr", "id": "HES-1"}],
        "zámek (sídlo)": [{"source": "teater", "id": "T1"}],
        "zámek (zámek)": [{"source": "amcr", "id": "HES-2"}],
        "sonda": [{"source": "amcr", "id": "HES-3"}],
    }
    strip = {"zámek (sídlo)": "zámek", "zámek (zámek)": "zámek"}
    results = [
        {
            "enrichment": {
                "teater_category": "kostel",
                "additional_categories": ["chrám", "zámek (sídlo)", "zámek (zámek)", "sonda"],
            }
        }
    ]
    lcs.attach_category_ids(results, id_lookup, strip)
    enrichment = results[0]["enrichment"]
    assert enrichment["additional_categories"] == ["zámek", "sonda"]
    assert enrichment["additional_category_ids"] == [
        [{"source": "teater", "id": "T1"}, {"source": "amcr", "id": "HES-2"}],
        [{"source": "amcr", "id": "HES-3"}],
    ]
    assert id_lookup["zámek (sídlo)"] == [{"source": "teater", "id": "T1"}], (
        "the lookup is not mutated"
    )
    off = [{"enrichment": {"teater_category": "kostel", "additional_categories": ["sonda"]}}]
    lcs.attach_category_ids(off, id_lookup, strip, emit_ids=False)
    assert "additional_category_ids" not in off[0]["enrichment"]
    assert off[0]["enrichment"]["additional_categories"] == ["sonda"]


def test_the_document_header_names_the_further_terms_above_one():
    assert "additional_categories" not in lcs.document_system_header(1)
    header = lcs.document_system_header(3)
    assert "additional_categories: a JSON ARRAY of at most 2 other entries" in header
    assert header.index("confidence_score") < header.index("additional_categories")


def test_a_document_item_keeps_its_further_terms_and_an_unknown_one_fails_the_document():
    model = build_document_schema(_MULTI_TERMS, _MULTI_HALVES, 3)
    good = {
        "locator": "a",
        "page": "1",
        "teater_category": "kostel",
        "confidence_score": 0.7,
        "additional_categories": ["Hradiště", "jímka"],
    }
    validated, dropped = lcs._repair_document_response(
        json.dumps({"items": [good]}, ensure_ascii=False), model, "d"
    )
    assert dropped == []
    assert lcs.answer_dump(validated.items[0])["additional_categories"] == [
        "hradiště",
        "jáma odpadní/jímka",
    ]
    bad = dict(good, additional_categories=["chrám", "kostel", "sonda", "hradiště"])
    validated, dropped = lcs._repair_document_response(
        json.dumps({"items": [bad]}, ensure_ascii=False), model, "d"
    )
    assert any("'chrám' is not in the vocabulary" in reason for reason in dropped)
    assert any("further terms, at most 2" in reason for reason in dropped)


def test_a_batch_file_without_ids_leaves_the_results_whole():
    """atrium-project#84, 13 December: every term keeps its concept IDs in what a record is written
    from; `EMIT_CATEGORY_IDS=false` drops them from a batch's own result file only."""
    results = [
        {
            "line": 1,
            "enrichment": {
                "teater_category": "kostel",
                "teater_category_ids": [{"source": "amcr", "id": "HES-1"}],
                "additional_categories": ["hrob"],
                "additional_category_ids": [[{"source": "amcr", "id": "HES-2"}]],
            },
        },
        {"line": 2},
    ]
    stripped = lcs.without_category_ids(results)
    assert stripped[0]["enrichment"] == {
        "teater_category": "kostel",
        "additional_categories": ["hrob"],
    }
    assert stripped[1] == {"line": 2}
    assert results[0]["enrichment"]["additional_category_ids"] == [
        [{"source": "amcr", "id": "HES-2"}]
    ]
