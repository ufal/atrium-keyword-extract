"""
tests/test_llm_run.py — the llm_run.py entry point, without a GPU.

Schema construction, system-prompt assembly with its token-budget truncation, the id/qualifier
passthrough (issue #6, B2/B3/C4), the abort-marker sidecar, the inputs and the record options,
and two whole runs through the real vLLM document loop with a fake engine: a record in and out,
and a failed line that writes nothing. Real inference needs a model and a GPU.

llm_run imports torch and transformers at module scope, so this file skips on a machine without
them rather than failing; the docker-tool test lane has both (through sentence-transformers), so
it runs there. pysqlite3 is optional in llm_run.py itself (it stands in for an old system SQLite)
and is not required here: requiring it skipped this file in every CI lane. The schema, truncation
and abort-marker cases came with llm-enrich's copy of the engine (atrium-digital-convert 31534d5,
atrium-keyword-extract#1).
"""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import llm_run  # noqa: E402
import llm_utils  # noqa: E402

VOCAB_DATA = {
    "Artefact": {
        "priority": 6,
        "in_prompt": True,
        "zámek": {
            "cs": "zámek",
            "en": "lock",
            "sub": "",
            "source": "amcr",
            "source_id": "HES-000817",
            "discarded_ids": [
                {"source": "teater", "id": "2358", "scheme": "1788", "cs": "zámek", "en": "lock"}
            ],
        },
    },
    "Activity Area": {
        "priority": 8,
        "in_prompt": True,
        "zámek (sídlo elity)": {
            "cs": "zámek (sídlo elity)",
            "en": "châteaux",
            "sub": "sídlo elity",
            "source": "teater",
            "source_id": "1439",
            "discarded_ids": [],
            "bare_cs": "zámek",
        },
    },
    "Other": {"priority": -1, "in_prompt": False, "keywords": {}},
}

#: The legacy flat shape (`{"keywords": {"cs": [...], "en": [...]}}`), still read.
_VOCAB = {
    "Structures": {"keywords": {"cs": ["kostel", "hrad"], "en": ["church", "castle"]}},
    "Periods": {"keywords": {"cs": ["středověk"], "en": ["Middle Ages"]}},
}


class _FakeTokenizer:
    """count_tokens() takes the ``tokenizer.encode(text)`` branch for anything without
    a ``tokenize`` method (that branch is reserved for llama.cpp-style tokenizers)."""

    def encode(self, text: str) -> list:
        return text.split()


def _tokenizer():
    return _FakeTokenizer()


# ── build_schema ─────────────────────────────────────────────────────────────


def test_build_schema_empty_raises():
    with pytest.raises(ValueError, match="term_names is empty"):
        llm_run.build_schema([])


def test_build_schema_accepts_valid_category():
    Model = llm_run.build_schema(["kostel", "hrad"])
    inst = Model(
        extracted_keywords_cs=["věž"],
        extracted_keywords_en=["tower"],
        teater_category="hrad",
        confidence_score=0.8,
    )
    assert inst.category_name() == "hrad"


def test_one_term_per_line_has_no_additional_categories():
    Model = llm_run.build_schema(["kostel", "hrad"])
    assert "additional_categories" not in Model.model_fields
    inst = Model(
        extracted_keywords_cs=[],
        extracted_keywords_en=[],
        teater_category="hrad",
        confidence_score=0.8,
    )
    assert inst.category_names() == ["hrad"]


def test_ranked_terms_keep_the_most_important_first_and_each_once():
    """atrium-keyword-extract#2: several terms a line, the most relevant first (3 by default, at most 3)."""
    Model = llm_run.build_schema(["kostel", "hrad", "věž"], terms_per_line=3)
    inst = Model(
        extracted_keywords_cs=["věž"],
        extracted_keywords_en=["tower"],
        teater_category="hrad",
        additional_categories=["věž", "hrad"],
        confidence_score=0.8,
    )
    assert inst.category_names() == ["hrad", "věž"], "the first term is not repeated"
    dumped = llm_utils.answer_dump(inst)
    assert dumped["teater_category"] == "hrad" and dumped["additional_categories"] == ["věž"]
    json.dumps(dumped)  # the enum members became the vocabulary's strings


def test_ranked_terms_are_capped_and_never_add_the_meta_term():
    """More distinct further terms than asked for fail the line; a repeat, including one in the
    other case of its first letter, names no further term and is dropped before the count."""
    from pydantic import ValidationError

    Model = llm_run.build_schema(
        ["kostel", "hrad", "věž", "Nerelevantní (meta-text)"], terms_per_line=2
    )
    with pytest.raises(ValidationError):
        Model(
            extracted_keywords_cs=[],
            extracted_keywords_en=[],
            teater_category="hrad",
            additional_categories=["kostel", "věž"],
            confidence_score=0.5,
        )
    repeated = Model(
        extracted_keywords_cs=[],
        extracted_keywords_en=[],
        teater_category="hrad",
        additional_categories=["kostel", "Kostel", "hrad"],
        confidence_score=0.5,
    )
    assert repeated.category_names() == ["hrad", "kostel"]
    inst = Model(
        extracted_keywords_cs=[],
        extracted_keywords_en=[],
        teater_category="hrad",
        additional_categories=["Nerelevantní (meta-text)"],
        confidence_score=0.5,
    )
    assert inst.category_names() == ["hrad"]


def test_the_ranked_terms_get_their_ids_and_bare_labels():
    records = [
        {
            "enrichment": {
                "teater_category": "hrad",
                "additional_categories": ["zámek (sídlo)", "věž"],
            }
        }
    ]
    id_lookup = {
        "hrad": [{"source": "amcr", "id": "H1"}],
        "zámek (sídlo)": [{"source": "amcr", "id": "Z1"}],
    }
    llm_run._attach_category_ids(records, id_lookup, {"zámek (sídlo)": "zámek"}, emit_ids=True)
    enrichment = records[0]["enrichment"]
    assert enrichment["additional_categories"] == ["zámek", "věž"]
    assert enrichment["additional_category_ids"] == [[{"source": "amcr", "id": "Z1"}], []]


def test_the_runner_reads_records_tables_and_teitok_and_refuses_anything_else(tmp_path):
    """The inputs of the line mode, a record first among them (the pipeline hands one over)."""
    names = ["CTX1.document.json", "CTX2.csv", "CTX3.teitok.xml", "notes.md", "CTX4.alto.xml"]
    for name in names:
        (tmp_path / name).write_text("x", encoding="utf-8")
    found = llm_run.collect_input_files(tmp_path)
    assert [p.name for p in found] == ["CTX1.document.json", "CTX2.csv", "CTX3.teitok.xml"]
    assert llm_run.collect_input_files(tmp_path / "CTX1.document.json") == [
        tmp_path / "CTX1.document.json"
    ]
    # A file named on purpose that the runner cannot read stops the run before the model loads.
    with pytest.raises(SystemExit, match="notes.md"):
        llm_run.collect_input_files(tmp_path / "notes.md")
    with pytest.raises(SystemExit, match="no input"):
        llm_run.collect_input_files(tmp_path / "missing")


def test_the_one_file_record_options_need_one_input_and_file_the_baseline(tmp_path):
    record = tmp_path / "CTX000000001.document.json"
    record.write_text("{}", encoding="utf-8")
    table = tmp_path / "CTX000000002.csv"
    table.write_text("text\n", encoding="utf-8")
    assert llm_run.prepare_document_json([record], None, None, None) is None
    assert llm_run.prepare_document_json([record], tmp_path, None, None) == tmp_path
    with pytest.raises(SystemExit, match="exactly one input"):
        llm_run.prepare_document_json([record, table], None, None, tmp_path / "out.json")
    # A record input is its own baseline, filed under its canonical doc_id.
    scratch = llm_run.prepare_document_json([record], None, None, tmp_path / "out.json")
    assert (scratch / "CTX000000001.document.json").read_text(encoding="utf-8") == "{}"
    # Another input takes the named baseline under the input's doc_id.
    scratch = llm_run.prepare_document_json([table], None, record, None)
    assert (scratch / "CTX000000002.document.json").is_file()
    with pytest.raises(SystemExit, match="not found"):
        llm_run.prepare_document_json([table], None, tmp_path / "none.json", None)


class _ChatTokenizer(_FakeTokenizer):
    """The two calls llm_utils makes of a tokenizer on the vLLM path."""

    bos_token_id = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
        return "\n".join(m["content"] for m in messages)

    def encode(self, text: str) -> list:
        return list(range(len(text.split())))


def _stub_vllm(monkeypatch, answer):
    """Everything of a vLLM run but the GPU: the engine answers ``answer`` to every line."""
    from types import SimpleNamespace

    class _Engine:
        def generate(self, prompts, _params):
            return [
                SimpleNamespace(
                    prompt_token_ids=p["prompt_token_ids"],
                    outputs=[
                        SimpleNamespace(text=json.dumps(answer, ensure_ascii=False), token_ids=[1])
                    ],
                )
                for p in prompts
            ]

    import sys
    import types

    # process_document_vllm checks that vLLM is importable; the engine itself is the fake above.
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setattr(llm_run, "_check_backend_deps", lambda *a: None)
    monkeypatch.setattr(llm_run, "log_gpu_info", lambda: None)
    monkeypatch.setattr(llm_run, "log_gpu_memory", lambda label="": None)
    monkeypatch.setattr(llm_run.llm_utils, "hub_offline", lambda: False)
    monkeypatch.setattr(llm_utils, "_guided_json_sampling_params", lambda schema, n: None)
    monkeypatch.setattr(
        llm_run,
        "load_vllm_engine",
        lambda **_kw: (_Engine(), _ChatTokenizer(), {"context_window": 100_000}),
    )


_ANSWER = {
    "extracted_keywords_cs": ["kostel"],
    "extracted_keywords_en": ["church"],
    "teater_category": "Kostel",  # the other case of the first letter: in the enum on this path
    "confidence_score": 0.9,
}


def _vllm_config(env):
    text = env.config.read_text(encoding="utf-8")
    env.config.write_text(text + "MODEL_KEY=qwen-3.8-27b-it\nBACKEND=vllm\n", encoding="utf-8")
    return str(env.config)


def test_a_local_run_writes_the_record_with_the_clients_writer(
    remote_client_env, seeded_baseline, monkeypatch
):
    """A record in, the record out with keyword-extract's `enrichment` block and every upstream
    block kept: the same write as the batch clients', through the real vLLM document loop."""
    from atrium_document import load_document

    env = remote_client_env
    _stub_vllm(monkeypatch, _ANSWER)
    out_path = env.root / "5_kw.json"

    llm_run.main(
        _vllm_config(env),
        input_path=seeded_baseline,
        output_dir=env.output_dir,
        document_json_out=out_path,
    )

    record = load_document(str(out_path))
    assert record["doc_id"] == env.doc_id
    for block in ("pages", "lines", "entities"):
        assert block in record, f"upstream {block!r} block was discarded"
    item = record["enrichment"]["items"][0]
    assert item["teater_category"] == "kostel"  # recorded as the vocabulary spells it
    assert item["page"] == "1" and item["line"] == 1  # the record's own page label
    assert (env.output_dir / f"{env.doc_id}_enriched.json").is_file()
    paradata = sorted((env.root / "paradata").glob("*.json"))
    assert paradata, "the run wrote no paradata"
    run = json.loads(paradata[-1].read_text(encoding="utf-8"))
    assert "/tmp" not in json.dumps(run.get("config", {})), "a local path reached the paradata"


def test_a_failed_line_writes_nothing_and_fails_the_run(
    remote_client_env, seeded_baseline, monkeypatch
):
    """An answer outside the vocabulary fails its line; the document writes nothing, no record
    included, and the run exits 1 (atrium-project#84, D13)."""
    env = remote_client_env
    _stub_vllm(monkeypatch, {**_ANSWER, "teater_category": "not a term"})

    with pytest.raises(SystemExit) as stop:
        llm_run.main(
            _vllm_config(env),
            input_path=seeded_baseline,
            output_dir=env.output_dir,
            document_json_dir=env.record_dir,
        )
    assert stop.value.code == 1
    assert not (env.output_dir / f"{env.doc_id}_enriched.json").exists()
    assert "enrichment" not in json.loads(seeded_baseline.read_text(encoding="utf-8"))


def test_build_schema_rejects_unknown_category():
    from pydantic import ValidationError

    Model = llm_run.build_schema(["kostel", "hrad"])
    with pytest.raises(ValidationError):
        Model(
            extracted_keywords_cs=[],
            extracted_keywords_en=[],
            teater_category="not-a-term",
            confidence_score=0.5,
        )


def test_build_schema_accepts_a_qualified_label_as_an_enum_value():
    surviving = ["Nerelevantní (meta-text)", "zámek", "zámek (sídlo elity)"]
    Model = llm_run.build_schema(surviving)
    instance = Model.model_validate(
        {
            "extracted_keywords_cs": ["zámek"],
            "extracted_keywords_en": ["chateau"],
            "teater_category": "zámek (sídlo elity)",
            "confidence_score": 0.9,
        }
    )
    assert instance.category_name() == "zámek (sídlo elity)"


def _enrichment(category):
    return {
        "extracted_keywords_cs": ["střep"],
        "extracted_keywords_en": ["sherd"],
        "teater_category": category,
        "confidence_score": 0.8,
    }


def test_build_schema_takes_either_case_of_the_first_letter():
    """Under the enum, a model that began the category with a capital letter could only end
    it as a capitalised label: `artefakt` came back as `Artemísion` (2026-10-12 runs)."""
    Model = llm_run.build_schema(["artefakt", "Artemísion", "Nerelevantní (meta-text)"])
    assert Model.model_validate(_enrichment("Artefakt")).category_name() == "artefakt"
    assert Model.model_validate(_enrichment("artemísion")).category_name() == "Artemísion"
    assert Model.model_validate(_enrichment("artefakt")).category_name() == "artefakt"
    meta = Model.model_validate(_enrichment("nerelevantní (meta-text)"))
    assert meta.category_name() == "Nerelevantní (meta-text)"
    enum_values = Model.model_json_schema()["$defs"]["TermEnum"]["enum"]
    assert {"Artefakt", "artefakt", "Artemísion", "artemísion"} <= set(enum_values)


def test_build_schema_decodes_a_half_and_records_its_composite():
    """Under the enum, `jímka` could only be finished as a label sharing its prefix
    (`jámová kultura`, 2026-10-16). An accepted half is an enum value of its own and is
    recorded as its composite (issue #2, Option 2)."""
    labels = ["Nerelevantní (meta-text)", "jáma odpadní/jímka", "jámová kultura"]
    Model = llm_run.build_schema(labels, {"jímka": "jáma odpadní/jímka"})
    assert Model.model_validate(_enrichment("jímka")).category_name() == "jáma odpadní/jímka"
    assert Model.model_validate(_enrichment("Jímka")).category_name() == "jáma odpadní/jímka"
    enum_values = Model.model_json_schema()["$defs"]["TermEnum"]["enum"]
    assert {"jímka", "Jímka"} <= set(enum_values)
    assert (
        "jímka" not in llm_run.build_schema(labels).model_json_schema()["$defs"]["TermEnum"]["enum"]
    )


def test_build_schema_keeps_a_label_whose_other_spelling_is_another_label():
    from pydantic import ValidationError

    Model = llm_run.build_schema(["Slované", "slované", "10–20 km"])
    assert Model.model_validate(_enrichment("Slované")).category_name() == "Slované"
    assert Model.model_validate(_enrichment("slované")).category_name() == "slované"
    assert len(Model.model_json_schema()["$defs"]["TermEnum"]["enum"]) == 3  # nothing added
    with pytest.raises(ValidationError):
        Model.model_validate(_enrichment("ARTEFAKT"))


# ── build_system_prompt ──────────────────────────────────────────────────────


def test_build_system_prompt_full_fit():
    prompt, terms, _, _ = llm_run.build_system_prompt(_VOCAB, _tokenizer(), max_tokens=100_000)
    # The mandatory meta-text fallback term is always injected first.
    assert terms[0] == "Nerelevantní (meta-text)"
    for cs in ("kostel", "hrad", "středověk"):
        assert cs in terms
        assert cs in prompt
    assert "THEMATIC VOCABULARY" in prompt


def test_build_system_prompt_truncates_under_tiny_budget():
    full, full_terms, _, _ = llm_run.build_system_prompt(_VOCAB, _tokenizer(), max_tokens=100_000)
    budget = llm_run.count_tokens(full, _tokenizer()) - 1
    trunc, trunc_terms, _, _ = llm_run.build_system_prompt(_VOCAB, _tokenizer(), max_tokens=budget)
    assert len(trunc_terms) < len(full_terms)
    assert len(trunc) < len(full)


def test_build_system_prompt_skip_truncation_keeps_full():
    # Even with a tiny budget, skip_truncation must return the full vocabulary
    # (used when vLLM prefix caching makes truncation pointless).
    _, terms, _, _ = llm_run.build_system_prompt(
        _VOCAB, _tokenizer(), max_tokens=1, skip_truncation=True
    )
    for cs in ("kostel", "hrad", "středověk"):
        assert cs in terms


def test_build_system_prompt_returns_id_lookup_and_strip_map():
    prompt, surviving, id_lookup, strip_map = llm_run.build_system_prompt(
        VOCAB_DATA, _tokenizer(), max_tokens=10**9
    )
    assert "zámek (sídlo elity)" in surviving
    assert "zámek" in surviving

    assert id_lookup["zámek"] == [
        {"source": "amcr", "id": "HES-000817"},
        {"source": "teater", "id": "2358"},
    ]
    assert id_lookup["zámek (sídlo elity)"] == [{"source": "teater", "id": "1439"}]
    assert strip_map == {"zámek (sídlo elity)": "zámek"}
    # the synthetic meta-text term carries no ids and must not appear in either map
    assert "Nerelevantní (meta-text)" not in id_lookup
    assert "Nerelevantní (meta-text)" not in strip_map


def test_build_system_prompt_id_lookup_survives_truncation():
    """A term dropped by the binary-search truncation must not leave a stale id_lookup
    entry — the model was never shown that label, so nothing should claim to back it."""
    tok = _tokenizer()
    # The injected "Nerelevantní (meta-text)" term is always first, so a budget sized
    # to exactly the meta-text-only prompt admits that one term and nothing else.
    meta_only_prompt, _, _, _ = llm_run.build_system_prompt({}, tok, max_tokens=10**9)
    budget = llm_run.count_tokens(meta_only_prompt, tok)

    prompt, surviving, id_lookup, strip_map = llm_run.build_system_prompt(
        VOCAB_DATA, tok, max_tokens=budget
    )
    assert surviving == ["Nerelevantní (meta-text)"]
    assert id_lookup == {}
    assert strip_map == {}


# ── _attach_category_ids (B2/B3/C4 post-inference passthrough) ─────────────────

ID_LOOKUP = {
    "zámek": [{"source": "amcr", "id": "HES-000817"}, {"source": "teater", "id": "2358"}],
    "zámek (sídlo elity)": [{"source": "teater", "id": "1439"}],
}
STRIP_MAP = {"zámek (sídlo elity)": "zámek"}


def test_attach_category_ids_strips_qualifier_and_attaches_full_id_set():
    results = [{"enrichment": {"teater_category": "zámek (sídlo elity)"}}]
    llm_run._attach_category_ids(results, ID_LOOKUP, STRIP_MAP, emit_ids=True)
    enrichment = results[0]["enrichment"]
    assert enrichment["teater_category"] == "zámek"  # bracket stripped
    assert enrichment["teater_category_ids"] == [{"source": "teater", "id": "1439"}]


def test_attach_category_ids_leaves_a_native_bracket_untouched():
    """A term that legitimately contains parentheses in its own source label (319 of
    them exist, e.g. 'GPS (navigační systém)') must never be stripped — only labels
    vocab_sources.to_term_pairs itself qualified (present in strip_map) are."""
    results = [{"enrichment": {"teater_category": "GPS (navigační systém)"}}]
    llm_run._attach_category_ids(results, {}, {}, emit_ids=True)
    assert results[0]["enrichment"]["teater_category"] == "GPS (navigační systém)"
    assert results[0]["enrichment"]["teater_category_ids"] == []


def test_attach_category_ids_can_be_disabled():
    results = [{"enrichment": {"teater_category": "zámek"}}]
    llm_run._attach_category_ids(results, ID_LOOKUP, STRIP_MAP, emit_ids=False)
    assert "teater_category_ids" not in results[0]["enrichment"]


# ── _write_abort_marker ──────────────────────────────────────────────────────


def test_write_abort_marker(tmp_path):
    out_file = tmp_path / "CTX1_enriched.json"
    llm_run._write_abort_marker(out_file, {"processed": 7, "skipped_error": 10}, reason="boom")
    marker = tmp_path / "CTX1_enriched.abort.json"
    assert marker.exists()
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["aborted"] is True
    assert data["abort_reason"] == "boom"
    assert data["processed_before_abort"] == 7
    assert data["errors_before_abort"] == 10


# ── offline GPU nodes: --download and the cache check before the load ────────


class _Loading(Exception):
    """Raised where the model load begins: the run got past its checks."""


def _run_until_loading(tmp_path, monkeypatch, offline, problem):
    import huggingface_hub

    monkeypatch.chdir(tmp_path)
    (tmp_path / "cfg.txt").write_text("MODEL_KEY=qwen-3.8-27b-it\nINPUT_DIR=in\n", encoding="utf-8")
    (tmp_path / "in").mkdir(exist_ok=True)
    monkeypatch.setattr(huggingface_hub, "is_offline_mode", lambda: offline)
    checked = []
    monkeypatch.setattr(
        llm_run.llm_utils, "cached_model_problem", lambda key: checked.append(key) or problem
    )
    monkeypatch.setattr(llm_run, "_check_backend_deps", lambda *a: None)
    monkeypatch.setattr(llm_run, "log_gpu_info", lambda: (_ for _ in ()).throw(_Loading()))
    with pytest.raises((_Loading, RuntimeError)) as err:
        llm_run.main("cfg.txt")
    return err.value, checked


def test_an_offline_run_stops_before_the_load_on_what_the_cache_lacks(tmp_path, monkeypatch):
    lacks = (
        "/hf/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4b lacks 1 of the 4 files the model loads: x"
    )
    stop, checked = _run_until_loading(tmp_path, monkeypatch, offline=True, problem=lacks)
    assert isinstance(stop, RuntimeError) and checked == ["qwen-3.8-27b-it"]
    assert lacks in str(stop) and "python llm_run.py --download qwen-3.8-27b-it" in str(stop)

    stop, _ = _run_until_loading(tmp_path, monkeypatch, offline=True, problem=None)
    assert isinstance(stop, _Loading)
    stop, checked = _run_until_loading(tmp_path, monkeypatch, offline=False, problem=lacks)
    assert isinstance(stop, _Loading) and checked == []  # online, the load downloads


def test_download_says_what_the_cache_holds(tmp_path, monkeypatch, capsys):
    """huggingface_hub reports the bytes it fetched, 0 B when the files were cached already."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cfg.txt").write_text("MODEL_KEY=qwen-3.8-27b-it\n", encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    (snapshot / "sub").mkdir(parents=True)
    (snapshot / "config.json").write_bytes(b"{}")
    with open(snapshot / "sub" / "model.safetensors", "wb") as f:
        f.truncate(1024**3 // 10)  # sparse: 0.1 GB that takes no disk
    keys = []
    monkeypatch.setattr(
        llm_run.llm_utils,
        "download_model_files",
        lambda key, token: keys.append(key) or str(snapshot),
    )
    llm_run.main("cfg.txt", download=[])
    llm_run.main("cfg.txt", download=["granite-4.1-30b", "gemma-4-12b-it"])
    assert keys == ["qwen-3.8-27b-it", "granite-4.1-30b", "gemma-4-12b-it"]
    assert capsys.readouterr().out.count(f"complete: 2 files, 0.1 GB in {snapshot}") == 3


def test_a_vocabulary_variant_sets_its_file_its_own_output_and_says_so():
    from vocab_manager import VOCAB_VARIANTS, vocab_variant_config

    config = vocab_variant_config(
        {"OUTPUT_DIR": "data_samples/KW_PER_DOC_LLM", "MODEL_KEY": "m"}, "amcr"
    )
    assert config["VOCAB_PATH"] == VOCAB_VARIANTS["amcr"] == "data_samples/vocab/amcr_nested.json"
    assert (
        config["OUTPUT_DIR"] == "data_samples/KW_PER_DOC_LLM_amcr"
        and config["VOCAB_VARIANT"] == "amcr"
    )
    assert set(VOCAB_VARIANTS) == {"amcr", "teater", "union"}
    for path in VOCAB_VARIANTS.values():
        assert (llm_run.Path(__file__).resolve().parent.parent / path).is_file(), path
    with pytest.raises(ValueError, match="unknown vocabulary variant"):
        vocab_variant_config({}, "aat")
