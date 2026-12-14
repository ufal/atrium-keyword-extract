"""
tests/test_prompt_template.py — the system prompt as data (issue #6, C1).

These run against the SHIPPED `prompts/system_prompt.txt` and `prompts/output_template.json`
rather than fixtures wherever the assertion is about what the pipeline actually sends.
A fixture would pass while the real prompt said something else, which is the failure
this module exists to prevent: the guardrail wording and `taxonomy_config.json` are one
decision held in two files, and the build gate can only enforce that if the text it
checks is the text the model gets.
"""

import json
from pathlib import Path

import pytest

import prompt_template as pt

REPO_ROOT = Path(__file__).resolve().parent.parent


def _blocks():
    return pt.load_blocks()


# ── template parsing ────────────────────────────────────────────────────────────


def test_shipped_template_parses_and_declares_every_required_block():
    blocks = _blocks()
    for name in pt.REQUIRED_BLOCKS:
        assert name in blocks, f"required block [[{name}]] missing from the shipped template"
    assert blocks["vocabulary.header"].endswith("THEMATIC VOCABULARY:\n")


def test_every_shipped_block_is_reachable():
    """A block with no flag and no required status would sit in the file rendering
    nothing — the exact dead config `validate_settings` refuses elsewhere."""
    known = (
        set(pt.REQUIRED_BLOCKS)
        | set(pt.BLOCK_FLAGS)
        | {pt.GEO_GUARDRAIL_BLOCK}
        | {pt.RANKED_TERMS_BLOCK}
    )
    assert set(_blocks()) <= known, f"unreachable blocks: {set(_blocks()) - known}"


def test_a_body_keeps_its_leading_blank_line_and_normalises_the_trailing_one(tmp_path):
    """Leading blank lines are load-bearing (that is how `vocabulary.header` asks for a
    blank line ahead of it); trailing ones are not, so an editor stripping whitespace
    cannot change the prompt."""
    f = tmp_path / "t.txt"
    f.write_text("[[a]]\n\nbody\n\n\n[[b]]\nx\n", encoding="utf-8")
    blocks = pt.load_blocks(f)
    assert blocks["a"] == "\nbody\n"
    assert blocks["b"] == "x\n"


def test_a_duplicate_block_is_an_error(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("[[a]]\nfirst\n[[a]]\nsecond\n", encoding="utf-8")
    with pytest.raises(pt.TemplateError, match="duplicate block"):
        pt.load_blocks(f)


def test_text_before_the_first_block_is_an_error(tmp_path):
    """Almost always a typo'd header; silently discarding it would drop prompt text."""
    f = tmp_path / "t.txt"
    f.write_text("[a]\noops\n[[role]]\nx\n", encoding="utf-8")
    with pytest.raises(pt.TemplateError, match="text before the first"):
        pt.load_blocks(f)


def test_comments_before_the_first_block_are_allowed(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("# a file comment\n\n[[role]]\nx\n", encoding="utf-8")
    assert pt.load_blocks(f) == {"role": "x\n"}


# ── block selection ─────────────────────────────────────────────────────────────


def test_default_config_renders_every_optional_block():
    """An absent flag means "on": a config that says nothing gets the prompt the
    pipeline has always sent, not a silently reduced one."""
    chosen = set(pt.selected_blocks(_blocks(), {}))
    assert set(pt.BLOCK_FLAGS) <= chosen
    assert "guardrail.geographic.preference" in chosen


@pytest.mark.parametrize("block,flag", sorted(pt.BLOCK_FLAGS.items(), key=lambda kv: kv[1]))
def test_each_flag_actually_removes_its_block(block, flag):
    blocks = _blocks()
    assert block in pt.selected_blocks(blocks, {})
    assert block not in pt.selected_blocks(blocks, {flag: "false"})


def test_required_blocks_ignore_every_flag():
    off = {v: "false" for v in pt.BLOCK_FLAGS.values()}
    chosen = pt.selected_blocks(_blocks(), off)
    assert set(pt.REQUIRED_BLOCKS) <= set(chosen)


def test_the_guardrail_renders_its_decided_wording_whatever_the_flags():
    off = {v: "false" for v in pt.BLOCK_FLAGS.values()}
    for config in ({}, {"PROMPT_GEO_GUARDRAIL": "preference"}, off):
        chosen = pt.selected_blocks(_blocks(), config)
        assert pt.GEO_GUARDRAIL_BLOCK in chosen
    assert "guardrail.geographic.strict" not in _blocks()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("PROMPT_GEO_GUARDRAIL", "strict"),
        ("PROMPT_GEO_GUARDRAIL", "off"),
        ("PROMPT_VOCAB_GROUPING", "flat"),
        ("PROMPT_VOCAB_GROUPING", "facet"),
    ],
)
def test_a_config_asking_for_a_wording_or_layout_that_moved_is_refused(flag, value):
    """`strict`, `off`, `facet` and `flat` are on the research branch. A config that still
    asks for one would otherwise get a prompt it does not describe."""
    with pytest.raises(pt.TemplateError, match=f"{flag}.*research branch"):
        pt.selected_blocks(_blocks(), {flag: value})


def test_the_decided_values_are_accepted_when_a_config_states_them():
    config = {"PROMPT_GEO_GUARDRAIL": " Preference ", "PROMPT_VOCAB_GROUPING": "facet_sub"}
    assert pt.resolve_geo_guardrail(config) == "preference"
    assert pt.resolve_grouping(config) == "facet_sub"


def test_a_template_missing_the_selected_guardrail_is_an_error(tmp_path):
    """Flag and template drifting apart must fail loudly: the prompt would otherwise
    silently carry no geographic rule while the config says it does."""
    f = tmp_path / "t.txt"
    f.write_text(
        "[[role]]\nr\n[[rule.json_only]]\nj\n[[vocabulary.header]]\nV:\n", encoding="utf-8"
    )
    with pytest.raises(pt.TemplateError, match="guardrail.geographic.preference"):
        pt.selected_blocks(pt.load_blocks(f), {})


# ── rendering ───────────────────────────────────────────────────────────────────


def test_preamble_ends_at_the_vocabulary_anchor_and_footer_follows_it():
    preamble, footer = pt.render({})
    assert preamble.endswith("THEMATIC VOCABULARY:\n")
    assert footer.startswith("\nEXAMPLES:")
    assert "EXAMPLES" not in preamble


#: The blocks added for issue #2 on 2026-10-16 (Option 1). With them off, the template renders
#: the prompt every run before them was made with.
_ISSUE2_FLAGS = ("PROMPT_CATEGORY_FROM_LIST", "PROMPT_MOST_SPECIFIC", "PROMPT_CONFIDENCE_RUBRIC")


def test_the_default_render_is_the_prompt_the_pipeline_shipped_with():
    """Byte-for-byte against the wording that was hard-coded in llm_run.py before the
    template existed. Moving text into a file must not change what the model reads —
    otherwise every score before and after this refactor is incomparable. The three issue-#2
    blocks (on by default) are switched off here, and one term a line is asked for, so the
    committed runs stay reproducible. Two sentences did change on purpose: `task.select` no longer
    says SINGLE, since several terms a line are the standard (#2, 2026-12-04), and the geographic
    guardrail is the relaxed wording (issue #6, M11/M12), the only one the template keeps."""
    preamble, footer = pt.render(
        {**{flag: "false" for flag in _ISSUE2_FLAGS}, pt.TERMS_PER_LINE_FLAG: "1"}
    )
    assert preamble == (
        "You are an expert archaeological data extractor. "
        "Analyze the MARKED LINE enclosed in <target_line> ... </target_line> "
        "within its surrounding document context.\n"
        "1. Extract ONLY archaeological entities, features, periods, or materials "
        "from the marked line. "
        "Do NOT extract names of researchers, dates, conjunctions, or "
        "administrative words.\n"
        "2. Select the most relevant category from the thematic vocabulary "
        "list below.\n"
        "CRITICAL: If the marked line is purely administrative, a table of contents, "
        "a generic heading (e.g. page numbers, titles, author names, 'Práce:', "
        "'Obsah:', literature references) or lacks direct archaeological context, "
        "you MUST select 'Nerelevantní (meta-text)'.\n"
        "Select a geographic, ethnic or dynastic term only when the line is genuinely "
        "about it; prefer an archaeological content term otherwise.\n"
        "When extracting keywords, normalize obvious OCR artifacts and typos to "
        "their correct Czech forms. "
        "Do NOT include garbled tokens or split words as keywords. "
        "Prefer the normalized phrase over the raw OCR text.\n"
        "You MUST use the exact Czech term as written in the vocabulary.\n"
        "You MUST respond ONLY with a valid JSON object matching the requested "
        "schema.\n\n"
        "THEMATIC VOCABULARY:\n"
    )
    assert footer == (
        "\nEXAMPLES:\n\n"
        'Input line: "Výzkum odhalil základy gotického kostela ze 14. '
        'století."\n'
        "Correct output:\n"
        "{\n"
        '  "extracted_keywords_cs": ["základy", "gotický kostel"],\n'
        '  "extracted_keywords_en": ["foundations", "Gothic church"],\n'
        '  "teater_category": "kostel",\n'
        '  "confidence_score": 0.92\n'
        "}\n\n"
        'Input line: "Praha, dne 6. října 1956, Dr. Solle"\n'
        "Correct output:\n"
        "{\n"
        '  "extracted_keywords_cs": [],\n'
        '  "extracted_keywords_en": [],\n'
        '  "teater_category": "Nerelevantní (meta-text)",\n'
        '  "confidence_score": 1.0\n'
        "}\n"
    )


def test_turning_a_block_off_removes_exactly_that_text():
    full, _ = pt.render({})
    without, _ = pt.render({"PROMPT_OCR_NORMALISATION": "false"})
    assert "normalize obvious OCR artifacts" in full
    assert "normalize obvious OCR artifacts" not in without
    # and nothing else moved
    assert len(full) > len(without)
    assert without == full.replace(_blocks()["rule.ocr_normalisation"], "")


def test_the_template_path_is_configurable(tmp_path):
    f = tmp_path / "variant.txt"
    f.write_text(
        "[[role]]\nvariant role\n[[guardrail.geographic.preference]]\ng\n"
        "[[rule.json_only]]\nj\n[[vocabulary.header]]\nV:\n",
        encoding="utf-8",
    )
    preamble, _ = pt.render({"PROMPT_TEMPLATE": str(f)})
    assert preamble.startswith("variant role")


# ── the guardrail's two halves ──────────────────────────────────────────────────


def test_guardrail_text_returns_the_wording_in_force():
    assert "genuinely about it" in pt.guardrail_text({})
    assert pt.guardrail_text({}) == pt.guardrail_text({"PROMPT_GEO_GUARDRAIL": "preference"})


def test_the_decided_wording_carries_none_of_the_markers_of_a_ban():
    """`geo_guardrail.prompt_markers` is how the build recognises a wording that forbids the
    geographic terms. The taxonomy reinstated them (`active` false), so the wording in force
    must not read as a ban, or the build would refuse the shipped vocabulary."""
    from vocab_manager import VocabularyManager

    manager = VocabularyManager(
        config_path=str(REPO_ROOT / "data_samples" / "taxonomy_config.json")
    )
    wording = pt.guardrail_text({}).lower()
    for marker in manager.geo_guardrail()["prompt_markers"]:
        assert marker.lower() not in wording, f"marker {marker!r} in the decided wording"


def test_the_shipped_config_and_the_shipped_taxonomy_agree():
    """The invariant vocab_build.py enforces, asserted here too so a bad pairing fails
    the fast test lane and not only the build."""
    from vocab_manager import VocabularyManager

    config = pt.load_run_config(REPO_ROOT / "llm_config.txt")
    manager = VocabularyManager(
        config_path=str(REPO_ROOT / "data_samples" / "taxonomy_config.json")
    )
    assert manager.geo_guardrail_problems(pt.guardrail_text(config)) == []


# ── the CLI: reading the prompt without a GPU run ───────────────────────────────


def test_blocks_lists_every_block_with_its_state(capsys):
    assert pt.main(["--blocks", "--set", "PROMPT_EXAMPLES=false"]) == 0
    out = capsys.readouterr().out
    for name in pt.load_blocks():
        assert name in out
    assert "[on ]" in out and "[off]" in out


def test_blocks_reports_a_token_cost_per_rule(capsys):
    """The instruction preamble competes with the vocabulary for one budget, so "is this
    rule worth its tokens" is a real question — and at a tight window a rule kept is
    terms dropped. The examples block is the expensive one."""
    assert pt.main(["--blocks"]) == 0
    out = capsys.readouterr().out
    assert "tokens of instructions" in out
    assert "tok" in out
    blocks = pt.load_blocks()
    assert pt.block_cost(blocks["examples"]) > pt.block_cost(blocks["rule.exact_term"])
    assert pt.block_cost(blocks["examples"]) > 100


def test_preview_prints_the_prompt_and_marks_where_the_vocabulary_goes(capsys):
    """The term list is 4 700 lines and lives in the built artifact; a preview that
    dumped it would be unreadable and would duplicate union_nested.json."""
    assert pt.main(["--preview"]) == 0
    out = capsys.readouterr().out
    assert "You are an expert archaeological data extractor" in out
    assert "genuinely about it" in out
    assert "the vocabulary term list is injected here" in out
    assert out.index("THEMATIC VOCABULARY") < out.index("EXAMPLES")


def test_diff_shows_exactly_the_block_a_flag_removes(capsys):
    """A wording decision in one command: what changes when a rule is switched off. A
    reviewer ruling on prompt text should be able to read the change, not infer it."""
    assert (
        pt.main(["--diff", "PROMPT_OCR_NORMALISATION=true", "PROMPT_OCR_NORMALISATION=false"]) == 0
    )
    out = capsys.readouterr().out
    changed = [
        ln for ln in out.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))
    ]
    assert changed and all(ln.startswith("-") for ln in changed)
    assert any("normalize obvious OCR artifacts" in ln for ln in changed)


def test_diff_of_two_identical_settings_says_so(capsys):
    assert pt.main(["--diff", "PROMPT_EXAMPLES=true", "PROMPT_EXAMPLES=true"]) == 0
    assert "no difference" in capsys.readouterr().out


def test_a_malformed_set_is_rejected():
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        pt.main(["--preview", "--set", "PROMPT_EXAMPLES"])


def test_no_action_prints_help_rather_than_doing_something(capsys):
    assert pt.main([]) == 2


# ── the committed output template ───────────────────────────────────────────────


def test_output_template_is_valid_and_documents_the_record_shape():
    tpl = pt.output_template()
    assert tpl["shape"] == "array of records"
    assert tpl["example_records"], "the template must carry at least one example record"
    for record in tpl["example_records"]:
        assert set(record) >= {
            "file_id",
            "page",
            "line",
            "categ",
            "quality_score",
            "original_text",
            "enrichment",
        }


def test_output_template_fields_match_the_documented_field_list():
    """The prose `fields` block and the machine-readable `example_records` are two
    statements of the same contract; a reader who trusts one must not be misled."""
    tpl = pt.output_template()
    documented = set(tpl["fields"]["enrichment"])
    for record in tpl["example_records"]:
        assert set(record["enrichment"]) == documented


#: What the model returns at more than one term a line (llm_client_shared.build_schema), and what
#: is attached after inference (llm_client_shared.attach_category_ids).
_MODEL_FIELDS = {
    "extracted_keywords_cs",
    "extracted_keywords_en",
    "teater_category",
    "additional_categories",
    "confidence_score",
}
_ATTACHED_FIELDS = {"teater_category_ids", "additional_category_ids"}


def test_output_template_matches_the_schema_the_model_is_given():
    """The fields `build_schema` declares (llm_client_shared.py, one copy for every path) must be
    exactly the ones the template says the model returns; the id lists are the additions,
    attached after inference rather than generated. Read from the source: this file also runs in
    the vocabulary-drift lane, which installs no pydantic."""
    import re

    src = (REPO_ROOT / "llm_client_shared.py").read_text(encoding="utf-8")

    def declared(field):
        return re.search(rf"^\s+{field}: ", src, re.MULTILINE) is not None

    assert all(declared(f) for f in _MODEL_FIELDS), sorted(
        f for f in _MODEL_FIELDS if not declared(f)
    )
    assert not any(declared(f) for f in _ATTACHED_FIELDS), (
        "the id lists are attached, not generated"
    )
    assert set(pt.output_record_fields()) == _MODEL_FIELDS | _ATTACHED_FIELDS


def test_the_prompt_examples_agree_with_the_output_template():
    """The examples in the prompt teach the model the output shape; the template
    documents it for consumers. They are the same contract stated twice, so they get
    checked against each other rather than trusted separately."""
    _, footer = pt.render({})
    example_blocks = [b for b in footer.split("Correct output:\n")[1:]]
    assert len(example_blocks) >= 2

    model_fields = set(pt.output_record_fields()) - _ATTACHED_FIELDS
    for block in example_blocks:
        obj = json.loads(block[block.index("{") : block.index("}") + 1])
        assert set(obj) == model_fields, f"prompt example fields {set(obj)} != {model_fields}"


def test_the_metatext_example_shows_empty_keyword_arrays():
    """A rule the pipeline also enforces in code (llm_client_shared.answer_dump blanks them). The
    example must not contradict it, or the model is being shown one thing and corrected after."""
    _, footer = pt.render({})
    block = footer.split("Correct output:\n")[2]
    obj = json.loads(block[block.index("{") : block.index("}") + 1])
    assert obj["teater_category"] == "Nerelevantní (meta-text)"
    assert obj["extracted_keywords_cs"] == []
    assert obj["extracted_keywords_en"] == []


# ── the vocabulary half (shared with llm_client_shared.build_system_prompt) ──────
#
# `vocabulary_terms` and `vocabulary_block` were lifted verbatim out of the GPU path's
# `llm_run.build_system_prompt` (now on the `research` branch) so that `--full` renders
# the prompt the pipeline actually sends. The risk that creates is a silent transcription error: the extraction
# would still run, still look plausible, and quietly render a different prompt than the
# one under test elsewhere. `_reference_terms` / `_reference_block` below are the
# pre-extraction code, kept as the independent second opinion, and the first test asserts
# byte equality against the real 4 711-term artifact.

VOCAB_FILE = REPO_ROOT / "data_samples" / "vocab" / "union_nested.json"


def _reference_terms(vocab_data, excluded_themes=None):
    skip = {"other"} if excluded_themes is None else {t.lower() for t in excluded_themes}
    raw_terms = [
        {
            "theme": "Administrative / Meta",
            "sub": "",
            "cs": "Nerelevantní (meta-text)",
            "en": "Irrelevant / Meta-text",
        }
    ]
    for theme, data in vocab_data.items():
        if theme.startswith("_") or theme.lower() in skip:
            continue
        if isinstance(data, dict):
            if "keywords" in data and isinstance(data["keywords"], dict):
                cs_list = data["keywords"].get("cs", [])
                en_list = data["keywords"].get("en", [])
                for i, cs_key in enumerate(cs_list):
                    en = en_list[i] if i < len(en_list) else cs_key
                    raw_terms.append({"theme": theme, "sub": "", "cs": cs_key, "en": en})
            else:
                for cs_key, pair in data.items():
                    en = pair.get("en", cs_key) if isinstance(pair, dict) else cs_key
                    sub = pair.get("sub", "") if isinstance(pair, dict) else ""
                    term = {"theme": theme, "sub": sub, "cs": cs_key, "en": en}
                    if isinstance(pair, dict) and pair.get("source") and pair.get("source_id"):
                        term["ids"] = [{"source": pair["source"], "id": pair["source_id"]}] + [
                            {"source": d["source"], "id": d["id"]}
                            for d in (pair.get("discarded_ids") or [])
                        ]
                        if pair.get("bare_cs"):
                            term["bare_cs"] = pair["bare_cs"]
                    raw_terms.append(term)
    return raw_terms


def _reference_block(term_list):
    groups = {}
    for t in term_list:
        key = (t["theme"], t.get("sub") or "")
        groups.setdefault(key, []).append(f"{t['cs']} ({t['en']})")
    prompt = ""
    for (theme_name, sub_name), lines in groups.items():
        title = f"{theme_name} / {sub_name}" if sub_name else theme_name
        prompt += f"\n--- {title} ---\n"
        prompt += "\n".join(f"- {line}" for line in lines) + "\n"
    return prompt


def _shipped_vocab():
    if not VOCAB_FILE.exists():
        pytest.skip("union_nested.json not built")
    return json.loads(VOCAB_FILE.read_text(encoding="utf-8"))


def test_the_extracted_renderer_reproduces_the_reference_implementation_byte_for_byte():
    vocab = _shipped_vocab()
    withheld = pt.themes_withheld()

    assert pt.vocabulary_terms(vocab, withheld) == _reference_terms(vocab, withheld)
    assert pt.vocabulary_block(pt.vocabulary_terms(vocab, withheld)) == _reference_block(
        _reference_terms(vocab, withheld)
    )


def test_vocabulary_terms_defaults_to_withholding_only_other():
    vocab = {
        "Artefact": {"nůž": {"en": "knife", "sub": "tools"}},
        "Other": {"cosi": {"en": "something"}},
    }
    labels = {t["cs"] for t in pt.vocabulary_terms(vocab)}
    assert "nůž" in labels
    assert "cosi" not in labels, "the default must match build_system_prompt's own"


def test_the_meta_text_sentinel_is_always_first_and_carries_no_ids():
    """It is the answer for a line that is not archaeology, so it cannot depend on which
    facets are in the vocabulary — and it must not look like a term with a source id,
    or `_id_lookup_and_strip_map` would claim records back it."""
    terms = pt.vocabulary_terms({})
    assert terms[0]["cs"] == "Nerelevantní (meta-text)"
    assert "ids" not in terms[0]


def test_vocabulary_terms_carries_ids_and_bare_cs_through():
    vocab = {
        "Feature": {
            "zámek (sídlo elity)": {
                "en": "chateau",
                "source": "teater",
                "source_id": "1439",
                "bare_cs": "zámek",
                "discarded_ids": [{"source": "amcr", "id": "HES-000817"}],
            }
        }
    }
    term = pt.vocabulary_terms(vocab, [])[1]
    assert term["ids"] == [
        {"source": "teater", "id": "1439"},
        {"source": "amcr", "id": "HES-000817"},
    ]
    assert term["bare_cs"] == "zámek"
    assert "bare_cs" not in pt.vocabulary_block([term]), "internals must not reach the prompt"


def test_themes_withheld_reads_in_prompt_from_the_shipped_taxonomy_config(tmp_path):
    assert pt.themes_withheld() == {"other"}, "the shipped config withholds only Other"

    config = tmp_path / "taxonomy_config.json"
    config.write_text(
        json.dumps(
            {
                "_settings": {"tie_break": []},
                "Artefact": {"priority": 5},
                "Draft": {"priority": 0, "in_prompt": False},
                "Other": {"priority": 0, "in_prompt": True},
            }
        ),
        encoding="utf-8",
    )
    assert pt.themes_withheld(config) == {"draft"}


def test_render_full_is_the_preamble_then_the_terms_then_the_footer():
    _shipped_vocab()
    preamble, footer = pt.render({})
    full = pt.render_full({})

    assert full.startswith(preamble)
    assert full.endswith(footer)
    assert "… the vocabulary term list is injected here …" not in full
    assert "\n--- Administrative / Meta ---\n" in full


def test_render_full_renders_every_term_the_prompt_offers():
    vocab = _shipped_vocab()
    terms = pt.vocabulary_terms(vocab, pt.themes_withheld())
    full = pt.render_full({})
    # one bullet per term, plus the sentinel, and nothing else claiming to be one
    assert full.count("\n- ") == len(terms)


def test_render_full_respects_the_prompt_flags():
    """The instruction half of --full is the configured one — otherwise a reviewer would
    read a prompt nobody sends."""
    _shipped_vocab()
    on = pt.render_full({})
    off = pt.render_full({"PROMPT_OCR_NORMALISATION": "false"})
    assert "normalize obvious OCR artifacts" in on
    assert "normalize obvious OCR artifacts" not in off


def test_render_full_says_how_to_fix_a_missing_vocabulary(tmp_path):
    with pytest.raises(pt.TemplateError) as excinfo:
        pt.render_full({}, vocab_path=tmp_path / "absent.json")
    assert "vocab_build.py --from-flat" in str(excinfo.value)


def test_full_cli_prints_the_whole_prompt(capsys):
    _shipped_vocab()
    assert pt.main(["--full"]) == 0
    out = capsys.readouterr().out
    assert "THEMATIC VOCABULARY:" in out
    assert "--- Administrative / Meta ---" in out
    assert out.rstrip().endswith("}"), "the examples footer must be the last thing printed"


# ── the vocabulary layout (facet and sub-group, M2) ──────────────────────────────


def test_the_shipped_grouping_is_the_prompt_that_was_always_sent():
    """The layout must be byte-identical to the one the pipeline has always used, or every
    earlier run becomes incomparable with every later one."""
    vocab = _shipped_vocab()
    terms = pt.vocabulary_terms(vocab, pt.themes_withheld())
    assert pt.vocabulary_block(terms) == _reference_block(terms)


def test_group_titles_reports_the_headers_the_block_emits():
    terms = [
        {"theme": "Feature", "sub": "objekt", "cs": "a", "en": "a"},
        {"theme": "Feature", "sub": "areál", "cs": "b", "en": "b"},
        {"theme": "Artefact", "sub": "", "cs": "c", "en": "c"},
    ]
    assert pt.group_titles(terms) == ["Feature / objekt", "Feature / areál", "Artefact"]


def test_the_shipped_config_leaves_the_decided_values_to_the_code():
    config = pt.load_run_config(REPO_ROOT / "llm_config.txt")
    assert pt.GROUPING_FLAG not in config and pt.GEO_GUARDRAIL_FLAG not in config


def test_render_full_and_the_banner_show_the_layout():
    _shipped_vocab()
    assert "--- Chronology / geologická doba ---" in pt.render_full({})
    assert "geo guardrail: preference, vocabulary grouping: facet_sub" in pt.describe({})


# ── the committed prompt sheets ─────────────────────────────────────────────────


def test_the_committed_sheets_match_a_fresh_render():
    """`prompts/prompt_*.txt` are generated files the reviewers read. They move whenever
    the vocabulary, a `PROMPT_*` flag or the template changes — and none of those edits
    touches the sheets, which is how `union_nested.json` went stale twice."""
    _shipped_vocab()
    config = pt.load_run_config(REPO_ROOT / "llm_config.txt")
    assert pt.stale_sheets(config) == [], "regenerate with `python3 prompt_template.py --write`"


def test_a_tampered_sheet_is_reported_stale(tmp_path):
    config = pt.load_run_config(REPO_ROOT / "llm_config.txt")
    pt.write_sheets(config, tmp_path)
    assert pt.stale_sheets(config, tmp_path) == []

    (tmp_path / "prompt_blocks.txt").write_text("nonsense\n", encoding="utf-8")
    assert pt.stale_sheets(config, tmp_path) == ["prompt_blocks.txt"]


def test_a_missing_sheet_is_reported_stale(tmp_path):
    config = pt.load_run_config(REPO_ROOT / "llm_config.txt")
    pt.write_sheets(config, tmp_path)
    (tmp_path / "prompt_full.txt").unlink()
    assert "prompt_full.txt" in pt.stale_sheets(config, tmp_path)


def test_write_is_idempotent_and_reports_only_what_it_changed(tmp_path):
    config = pt.load_run_config(REPO_ROOT / "llm_config.txt")
    assert sorted(pt.write_sheets(config, tmp_path)) == sorted(pt.sheet_contents(config))
    assert pt.write_sheets(config, tmp_path) == []


def test_the_sheets_follow_the_flags_they_document(tmp_path):
    """A sheet generated under different flags must differ — otherwise `--check` would
    pass against a configuration the sheets do not describe."""
    without = pt.sheet_contents({"PROMPT_EXAMPLES": "false"})
    shipped = pt.sheet_contents(pt.load_run_config(REPO_ROOT / "llm_config.txt"))

    assert without["prompt_preview.txt"] != shipped["prompt_preview.txt"]
    assert without["prompt_full.txt"] != shipped["prompt_full.txt"]
    assert "[off] examples" in without["prompt_blocks.txt"]


def test_the_sheets_are_exactly_what_the_cli_prints(capsys):
    """`--write` and a shell redirect must produce the same bytes, or the RUNBOOK's two
    documented ways of getting a sheet would disagree."""
    _shipped_vocab()
    config = pt.load_run_config(REPO_ROOT / "llm_config.txt")
    sheets = pt.sheet_contents(config)

    for flag, name in (("--blocks", "prompt_blocks.txt"), ("--preview", "prompt_preview.txt")):
        capsys.readouterr()
        assert pt.main([flag]) == 0
        assert capsys.readouterr().out == sheets[name]


def test_check_exits_1_on_drift_and_0_when_current(tmp_path, monkeypatch, capsys):
    config_file = REPO_ROOT / "llm_config.txt"
    monkeypatch.setattr(pt, "SHEET_DIR", tmp_path)
    assert pt.main(["--check", "--config", str(config_file)]) == 1
    capsys.readouterr()
    assert pt.main(["--write", "--config", str(config_file)]) == 0
    assert pt.main(["--check", "--config", str(config_file)]) == 0
    assert "match the configured prompt" in capsys.readouterr().out


def test_the_issue2_blocks_sit_before_the_vocabulary_and_render_by_default():
    """Blocks after `vocabulary.header` would reach the model after 4,711 terms."""
    names = pt.selected_blocks(_blocks(), {})
    anchor = names.index(pt.VOCABULARY_ANCHOR)
    for block in ("rule.category_from_list", "rule.most_specific", "rule.confidence"):
        assert block in names and names.index(block) < anchor
    preamble, _footer = pt.render({})
    assert 'starting with "- "' in preamble and "confidence_score says" in preamble


# ── ranked terms (atrium-keyword-extract#2, 2026-11-13) ─────────────────────────────────


def test_three_terms_a_line_are_the_default_and_render_the_ranked_block():
    """Several terms a line are the standard (atrium-keyword-extract#2, 2026-12-04): three by
    default, also for a config without the key, and the shipped config says so."""
    assert pt.resolve_terms_per_line({}) == pt.resolve_terms_per_line(None) == 3
    assert pt.RANKED_TERMS_BLOCK in pt.selected_blocks(_blocks(), {})
    shipped = (REPO_ROOT / "llm_config.txt").read_text(encoding="utf-8")
    assert "\nTERMS_PER_LINE=3\n" in shipped


def test_one_term_a_line_renders_no_ranked_block_and_no_further_terms():
    config = {pt.TERMS_PER_LINE_FLAG: "1"}
    assert pt.RANKED_TERMS_BLOCK not in pt.selected_blocks(_blocks(), config)
    preamble, footer = pt.render(config)
    assert "additional_categories" not in preamble + footer
    assert (
        pt.EXAMPLE_TERMS_PLACEHOLDER not in footer and pt.EXAMPLE_NO_TERMS_PLACEHOLDER not in footer
    )


@pytest.mark.parametrize("n", [2, 3])
def test_ranked_terms_render_before_the_vocabulary_with_their_number(n):
    config = {pt.TERMS_PER_LINE_FLAG: str(n)}
    names = pt.selected_blocks(_blocks(), config)
    assert pt.RANKED_TERMS_BLOCK in names
    assert names.index(pt.RANKED_TERMS_BLOCK) < names.index(pt.VOCABULARY_ANCHOR)
    preamble, footer = pt.render(config)
    assert f"the more relevant first, at most {n - 1}." in preamble
    assert pt.RANKED_TERMS_PLACEHOLDER not in preamble
    examples = [
        json.loads(b[b.index("{") : b.index("}") + 1])
        for b in footer.split("Correct output:\n")[1:]
    ]
    assert examples[0]["additional_categories"] == list(pt.EXAMPLE_ADDITIONAL_TERMS[: n - 1])
    assert examples[1]["additional_categories"] == []


def test_the_ranked_rule_forbids_twins_and_further_terms_on_meta_text():
    """The user's decision of 2026-12-04: another spelling, word order or a broader or narrower
    form of a term already given is not a further term; a meta-text line has none."""
    preamble, _ = pt.render({})
    rule = _blocks()[pt.RANKED_TERMS_BLOCK]
    assert "twin" in rule and "word order" in rule and "broader or narrower" in rule
    assert "'hrob skříňkový' and 'skříňkový hrob' are one term" in preamble
    assert "always when teater_category is 'Nerelevantní (meta-text)'" in rule


def test_the_example_further_terms_are_vocabulary_labels():
    vocab = json.loads(pt.DEFAULT_VOCAB.read_text(encoding="utf-8"))
    labels = {term["cs"] for term in pt.vocabulary_terms(vocab, None)}
    assert set(pt.EXAMPLE_ADDITIONAL_TERMS) <= labels
    assert len(pt.EXAMPLE_ADDITIONAL_TERMS) >= 2


@pytest.mark.parametrize("value", ["0", "4", "5", "two", ""])
def test_a_terms_per_line_outside_one_to_three_is_an_error(value):
    """AMČR stores up to three terms a line (atrium-project#84, 13 December): 4 and 5, allowed
    before, are refused."""
    with pytest.raises(pt.TemplateError, match="TERMS_PER_LINE"):
        pt.resolve_terms_per_line({pt.TERMS_PER_LINE_FLAG: value})
