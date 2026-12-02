"""
tests/test_document_record.py
==============================
Tests for the paired per-document record (`atrium_document.py`) as wired into the
service's controlled kind and both batch clients through
`llm_client_shared.write_document_record()` (came with llm-enrich's engine,
atrium-digital-convert 31534d5; atrium-keyword-extract#1).

The record is built by **accretion**: each ATRIUM tool takes the previous version of
the JSON, if it is given one, and returns it with only its own block updated. These
tests pin the two properties that make that safe for this stage specifically:

  * keyword-extract — llm-enrich's successor as the owner of `enrichment` — writes
    `enrichment` (and `keywords`, `entities[].pid`) and **nothing else**: an upstream tool's
    blocks survive verbatim, and since record schema 2.0 no run data is written at all;
  * with no baseline the client still produces a valid standalone record.

Plus the projection from this repo's `*_enriched.json` shapes onto `enrichment.items[]`,
which is the part most likely to drift if the enrichment schema changes.
"""

import json
import sys

import pytest

import llm_client_shared  # noqa: F401  (monkeypatched below)
from llm_client_shared import enrichment_block, write_document_record

atrium_document = pytest.importorskip("atrium_document")
DocumentRecord = atrium_document.DocumentRecord
FILE_SUFFIX = atrium_document.FILE_SUFFIX
load_document = atrium_document.load_document

DOC = "CTX000000001"

# The two record shapes this repo writes to <doc_id>_enriched.json.
DOC_LEVEL = [
    {
        "file_id": DOC,
        "locator": "gotického kostela",
        "page": "1",
        "enrichment": {
            "extracted_keywords_cs": ["gotický kostel"],
            "extracted_keywords_en": ["gothic church"],
            "teater_category": "kostel",
            "confidence_score": 0.95,
        },
    }
]
LINE_LEVEL = [
    {
        "file_id": DOC,
        "page": 1,
        "line": 14,
        "categ": "Text",
        "quality_score": 0.98,
        "original_text": "Výzkum odhalil základy.",
        "enrichment": {
            "extracted_keywords_cs": ["základy"],
            "extracted_keywords_en": ["foundations"],
            "teater_category": "kostel",
            "confidence_score": 0.9,
        },
    }
]


# ──────────────────────────────────────────────────────────────────────────────
# enrichment_block() — projection of both record shapes
# ──────────────────────────────────────────────────────────────────────────────


def test_enrichment_block_flattens_document_level_records():
    item = enrichment_block(DOC, DOC_LEVEL)["items"][0]
    assert item["locator"] == "gotického kostela"
    assert item["page"] == "1"
    # the nested enrichment dict is flattened up into the item
    assert item["teater_category"] == "kostel"
    assert item["extracted_keywords_en"] == ["gothic church"]
    assert item["confidence_score"] == 0.95


def test_enrichment_block_keeps_line_numbers_for_line_level_records():
    item = enrichment_block(DOC, LINE_LEVEL)["items"][0]
    assert item["line"] == 14
    # `page` is a STRING in atrium_document.schema.json, so the projection stringifies the
    # int run_line_level() coerces page_num into (atrium-project#10, D4). This assertion
    # expected the raw int, which is what the record used to carry — and what made every
    # line-level record schema-invalid until the Layer D gate started checking.
    assert item["page"] == "1"
    assert "locator" not in item  # line-level records have none


def test_an_items_line_names_a_line_of_the_record_or_goes():
    """The record's one line key (atrium-project#84): with the record's line keys, an item keeps
    its `line` only when it names one of them; a line of a file sent beside the record, a record
    without lines, or a `line` of 0 (an unknown line) leaves the item its page only."""
    from llm_client_shared import record_line_keys

    record = {"lines": [{"page": "1", "line": 14, "text": "Výzkum odhalil základy."}]}
    assert enrichment_block(DOC, LINE_LEVEL, record_line_keys(record))["items"][0]["line"] == 14
    elsewhere = [{**LINE_LEVEL[0], "line": 15}]
    item = enrichment_block(DOC, elsewhere, record_line_keys(record))["items"][0]
    assert "line" not in item and item["page"] == "1"
    assert "line" not in enrichment_block(DOC, LINE_LEVEL, record_line_keys({}))["items"][0]
    assert "line" not in enrichment_block(DOC, [{**LINE_LEVEL[0], "line": 0}])["items"][0]


def test_enrichment_block_adds_page_citation():
    assert enrichment_block(DOC, DOC_LEVEL)["items"][0]["citation"] == f"[Source: {DOC}, Page 1]"


def test_enrichment_block_omits_citation_when_page_unknown():
    records = [{"locator": "x", "page": None, "enrichment": {}}]
    assert "citation" not in enrichment_block(DOC, records)["items"][0]


def test_enrichment_block_tolerates_missing_enrichment_key():
    assert enrichment_block(DOC, [{"locator": "x"}])["items"] == [{"locator": "x"}]


# ──────────────────────────────────────────────────────────────────────────────
# write_document_record() — standalone and accretion behaviour
# ──────────────────────────────────────────────────────────────────────────────


def test_writes_standalone_record_without_baseline(tmp_path):
    path = write_document_record(DOC, DOC_LEVEL, tmp_path)

    assert path == tmp_path / f"{DOC}{FILE_SUFFIX}"
    record = load_document(str(path))
    assert record["doc_id"] == DOC
    assert record["enrichment"]["items"][0]["teater_category"] == "kostel"
    # rule 3: no baseline → this tool's own part only; record schema 2.0: no run data
    assert "entities" not in record and "pages" not in record
    assert not {"assembled", "provenance", "derived_from", "regenerable"} & set(record)


def _paradata(tmp_path):
    from atrium_paradata import ParadataLogger

    return ParadataLogger("keyword-extract", {}, paradata_dir=None, config_dir=str(tmp_path))


def test_the_paradata_name_the_record_read_and_the_fields_written(tmp_path):
    """Paradata 3.0 (atrium-project#84): the record version read is an input and the record
    written an output, each by SHA-512, the output naming the blocks and fields written."""
    import hashlib

    _seed_lines(tmp_path)
    before = (tmp_path / f"{DOC}{FILE_SUFFIX}").read_bytes()
    logger = _paradata(tmp_path)
    path = write_document_record(DOC, DOC_LEVEL, tmp_path, logger=logger)
    logger.finalize()

    (read,) = logger.record["inputs"]
    (written,) = logger.record["outputs"]
    assert (read["name"], read["sha512"]) == (
        "atrium/document-json",
        hashlib.sha512(before).hexdigest(),
    )
    assert written["name"] == "atrium/document-json"
    assert written["sha512"] == hashlib.sha512(path.read_bytes()).hexdigest()
    assert written["record_fields"] == {"enrichment": ["items"]}


def test_preserves_upstream_blocks_verbatim(tmp_path):
    """The core accretion guarantee: this stage must not disturb anyone else's block."""
    baseline = tmp_path / f"{DOC}{FILE_SUFFIX}"
    with DocumentRecord(DOC, "nlp-enrich", out_dir=str(tmp_path)) as up:
        up.set_source(sha512="a" * 128, filename=f"{DOC}.pdf", media_type="application/pdf")
        up.set_block(
            "entities",
            [{"page": "1", "line": 14, "surface": "gotického kostela", "type_onto": "FAC"}],
        )
        up.merge_block("lines", [{"page": "1", "line": 14, "lemma": "výzkum"}])
    before = json.loads(baseline.read_text(encoding="utf-8"))

    write_document_record(DOC, DOC_LEVEL, tmp_path)
    after = load_document(str(baseline))

    for block in ("source", "entities", "lines"):
        assert after[block] == before[block], f"{block} was modified by keyword-extract"
    assert after["enrichment"]["items"][0]["locator"] == "gotického kostela"


def test_no_derived_from_and_no_markdown_recipe(tmp_path):
    """Record schema 2.0 holds no run data: no `derived_from` link to `*_enriched.json` and no
    `regenerable.markdown` recipe, whatever the run fed the model (atrium-project#84, D1)."""
    _seed_lines(tmp_path)
    path = write_document_record(DOC, DOC_LEVEL, tmp_path)
    record = load_document(str(path))
    assert "derived_from" not in record and "regenerable" not in record
    assert not json.dumps(record).count(f"{DOC}.md")


def _seed_lines(tmp_path, doc_id=DOC):
    """A baseline with text in it, as the record builder (ocr-postprocess) leaves one."""
    with DocumentRecord(doc_id, "ocr-postprocess", out_dir=str(tmp_path)) as up:
        up.set_source(
            sha512="a" * 128, filename=f"{doc_id}.pdf", media_type="application/pdf", origin="atr"
        )
        up.set_block(
            "lines",
            [{"page": "1", "line": 1, "text": "Výzkum odhalil základy.", "text_source": "atr"}],
        )


def test_the_record_keeps_the_seed_id_and_is_written_under_it(tmp_path):
    """#68: the record keeps the seed's doc_id and is written back to the file it was read from."""
    _seed_lines(tmp_path, doc_id="C-202400123A")
    seed = tmp_path / f"C-202400123A{FILE_SUFFIX}"
    seed.rename(tmp_path / f"{DOC}{FILE_SUFFIX}")
    path = write_document_record(DOC, DOC_LEVEL, tmp_path)
    assert path == tmp_path / f"{DOC}{FILE_SUFFIX}"
    assert load_document(str(path))["doc_id"] == "C-202400123A"


def test_rerun_replaces_only_its_own_block(tmp_path):
    """Granularity: a second run rewrites `enrichment`, not the neighbours."""
    _seed_lines(tmp_path)
    write_document_record(DOC, DOC_LEVEL, tmp_path)
    path = tmp_path / f"{DOC}{FILE_SUFFIX}"

    # the seeded record's own line: an item's `line` names a line of the record (atrium-project#84)
    write_document_record(DOC, [{**LINE_LEVEL[0], "line": 1}], tmp_path)
    record = load_document(str(path))

    assert record["lines"][0]["text"] == "Výzkum odhalil základy."  # survived
    assert record["enrichment"]["items"][0]["line"] == 1  # replaced


def test_no_licence_is_written_into_the_record(tmp_path):
    """D2: the run's components are paradata facts; the record carries no licence."""
    path = write_document_record(DOC, DOC_LEVEL, tmp_path)
    assert "provenance" not in load_document(str(path))


# ──────────────────────────────────────────────────────────────────────────────
# entities[].pid — a configured vocabulary that cannot be consulted fails the record (D13)
# ──────────────────────────────────────────────────────────────────────────────

ENTITY = {"page": "1", "line": 14, "surface": "gotického kostela", "lemma": "kostel"}


def _seed_entities(tmp_path):
    with DocumentRecord(DOC, "nlp-enrich", out_dir=str(tmp_path)) as up:
        up.set_source(sha512="a" * 128, filename=f"{DOC}.pdf", media_type="application/pdf")
        up.set_block("entities", [dict(ENTITY, type_onto="FAC")])
    return tmp_path / f"{DOC}{FILE_SUFFIX}"


def test_a_configured_vocabulary_whose_lookup_fails_raises(tmp_path, monkeypatch):
    """It used to return no rows, with a NOTE once per process: the record went out without the
    pids its vocabulary would give, and the run said completed."""
    import vocab_manager

    def broken(_label, **_kw):
        raise KeyError("terms")

    monkeypatch.setattr(vocab_manager, "resolve_pid", broken)
    with pytest.raises(llm_client_shared.VocabularyUnavailable, match="cannot be consulted"):
        llm_client_shared.entity_pid_rows([ENTITY], str(tmp_path))
    # No vocabulary configured: no rows, as before.
    assert llm_client_shared.entity_pid_rows([ENTITY]) == []


def test_a_configured_vocabulary_that_cannot_be_imported_raises(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vocab_manager", None)  # `import vocab_manager` fails
    with pytest.raises(llm_client_shared.VocabularyUnavailable):
        llm_client_shared.entity_pid_rows([ENTITY], str(tmp_path))
    assert llm_client_shared.entity_pid_rows([ENTITY]) == []


def test_an_unreadable_flat_vocabulary_fails_the_record_and_writes_nothing(tmp_path):
    vocab_dir = tmp_path / "vocab"
    vocab_dir.mkdir()
    (vocab_dir / "amcr_flat.json").write_text('{"terms": [', encoding="utf-8")
    baseline = _seed_entities(tmp_path)
    before = baseline.read_bytes()
    with pytest.raises(llm_client_shared.VocabularyUnavailable, match="amcr_flat.json"):
        write_document_record(DOC, DOC_LEVEL, tmp_path, vocab_dir=str(vocab_dir))
    assert baseline.read_bytes() == before, "no record is written without its pids"


# ──────────────────────────────────────────────────────────────────────────────
# Layer D — the schema gate on the write path (atrium-project#10, D4)
# ──────────────────────────────────────────────────────────────────────────────
#
# `validate_document()` existed, was documented as normative in docs/document_schema.md,
# and was called from no production path in any of the five repos. These tests pin the
# ecosystem-wide policy now that write_document_record() applies it:
#
#   * our own invalid output      -> raise, emit nothing;
#   * an invalid inherited baseline -> warn, continue, and demote the check above;
#   * no `jsonschema` installed   -> one loud warning, and still write.
#
# The middle rule is the one that needs a test rather than a comment: refusing to run
# because an upstream tool wrote something invalid would turn one bad record into a
# stalled pipeline, and rule 6 already commits to passing unknown content through.

#: A result whose projection violates the schema: `confidence_score` is capped at 1.
INVALID_RESULTS = [
    {
        "file_id": DOC,
        "locator": "gotického kostela",
        "page": "1",
        "enrichment": {"teater_category": "kostel", "confidence_score": 42},
    }
]

#: A baseline no tool in this repo could have produced — `pages` must be an array.
INVALID_BASELINE = {
    "schema_version": "2.0",
    "record_type": "atrium-document",
    "doc_id": DOC,
    "pages": "not-an-array",
}


def _write_invalid_baseline(tmp_path):
    path = tmp_path / f"{DOC}{FILE_SUFFIX}"
    path.write_text(json.dumps(INVALID_BASELINE), encoding="utf-8")
    return path


def test_refuses_to_emit_its_own_invalid_record(tmp_path):
    """Layer D's actual promise: "no doc.json is emitted if validation fails"."""
    with pytest.raises(RuntimeError, match="refusing to emit"):
        write_document_record(DOC, INVALID_RESULTS, tmp_path)

    assert not (tmp_path / f"{DOC}{FILE_SUFFIX}").exists()
    # finalize() writes `<path>.tmp` then renames, so a gate that fired too late would
    # leave the temp file behind for the next load_document() to trip over.
    assert not list(tmp_path.glob("*.tmp"))


def test_invalid_inherited_baseline_warns_and_still_writes(tmp_path, capsys):
    """An upstream tool's bad record must not stall this stage (rule 6)."""
    _write_invalid_baseline(tmp_path)

    path = write_document_record(DOC, DOC_LEVEL, tmp_path)

    assert "inherited baseline" in capsys.readouterr().err
    record = load_document(str(path))
    assert record["enrichment"]["items"][0]["teater_category"] == "kostel"  # our part landed
    assert record["pages"] == "not-an-array"  # …and theirs passed through untouched


def test_an_amcr_seed_is_a_valid_baseline_and_keeps_its_identity(tmp_path, capsys):
    """atrium-project#71: a seed (a foreign doc_id and the archive's view of the original) is
    checked against the seed profile, so it is no "invalid baseline", and the gate on this
    tool's own output keeps raising. Its identity survives; the record carries no run data."""
    seed = {
        "doc_id": "AMCR-F-0001",
        "source": {"sha512": "c" * 128, "filename": "zprava.pdf", "media_type": "application/pdf"},
    }
    (tmp_path / f"{DOC}{FILE_SUFFIX}").write_text(json.dumps(seed), encoding="utf-8")

    path = write_document_record(DOC, DOC_LEVEL, tmp_path)

    assert "inherited baseline" not in capsys.readouterr().err
    record = load_document(str(path))
    assert record["doc_id"] == seed["doc_id"] and record["source"] == seed["source"]
    assert "assembled" not in record and "provenance" not in record
    atrium_document.validate_document(record)
    # The own-output gate was not demoted: a bad contribution onto a seed is still refused.
    again = tmp_path / "again"
    again.mkdir()
    (again / f"{DOC}{FILE_SUFFIX}").write_text(json.dumps(seed), encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing to emit"):
        write_document_record(DOC, INVALID_RESULTS, again)


def test_inherited_invalidity_demotes_our_own_check_to_a_warning(tmp_path, capsys):
    """With the baseline already broken, refusing to emit would punish this tool for
    somebody else's output — and lose our block as well as theirs."""
    _write_invalid_baseline(tmp_path)

    path = write_document_record(DOC, INVALID_RESULTS, tmp_path)

    assert "emitting it anyway" in capsys.readouterr().err
    assert path.exists()


def test_missing_jsonschema_degrades_loudly_and_once(tmp_path, capsys, monkeypatch):
    """A gate that quietly becomes a no-op is worse than no gate: you cannot tell the two
    apart from the output. So it announces itself — once per process, not once per
    document — and never turns a missing dependency into a missing record."""
    monkeypatch.setitem(sys.modules, "jsonschema", None)  # `import jsonschema` -> ImportError
    monkeypatch.setattr(llm_client_shared, "_schema_gate_disabled_warned", False)

    first = write_document_record(DOC, INVALID_RESULTS, tmp_path)
    err = capsys.readouterr().err
    assert "DISABLED" in err and "jsonschema" in err
    assert first.exists()

    write_document_record(DOC, INVALID_RESULTS, tmp_path)
    assert "DISABLED" not in capsys.readouterr().err


def test_record_validates_against_the_shared_schema(tmp_path):
    """A real gate, not an importorskip.

    `jsonschema` was in no requirements file, so this guarded on
    `pytest.importorskip("jsonschema")` and therefore SKIPPED on a clean venv — the only
    schema check in the repo, silently not running. It is now declared in
    requirements-test.txt and requirements_digital.txt, and the locator lives in
    atrium_document.validate_document() so the hub and tool-repo layouts both resolve.
    """
    from atrium_document import validate_document

    path = write_document_record(DOC, DOC_LEVEL, tmp_path)
    validate_document(load_document(str(path)))
