"""
tests/test_service_document_json.py
====================================
The controlled kind of ``service/api.py``: the record after nlp-enrich in, the record with
keyword-extract's ``enrichment`` block (and ``entities[].pid``) out (atrium-keyword-extract#1, #2).

Ported from llm-enrich's test of the same name (atrium-digital-convert 31534d5), which tested
the ``document_json`` part of llm-enrich's ``/extract_keywords``: what is pinned is still the
accretion guarantee (the record's other blocks come back untouched) and Layer D on the way out
(atrium-project#10, D4). The engine is the real one — the shipped vocabulary, the prompt
``llm_config.txt`` configures, the 4712-term schema — with the LLM call stubbed
(``tests/conftest.py``: ``controlled``), so no network is needed.
"""

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from service import api  # noqa: E402

client = TestClient(api.app)

DOC = "CTX000000001"

#: The record the AMČR pipeline sends: an OCR'd page with a quality-filtered line, a heading,
#: nlp-enrich's entities, and a page this stage must not touch.
RECORD = {
    "schema_version": "2.0",
    "record_type": "atrium-document",
    "doc_id": DOC,
    "pages": [
        {"page": "1", "page_index": 1, "content_status": "text"},
        {"page": "2", "page_index": 2, "content_status": "text"},
    ],
    "lines": [
        {
            "page": "1",
            "line": 1,
            "text": "Výzkum odhalil základy gotického kostela.",
            "categ": "Clear",
            "quality_score": 0.91,
        },
        {"page": "1", "line": 2, "text": "garbage ~~ ##", "categ": "Trash", "quality_score": 0.1},
        {
            "page": "2",
            "line": 1,
            "text": "Zámek nad řekou, v příkopu nalezena keramika.",
            "categ": "Clear",
            "quality_score": 0.88,
        },
        {
            "page": "2",
            "line": 2,
            "text": "Praha, dne 6. října 1956, Dr. Solle",
            "categ": "Clear",
            "quality_score": 0.9,
        },
    ],
    "entities": [
        {
            "page": "1",
            "line": 1,
            "char_span": [27, 44],
            "surface": "gotického kostela",
            "lemma": "kostel",
            "type_onto": "FAC",
        },
        {
            "page": "2",
            "line": 2,
            "char_span": [0, 5],
            "surface": "Praha",
            "lemma": "Praha",
            "type_onto": "GPE",
        },
    ],
}


def _post(record=RECORD, **data):
    files = {
        "document_json": (
            "r.document.json",
            json.dumps(record, ensure_ascii=False),
            "application/json",
        )
    }
    return client.post("/extract_keywords", files=files, data=data)


def test_the_record_comes_back_with_its_enrichment_block_and_every_other_block_untouched(
    controlled,
):
    response = _post(kind="controlled")
    assert response.status_code == 200, response.text
    body = response.json()
    record = body["document_json"]
    assert record["doc_id"] == DOC
    assert record["pages"] == RECORD["pages"]
    assert [line["text"] for line in record["lines"]] == [line["text"] for line in RECORD["lines"]]
    # Record schema 2.0 holds no run data (atrium-project#84): the paradata say who wrote what.
    assert "assembled" not in record and "provenance" not in record
    assert record["enrichment"] == body["enrichment"]
    assert "document_json_schema_error" not in body
    # The statistical kind did not run: no keywords, and the record has no `keywords` block.
    assert body["keywords"] == [] and body["method_used"] is None and "keywords" not in record


def test_one_item_per_line_the_model_was_asked_about_with_the_records_page_labels(controlled):
    body = _post(kind="controlled").json()
    items = body["enrichment"]["items"]
    # The Trash line was not sent; the three others were, in record order.
    assert [(i["page"], i["line"]) for i in items] == [("1", 1), ("2", 1), ("2", 2)]
    assert len(controlled.chat.calls) == 3
    assert body["controlled"]["outcome"] == "contributed"
    assert body["controlled"]["stats"]["skipped_filter"] == 1
    assert items[1]["citation"] == f"[Source: {DOC}, Page 2]"


def test_ids_are_attached_and_a_qualified_homonym_comes_back_bare(controlled):
    items = _post(kind="controlled").json()["enrichment"]["items"]
    church, chateau, meta = items
    assert church["teater_category"] == "kostel"
    assert church["teater_category_ids"] == [
        {"source": "amcr", "id": "HES-000021"},
        {"source": "amcr", "id": "HES-000465"},
        {"source": "teater", "id": "1333"},
    ]
    # The model chose "zámek (sídlo elity)"; the record carries the bare label, the ids the sense.
    assert chateau["teater_category"] == "zámek"
    assert chateau["teater_category_ids"] == [{"source": "teater", "id": "1439"}]
    assert meta["teater_category"] == "Nerelevantní (meta-text)"
    assert meta["teater_category_ids"] == []
    assert meta["extracted_keywords_cs"] == [] and meta["extracted_keywords_en"] == []


def test_a_line_gets_its_further_terms_with_their_records_in_the_answer_and_the_record(controlled):
    """atrium-keyword-extract#2 (2026-12-04): several terms a line on the service too, three by
    default. The model named `zámek` and `keramika` for the third line; before, the schema the
    service validated under had no `additional_categories`, so the second term was dropped."""
    body = _post(kind="controlled").json()
    church, chateau, meta = body["enrichment"]["items"]
    assert chateau["teater_category"] == "zámek"
    assert chateau["additional_categories"] == ["keramika"]
    (ids,) = chateau["additional_category_ids"]
    assert ids and all({"source", "id"} <= set(ref) for ref in ids)
    assert (church["additional_categories"], church["additional_category_ids"]) == ([], [])
    assert meta["additional_categories"] == []
    record_item = body["document_json"]["enrichment"]["items"][1]
    assert record_item["additional_categories"] == ["keramika"]
    assert "document_json_schema_error" not in body
    assert body["paradata"]["paradataRecord"]["config"]["terms_per_line"] == 3


def test_every_term_keeps_its_ids_whatever_emit_category_ids_says(controlled, monkeypatch):
    """AMČR stores up to three terms a line, each with its concept IDs (atrium-project#84,
    13 December): the service's items are the record's, so `EMIT_CATEGORY_IDS=false`, which once
    left the IDs out here, no longer does (it concerns a batch's own result files)."""
    monkeypatch.setitem(
        controlled.engine, "emit_ids", False
    )  # a setting the service no longer reads
    body = _post(kind="controlled").json()
    items = body["enrichment"]["items"]
    assert all("teater_category_ids" in item for item in items)
    chateau = items[1]
    assert chateau["teater_category"] == "zámek"  # the qualifier is stripped regardless
    assert chateau["additional_categories"] == ["keramika"]
    assert len(chateau["additional_category_ids"]) == 1
    record_items = body["document_json"]["enrichment"]["items"]
    assert all(
        len(i.get("additional_category_ids", [])) == len(i.get("additional_categories", []))
        for i in record_items
    )


def test_the_entities_the_vocabulary_knows_get_a_pid_and_no_other_field_changes(controlled):
    record = _post(kind="controlled").json()["document_json"]
    church, place = record["entities"]
    assert church["pid"]["amcr"] == "https://api.aiscr.cz/id/HES-000021"
    assert church["pid"]["aat"] == "http://vocab.getty.edu/aat/300007466"
    assert {k: v for k, v in church.items() if k != "pid"} == RECORD["entities"][0]
    assert "pid" not in place  # Praha is not an archaeological term: no row of nulls


def test_a_vocabulary_that_cannot_be_consulted_for_the_pids_fails_the_call(controlled, monkeypatch):
    """D13: the record would go out without the entities[].pid links its vocabulary gives. It used
    to answer 200 with the record and no pids, after a NOTE on stderr once per process."""
    import vocab_manager

    def broken(_label, **_kw):
        raise ValueError("amcr_flat.json cannot be read")

    monkeypatch.setattr(vocab_manager, "resolve_pid", broken)
    response = _post(kind="controlled")
    assert response.status_code == 500, response.text
    assert "No record is written" in response.json()["detail"]
    assert "amcr_flat.json cannot be read" in response.json()["detail"]
    assert "document_json" not in response.json()


def test_the_model_is_sent_the_configured_prompt_and_one_marked_line_in_its_context(controlled):
    _post(kind="controlled")
    system, user = controlled.chat.calls[0]
    assert system["content"] == controlled.engine["prompt"]
    # llm_config.txt's PROMPT_GEO_GUARDRAIL=preference: the relaxed wording, not the strict one.
    assert "Select a geographic, ethnic or dynastic term only when" in system["content"]
    assert "NEVER select a country name" not in system["content"]
    assert "THEMATIC VOCABULARY" in system["content"]
    assert (
        "<target_line> >>> [P1 L1] Výzkum odhalil základy gotického kostela. </target_line>"
        in user["content"]
    )
    assert "garbage" not in user["content"]  # a Trash neighbour is not context either


def test_kind_both_returns_both_kinds_apart(controlled, monkeypatch):
    import keywords

    def yake(text, num_keywords, lang="cs", max_words=3, source="text"):
        return [("keramika", 0.9), ("zámek", 0.5)][:num_keywords]

    monkeypatch.setattr(keywords, "_yake_from_text", yake)
    body = _post(kind="both", method="yake", num_keywords="2").json()
    assert [k["kind"] for k in body["kinds"]] == ["statistical", "controlled"]
    assert all(k["status"] == "ok" for k in body["kinds"])
    assert {k["method"] for k in body["keywords"]} == {"yake"}
    # One record, each kind in its own block (atrium-project#73), never one list.
    record = body["document_json"]
    assert record["keywords"] == {"document": body["keywords"], "pages": body["pages"]}
    assert record["enrichment"] == body["enrichment"] and body["enrichment"]["items"]
    assert not any(
        {"method", "rank", "score"} & set(item) for item in record["enrichment"]["items"]
    )
    # One run, one action: its one record output names both blocks.
    (written,) = body["paradata"]["result"]
    assert {"keywords", "enrichment"} <= set(written["recordFields"])


def test_every_call_failing_is_a_502_for_the_controlled_kind_alone(controlled, monkeypatch):
    monkeypatch.setenv("LLM_MAX_CONSECUTIVE_ERRORS", "2")

    def failing(_messages):
        raise RuntimeError("OpenRouter request failed after 3 attempts: HTTP 503")

    controlled.chat.reply = failing
    response = _post(kind="controlled")
    assert response.status_code == 502
    assert "after 3 attempts" in response.json()["detail"]
    assert len(controlled.chat.calls) == 2  # given up after LLM_MAX_CONSECUTIVE_ERRORS


def test_with_kind_both_a_failed_controlled_kind_fails_the_call(controlled, monkeypatch):
    """D13 (atrium-project#84): a failed step fails the job, so no record with the statistical
    keywords and without the controlled verdict asked for comes back. Until #84 it did."""
    import keywords

    def yake(text, num_keywords, lang="cs", max_words=3, source="text"):
        return [("keramika", 0.9)]

    monkeypatch.setattr(keywords, "_yake_from_text", yake)

    def refused(_messages):
        raise RuntimeError("OpenRouter refused the request: HTTP 401")

    controlled.chat.reply = refused
    response = _post(kind="both", method="yake")
    assert response.status_code == 502
    assert "HTTP 401" in response.json()["detail"] and "document_json" not in response.json()


def test_no_record_is_written_when_no_line_reached_the_model(controlled):
    record = {
        **RECORD,
        "lines": [
            {"page": "1", "line": 1, "text": "garbage", "categ": "Trash"},
            {"page": "1", "line": 2, "text": "ab", "categ": "Clear"},
        ],
    }
    body = _post(record, kind="controlled").json()
    assert controlled.chat.calls == []
    assert body["controlled"]["outcome"] == "not-asked"
    assert body["kinds"][0] == {
        "kind": "controlled",
        "status": "ok",
        "detail": "no line passed the quality filter; the model was not asked",
    }
    # Never asked is not "found nothing": no block is written, so no record comes back.
    assert "enrichment" not in body and "document_json" not in body


def test_returned_record_is_schema_checked_and_the_response_says_when_it_is_not(controlled):
    """Layer D on the way out (D4): a record let through because the CALLER's record did not
    validate comes back, with the schema error in a field a client can test (rule 6)."""
    body = _post({**RECORD, "pages": "not-an-array"}, kind="controlled").json()
    assert "pages" in body["document_json_schema_error"]
    assert body["document_json"]["enrichment"]["items"]
    assert body["document_json"]["pages"] == "not-an-array"


def test_layer_d_refusal_is_a_500_not_a_502(controlled, monkeypatch):
    """A record this service built wrong is a defect on THIS side: never blamed on the backend."""
    import llm_client_shared

    monkeypatch.setattr(
        llm_client_shared,
        "schema_gate",
        lambda record, what, baseline=False: None if baseline else "deliberate failure",
    )
    response = _post(kind="controlled")
    assert response.status_code == 500
    assert "schema" in response.json()["detail"]


def test_a_record_keyed_unlike_a_file_name_keeps_its_id(controlled):
    seed_id = "C-202000543A/DT-27"
    body = _post({**RECORD, "doc_id": seed_id}, kind="controlled").json()
    assert body["doc_id"] == seed_id
    assert body["document_json"]["doc_id"] == seed_id
    assert (
        body["document_json"]["enrichment"]["items"][0]["citation"]
        == f"[Source: {seed_id}, Page 1]"
    )


@pytest.mark.parametrize("doc_id", ["../escape", "a/b", "a\\b", "nul\x00", "..", "", "x" * 201, 7])
def test_a_record_id_that_is_not_a_plain_file_name_is_never_a_path(doc_id):
    assert api._record_stem({"doc_id": doc_id}) == "record"
    assert api._record_stem(None) == "record"
    assert api._record_stem({"doc_id": DOC}) == DOC


def test_the_text_endpoint_reads_the_texts_lines_as_one_page(controlled):
    body = client.post(
        "/extract_keywords_text",
        json={"text": "Základy kostela.\n\nZámek na kopci.", "kind": "controlled", "doc_id": "T1"},
    ).json()
    items = body["enrichment"]["items"]
    assert [(i["page"], i["line"], i["teater_category"]) for i in items] == [
        ("1", 1, "kostel"),
        ("1", 2, "zámek"),
    ]
    assert items[0]["citation"] == "[Source: T1, Page 1]"
    assert "document_json" not in body


def test_the_paradata_names_the_blocks_written_and_the_vocabularies_used(controlled):
    """Paradata 3.0: the record read and written by distribution name and SHA-512, the fields
    written, and the vocabularies as components (facts, no licence computed)."""
    import hashlib

    body = _post(kind="controlled").json()
    action = body["paradata"]
    (read,) = action["object"]
    assert read["name"] == "atrium/document-json"
    sent = json.dumps(RECORD, ensure_ascii=False).encode("utf-8")
    assert read["sha512"] == hashlib.sha512(sent).hexdigest()
    (written,) = action["result"]
    assert written["name"] == "atrium/document-json"
    assert written["recordFields"]["enrichment"] == ["items"]
    assert "pid" in written["recordFields"]["entities"]
    record = action["paradataRecord"]
    assert {"amcr_vocab", "teater_data"} <= {c["name"] for c in record["components"]}
    assert not {"license", "license_url", "license_detail"} & set(record)
    assert action["paradataRecord"]["config"]["model"] == "test/model"


def test_info_reports_the_controlled_kind(controlled):
    info = client.get("/info").json()
    assert info["kinds"]["available"] == ["statistical", "controlled"]
    controlled_info = info["controlled"]
    assert controlled_info["ready"] is True and controlled_info["detail"] is None
    assert controlled_info["backend"] == "openrouter" and controlled_info["model"] == "test/model"
    assert controlled_info["vocabulary"]["terms"] == controlled_info["vocabulary"]["prompt_terms"]
    prompt = controlled_info["prompt"]
    assert (prompt["geo_guardrail"], prompt["vocabulary_grouping"]) == ("preference", "facet_sub")
    # The issue #2 blocks and the accepted halves of composite terms (v1.4.0-beta).
    assert {"rule.category_from_list", "rule.most_specific", "rule.confidence"} <= set(
        prompt["blocks"]
    )
    assert prompt["blocks"][0] == "role"
    assert prompt["composite_halves"] > 0
    # Several terms a line are the standard (#2): the ranked block renders, three by default.
    assert prompt["terms_per_line"] == 3 and "rule.ranked_terms" in prompt["blocks"]
