"""tests/test_api_service.py
=========================
Hermetic tests for the keyword-extract API service (atrium-keyword-extract#1).

YAKE and the legacy method run for real (CPU, no model); KeyBERT is replaced by a stub at
``keywords._keybert_from_texts`` so no embedding model is loaded.
"""

import json

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("fastapi.testclient")
pytest.importorskip("yake")

from fastapi.testclient import TestClient  # noqa: E402

import atrium_rocrate  # noqa: E402
import keywords  # noqa: E402
from service import api  # noqa: E402

client = TestClient(api.app)

TEXT = (
    "Archeologický výzkum odkryl zahloubený objekt se sídlištní keramikou a kamennými nástroji. "
    "Keramika pochází z doby bronzové a objekt byl zahlouben do spraše."
)


def _record():
    return {
        "doc_id": "AMCR-F-1",
        "lines": [
            {
                "page": "1",
                "line": 1,
                "text": "Keramika z doby bronzové",
                "lemma": "keramika",
                "upos": "NOUN",
            },
            {
                "page": "1",
                "line": 2,
                "text": "kamenné nástroje",
                "lemma": "nástroj",
                "upos": "NOUN",
            },
            {
                "page": "2",
                "line": 1,
                "text": "Zahloubený objekt se sídlištní keramikou",
                "lemma": "objekt",
                "upos": "NOUN",
            },
            {"page": "2", "line": 2, "text": "garbage ~~ ##", "categ": "Trash"},
            {"page": "2", "line": 3, "text": "", "categ": "Empty"},
        ],
    }


def _post_record(record, **data):
    files = {"document_json": ("r.document.json", json.dumps(record), "application/json")}
    return client.post("/extract_keywords", files=files, data=data)


@pytest.fixture
def fake_keybert(monkeypatch):
    calls = []

    def fake(texts, num_keywords, **kwargs):
        calls.append(list(texts))
        return [[(f"kb-{i}", 0.9 - i / 10) for i in range(min(num_keywords, 2))] for _ in texts]

    monkeypatch.setattr(keywords, "_keybert_from_texts", fake)
    return calls


def test_text_endpoint_returns_keywords_with_method_score_and_rank():
    r = client.post(
        "/extract_keywords_text", json={"text": TEXT, "method": "yake", "num_keywords": 4}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["method_used"] == "yake" and body["words"] == len(TEXT.split())
    assert 1 <= len(body["keywords"]) <= 4
    for rank, kwd in enumerate(body["keywords"], start=1):
        assert kwd["method"] == "yake" and isinstance(kwd["score"], float) and kwd["rank"] == rank
    assert body["pages"] == []


def test_the_response_carries_the_runs_create_action():
    body = client.post("/extract_keywords_text", json={"text": TEXT, "method": "yake"}).json()
    action = body["paradata"]
    assert atrium_rocrate.action_problems(action) == []
    assert action["instrument"]["name"] == "atrium-keyword-extract"
    assert action["actionStatus"].endswith("CompletedActionStatus")
    record = action["paradataRecord"]
    assert any(c["name"] == "yake" for c in record["components"])
    assert not {"license", "license_url", "license_detail"} & set(record)
    assert [e["name"] for e in action["object"]] == ["original"]


def test_record_endpoint_gives_document_and_page_keywords(fake_keybert):
    r = _post_record(_record(), kind="statistical", method="keybert", num_keywords="2")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["doc_id"] == "AMCR-F-1" and body["kind"] == "statistical"
    assert [p["page"] for p in body["pages"]] == ["1", "2"]
    assert all(k["method"] == "keybert" for p in body["pages"] for k in p["keywords"])
    # one batch: the document, then each page; Trash and Empty lines are not read
    assert len(fake_keybert) == 1 and len(fake_keybert[0]) == 3
    assert "garbage" not in " ".join(fake_keybert[0])


def test_the_statistical_kind_writes_the_records_keywords_block(fake_keybert):
    """atrium-project#73: the record comes back with `keywords` — the same document and page lists
    as the response, stamped keyword-extract — and every other block as it came."""
    record = _record()
    record["entities"] = [{"page": "1", "line": 1, "char_span": [0, 8], "surface": "Keramika"}]
    body = _post_record(record, kind="statistical", method="keybert", num_keywords="2").json()
    out = body["document_json"]
    assert out["keywords"] == {"document": body["keywords"], "pages": body["pages"]}
    assert [p["page"] for p in out["keywords"]["pages"]] == ["1", "2"]
    assert all(k["method"] == "keybert" for k in out["keywords"]["document"])
    # Record schema 2.0 holds no run data: the paradata name what was read and written.
    assert "assembled" not in out and "provenance" not in out
    # Nothing of the controlled kind is written, and the other blocks pass through.
    assert "enrichment" not in out
    assert out["entities"] == record["entities"] and out["lines"] == record["lines"]
    assert out["doc_id"] == "AMCR-F-1"
    action = body["paradata"]
    assert [e["name"] for e in action["object"]] == ["atrium/document-json"]
    (written,) = action["result"]
    assert written["name"] == "atrium/document-json"
    assert written["recordFields"] == {"keywords": ["document", "pages"]}


def test_document_keywords_only_make_an_empty_page_list(fake_keybert):
    body = _post_record(_record(), method="keybert", per_page="false").json()
    assert body["document_json"]["keywords"] == {"document": body["keywords"], "pages": []}


def test_a_rerun_replaces_the_block_with_the_new_methods_lists(fake_keybert):
    """One run, one method: a second run over the returned record replaces `keywords` whole."""
    first = _post_record(_record(), method="keybert", num_keywords="2").json()["document_json"]
    second = _post_record(first, method="legacy", num_keywords="3").json()
    methods = {k["method"] for k in second["document_json"]["keywords"]["document"]}
    methods |= {
        k["method"] for p in second["document_json"]["keywords"]["pages"] for k in p["keywords"]
    }
    assert methods == {"legacy"}


def test_a_seed_keeps_its_id_when_the_keywords_are_written(fake_keybert):
    record = dict(_record(), doc_id="AMCR-F-1/seed")  # not a file name: written as `record`
    body = _post_record(record, method="keybert").json()
    assert body["document_json"]["doc_id"] == "AMCR-F-1/seed"
    assert body["document_json"]["keywords"]["document"] == body["keywords"]


def test_text_input_returns_no_record():
    body = client.post("/extract_keywords_text", json={"text": TEXT, "method": "yake"}).json()
    assert "document_json" not in body and body["keywords"]


def test_the_skipped_categories_are_the_hub_registrys():
    """`atrium_vocab.UNTRUSTWORTHY_LINE_CATEGORIES` is the one declaration downstream filters key off."""
    from atrium_vocab import UNTRUSTWORTHY_LINE_CATEGORIES
    from service import api

    assert api._SKIPPED_CATEGORIES == frozenset(UNTRUSTWORTHY_LINE_CATEGORIES) | {"Empty"}


def test_per_page_can_be_switched_off(fake_keybert):
    body = _post_record(_record(), method="keybert", per_page="false").json()
    assert body["pages"] == [] and len(fake_keybert[0]) == 1


def test_legacy_counts_the_lemmas_of_the_record():
    body = _post_record(_record(), method="legacy", num_keywords="5").json()
    assert {k["keyword"] for k in body["keywords"]} == {"keramika", "nástroj", "objekt"}
    assert all(k["method"] == "legacy" for k in body["keywords"])


def test_legacy_without_lemmas_is_refused():
    r = client.post("/extract_keywords_text", json={"text": TEXT, "method": "legacy"})
    assert r.status_code == 422 and "lemma" in r.json()["detail"]


#: What the startup warm-up records in a deployment that configures no LLM backend.
_NO_BACKEND = {
    "error": "OPENROUTER_API_KEY is not set (LLM_BACKEND=openrouter)",
    "backend": "openrouter",
}


@pytest.fixture
def no_backend(monkeypatch):
    monkeypatch.setattr(api, "_controlled", dict(_NO_BACKEND))


@pytest.mark.parametrize("endpoint", ["/extract_keywords_text", "/extract_keywords"])
def test_both_kinds_without_a_backend_is_501_and_writes_nothing(no_backend, endpoint):
    """D13: `both` asks for the controlled kind too. It used to answer 200 with the statistical
    keywords, the controlled kind `skipped`, and the record written with the `keywords` block alone."""
    if endpoint == "/extract_keywords":
        r = _post_record(_record(), kind="both", method="yake")
    else:
        r = client.post(endpoint, json={"text": TEXT, "method": "yake", "kind": "both"})
    assert r.status_code == 501 and r.json()["status"] == 501
    assert "OPENROUTER_API_KEY is not set" in r.json()["detail"]
    assert "document_json" not in r.json() and "keywords" not in r.json()


def test_the_default_kind_is_statistical(controlled):
    """AMČR stores the statistical keywords (KeyBERT): a call that names no kind gets those alone,
    even where the controlled kind is ready. The default used to be `both`."""
    body = client.post("/extract_keywords_text", json={"text": TEXT, "method": "yake"}).json()
    assert body["kind"] == "statistical"
    assert [k["kind"] for k in body["kinds"]] == ["statistical"]
    assert "controlled" not in body and not controlled.chat.calls
    record = _post_record(_record(), method="yake").json()
    assert record["kind"] == "statistical" and "enrichment" not in record["document_json"]
    assert not controlled.chat.calls


def test_the_controlled_kind_alone_without_a_backend_is_501_naming_what_is_missing(no_backend):
    r = client.post("/extract_keywords_text", json={"text": TEXT, "kind": "controlled"})
    assert r.status_code == 501 and r.json()["status"] == 501
    assert "OPENROUTER_API_KEY is not set" in r.json()["detail"]


def test_an_unopenable_record_is_invalid_record():
    files = {"document_json": ("r.json", "[1, 2]", "application/json")}
    r = client.post("/extract_keywords", files=files)
    assert r.status_code == 422 and r.json()["reason"] == "invalid_record"


def test_a_record_without_text_is_refused():
    r = _post_record({"doc_id": "X", "lines": []})
    assert r.status_code == 422 and "no text" in r.json()["detail"]


def test_over_the_keyword_limit_is_limit_exceeded(monkeypatch):
    monkeypatch.setenv("MAX_KEYWORDS", "3")
    r = client.post(
        "/extract_keywords_text", json={"text": TEXT, "method": "yake", "num_keywords": 4}
    )
    assert r.status_code == 422 and r.json()["reason"] == "limit_exceeded"
    assert r.json()["limit"]["key"] == "max_keywords"


def test_over_the_document_word_limit_is_413(monkeypatch):
    monkeypatch.setenv("MAX_DOCUMENT_WORDS", "5")
    r = client.post("/extract_keywords_text", json={"text": TEXT, "method": "yake"})
    assert r.status_code == 413 and r.json()["limit"]["key"] == "max_document_words"


def test_every_slot_taken_is_busy(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_REQUESTS", "1")
    api._semaphore.running = 1
    try:
        r = client.post("/extract_keywords_text", json={"text": TEXT, "method": "yake"})
    finally:
        api._semaphore.running = 0
    assert (
        r.status_code == 429 and r.json()["reason"] == "busy" and r.headers["Retry-After"] == "15"
    )


def test_the_slot_is_released_after_a_request():
    client.post("/extract_keywords_text", json={"text": TEXT, "method": "yake"})
    assert api._semaphore.running == 0


def test_keybert_limits_that_shaped_the_result_are_reported(monkeypatch):
    def fake(texts, num_keywords, limit_counts=None, **kwargs):
        limit_counts["split"] = 1
        return [[("kb", 0.5)] for _ in texts]

    monkeypatch.setattr(keywords, "_keybert_from_texts", fake)
    body = client.post("/extract_keywords_text", json={"text": TEXT, "method": "keybert"}).json()
    assert [(n["limit"], n["effect"]) for n in body["limits_applied"]] == [
        ("keybert_chunk_words", "split")
    ]


def test_info_names_the_methods_and_kinds(no_backend):
    info = client.get("/info").json()
    assert info["methods"]["default"] == api.DEFAULT_KW_METHOD
    assert set(info["methods"]["available"]) == {"keybert", "yake", "legacy"}
    assert info["kinds"] == {"available": ["statistical"], "planned": []}
    assert info["controlled"] == {
        "ready": False,
        "detail": _NO_BACKEND["error"],
        "backend": "openrouter",
        "model": None,
        "vocabulary": None,
        "prompt": None,
    }


@pytest.mark.parametrize(
    ("env", "reason"),
    [
        ({}, "OPENROUTER_API_KEY is not set"),
        ({"OPENROUTER_API_KEY": "k"}, "OPENROUTER_MODEL is not set"),
        ({"LLM_BACKEND": "ollama"}, "OLLAMA_MODEL is not set"),
        ({"LLM_BACKEND": "vllm"}, "is not one of openrouter, ollama"),
    ],
)
def test_the_warmup_records_why_the_controlled_kind_is_unavailable(monkeypatch, env, reason):
    for name in (
        "LLM_BACKEND",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OLLAMA_MODEL",
        "LLM_CONFIG",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(api, "DEFAULT_KW_METHOD", "yake")  # no KeyBERT model to load
    monkeypatch.setattr(api, "_controlled", {})
    api._warmup()
    assert reason in api._controlled["error"] and not api._controlled_ready()


# ── the document's job crate (atrium-project#84 Q23) ─────────────────────────────────────


def _job_with_an_earlier_step():
    """A job crate already holding ocr-postprocess's run, as the record builder would return it."""
    return atrium_rocrate.put_block(
        atrium_rocrate.job_crate("AMCR-F-1"),
        "ocr-postprocess",
        [atrium_rocrate._sample_paradata()[0]],
    )


def test_extract_keywords_returns_the_job_crate_with_its_run_in_its_own_block(fake_keybert):
    job = _job_with_an_earlier_step()
    files = {
        "document_json": ("r.document.json", json.dumps(_record()), "application/json"),
        "paradata_job": ("AMCR-F-1.job.json", atrium_rocrate.to_json(job), "application/json"),
    }
    body = client.post("/extract_keywords", files=files, data={"method": "yake"}).json()
    returned = body["paradata_job"]
    assert sorted(atrium_rocrate.blocks_of(returned)) == ["keyword-extract", "ocr-postprocess"]
    assert atrium_rocrate.check_update(job, returned, "keyword-extract") == []
    (run,) = atrium_rocrate.blocks_of(returned)["keyword-extract"]
    assert run["run_uuid"] == body["paradata"]["@id"]


def test_the_text_endpoint_takes_the_job_crate_as_a_json_member():
    job = _job_with_an_earlier_step()
    body = client.post(
        "/extract_keywords_text", json={"text": TEXT, "method": "yake", "paradata_job": job}
    ).json()
    assert atrium_rocrate.check_update(job, body["paradata_job"], "keyword-extract") == []
    assert (
        "paradata_job"
        not in client.post("/extract_keywords_text", json={"text": TEXT, "method": "yake"}).json()
    )


def test_a_job_crate_that_is_not_one_is_refused_before_any_work(monkeypatch):
    def no_work(*args, **kwargs):
        raise AssertionError("the extraction ran on a refused request")

    monkeypatch.setattr(api, "_run", no_work)
    edited = json.loads(atrium_rocrate.to_json(_job_with_an_earlier_step()))
    edited["@graph"][1]["name"] = "edited by hand"
    files = {
        "document_json": ("r.document.json", json.dumps(_record()), "application/json"),
        "paradata_job": ("j.json", json.dumps(edited), "application/json"),
    }
    r = client.post("/extract_keywords", files=files)
    assert r.status_code == 422 and r.json()["reason"] == "invalid_paradata_job"
    r = client.post("/extract_keywords_text", json={"text": TEXT, "paradata_job": {"@graph": "x"}})
    assert r.status_code == 422 and r.json()["reason"] == "invalid_paradata_job"


def test_a_rerun_on_the_same_record_follows_the_policy(fake_keybert, monkeypatch):
    files = {"document_json": ("r.document.json", json.dumps(_record()), "application/json")}

    def call(job):
        sent = dict(files, paradata_job=("j.json", atrium_rocrate.to_json(job), "application/json"))
        return client.post("/extract_keywords", files=sent, data={"method": "yake"})

    first = call(atrium_rocrate.job_crate("AMCR-F-1")).json()["paradata_job"]
    assert len(atrium_rocrate.blocks_of(call(first).json()["paradata_job"])["keyword-extract"]) == 1
    monkeypatch.setenv("ATRIUM_PARADATA_JOB_ON_RERUN", "fail")
    refused = call(first)
    assert refused.status_code == 409 and refused.json()["reason"] == "invalid_paradata_job"
