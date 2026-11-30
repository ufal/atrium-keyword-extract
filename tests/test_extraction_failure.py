"""A method that fails while it extracts fails the call and the run (atrium-project#84, D13).

Until #84 a YAKE or KeyBERT error gave an empty keyword list with a ``[Warning]`` on stderr: the
service answered 200 with no keywords, wrote the record's ``keywords`` block empty, and the batch
run wrote an empty row and exited 0. An empty list reads as "this document has no keywords", so the
error now fails the call (500) and the documents of that run (no row, no record, ``failed``
paradata, exit 1). A method that cannot be loaded at all keeps its own 500 ("not available in this
image", ``KeywordBackendError``).
"""

from __future__ import annotations

import csv
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

import keywords

REPO = Path(__file__).resolve().parent.parent
CONLLU = REPO / "data_samples" / "UDP" / "CTX000000001.conllu"
TEXT = (
    "Archeologický výzkum odkryl zahloubený objekt se sídlištní keramikou a kamennými nástroji. "
    "Keramika pochází z doby bronzové a objekt byl zahlouben do spraše."
)


class _BrokenYake:
    """A YAKE module whose extractor fails on every text."""

    class KeywordExtractor:
        def __init__(self, **_kw):
            pass

        def extract_keywords(self, _text):
            raise RuntimeError("the stop-word list could not be read")


class _Encoder:
    max_seq_length = 512

    @staticmethod
    def tokenizer(text):
        return {"input_ids": text.split()}


class _BrokenKeyBERT:
    model = SimpleNamespace(embedding_model=_Encoder())

    def extract_keywords(self, _chunks, **_kw):
        raise RuntimeError("CUDA out of memory")


# ── the backends ───────────────────────────────────────────────────────────────────────────────


def test_a_yake_failure_raises_instead_of_an_empty_list(monkeypatch):
    monkeypatch.setattr(keywords, "_load_yake", lambda: _BrokenYake)
    with pytest.raises(
        keywords.KeywordExtractionError, match="YAKE failed on doc-1: the stop-word"
    ):
        keywords._yake_from_text(TEXT, 5, source="doc-1")


def test_an_empty_text_still_gives_no_keywords_without_running_yake(monkeypatch):
    """No text is not a failure: the readers refuse such an input before (kw_inputs.NoText)."""
    monkeypatch.setattr(keywords, "_load_yake", lambda: _BrokenYake)
    assert keywords._yake_from_text("", 5) == []


def test_a_keybert_failure_raises_for_the_whole_batch(monkeypatch):
    monkeypatch.setattr(keywords, "_get_keybert_model", lambda _name: _BrokenKeyBERT())
    with pytest.raises(keywords.KeywordExtractionError, match=r"KeyBERT failed on a batch of 2"):
        keywords.extract_from_texts([TEXT, "druhý text o keramice"], "keybert", 5)


def test_an_extraction_failure_is_not_a_backend_that_cannot_load():
    """The service words the two apart: a missing library is the image's, a failure the run's."""
    assert not issubclass(keywords.KeywordExtractionError, keywords.KeywordBackendError)


# ── the service ────────────────────────────────────────────────────────────────────────────────

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient  # noqa: E402

from service import api  # noqa: E402

client = TestClient(api.app)

RECORD = {
    "doc_id": "AMCR-F-1",
    "lines": [
        {"page": "1", "line": 1, "text": "Keramika z doby bronzové", "categ": "Clear"},
        {"page": "2", "line": 1, "text": "Zahloubený objekt se sídlištní keramikou"},
    ],
}


def test_a_yake_failure_fails_the_text_call(monkeypatch):
    monkeypatch.setattr(keywords, "_load_yake", lambda: _BrokenYake)
    r = client.post("/extract_keywords_text", json={"text": TEXT, "method": "yake"})
    assert r.status_code == 500, r.text
    assert "The yake method failed; no keywords are returned or written" in r.text
    assert "not available in this image" not in r.text
    assert api._semaphore.running == 0, "the slot is released after a failed call"


def test_a_keybert_failure_fails_the_record_call_and_writes_nothing(monkeypatch):
    monkeypatch.setattr(keywords, "_get_keybert_model", lambda _name: _BrokenKeyBERT())
    writes = []
    monkeypatch.setattr(api, "_write_record", lambda *a, **k: writes.append(a))
    files = {"document_json": ("r.document.json", json.dumps(RECORD), "application/json")}
    r = client.post(
        "/extract_keywords", files=files, data={"kind": "statistical", "method": "keybert"}
    )
    assert r.status_code == 500, r.text
    assert "The keybert method failed" in r.text and "CUDA out of memory" in r.text
    assert writes == [], "no record is written with an empty keywords block"


# ── the command line ───────────────────────────────────────────────────────────────────────────


class _InProcess(ThreadPoolExecutor):
    """The run's worker pool in this process, so the broken YAKE above reaches the workers."""

    def __init__(self, max_workers=None, mp_context=None):
        super().__init__(max_workers=max_workers)


def test_a_yake_failure_fails_the_run_with_no_row_and_failed_paradata(monkeypatch, tmp_path):
    monkeypatch.setattr(keywords, "ProcessPoolExecutor", _InProcess)
    monkeypatch.setattr(keywords, "_load_yake", lambda: _BrokenYake)
    folder = tmp_path / "in"
    folder.mkdir()
    shutil.copy(CONLLU, folder / CONLLU.name)
    out = tmp_path / "out"
    code = keywords.main(
        [
            "-i",
            str(folder),
            "-o",
            str(out / "summary.csv"),
            "-d",
            str(out / "per_doc"),
            "--paradata-dir",
            str(out / "paradata"),
            "-m",
            "yake",
            "--workers",
            "1",
            "--document-json-out-dir",
            str(out / "records"),
        ]
    )
    assert code == 1
    with open(out / "summary.csv", encoding="utf-8", newline="") as fh:
        assert list(csv.DictReader(fh)) == [], "no empty row for the failed document"
    assert not any((out / "per_doc").glob("*.csv"))
    assert not (out / "records").exists() or not any((out / "records").iterdir())
    (paradata,) = (out / "paradata").glob("*_keyword-extract.json")
    record = json.loads(paradata.read_text(encoding="utf-8"))
    text = json.dumps(record, ensure_ascii=False)
    assert "YAKE failed on" in text and "the stop-word list could not be read" in text
