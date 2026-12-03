"""An input that cannot be read, or a table that cannot be written, fails its document (D13).

Until these fixes a CoNLL-U file was read with ``errors="ignore"``: its bad bytes were dropped without
a word, and the file-path backends of ``keywords.py`` read an unreadable file as an empty text. A
keywords table that could not be written printed ``[Warning] Could not write …`` and the document
still counted as processed. And a run that failed a document exited 1 while its paradata said
``completed``. Each now fails: the document is listed as skipped, nothing of it is written, the run
exits 1 and its paradata say ``failed``.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import keywords
import kw_inputs

REPO = Path(__file__).resolve().parent.parent
CONLLU = REPO / "data_samples" / "UDP" / "CTX000000001.conllu"


def _broken_conllu(tmp_path: Path) -> Path:
    """The sample CoNLL-U with one byte that is not UTF-8 in a token's form."""
    data = CONLLU.read_bytes().replace("zpráva".encode(), b"zpr\xe1va", 1)
    path = tmp_path / "CTX000000001.conllu"
    path.write_bytes(data)
    return path


# ── reading ────────────────────────────────────────────────────────────────────────────────────


def test_a_conllu_file_that_is_not_utf8_cannot_be_read():
    data = CONLLU.read_bytes().replace("zpráva".encode(), b"zpr\xe1va", 1)
    with pytest.raises(ValueError, match="not UTF-8"):
        kw_inputs.read_document("CTX000000001.conllu", data)


def test_the_file_path_backends_fail_on_a_file_they_cannot_read(tmp_path):
    broken = _broken_conllu(tmp_path)
    with pytest.raises(keywords.KeywordExtractionError, match="Could not read the CoNLL-U file"):
        keywords.extract_keywords(str(broken), "legacy", 5)
    with pytest.raises(keywords.KeywordExtractionError, match="Could not read the CoNLL-U file"):
        keywords._extract_surface_text(str(tmp_path / "missing.conllu"))


def test_a_conllu_upload_that_is_not_utf8_is_refused():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from service import api

    data = CONLLU.read_bytes().replace("zpráva".encode(), b"zpr\xe1va", 1)
    r = TestClient(api.app).post(
        "/extract_keywords",
        files={"file": ("CTX000000001.conllu", data, "text/plain")},
        data={"kind": "statistical", "method": "legacy"},
    )
    assert r.status_code == 422, r.text
    assert "not UTF-8" in r.json()["detail"]


# A text file and a line table were read with ``errors="replace"``: their bad bytes became U+FFFD,
# and the keywords came from what was left. They now fail as a CoNLL-U file does.
TEXT_NOT_UTF8 = "Archeologický výzkum odkryl zahloubený objekt.".encode("cp1250")
CSV_NOT_UTF8 = "page_num,line_num,text\n1,1,Archeologický výzkum odkryl objekt.\n".encode("cp1250")


@pytest.mark.parametrize(
    "name, data, what",
    [("plain.txt", TEXT_NOT_UTF8, "text file"), ("lines.csv", CSV_NOT_UTF8, "CSV file")],
)
def test_a_text_or_csv_file_that_is_not_utf8_cannot_be_read(name, data, what):
    with pytest.raises(ValueError, match=f"The {what} is not UTF-8"):
        kw_inputs.read_document(name, data)


def test_a_text_file_with_a_byte_order_mark_still_reads():
    data = "﻿Archeologický výzkum odkryl objekt.".encode("utf-8")
    doc = kw_inputs.read_document("plain.txt", data)
    assert doc.text == "Archeologický výzkum odkryl objekt."


@pytest.mark.parametrize("name, data", [("plain.txt", TEXT_NOT_UTF8), ("lines.csv", CSV_NOT_UTF8)])
def test_a_text_or_csv_upload_that_is_not_utf8_is_refused(name, data):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from service import api

    r = TestClient(api.app).post(
        "/extract_keywords",
        files={"file": (name, data, "text/plain")},
        data={"kind": "statistical", "method": "yake"},
    )
    assert r.status_code == 422, r.text
    assert "not UTF-8" in r.json()["detail"]


# ── writing ────────────────────────────────────────────────────────────────────────────────────


def _task(path: Path, per_doc: Path, per_page: Path | None = None, method: str = "yake"):
    return (str(path), method, 5, str(per_doc), "cs", 3, "unused", True, 0.5, per_page)


def test_a_keywords_table_that_cannot_be_written_fails_its_document(tmp_path):
    per_doc = tmp_path / "per_doc"
    per_doc.mkdir()
    (per_doc / "CTX000000001_keywords.csv").mkdir()  # a directory where the table goes
    output, _counts, failed = keywords._process_document_task(
        _task(CONLLU, per_doc, method="legacy")
    )
    assert output == [], "the document is not counted as processed"
    ((path, reason),) = failed
    assert path == str(CONLLU) and "could not write CTX000000001_keywords.csv" in reason


def test_a_document_whose_second_table_fails_keeps_neither(tmp_path):
    """Nothing partial: the per-document table written before the per-page one failed goes too."""
    pytest.importorskip("yake")
    text = tmp_path / "paged.txt"
    text.write_text(
        "Archeologický výzkum odkryl zahloubený objekt.\fKeramika pochází z doby bronzové.",
        encoding="utf-8",
    )
    per_doc, per_page = tmp_path / "per_doc", tmp_path / "per_page"
    per_doc.mkdir()
    per_page.mkdir()
    (per_page / "paged_keywords.csv").mkdir()
    output, _counts, failed = keywords._process_document_task(_task(text, per_doc, per_page))
    assert output == [] and len(failed) == 1
    assert not (per_doc / "paged_keywords.csv").exists()


# ── the run ────────────────────────────────────────────────────────────────────────────────────


class _InProcess(ThreadPoolExecutor):
    """The run's worker pool in this process."""

    def __init__(self, max_workers=None, mp_context=None):
        super().__init__(max_workers=max_workers)


def _run(monkeypatch, folder: Path, out: Path, *extra: str) -> int:
    monkeypatch.setattr(keywords, "ProcessPoolExecutor", _InProcess)
    return keywords.main(
        [
            "-i",
            str(folder),
            "-o",
            str(out / "summary.csv"),
            "-d",
            str(out / "per_doc"),
            "--paradata-dir",
            str(out / "paradata"),
            "--workers",
            "1",
            *extra,
        ]
    )


def _paradata(out: Path) -> dict:
    (path,) = (out / "paradata").glob("*_keyword-extract.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_run_that_fails_a_document_says_failed_in_its_paradata(monkeypatch, tmp_path):
    """KER over a text without lemmas fails that document and the run exits 1; the paradata said
    `completed` all the same."""
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "plain.txt").write_text("Archeologický výzkum odkryl objekt.", encoding="utf-8")
    out = tmp_path / "out"
    assert _run(monkeypatch, folder, out, "-m", "legacy") == 1
    record = _paradata(out)
    assert record["action_status"] == "failed"
    assert record["error"] == "1 of 1 document(s) failed"
    assert [entry["file"] for entry in record["skipped_files_detail"]] == ["plain.txt"]


def test_a_run_over_an_unreadable_conllu_file_fails(monkeypatch, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    _broken_conllu(folder)
    shutil.copy(CONLLU, folder / "CTX000000002.conllu")
    out = tmp_path / "out"
    assert _run(monkeypatch, folder, out, "-m", "legacy") == 1
    record = _paradata(out)
    assert record["action_status"] == "failed"
    (skipped,) = record["skipped_files_detail"]
    assert skipped["file"] == "CTX000000001.conllu" and "not UTF-8" in skipped["reason"]
    assert not (out / "per_doc" / "CTX000000001_keywords.csv").exists()
    assert (out / "per_doc" / "CTX000000002_keywords.csv").is_file()


def test_a_run_over_a_text_file_that_is_not_utf8_fails(monkeypatch, tmp_path):
    pytest.importorskip("yake")
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "bad.txt").write_bytes(TEXT_NOT_UTF8)
    (folder / "good.txt").write_text(
        "Archeologický výzkum odkryl zahloubený objekt. Keramika z objektu pochází z doby bronzové.",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    assert _run(monkeypatch, folder, out, "-m", "yake") == 1
    record = _paradata(out)
    assert record["action_status"] == "failed"
    (skipped,) = record["skipped_files_detail"]
    assert skipped["file"] == "bad.txt" and "not UTF-8" in skipped["reason"]
    assert not (out / "per_doc" / "bad_keywords.csv").exists()
    assert (out / "per_doc" / "good_keywords.csv").is_file()


def test_a_run_that_raises_says_failed_in_its_paradata(monkeypatch, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    shutil.copy(CONLLU, folder / CONLLU.name)
    out = tmp_path / "out"

    def pool_gone(_futures):
        raise OSError("gone")

    monkeypatch.setattr(keywords, "as_completed", pool_gone)
    with pytest.raises(OSError, match="gone"):
        _run(monkeypatch, folder, out, "-m", "legacy")
    record = _paradata(out)
    assert record["action_status"] == "failed" and "gone" in record["error"]
