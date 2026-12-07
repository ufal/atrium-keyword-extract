"""The paradata of a command-line run name the summary table as it is stored.

`keywords.py` sorts `keywords_summary*.csv` by document at the end of a run. It used to sort the table
after recording it, so with several workers, whose rows arrive in any order, the SHA-512 in the
paradata could name a table that was no longer there.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import keywords

UDP = Path(__file__).resolve().parent.parent / "data_samples" / "UDP"


class _InProcess(ThreadPoolExecutor):
    """The run's worker pool in this process."""

    def __init__(self, max_workers=None, mp_context=None):
        super().__init__(max_workers=max_workers)


def test_the_paradata_name_the_summary_table_as_it_is_stored(monkeypatch, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for conllu in sorted(UDP.glob("*.conllu")):
        shutil.copy(conllu, folder / conllu.name)
    monkeypatch.setattr(keywords, "ProcessPoolExecutor", _InProcess)
    # The documents finish last first, as they can with several workers: the rows arrive unsorted.
    monkeypatch.setattr(keywords, "as_completed", lambda futures: list(futures)[::-1])
    out = tmp_path / "out"
    summary = out / "summary.csv"
    code = keywords.main(
        [
            "-i",
            str(folder),
            "-o",
            str(summary),
            "-d",
            str(out / "per_doc"),
            "--paradata-dir",
            str(out / "paradata"),
            "-m",
            "legacy",
            "--workers",
            "1",
            "--no-per-page",
        ]
    )
    assert code == 0
    ids = [line.split(",", 1)[0] for line in summary.read_text(encoding="utf-8").splitlines()[1:]]
    assert len(ids) == 3 and ids == sorted(ids)
    (paradata,) = (out / "paradata").glob("*_keyword-extract.json")
    outputs = json.loads(paradata.read_text(encoding="utf-8"))["outputs"]
    recorded = {e["name"]: e["sha512"] for e in outputs}
    assert recorded["summary.csv"] == hashlib.sha512(summary.read_bytes()).hexdigest()
