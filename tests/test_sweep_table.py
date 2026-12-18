"""
tests/test_sweep_table.py — cluster/issue2_sweep/sweep_table.py, the table of the #2 sweep.

A small manifest over the committed runs on the synthetic documents (CTX000000001-3): the R3
runs as `base`, their earlier runs as a variant, and one planned run with no output.
"""

import csv
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

import score_categories as sc

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = REPO_ROOT / "data_samples"
COLUMNS = ["idx", "run", "model", "vocab", "variant", "config", "output_dir", "input_dir"]


def _load_table():
    path = REPO_ROOT / "cluster" / "issue2_sweep" / "sweep_table.py"
    spec = importlib.util.spec_from_file_location("sweep_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sweep(tmp_path):
    """Two models on `amcr`: `base` (the R3 runs), `grpflat` (the runs before R3); a
    `prelude-9b-sft` `base` run that never wrote anything; and two `qwen3-14b` runs with abort
    markers, one beside its output and one with nothing else (the quota failures of 16 Dec)."""
    runs = tmp_path / "runs"
    rows = []

    def add(model, vocab, variant, source):
        suffix = model.replace(".", "").replace("-", "_")
        name = f"KW_PER_DOC_LLM_{vocab}_{variant}_{suffix}"
        if source:
            shutil.copytree(SAMPLES / source, runs / name)
        rows.append([len(rows) + 1, name, model, vocab, variant, "cfg", runs / name, "inputs"])

    add("qwen-3.8-27b-it", "amcr", "base", "KW_PER_DOC_LLM_R3_qwen_38_27b_it")
    add("qwen-3.8-27b-it", "amcr", "grpflat", "KW_PER_DOC_LLM_qwen_38_27b_it")
    add("qwen-3.6-27b-it", "amcr", "base", "KW_PER_DOC_LLM_R3_qwen_36_27b_it")
    add("qwen-3.6-27b-it", "amcr", "grpflat", "KW_PER_DOC_LLM_qwen_36_27b_it")
    add("prelude-9b-sft", "amcr", "base", None)
    add("qwen3-14b", "union", "base", "KW_PER_DOC_LLM_R3_qwen3_14b")
    add("qwen3-14b", "teater", "base", None)
    abort = '{"aborted": true, "abort_reason": "10 consecutive inference errors"}'
    (runs / rows[5][1] / "CTX000000003_enriched.abort.json").write_text(abort, encoding="utf-8")
    (runs / rows[6][1]).mkdir(parents=True)
    (runs / rows[6][1] / "CTX000000001_enriched.abort.json").write_text(abort, encoding="utf-8")
    manifest = tmp_path / "manifest.tsv"
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    scores = tmp_path / "scores"
    done = [runs / row[1] for row in rows if any((runs / row[1]).glob("*_enriched.json"))]
    argv = ["--runs", *map(str, done), "--input-dir", str(SAMPLES / "DOC_LINE_CATEG")]
    argv += ["--config", str(REPO_ROOT / "llm_config.txt"), "--out", str(scores)]
    assert sc.main(argv) == 0
    return manifest, scores


def _table_rows(scores):
    with open(scores / "sweep_table.csv", encoding="utf-8", newline="") as fh:
        return {row["run"]: row for row in csv.DictReader(fh)}


def test_every_planned_run_gets_a_row_and_a_missing_one_says_so(sweep):
    manifest, scores = sweep
    assert _load_table().main(["--manifest", str(manifest), "--scores", str(scores)]) == 0
    rows = _table_rows(scores)
    assert len(rows) == 7
    assert rows["KW_PER_DOC_LLM_amcr_base_prelude_9b_sft"]["status"] == "no output"
    base = rows["KW_PER_DOC_LLM_amcr_base_qwen_38_27b_it"]
    assert (base["status"], base["expected"], base["missing"]) == ("ok", "11", "0")
    assert "| 5 | KW_PER_DOC_LLM_amcr_base_prelude_9b_sft | no output |" in (
        scores / "sweep_table.md"
    ).read_text(encoding="utf-8")


def test_a_variant_is_set_against_its_models_base(sweep):
    manifest, scores = sweep
    _load_table().main(["--manifest", str(manifest), "--scores", str(scores)])
    rows = _table_rows(scores)
    variant = rows["KW_PER_DOC_LLM_amcr_grpflat_qwen_38_27b_it"]
    agreement = float(variant["base_top_agreement"])
    assert int(variant["base_both_content"]) > 0 and 0.0 <= agreement <= 1.0
    # One term a line in these runs: the term sets overlap exactly when the top terms agree.
    assert float(variant["base_term_jaccard"]) == agreement
    assert rows["KW_PER_DOC_LLM_amcr_base_qwen_38_27b_it"]["base_top_agreement"] == ""


def test_the_table_never_carries_a_lines_text(sweep):
    manifest, scores = sweep
    _load_table().main(["--manifest", str(manifest), "--scores", str(scores)])
    text = (scores / "sweep_table.md").read_text(encoding="utf-8")
    text += (scores / "sweep_table.csv").read_text(encoding="utf-8")
    with open(SAMPLES / "DOC_LINE_CATEG" / "CTX000000001.csv", encoding="utf-8") as fh:
        lines = [row["text"] for row in csv.DictReader(fh) if len(row["text"]) > 12]
    assert lines and not any(line in text for line in lines)


def test_without_a_manifest_it_stops(tmp_path, capsys):
    code = _load_table().main(["--manifest", str(tmp_path / "none.tsv"), "--scores", str(tmp_path)])
    assert code == 2 and "no manifest" in capsys.readouterr().err


def test_the_runs_to_redo_are_listed_for_sbatch_array(sweep):
    """Not complete: no output, or an abort marker even beside output. The complete runs are left
    out, and the list is ranges, as `--array` takes it."""
    manifest, scores = sweep
    _load_table().main(["--manifest", str(manifest), "--scores", str(scores)])
    rows = _table_rows(scores)
    assert rows["KW_PER_DOC_LLM_union_base_qwen3_14b"]["status"] == "aborted"
    assert rows["KW_PER_DOC_LLM_teater_base_qwen3_14b"]["status"] == "aborted"
    assert rows["KW_PER_DOC_LLM_union_base_qwen3_14b"]["abort_markers"] == "1"
    assert (scores / "rerun_tasks.txt").read_text(encoding="utf-8") == "5-7\n"
    text = (scores / "sweep_table.md").read_text(encoding="utf-8")
    assert "3 to re-run: `ARRAY=$(cat scores/rerun_tasks.txt) bash submit_sweep.sh`" in text


@pytest.mark.parametrize(
    "done, expected",
    [((), "1-9"), ((1, 4, 7), "2-3,5-6,8-9"), (tuple(range(1, 10)), "")],
)
def test_the_task_list_is_compact(done, expected):
    rows = [{"idx": str(i), "status": "ok" if i in done else "no output"} for i in range(1, 10)]
    assert _load_table().rerun_tasks(rows) == expected


def _job_state(manifest, run, state, failed=()):
    status = manifest.parent / "status"
    status.mkdir(exist_ok=True)
    record = {"run": run, "state": state, "exit": 1, "failed_documents": list(failed)}
    (status / f"{run}.json").write_text(json.dumps(record), encoding="utf-8")


def test_a_run_the_model_failed_is_reported_and_not_rerun(sweep):
    """job.sh's `model_failed` (the model's answer could not be read; greedy decoding repeats it)
    is reported with its lost document and kept out of the re-run list; `started` (cancelled or out
    of time) is re-run although its outputs look complete."""
    manifest, scores = sweep
    _job_state(
        manifest, "KW_PER_DOC_LLM_amcr_grpflat_qwen_38_27b_it", "model_failed", ["CTX000000002.csv"]
    )
    _job_state(manifest, "KW_PER_DOC_LLM_amcr_grpflat_qwen_36_27b_it", "started")
    _load_table().main(["--manifest", str(manifest), "--scores", str(scores)])
    rows = _table_rows(scores)
    failed = rows["KW_PER_DOC_LLM_amcr_grpflat_qwen_38_27b_it"]
    assert (failed["status"], failed["failed_documents"]) == ("model failed", "CTX000000002.csv")
    assert rows["KW_PER_DOC_LLM_amcr_grpflat_qwen_36_27b_it"]["status"] == "started"
    assert (scores / "rerun_tasks.txt").read_text(encoding="utf-8") == "4-7\n"
    text = (scores / "sweep_table.md").read_text(encoding="utf-8")
    assert "## Runs not re-run" in text
    assert (
        "| 2 | KW_PER_DOC_LLM_amcr_grpflat_qwen_38_27b_it | model failed | CTX000000002.csv |"
        in text
    )
    assert "4 to re-run:" in text
