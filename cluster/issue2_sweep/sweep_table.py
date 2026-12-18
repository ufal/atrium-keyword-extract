#!/usr/bin/env python3
"""
atrium-keyword-extract#2 — controlled-vocabulary sweep: the comparison table.

Reads the sweep's manifest (one row per run: model, vocabulary, variant, output folder),
`score_categories.py`'s `runs.csv` (and `ranked_scores.csv` when the score ran with `--gold`)
and the runs' `*_enriched.json` through `score_categories.read_run`. Writes:

* `sweep_table.csv` — one row per run: coverage, meta-text, terms per content line, forced and
  no-shared-word picks, confidence spread, agreement with the same model's `base` run on the
  same vocabulary (top term, and the overlap of the term sets), and the gold columns;
* `sweep_table.md` — the runs without a complete result, the three vocabularies at the release
  defaults, each setup variant against its base, and the agreement between models;
* `rerun_tasks.txt` — the manifest's task numbers of the runs that are not complete (no output, an
  abort marker, missing lines, a task cancelled or out of time), as `sbatch --array` takes them
  (`2,3,5-49`); empty when all are. `ARRAY=$(cat scores/rerun_tasks.txt) bash submit_sweep.sh`
  re-runs just those. A run job.sh ended as `model_failed` (the model's answer on a line could not
  be read, e.g. a generation that ran to the token cap) or `vocab_cut` is not listed: greedy
  decoding and the same window would repeat it. It is reported, and its other documents scored.

job.sh writes how each task ended to RUN_ROOT/status/<run>.json (RUN_ROOT: the manifest's folder);
a run without one is judged from its outputs alone.

Like `score_categories.py`, it names runs, labels and counts and never copies a line's text,
so its output may leave the cluster (atrium-project#16). It imports `score_categories` from the
checkout it sits in (`--repo` names another).

    python3 cluster/issue2_sweep/sweep_table.py \\
        --manifest RUN_ROOT/manifest.tsv --scores RUN_ROOT/scores --out RUN_ROOT/scores
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
#: Statuses a re-run would only repeat: greedy decoding gives the same unreadable answer, and the
#: same window cuts the same vocabulary.
NOT_RERUN = ("model failed", "vocab cut")
#: job.sh's end states (RUN_ROOT/status/<run>.json) that decide a run's status on their own.
JOB_STATES = {"model_failed": "model failed", "vocab_cut": "vocab cut", "started": "started"}
TOP5 = (
    "qwen-3.8-27b-it",
    "qwen-3.8-27b-fp8",
    "qwen-3.6-35b-moe-fp8",
    "qwen-3.6-27b-it",
    "qwen3-14b",
)
VOCABS = ("amcr", "teater", "union")
VARIANTS = ("base", "grpfacet", "grpflat", "geooff", "halvesoff")
GOLD_COLUMNS = ("presence_accuracy", "top_term_in_gold", "any_term_overlap")

COLUMNS = [
    "run",
    "model",
    "vocab",
    "variant",
    "status",
    "abort_markers",
    "failed_documents",
    "documents",
    "expected",
    "produced",
    "missing",
    "meta_share",
    "terms_per_content_line",
    "three_term_share",
    "distinct_categories",
    "forced_capital",
    "watch_hits",
    "no_shared_word_share",
    "confidence_top2_share",
    "base_both_content",
    "base_top_agreement",
    "base_term_jaccard",
    *GOLD_COLUMNS,
]


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _read_csv(path: Path, delimiter: str = ",") -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=delimiter))


def compare(run: Any, base: Any, sc: Any) -> Tuple[int, Optional[float], Optional[float]]:
    """(lines both call content, top-term agreement, mean Jaccard of the term sets)."""
    left, right = sc._content(run), sc._content(base)
    both = sorted(left.keys() & right.keys())
    if not both:
        return 0, None, None
    same = sum(left[k].category == right[k].category for k in both)
    jaccard = []
    for k in both:
        a, b = set(left[k].terms()), set(right[k].terms())
        jaccard.append(len(a & b) / len(a | b) if a | b else 1.0)
    return len(both), round(same / len(both), 3), round(mean(jaccard), 3)


def term_counts(run: Any, sc: Any) -> Tuple[Optional[float], Optional[float]]:
    """(mean terms per content line, share of content lines with three terms)."""
    counts = [len(pick.terms()) for pick in sc._content(run).values()]
    if not counts:
        return None, None
    return round(mean(counts), 2), round(sum(c >= 3 for c in counts) / len(counts), 3)


def build(manifest: Path, scores: Path, sc: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    plan = _read_csv(manifest, delimiter="\t")
    scored = {row["run"]: row for row in _read_csv(scores / "runs.csv")}
    ranked = {row["run"]: row for row in _read_csv(scores / "ranked_scores.csv")}
    loaded: Dict[str, Any] = {}
    for row in plan:
        out = Path(row["output_dir"])
        if out.is_dir() and any(out.glob("*_enriched.json")):
            loaded[row["run"]] = sc.read_run(out)

    status_dir = manifest.parent / "status"
    base_of = {(r["model"], r["vocab"]): r["run"] for r in plan if r["variant"] == "base"}
    rows: List[Dict[str, Any]] = []
    for r in plan:
        name = r["run"]
        s = scored.get(name, {})
        row: Dict[str, Any] = {k: r[k] for k in ("idx", "run", "model", "vocab", "variant")}
        out = Path(r["output_dir"])
        row["abort_markers"] = len(list(out.glob("*.abort.json"))) if out.is_dir() else 0
        row["has_output"] = name in loaded
        job = _job_state(status_dir / f"{name}.json")
        row["failed_documents"] = "; ".join(job.get("failed_documents") or [])
        if name not in loaded:
            row["status"] = JOB_STATES.get(job.get("state"), "")
            row["status"] = row["status"] or ("aborted" if row["abort_markers"] else "no output")
            rows.append(row)
            continue
        missing = int(s.get("missing") or 0)
        if job.get("state") in JOB_STATES:
            row["status"] = JOB_STATES[job["state"]]
        elif row["abort_markers"]:
            row["status"] = "aborted"
        else:
            row["status"] = (
                "ok" if s and missing == 0 else ("not scored" if not s else "incomplete")
            )
        for key in (
            "documents",
            "expected",
            "produced",
            "missing",
            "meta_share",
            "distinct_categories",
            "forced_capital",
            "watch_hits",
            "no_shared_word_share",
            "confidence_top2_share",
        ):
            row[key] = s.get(key, "")
        row["terms_per_content_line"], row["three_term_share"] = term_counts(loaded[name], sc)
        base = base_of.get((r["model"], r["vocab"]))
        if r["variant"] != "base" and base in loaded:
            both, top, jac = compare(loaded[name], loaded[base], sc)
            row.update(base_both_content=both, base_top_agreement=top, base_term_jaccard=jac)
        for key in GOLD_COLUMNS:
            row[key] = ranked.get(name, {}).get(key, "")
        rows.append(row)

    # Agreement between models at the release defaults, per vocabulary.
    between: Dict[str, Any] = {}
    for vocab in VOCABS:
        top5 = [base_of.get((m, vocab)) for m in TOP5]
        top5 = [n for n in top5 if n in loaded]
        pairs = [compare(loaded[a], loaded[b], sc)[1] for a, b in combinations(top5, 2)]
        pairs = [p for p in pairs if p is not None]
        extra = {}
        for model in sorted({r["model"] for r in plan} - set(TOP5)):
            name = base_of.get((model, vocab))
            if name in loaded and top5:
                vals = [compare(loaded[name], loaded[t], sc)[1] for t in top5]
                vals = [v for v in vals if v is not None]
                extra[model] = round(mean(vals), 3) if vals else None
        between[vocab] = {
            "runs": len(top5),
            "mean": round(mean(pairs), 3) if pairs else None,
            "min": min(pairs) if pairs else None,
            "max": max(pairs) if pairs else None,
            "new": extra,
        }
    return rows, between


# ── markdown ─────────────────────────────────────────────────────────────────────


def _pct(value: Any) -> str:
    f = _float(value)
    return "" if f is None else f"{100 * f:.0f}"


def _num(value: Any) -> str:
    f = _float(value)
    return "" if f is None else (f"{f:g}" if f == int(f) else f"{f:.2f}")


def _delta_pp(a: Any, b: Any) -> str:
    fa, fb = _float(a), _float(b)
    return "" if fa is None or fb is None else f"{100 * (fa - fb):+.0f}"


def _delta(a: Any, b: Any) -> str:
    fa, fb = _float(a), _float(b)
    return "" if fa is None or fb is None else f"{fa - fb:+.2f}"


def _table(header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def _job_state(path: Path) -> Dict[str, Any]:
    """job.sh's record of how a task ended; empty when there is none (or it cannot be read)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _to_rerun(row: Dict[str, Any]) -> bool:
    return row.get("status") not in ("ok", *NOT_RERUN)


def rerun_tasks(rows: Sequence[Dict[str, Any]]) -> str:
    """The task numbers of the runs to re-run, as ranges for `sbatch --array`: not complete, and
    not a failure a re-run would repeat (NOT_RERUN)."""
    numbers = sorted({int(r["idx"]) for r in rows if _to_rerun(r)})
    spans: List[str] = []
    first = None
    for i, n in enumerate(numbers):
        first = n if first is None else first
        if i + 1 == len(numbers) or numbers[i + 1] != n + 1:
            spans.append(str(first) if first == n else f"{first}-{n}")
            first = None
    return ",".join(spans)


def markdown(
    rows: List[Dict[str, Any]], between: Dict[str, Any], gold: bool, rerun_hint: str = ""
) -> str:
    by = {(r["model"], r["vocab"], r["variant"]): r for r in rows}
    models = [m for m in TOP5 if any(r["model"] == m for r in rows)]
    models += sorted({r["model"] for r in rows} - set(TOP5))
    out = ["# atrium-keyword-extract#2 — controlled-vocabulary sweep", ""]
    done = sum(r.get("status") == "ok" for r in rows)
    out.append(
        f"{len(rows)} runs planned, {done} complete. Gold: {'yes' if gold else 'not scored this round'}. "
        "Shares in %, over content lines unless named otherwise; no line text."
    )

    bad = [r for r in rows if r.get("status") != "ok"]
    out += ["", "## Runs without a complete result", ""]
    out.append(
        _table(
            ["task", "run", "status", "missing lines", "abort markers"],
            [
                [
                    r["idx"],
                    r["run"],
                    r.get("status", ""),
                    r.get("missing", ""),
                    r["abort_markers"] or "",
                ]
                for r in bad
            ],
        )
        if bad
        else "None."
    )
    if bad and rerun_hint:
        todo = sum(_to_rerun(r) for r in bad)
        if todo:
            out += ["", f"{todo} to re-run: {rerun_hint}"]
    repeated = [r for r in rows if r.get("status") in NOT_RERUN]
    if repeated:
        out += [
            "",
            "## Runs not re-run",
            "",
            "A re-run would repeat these: the model's answer on a line could not be read (`model failed`,"
            " e.g. a generation that ran to the token cap; greedy decoding gives it again), or the"
            " vocabulary was cut to fit the window (`vocab cut`). The documents named are missing from"
            " the run; its other documents are scored.",
            "",
            _table(
                ["task", "run", "status", "documents lost"],
                [
                    [r["idx"], r["run"], r["status"], r.get("failed_documents", "")]
                    for r in repeated
                ],
            ),
        ]

    header = [
        "model",
        "vocab",
        "missing",
        "meta %",
        "terms/line",
        "3 terms %",
        "distinct",
        "forced",
        "no shared word %",
        "conf. top-2 %",
    ]
    if gold:
        header += ["presence %", "top ∈ gold %", "any ∩ gold %"]
    body = []
    for m in models:
        for v in VOCABS:
            r = by.get((m, v, "base"))
            if not r or not r.get("has_output"):
                continue
            line = [
                m,
                v,
                r.get("missing", ""),
                _pct(r.get("meta_share")),
                _num(r.get("terms_per_content_line")),
                _pct(r.get("three_term_share")),
                r.get("distinct_categories", ""),
                _num(r.get("forced_capital")) or "0",
                _pct(r.get("no_shared_word_share")),
                _pct(r.get("confidence_top2_share")),
            ]
            if gold:
                line += [_pct(r.get(k)) for k in GOLD_COLUMNS]
            body.append(line)
    out += [
        "",
        "## The three vocabularies at the release defaults (`base`)",
        "",
        _table(header, body),
    ]

    header = [
        "model",
        "vocab",
        "variant",
        "Δ meta pp",
        "Δ terms/line",
        "Δ no shared word pp",
        "top term = base %",
        "term overlap (Jaccard) %",
    ]
    if gold:
        header += ["Δ top ∈ gold pp"]
    body = []
    for m in models:
        for v in VOCABS:
            base = by.get((m, v, "base"))
            for var in VARIANTS[1:]:
                r = by.get((m, v, var))
                if not r or not base or not r.get("has_output"):
                    continue
                line = [
                    m,
                    v,
                    var,
                    _delta_pp(r.get("meta_share"), base.get("meta_share")),
                    _delta(r.get("terms_per_content_line"), base.get("terms_per_content_line")),
                    _delta_pp(r.get("no_shared_word_share"), base.get("no_shared_word_share")),
                    _pct(r.get("base_top_agreement")),
                    _pct(r.get("base_term_jaccard")),
                ]
                if gold:
                    line.append(_delta_pp(r.get("top_term_in_gold"), base.get("top_term_in_gold")))
                body.append(line)
    out += [
        "",
        "## Setup variants against `base` (same model, same vocabulary)",
        "",
        "`grpfacet`/`grpflat`: vocabulary layout; `geooff`: no geographic rule; "
        "`halvesoff`: no composite halves (TEATER offers 5 of the 80).",
        "",
        _table(header, body) if body else "No variant run has output yet.",
    ]

    new = sorted({m for b in between.values() for m in b["new"]})
    header = ["vocab", "top-5 runs", "mean %", "min %", "max %"] + [f"{m} vs top 5 %" for m in new]
    body = [
        [v, b["runs"], _pct(b["mean"]), _pct(b["min"]), _pct(b["max"])]
        + [_pct(b["new"].get(m)) for m in new]
        for v, b in between.items()
    ]
    out += [
        "",
        "## Agreement between models (`base`, top term, lines both call content)",
        "",
        _table(header, body),
        "",
    ]
    return "\n".join(out)


def main(argv: Any = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--manifest", type=Path, required=True, help="the sweep's manifest.tsv")
    p.add_argument("--scores", type=Path, required=True, help="score_categories.py's --out folder")
    p.add_argument("--out", type=Path, help="where sweep_table.md/.csv go (default: --scores)")
    p.add_argument(
        "--repo", type=Path, default=REPO_ROOT, help="the research checkout (score_categories.py)"
    )
    args = p.parse_args(argv)
    if not args.manifest.is_file():
        print(f"[table] no manifest at {args.manifest}", file=sys.stderr)
        return 2
    sys.path.insert(0, str(args.repo.resolve()))
    import score_categories as sc  # noqa: E402

    rows, between = build(args.manifest, args.scores, sc)
    gold = (args.scores / "ranked_scores.csv").is_file()
    out = args.out or args.scores
    out.mkdir(parents=True, exist_ok=True)
    tasks = rerun_tasks(rows)
    (out / "rerun_tasks.txt").write_text(tasks + "\n" if tasks else "", encoding="utf-8")
    submit = "submit_smoke.sh" if args.manifest.name == "manifest_smoke.tsv" else "submit_sweep.sh"
    hint = f"`ARRAY=$(cat {out.name}/rerun_tasks.txt) bash {submit}`, from the run folder"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (out / "sweep_table.csv").write_text(buf.getvalue(), encoding="utf-8")
    (out / "sweep_table.md").write_text(markdown(rows, between, gold, hint), encoding="utf-8")
    print(
        f"[table] {out}/sweep_table.md, sweep_table.csv, rerun_tasks.txt: {len(rows)} runs, "
        f"{sum(_to_rerun(r) for r in rows)} to re-run"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
