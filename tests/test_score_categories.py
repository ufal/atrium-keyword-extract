"""
tests/test_score_categories.py — score_categories.py, the issue #2 scorer.

Small fixture runs for the arithmetic, and the committed runs over the synthetic
documents (CTX000000001-3) for the same measures end to end.
"""

import csv
import json
from pathlib import Path

import pytest

import llm_client_shared as lcs
import score_categories as sc

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = REPO_ROOT / "data_samples"
CONFIG = {"INCLUDE_NON_TEXT": "true", "MIN_CHAR_COUNT": "3", "MIN_CHAR_NON_TEXT": "8"}

_WORKBOOK_COLUMNS = [
    "file_id",
    "page",
    "line",
    "original_text",
    "categ",
    "quality_score",
    "gold_category",
]


def _workbook(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_WORKBOOK_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in _WORKBOOK_COLUMNS})
    return path


def _record(line, category, text="Hrob s nádobou.", keywords=(), confidence=0.9):
    return {
        "file_id": "CTX1",
        "page": 1,
        "line": line,
        "original_text": text,
        "enrichment": {
            "extracted_keywords_cs": list(keywords),
            "extracted_keywords_en": [],
            "teater_category": category,
            "confidence_score": confidence,
        },
    }


def _run(root, name, records):
    folder = root / name
    folder.mkdir()
    (folder / "CTX1_enriched.json").write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8"
    )
    return folder


@pytest.fixture
def toy(tmp_path):
    workbook = _workbook(
        tmp_path / "gold_workbook.csv",
        [
            {
                "file_id": "CTX1",
                "page": "1",
                "line": "1",
                "original_text": "Hrob s nádobou.",
                "categ": "Clear",
                "quality_score": "0.9",
            },
            {
                "file_id": "CTX1",
                "page": "1",
                "line": "2",
                "original_text": "Artefakt z bronzu.",
                "categ": "Clear",
                "quality_score": "0.9",
                "gold_category": "artefakt",
            },
            {
                "file_id": "CTX1",
                "page": "1",
                "line": "3",
                "original_text": "Zpráva z roku 1956.",
                "categ": "Clear",
                "quality_score": "0.9",
            },
            # The quality filter drops it, so no run owes it.
            {
                "file_id": "CTX1",
                "page": "1",
                "line": "4",
                "original_text": "#~%",
                "categ": "Trash",
                "quality_score": "0.1",
            },
        ],
    )
    before = _run(
        tmp_path,
        "KW_PER_DOC_LLM_m",
        [
            _record(1, "hrob", keywords=["hrob"], confidence=0.95),
            _record(
                2, "Artemísion", text="Artefakt z bronzu.", keywords=["artefakt"], confidence=0.95
            ),
            _record(3, lcs.META_TERM, text="Zpráva z roku 1956.", confidence=1.0),
        ],
    )
    after = _run(
        tmp_path,
        "KW_PER_DOC_LLM_R3_m",
        [
            _record(1, "hrob", keywords=["hrob"], confidence=0.85),
            _record(
                2, "artefakt", text="Artefakt z bronzu.", keywords=["artefakt"], confidence=0.6
            ),
        ],
    )
    return workbook, before, after


def test_coverage_is_counted_from_the_expected_lines(toy):
    workbook, before, after = toy
    result = sc.score([before, after], workbook, CONFIG)
    rows = {row["run"]: row for row in result["runs"]}
    assert rows["KW_PER_DOC_LLM_m"]["expected"] == 3
    assert rows["KW_PER_DOC_LLM_m"]["missing"] == 0
    # A failed line is absent from the output: counted from the workbook, not the output.
    assert rows["KW_PER_DOC_LLM_R3_m"]["missing"] == 1
    assert rows["KW_PER_DOC_LLM_m"]["meta"] == 1


def test_a_capitalised_label_with_no_word_of_its_line_is_forced(toy):
    workbook, before, after = toy
    result = sc.score([before, after], workbook, CONFIG)
    rows = {row["run"]: row for row in result["runs"]}
    assert rows["KW_PER_DOC_LLM_m"]["forced_capital"] == 1
    assert rows["KW_PER_DOC_LLM_m"]["forced_capital_top"] == "Artemísion 1"
    assert rows["KW_PER_DOC_LLM_m"]["watch_hits"] == 1
    assert rows["KW_PER_DOC_LLM_R3_m"]["forced_capital"] == 0
    assert [(r["run"], r["line"], r["reason"]) for r in result["forced"]] == [
        ("KW_PER_DOC_LLM_m", 2, "capital")
    ]


def test_the_report_never_carries_a_lines_text(toy):
    workbook, before, after = toy
    result = sc.score([before, after], workbook, CONFIG)
    flat = (
        json.dumps({k: v for k, v in result.items() if k != "report"}, ensure_ascii=False)
        + result["report"]
    )
    for text in ("Hrob s nádobou", "Artefakt z bronzu", "Zpráva z roku"):
        assert text not in flat


def test_a_rerun_is_set_against_its_baseline(toy):
    workbook, before, after = toy
    assert sc.baseline_name("KW_PER_DOC_LLM_R3_qwen_38_27b_it") == "KW_PER_DOC_LLM_qwen_38_27b_it"
    assert sc.baseline_name("KW_PER_DOC_LLM_qwen_38_27b_it") is None
    result = sc.score([before, after], workbook, CONFIG)
    (row,) = result["before_after"]
    assert (row["run"], row["baseline"]) == ("KW_PER_DOC_LLM_R3_m", "KW_PER_DOC_LLM_m")
    assert (row["forced_capital_before"], row["forced_capital_after"]) == (1, 0)
    assert row["lines_changed"] == 1
    assert row["content_agreement"] == 0.5


def test_gold_accuracy_only_where_gold_is_filled(toy):
    workbook, before, after = toy
    result = sc.score([before, after], workbook, CONFIG)
    rows = {row["run"]: row for row in result["runs"]}
    assert (rows["KW_PER_DOC_LLM_m"]["gold_lines"], rows["KW_PER_DOC_LLM_m"]["gold_accuracy"]) == (
        1,
        0.0,
    )
    assert rows["KW_PER_DOC_LLM_R3_m"]["gold_accuracy"] == 1.0
    assert "1 lines carry a `gold_category`" in result["report"]


def test_agreement_counts_lines_both_call_content(toy):
    workbook, before, after = toy
    (row,) = sc.score([before, after], workbook, CONFIG)["agreement"]
    assert (row["both_content"], row["same"]) == (2, 1)


# ── the ranked gold (2026-11-09 format; 2026-11-13: up to three terms, the most important first) ──


def _ranked_gold(path, rows):
    columns = ["file_id", "page", "line", sc.GOLD_PRESENT, *sc.GOLD_TERMS]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    return path


def test_the_ranked_gold_reads_a_flag_and_up_to_three_terms(tmp_path):
    rows = sc.read_workbook(
        _ranked_gold(
            tmp_path / "gold.csv",
            [
                {
                    "file_id": "CTX1",
                    "page": 1,
                    "line": 1,
                    sc.GOLD_PRESENT: "true",
                    "term_extracted_1": "hrob",
                    "term_extracted_3": "nádoba",
                },
                {"file_id": "CTX1", "page": 1, "line": 2, sc.GOLD_PRESENT: "false"},
                {"file_id": "CTX1", "page": 1, "line": 3},  # not annotated
            ],
        )
    )
    gold = sc.ranked_gold(rows)
    assert gold == {
        ("CTX1", 1, 1): sc.RankedGold(present=True, terms=["hrob", "nádoba"]),
        ("CTX1", 1, 2): sc.RankedGold(present=False, terms=[]),
    }


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({sc.GOLD_PRESENT: "maybe"}, "neither true nor false"),
        ({sc.GOLD_PRESENT: "true", "term_extracted_2": "hrob"}, "term_extracted_1 is empty"),
    ],
)
def test_an_annotation_error_is_named_by_its_line(row, message):
    with pytest.raises(ValueError, match=message):
        sc.ranked_gold([{"file_id": "CTX1", "page": 1, "line": 7, **row}])


def test_a_run_is_scored_on_its_first_term_and_all_its_terms(tmp_path):
    gold_file = _ranked_gold(
        tmp_path / "gold.csv",
        [
            {
                "file_id": "CTX1",
                "page": 1,
                "line": 1,
                sc.GOLD_PRESENT: "true",
                "term_extracted_1": "hrob",
                "term_extracted_2": "nádoba",
            },
            {
                "file_id": "CTX1",
                "page": 1,
                "line": 2,
                sc.GOLD_PRESENT: "true",
                "term_extracted_1": "hrob",
            },
            {
                "file_id": "CTX1",
                "page": 1,
                "line": 3,
                sc.GOLD_PRESENT: "true",
                "term_extracted_1": "kostel",
            },
            {"file_id": "CTX1", "page": 1, "line": 4, sc.GOLD_PRESENT: "false"},
        ],
    )
    ranked = _record(1, "nádoba")
    ranked["enrichment"]["additional_categories"] = ["hrob"]
    run = _run(
        tmp_path,
        "KW_PER_DOC_LLM_ranked",
        [ranked, _record(2, "hrob"), _record(3, "hrad"), _record(4, lcs.META_TERM)],
    )
    _workbook(tmp_path / "wb.csv", [])
    result = sc.score([run], tmp_path / "wb.csv", CONFIG, gold_file=gold_file)
    (row,) = result["ranked"]
    assert (row["gold_lines"], row["answered"], row["with_terms"]) == (4, 4, 3)
    assert row["presence_accuracy"] == 1.0
    assert row["top_term_in_gold"] == round(2 / 3, 3), "lines 1 and 2 put a gold term first"
    assert row["first_term_hit"] == round(1 / 3, 3), "only line 2 names the gold first term first"
    assert row["any_term_overlap"] == round(2 / 3, 3), "lines 1 and 2 name a gold term"
    assert row["first_term_missed"] == round(1 / 3, 3), "line 3 names no gold first term at all"
    assert row["terms_per_content_line"] == round(4 / 3, 2)
    assert "## Ranked gold" in result["report"] and "Hrob" not in result["report"]


def test_the_gold_terms_count_alike_and_their_order_is_secondary(tmp_path):
    """Several terms often fit a line equally, so the annotator's first is not the best one
    (David Spáčil, 2026-12-04): a top term that is the gold second scores as fully as the gold
    first in the measures, and only the order-based columns tell them apart."""
    gold_file = _ranked_gold(
        tmp_path / "gold.csv",
        [
            {
                "file_id": "CTX1",
                "page": 1,
                "line": 1,
                sc.GOLD_PRESENT: "true",
                "term_extracted_1": "hrob",
                "term_extracted_2": "nádoba",
            }
        ],
    )
    _workbook(tmp_path / "wb.csv", [])
    second = _run(tmp_path, "KW_PER_DOC_LLM_second", [_record(1, "nádoba")])
    later = _record(1, "kostel")
    later["enrichment"]["additional_categories"] = ["hrob"]
    behind = _run(tmp_path, "KW_PER_DOC_LLM_behind", [later])
    result = sc.score([second, behind], tmp_path / "wb.csv", CONFIG, gold_file=gold_file)
    rows = {row["run"]: row for row in result["ranked"]}
    assert rows["KW_PER_DOC_LLM_second"]["top_term_in_gold"] == 1.0
    assert rows["KW_PER_DOC_LLM_second"]["first_term_hit"] == 0.0
    assert rows["KW_PER_DOC_LLM_behind"]["top_term_in_gold"] == 0.0, "its top term is no gold term"
    assert rows["KW_PER_DOC_LLM_behind"]["any_term_overlap"] == 1.0
    columns = sc.RANKED_COLUMNS
    assert columns.index("top_term_in_gold") < columns.index("first_term_hit")
    assert columns.index("any_term_overlap") < columns.index("first_term_missed")
    assert "Secondary" in result["report"]


def test_without_a_ranked_gold_nothing_is_scored_against_it(toy):
    workbook, before, after = toy
    assert sc.score([before, after], workbook, CONFIG)["ranked"] == []


def test_the_cli_refuses_what_it_cannot_score(tmp_path, capsys):
    code = sc.main(
        [
            "--runs",
            str(tmp_path / "nope"),
            "--workbook",
            str(tmp_path / "missing.csv"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == sc.EXIT_USAGE
    err = capsys.readouterr().err
    assert "does not exist" in err and "corpus_review.py --gold-workbook" in err


def test_the_cli_writes_the_report(toy, tmp_path):
    workbook, before, after = toy
    out = tmp_path / "out"
    config = tmp_path / "llm_config.txt"
    config.write_text("MIN_CHAR_COUNT=3\n", encoding="utf-8")
    code = sc.main(
        [
            "--runs",
            str(before),
            str(after),
            "--workbook",
            str(workbook),
            "--config",
            str(config),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert {p.name for p in out.iterdir()} == {
        "report.md",
        "runs.csv",
        "agreement.csv",
        "forced_labels.csv",
        "before_after.csv",
    }


# ── the committed runs: the synthetic documents ─────────────────────────────────


@pytest.fixture(scope="module")
def committed():
    # The 17 runs of 12–13 October over CTX000000001-3; the re-run (`KW_PER_DOC_LLM_R3_*`) is left out.
    runs = sorted(
        p
        for p in SAMPLES.glob("KW_PER_DOC_LLM_*")
        if p.is_dir() and sc.baseline_name(p.name) is None
    )
    if not runs or not (SAMPLES / "vocab" / "gold_workbook.csv").is_file():
        pytest.skip("the committed runs or gold_workbook.csv are not in this checkout")
    import prompt_template

    config = prompt_template.load_run_config(REPO_ROOT / "llm_config.txt")
    result = sc.score(runs, SAMPLES / "vocab" / "gold_workbook.csv", config)
    return {row["run"]: row for row in result["runs"]}


def test_the_committed_runs_owe_11_lines_and_granite_8b_misses_one(committed):
    assert {row["expected"] for row in committed.values()} == {11}
    missing = {name: row["missing"] for name, row in committed.items() if row["missing"]}
    # granite-4.1-8b returned nothing for CTX000000002 p1 l1 ("HRADIŠTĚ U HORNÍ MEZÍ").
    assert missing == {"KW_PER_DOC_LLM_granite_41_8b": 1}


def test_no_committed_run_forces_a_capital_label(committed):
    forced = {name: row["forced_capital"] for name, row in committed.items()}
    assert set(forced.values()) == {0}, forced


@pytest.mark.parametrize(
    "run,meta,content",
    [
        ("qwen3_8b", 1, 10),
        ("gemma_3_12b_it", 2, 9),
        ("granite_41_30b", 3, 8),
        ("granite_41_8b", 3, 7),
        ("qwen25_14b_awq", 5, 6),
        ("gemma_4_31b_it", 6, 5),
        ("qwen_35_35b_moe_gptq", 7, 4),
    ],
)
def test_the_committed_runs_reproduce_the_meta_split(committed, run, meta, content):
    row = committed[f"KW_PER_DOC_LLM_{run}"]
    assert (row["meta"], row["content"]) == (meta, content)
