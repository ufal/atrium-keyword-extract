"""tests/test_decision_schemas.py — the decision-model formats of decisions/ (#3; ufal/atrium-project#83).

Parked during the AMČR pilot: dm_run.py's question set (the descent tree, written by ``--dump-tree``,
not committed) and the answers its line mode is to write. Both schemas are valid Draft 2020-12; the set
the tree gives passes its schema; the example answers pass theirs, with the line key resolved through
the vendored record schema 2.0 (``atrium_document.schema.json``); and the example's descent walks the
real tree.
"""

import json
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

jsonschema = pytest.importorskip("jsonschema")
referencing = pytest.importorskip("referencing")

import dm_run  # noqa: E402

DECISIONS = _ROOT / "decisions"
EXAMPLE = DECISIONS / "examples" / "vocabulary_descent.v1.line.answers.json"


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validator(schema_name):
    record = _load(_ROOT / "atrium_document.schema.json")
    registry = referencing.Registry().with_resource(
        record["$id"], referencing.Resource.from_contents(record)
    )
    return jsonschema.Draft202012Validator(_load(DECISIONS / schema_name), registry=registry)


def _errors(validator, document):
    return [f"{list(e.absolute_path)}: {e.message}" for e in validator.iter_errors(document)]


@pytest.fixture(scope="module")
def tree():
    return dm_run.build_tree()


@pytest.mark.parametrize("name", ["question_set.schema.json", "answers.schema.json"])
def test_the_schemas_are_valid_draft_2020_12(name):
    schema = _load(DECISIONS / name)
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$id"] == f"https://github.com/ufal/atrium-keyword-extract/decisions/{name}"


def test_the_set_passes_its_schema_and_names_its_sources_by_file_and_sha512(tree):
    content = dm_run.decision_set(tree)
    assert _errors(_validator("question_set.schema.json"), content) == []
    assert (content["name"], content["version"]) == (dm_run.SET_NAME, dm_run.SET_VERSION)
    for source in content[
        "sources"
    ]:  # the file's name next to its hash (atrium-project#84 decision 2)
        assert len(source["sha512"]) == 128 and Path(source["path"]).suffix
        assert not Path(source["path"]).is_absolute()
    text = json.dumps(content, ensure_ascii=False)
    assert "sha256" not in text and "generated_utc" not in text


def test_no_set_is_committed():
    # About 1.7 MB, rebuilt from committed inputs: only the schemas and the example are committed.
    assert not list(DECISIONS.glob("*.v*.json"))


def test_the_example_passes_the_answers_schema():
    assert _errors(_validator("answers.schema.json"), _load(EXAMPLE)) == []


def test_the_examples_descent_walks_the_tree(tree):
    document = _load(EXAMPLE)
    assert document["set"] == {
        "name": dm_run.SET_NAME,
        "version": dm_run.SET_VERSION,
        "view": "line",
    }
    outcomes = []
    for row in document["lines"]:
        descent = row["answers"]["descent"]
        outcomes.append(descent["outcome"])
        first, *steps = descent["path"]
        assert (first["node"], first["question"]) == ("root", "L0_content")
        if descent["outcome"] == "meta_text":
            assert not steps and first["p_true"] < 0.5
            continue
        probability, here = first["p_true"], "root"
        for step in steps:
            assert step["node"] == here
            _instructions, options = dm_run.node_options(tree, here, step.get("chunk"))
            assert list(step["probabilities"]) == [label for label, _node, _description in options]
            assert math.isclose(sum(step["probabilities"].values()), 1.0, abs_tol=1e-3)
            assert step["choice"] == max(step["probabilities"], key=step["probabilities"].get)
            probability *= step["probabilities"][step["choice"]]
            if step["choice"] == dm_run.THIS_TERM:
                break
            here = next(node for label, node, _ in options if label == step["choice"])
        assert descent["outcome"] == "term" and descent["node"] == here
        assert descent["ids"] == tree["nodes"][here]["ids"]
        assert math.isclose(descent["probability"], probability, abs_tol=1e-3)
    assert sorted(outcomes) == ["meta_text", "term"]


def _term_line(document):
    return next(r for r in document["lines"] if r["answers"]["descent"]["outcome"] == "term")


def _meta_line(document):
    return next(r for r in document["lines"] if r["answers"]["descent"]["outcome"] == "meta_text")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(model="clef"), "Additional properties"),
        (
            lambda d: _term_line(d)["answers"]["descent"].update(latency_ms=12),
            "Additional properties",
        ),
        (lambda d: _term_line(d)["answers"]["descent"].pop("ids"), "is a required property"),
        (
            lambda d: _meta_line(d)["answers"]["descent"].update(node="t:Feature/hradba"),
            "should not be valid",
        ),
        (
            lambda d: _term_line(d)["answers"]["descent"]["path"][0].update(choice="yes"),
            "is not valid under any of the given schemas",
        ),
        (
            lambda d: _term_line(d)["answers"]["descent"]["path"][1].update(question="L4_term"),
            "is not one of",
        ),
        (lambda d: _term_line(d).update(page=1), "is not of type 'string'"),
        (lambda d: d["subject"].pop("source_filename"), "is a dependency of"),
        (lambda d: d["subject"].update(source_filename="in/CTX000000003.pdf"), "does not match"),
    ],
    ids=[
        "run data",
        "per-request data",
        "a term without its ids",
        "meta-text with a term",
        "a gate with a choice",
        "an unknown level",
        "a page as a number",
        "a hash without its file's name",
        "a path",
    ],
)
def test_the_answers_schema_refuses_run_data_and_bad_descents(change, message):
    document = _load(EXAMPLE)
    change(document)
    assert any(message in error for error in _errors(_validator("answers.schema.json"), document))
