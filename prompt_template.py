"""
prompt_template.py — the system prompt's instruction text, as data rather than code.

The prompt used to be two string literals inside the GPU path's ``llm_run.py`` (now on the
``research`` branch). That made every wording change a Python edit, and it made one particular change — relaxing the
geographic guardrail (issue #6, C1/M11/M12) — a code change that had to be kept in step
with a config file by hand. Both halves now live in a plain text file that a domain
reviewer can edit, and which of its blocks reach the model is a set of flags in
``llm_config.txt``.

**Import-light on purpose.** The clients pull in requests and pydantic; ``vocab_build.py``
must not need them. Both need to know what the prompt says, so this module depends on
nothing outside the standard library and can be imported from either side —
which is what lets the build gate check the *rendered* prompt rather than grepping
Python source for a sentence.

Template format
---------------
A block header is ``[[name]]`` alone on a line; everything up to the next header is that
block's body. Order in the file is render order: to move a rule, move it in the file.
A body's trailing newlines are normalised to exactly one, so an editor that strips
trailing whitespace cannot silently change the prompt; leading blank lines are kept,
because that is how a block asks for a blank line before itself.

    [[role]]
    You are an expert archaeological data extractor. …

    [[guardrail.geographic.preference]]
    Select a geographic, ethnic or dynastic term only when …

Selection
---------
:data:`REQUIRED_BLOCKS` always render. Every other block is gated by a flag in
:data:`BLOCK_FLAGS` — a plain ``true``/``false`` in the config — except the geographic
guardrail, which always renders in its decided wording, ``preference`` (issue #6, M11/M12):
the vocabulary must agree with it (see ``vocab_manager.geo_guardrail_problems``). The
vocabulary is laid out by facet and sub-group. The alternatives of both (``strict`` and
``off``; ``facet`` and ``flat``) are on the ``research`` branch.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = REPO_ROOT / "prompts" / "system_prompt.txt"
DEFAULT_OUTPUT_TEMPLATE = REPO_ROOT / "prompts" / "output_template.json"
DEFAULT_VOCAB = REPO_ROOT / "data_samples" / "vocab" / "union_nested.json"
DEFAULT_TAXONOMY_CONFIG = REPO_ROOT / "data_samples" / "taxonomy_config.json"

_HEADER_RE = re.compile(r"^\[\[([A-Za-z0-9_.]+)\]\]\s*$")

# Rendered whatever the config says. Removing any of these would produce a prompt that
# does not describe the task, the output contract, or where the vocabulary begins.
REQUIRED_BLOCKS = ("role", "rule.json_only", "vocabulary.header")

# block name -> the llm_config.txt flag that includes it. Every one defaults to true:
# the shipped configuration renders the prompt the pipeline has always sent.
BLOCK_FLAGS: Dict[str, str] = {
    "task.extract": "PROMPT_TASK_EXTRACT",
    "task.select": "PROMPT_TASK_SELECT",
    "rule.metatext": "PROMPT_METATEXT_RULE",
    "rule.ocr_normalisation": "PROMPT_OCR_NORMALISATION",
    "rule.exact_term": "PROMPT_EXACT_TERM",
    # atrium-keyword-extract#2 (2026-10-16): the decoder finishes whatever enum label shares the
    # prefix the model began, so a heading or a keyword it starts becomes an unrelated label
    # (`zvonice` for Bell Beaker vessels); the "most specific term" preference of 3 September and
    # the confidence rubric reach the model only as prompt text (a decoder constrained to the
    # schema never shows it the schema's descriptions).
    "rule.category_from_list": "PROMPT_CATEGORY_FROM_LIST",
    "rule.most_specific": "PROMPT_MOST_SPECIFIC",
    "rule.confidence": "PROMPT_CONFIDENCE_RUBRIC",
    "examples": "PROMPT_EXAMPLES",
}

# Up to how many vocabulary terms the model names per line, the most relevant first: the
# controlled kind's standard on every path, the service and its record included
# (atrium-keyword-extract#2; one term per line was the wrong requirement, the user, 2026-12-04).
# Above 1 the block below renders and llm_client_shared.build_schema() adds
# `additional_categories` (at most N - 1 terms); 1 gives the single-term answer.
TERMS_PER_LINE_FLAG = "TERMS_PER_LINE"
DEFAULT_TERMS_PER_LINE = 3
#: AMČR stores up to three terms a line, each with its concept IDs (atrium-project#84, 13 December).
MAX_TERMS_PER_LINE = 3
RANKED_TERMS_BLOCK = "rule.ranked_terms"
#: The placeholder in the block's text that becomes N - 1.
RANKED_TERMS_PLACEHOLDER = "{max_additional}"
#: The examples' placeholder lines: the further terms of the first example, and the empty list
#: of the meta-text example. Above 1 they become an `additional_categories` line; at 1 they go.
EXAMPLE_TERMS_PLACEHOLDER = "{additional_categories}"
EXAMPLE_NO_TERMS_PLACEHOLDER = "{additional_categories_none}"
#: The first example's further terms (vocabulary labels), cut to N - 1.
EXAMPLE_ADDITIONAL_TERMS = ("vrcholný středověk", "základy")
EXAMPLES_BLOCK = "examples"

# The geographic guardrail's wording, decided (issue #6, M11/M12: the geographic and cultural
# branches are reinstated, so a line may take one of their terms when it is genuinely about it).
# The block always renders; `strict` and `off`, the other two values the flag once had, are on
# the `research` branch. The flag is still read so that a config asking for another wording is
# refused rather than ignored.
GEO_GUARDRAIL_FLAG = "PROMPT_GEO_GUARDRAIL"
GEO_GUARDRAIL = "preference"
GEO_GUARDRAIL_BLOCK = "guardrail.geographic.preference"

# How the term list is laid out under the vocabulary header: "--- Facet / Subgroup ---", both
# curated levels, the facet's sub-groups contiguous (issue #6, M2). The comparison layouts
# (`facet`, `flat`) are on the `research` branch; the flag is read, like the guardrail's, only
# to refuse another value.
GROUPING_FLAG = "PROMPT_VOCAB_GROUPING"
GROUPING = "facet_sub"

# Blocks the vocabulary is rendered between: everything before `vocabulary.header` is
# the instruction preamble, everything after it is appended once the terms are in.
VOCABULARY_ANCHOR = "vocabulary.header"


# Where the template lives, overridable per run so a variant prompt is a config edit
# rather than a file swap.
TEMPLATE_PATH_FLAG = "PROMPT_TEMPLATE"


class TemplateError(ValueError):
    """A template or flag problem that would produce a prompt nobody intended."""


def template_path(config: Optional[Dict[str, str]] = None, override: Optional[Path] = None) -> Path:
    """Resolve the template file: explicit argument, then ``PROMPT_TEMPLATE``, then the
    shipped default. A relative configured path is taken against the repo root, so the
    same config works whatever directory the run started in."""
    if override is not None:
        return Path(override)
    configured = (config or {}).get(TEMPLATE_PATH_FLAG)
    if not configured:
        return DEFAULT_TEMPLATE
    path = Path(configured)
    return path if path.is_absolute() else REPO_ROOT / path


def load_run_config(path: Path) -> Dict[str, str]:
    """Read a ``KEY=VALUE`` config file, with the standard library only: ``vocab_build.py``
    and this module's own tests need the prompt flags without the clients' dependencies."""
    config: Dict[str, str] = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            config[key.strip()] = value.strip()
    return config


def load_blocks(path: Optional[Path] = None) -> Dict[str, str]:
    """Parse a template file into ``{block name: body}``, preserving file order.

    Raises :class:`TemplateError` on a duplicate block name — a silently-shadowed block
    is exactly the kind of edit this file exists to make reviewable — and on text before
    the first header, which is almost always a typo'd header.
    """
    path = Path(path) if path else DEFAULT_TEMPLATE
    if not path.exists():
        raise TemplateError(f"prompt template not found: {path}")

    blocks: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        match = _HEADER_RE.match(raw)
        if match:
            name = match.group(1)
            if name in blocks:
                raise TemplateError(f"{path}:{lineno}: duplicate block [[{name}]]")
            blocks[name] = []
            current = name
            continue
        if current is None:
            if raw.strip() and not raw.lstrip().startswith("#"):
                raise TemplateError(f"{path}:{lineno}: text before the first [[block]]")
            continue
        blocks[current].append(raw)

    # Normalise each body to end in exactly one newline; keep leading blank lines, which
    # are how a block asks for a blank line ahead of itself.
    return {name: "\n".join(lines).rstrip("\n") + "\n" for name, lines in blocks.items()}


def _is_true(value: object, default: bool = True) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _decided(config: Optional[Dict[str, str]], flag: str, value: str) -> str:
    """``value``, the decided setting of ``flag``. A config that asks for another one is refused:
    the prompt would not be the one it describes."""
    raw = (config or {}).get(flag)
    if raw is not None and str(raw).strip().lower() != value:
        raise TemplateError(
            f"{flag}={raw!r}: the prompt renders {value!r} only; the other values are on the "
            "research branch"
        )
    return value


def resolve_geo_guardrail(config: Optional[Dict[str, str]] = None) -> str:
    """The guardrail's wording, :data:`GEO_GUARDRAIL`; refuses a config that sets another."""
    return _decided(config, GEO_GUARDRAIL_FLAG, GEO_GUARDRAIL)


def resolve_grouping(config: Optional[Dict[str, str]] = None) -> str:
    """The vocabulary's layout, :data:`GROUPING`; refuses a config that sets another."""
    return _decided(config, GROUPING_FLAG, GROUPING)


def resolve_terms_per_line(config: Optional[Dict[str, str]] = None) -> int:
    """``TERMS_PER_LINE``, validated: an integer from 1 to :data:`MAX_TERMS_PER_LINE` (default
    :data:`DEFAULT_TERMS_PER_LINE`, also for a config without the key). Anything else is an error,
    not a fallback: a run would otherwise report terms it never asked for."""
    raw = str((config or {}).get(TERMS_PER_LINE_FLAG, DEFAULT_TERMS_PER_LINE)).strip()
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if not 1 <= value <= MAX_TERMS_PER_LINE:
        raise TemplateError(
            f"{TERMS_PER_LINE_FLAG}={raw!r} is not an integer from 1 to {MAX_TERMS_PER_LINE}"
        )
    return value


def selected_blocks(blocks: Dict[str, str], config: Optional[Dict[str, str]] = None) -> List[str]:
    """Block names to render, in template order, for this configuration.

    A flag naming a block the template does not define is an error rather than a no-op:
    it means the flag and the template have drifted apart, and the prompt is then not
    the one the config describes.
    """
    config = config or {}
    resolve_geo_guardrail(config)
    resolve_grouping(config)

    missing = [b for b in (*REQUIRED_BLOCKS, GEO_GUARDRAIL_BLOCK) if b not in blocks]
    if missing:
        raise TemplateError(f"prompt template is missing required block(s): {missing}")

    chosen: List[str] = []
    for name in blocks:  # dict preserves the template's own order
        if name in REQUIRED_BLOCKS or name == GEO_GUARDRAIL_BLOCK:
            chosen.append(name)
        elif name in BLOCK_FLAGS:
            if _is_true(config.get(BLOCK_FLAGS[name])):
                chosen.append(name)
        elif name == RANKED_TERMS_BLOCK:
            if resolve_terms_per_line(config) > 1:
                chosen.append(name)
        else:
            raise TemplateError(
                f"block [[{name}]] has no flag in BLOCK_FLAGS and is not required — "
                "add a flag for it, or remove it from the template"
            )
    return chosen


def rendered_blocks(config: Optional[Dict[str, str]] = None) -> List[str]:
    """The names of the blocks this configuration renders, in order: what the model was told,
    for the run's paradata and the service's `/info`."""
    return selected_blocks(load_blocks(template_path(config)), config)


def render(
    config: Optional[Dict[str, str]] = None,
    path: Optional[Path] = None,
    blocks: Optional[Dict[str, str]] = None,
) -> tuple[str, str]:
    """Return ``(preamble, footer)`` — the prompt with the vocabulary left out.

    ``preamble`` runs from ``role`` through ``vocabulary.header`` inclusive and is what
    the term list is appended to; ``footer`` is everything after it (the examples). The
    vocabulary itself is rendered by ``llm_client_shared.build_system_prompt``, which is the
    only place that knows about truncation.
    """
    blocks = blocks if blocks is not None else load_blocks(template_path(config, path))
    names = selected_blocks(blocks, config)
    if VOCABULARY_ANCHOR not in names:
        raise TemplateError(f"[[{VOCABULARY_ANCHOR}]] must render — it is where terms go")
    split = names.index(VOCABULARY_ANCHOR)
    preamble = "".join(_block_text(n, blocks[n], config) for n in names[: split + 1])
    footer = "".join(_block_text(n, blocks[n], config) for n in names[split + 1 :])
    return preamble, footer


def _block_text(name: str, body: str, config: Optional[Dict[str, str]]) -> str:
    """A block's text as the model reads it: the ranked-terms block gets its number filled in, and
    the examples show `additional_categories` when the model is asked for more than one term."""
    if name == RANKED_TERMS_BLOCK:
        return body.replace(RANKED_TERMS_PLACEHOLDER, str(resolve_terms_per_line(config) - 1))
    if name == EXAMPLES_BLOCK:
        extra = resolve_terms_per_line(config) - 1
        lines = []
        for line in body.split("\n"):
            stripped = line.strip()
            if stripped in (EXAMPLE_TERMS_PLACEHOLDER, EXAMPLE_NO_TERMS_PLACEHOLDER):
                if extra < 1:
                    continue
                terms = (
                    EXAMPLE_ADDITIONAL_TERMS[:extra]
                    if stripped == EXAMPLE_TERMS_PLACEHOLDER
                    else ()
                )
                indent = line[: len(line) - len(line.lstrip())]
                line = (
                    indent
                    + '"additional_categories": '
                    + json.dumps(list(terms), ensure_ascii=False)
                    + ","
                )
            lines.append(line)
        return "\n".join(lines)
    return body


# ── The vocabulary half of the prompt ────────────────────────────────────────────
#
# These two functions are here because two callers need the *same* answer:
# ``llm_client_shared`` renders the prompt it sends, and the CLI below renders the prompt a
# reviewer reads. A second copy of this loop would let the two drift, and a prompt
# preview that is not the prompt is worse than no preview at all.
#
# Truncation deliberately stays in ``llm_client_shared``: it is the one part of prompt
# assembly that depends on the model's window rather than on the vocabulary.

META_TEXT_TERM = {
    "theme": "Administrative / Meta",
    "sub": "",
    "cs": "Nerelevantní (meta-text)",
    "en": "Irrelevant / Meta-text",
}


def vocabulary_terms(
    vocab_data: dict, excluded_themes: Optional[Sequence[str]] = None
) -> List[dict]:
    """Flatten a nested vocabulary into the term dicts the prompt is rendered from.

    Each term carries ``theme``, ``sub``, ``cs`` and ``en``; a term that came from a
    source record also carries ``ids`` (its own ``{source, id}`` plus everything B1's
    dedup discarded onto it, M7) and, when B3 qualified it, ``bare_cs``. Neither extra
    reaches the prompt text — ``llm_client_shared`` uses them to build ``teater_category_ids``
    and to strip the qualifier back off the emitted label.

    ``excluded_themes`` is lower-cased theme names to withhold, defaulting to
    ``{"other"}``. The meta-text sentinel is always first: it is the answer for a line
    that is not archaeology, so it cannot be a term the vocabulary happens to contain.
    """
    skip = {"other"} if excluded_themes is None else {t.lower() for t in excluded_themes}

    terms: List[dict] = [dict(META_TEXT_TERM)]
    for theme, data in vocab_data.items():
        if theme.startswith("_") or theme.lower() in skip:
            continue
        if not isinstance(data, dict):
            continue
        if "keywords" in data and isinstance(data["keywords"], dict):
            cs_list = data["keywords"].get("cs", [])
            en_list = data["keywords"].get("en", [])
            for i, cs_key in enumerate(cs_list):
                en = en_list[i] if i < len(en_list) else cs_key
                terms.append({"theme": theme, "sub": "", "cs": cs_key, "en": en})
            continue
        for cs_key, pair in data.items():
            en = pair.get("en", cs_key) if isinstance(pair, dict) else cs_key
            sub = pair.get("sub", "") if isinstance(pair, dict) else ""
            term = {"theme": theme, "sub": sub, "cs": cs_key, "en": en}
            if isinstance(pair, dict) and pair.get("source") and pair.get("source_id"):
                term["ids"] = [{"source": pair["source"], "id": pair["source_id"]}] + [
                    {"source": d["source"], "id": d["id"]}
                    for d in (pair.get("discarded_ids") or [])
                ]
                if pair.get("bare_cs"):
                    term["bare_cs"] = pair["bare_cs"]
            terms.append(term)
    return terms


def _title(term: dict) -> str:
    theme, sub = term["theme"], (term.get("sub") or "")
    return f"{theme} / {sub}" if sub else theme


def group_titles(term_list: Sequence[dict]) -> List[str]:
    """The header lines the vocabulary block emits, in order. Split out because the
    context budget has to charge them against the window."""
    titles: List[str] = []
    for t in term_list:
        title = _title(t)
        if title not in titles:
            titles.append(title)
    return titles


def vocabulary_block(term_list: Sequence[dict]) -> str:
    """Render the term list under "--- Facet / Subgroup ---" headers.

    Both AMCR and TEATER curate a second level — 50 heslars, and TEATER's depth-2 groups
    — and the layout keeps both, because flattening a 700-term facet into one
    undifferentiated list throws away structure a domain expert already built. The terms
    are those of ``term_list``, reordered within each facet so its sub-groups are
    contiguous, which is what grouping by sub-branch means.
    """
    groups: Dict[str, List[str]] = {}
    for t in term_list:
        groups.setdefault(_title(t), []).append(f"{t['cs']} ({t['en']})")

    out: List[str] = []
    for title, lines in groups.items():
        out.append(f"\n--- {title} ---\n")
        out.append("\n".join(f"- {line}" for line in lines) + "\n")
    return "".join(out)


def themes_withheld(path: Optional[Path] = None) -> set:
    """Theme names withheld from the prompt, read from taxonomy_config.json.

    The same derivation the clients and the service make: a theme reaches the model unless its
    ``in_prompt`` is false, and absent the flag the default is everything except
    ``Other``. Read here so the CLI's rendered prompt matches the shipped one without
    importing the pipeline.
    """
    import json

    path = Path(path) if path else DEFAULT_TAXONOMY_CONFIG
    if not path.exists():
        raise TemplateError(f"taxonomy config not found: {path}")
    taxonomy = json.loads(path.read_text(encoding="utf-8"))
    return {
        name.lower()
        for name, cfg in taxonomy.items()
        if not name.startswith("_")
        and isinstance(cfg, dict)
        and not cfg.get("in_prompt", name.lower() != "other")
    }


def render_full(
    config: Optional[Dict[str, str]] = None,
    vocab_path: Optional[Path] = None,
    taxonomy_path: Optional[Path] = None,
    path: Optional[Path] = None,
) -> str:
    """The whole prompt — instructions *and* every term — without importing the pipeline.

    This is the untruncated prompt: what the model sees when the context window holds
    the full vocabulary (``SKIP_TRUNCATION`` or a budget that fits, which at 128k it
    does). At a tighter window ``llm_client_shared`` drops a tail of terms; the instruction
    half is identical either way.
    """
    import json

    vocab_file = Path(vocab_path) if vocab_path else DEFAULT_VOCAB
    if not vocab_file.exists():
        raise TemplateError(
            f"vocabulary not found: {vocab_file} — build it with "
            "`python3 vocab_build.py --from-flat`"
        )
    vocab_data = json.loads(vocab_file.read_text(encoding="utf-8"))
    preamble, footer = render(config, path)
    terms = vocabulary_terms(vocab_data, themes_withheld(taxonomy_path))
    return preamble + vocabulary_block(terms) + footer


# Chars per token, matching the ratio the vocabulary sheets use. Estimated rather than
# tokenised: no tokenizer is available where this runs (vocab_build, the CLI, the tests).
CHARS_PER_TOKEN = 3.35


def block_cost(body: str) -> int:
    """Rough token cost of one block, for "is this rule worth its tokens"."""
    return round(len(body) / CHARS_PER_TOKEN)


def describe(config: Optional[Dict[str, str]] = None, path: Optional[Path] = None) -> str:
    """One line per block, for the run banner: what the model is being told, and what
    each rule costs. The cost matters because the instruction preamble competes with the
    vocabulary for the same budget — at a tight context window a rule kept is terms
    dropped."""
    blocks = load_blocks(template_path(config, path))
    active = set(selected_blocks(blocks, config))
    total = sum(block_cost(body) for name, body in blocks.items() if name in active)
    lines = [
        f"  prompt blocks (geo guardrail: {GEO_GUARDRAIL}, vocabulary grouping: "
        f"{GROUPING}) — ~{total} tokens of instructions"
    ]
    for name, body in blocks.items():
        mark = "on " if name in active else "off"
        lines.append(f"    [{mark}] {name:32s} ~{block_cost(body):4d} tok")
    return "\n".join(lines)


def guardrail_text(config: Optional[Dict[str, str]] = None, path: Optional[Path] = None) -> str:
    """Just the guardrail wording in force.

    ``vocab_build.py`` checks this against ``taxonomy_config.json``'s declared
    ``geo_guardrail``, so the vocabulary and the prompt cannot disagree about whether
    geographic terms are selectable.
    """
    resolve_geo_guardrail(config)
    return load_blocks(template_path(config, path)).get(GEO_GUARDRAIL_BLOCK, "")


def output_template(path: Optional[Path] = None) -> dict:
    """The committed per-document output shape (``prompts/output_template.json``).

    Read it to know what ``<doc_id>_enriched.json`` looks like without running the
    pipeline; a test asserts it stays in step with the fields the schema actually emits.
    """
    import json

    path = Path(path) if path else DEFAULT_OUTPUT_TEMPLATE
    if not path.exists():
        raise TemplateError(f"output template not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def output_record_fields(path: Optional[Path] = None) -> Sequence[str]:
    """The enrichment field names the output template documents, in order."""
    tpl = output_template(path)
    example = (tpl.get("example_records") or [{}])[0]
    return list((example.get("enrichment") or {}).keys())


# ── The committed prompt sheets ──────────────────────────────────────────────────
#
# `prompts/prompt_*.txt` are the prompt as a reviewer reads it — @david-spacil and
# @motyc rule on wording and on vocabulary content without running the pipeline, and a
# file in the repo is what they can open. That makes them exactly the kind of generated
# artifact this repository has twice let go stale (union_nested.json, a5e3c8a and
# d4c46b2): committed, useful, and derived from files that keep moving.
#
# So they are generated, never hand-edited. `--write` regenerates all three and `--check`
# fails if any is out of date, in the same shape as `vocab_build.py --from-flat --check`.

SHEET_DIR = REPO_ROOT / "prompts"


def sheet_contents(config: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The three committed sheets, by filename, as the CLI would print them.

    Kept in one function so the writer and the drift check cannot disagree about what
    "up to date" means.
    """
    config = config or {}
    return {
        "prompt_blocks.txt": describe(config) + "\n",
        "prompt_preview.txt": "\n" + _preview_text(config),
        "prompt_full.txt": "\n" + render_full(config),
    }


def stale_sheets(
    config: Optional[Dict[str, str]] = None, directory: Optional[Path] = None
) -> List[str]:
    """Names of the committed sheets that no longer match a fresh render."""
    directory = Path(directory) if directory else SHEET_DIR
    stale = []
    for name, body in sheet_contents(config).items():
        path = directory / name
        if not path.exists() or path.read_text(encoding="utf-8") != body:
            stale.append(name)
    return stale


def write_sheets(
    config: Optional[Dict[str, str]] = None, directory: Optional[Path] = None
) -> List[str]:
    """Regenerate the committed sheets; returns the names actually rewritten."""
    directory = Path(directory) if directory else SHEET_DIR
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, body in sheet_contents(config).items():
        path = directory / name
        if not path.exists() or path.read_text(encoding="utf-8") != body:
            path.write_text(body, encoding="utf-8")
            written.append(name)
    return written


# ── CLI: read the prompt without running the pipeline ────────────────────────────
#
# A reviewer deciding whether a rule is worth its tokens should not have to call a model
# to find out what the model is currently told. `--preview` prints the rendered
# instruction text with the term list elided; `--full` prints the real thing, all 4 712
# terms of it, which is the version to redirect into a file and read or diff between
# builds; `--diff` shows what changes between two flag settings, which is the form a
# wording decision actually takes.


def _cli_config(pairs: Sequence[str], config_file: Optional[Path]) -> Dict[str, str]:
    config = load_run_config(config_file) if config_file else {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects KEY=VALUE, got {pair!r}")
        key, _, value = pair.partition("=")
        config[key.strip()] = value.strip()
    return config


def _preview_text(config: Optional[Dict[str, str]] = None) -> str:
    preamble, footer = render(config)
    return preamble + "    … the vocabulary term list is injected here …\n" + footer


def _diff_text(config: Optional[Dict[str, str]], left_pair: str, right_pair: str) -> str:
    import difflib

    left = dict(config or {})
    right = dict(config or {})
    for target, pair in ((left, left_pair), (right, right_pair)):
        key, _, value = pair.partition("=")
        target[key.strip()] = value.strip()
    lp, lf = render(left)
    rp, rf = render(right)
    delta = list(
        difflib.unified_diff(
            (lp + lf).splitlines(keepends=True),
            (rp + rf).splitlines(keepends=True),
            fromfile=left_pair,
            tofile=right_pair,
        )
    )
    return "".join(delta) if delta else f"no difference between {left_pair} and {right_pair}\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="prompt_template.py",
        description="Render, inspect and diff the system prompt's instruction text.",
    )
    parser.add_argument("--preview", action="store_true", help="print the rendered prompt")
    parser.add_argument("--blocks", action="store_true", help="list every block, on or off")
    parser.add_argument(
        "--full",
        action="store_true",
        help="print the complete prompt, vocabulary included (redirect this to a file)",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=None,
        metavar="PATH",
        help=f"nested vocabulary to render (default: {DEFAULT_VOCAB.name})",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help=f"regenerate the committed sheets in {SHEET_DIR.name}/",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if a committed sheet no longer matches the configured prompt",
    )
    parser.add_argument(
        "--diff",
        nargs=2,
        metavar=("KEY=VALUE", "KEY=VALUE"),
        help="unified diff of the prompt under two settings, e.g. "
        "--diff PROMPT_EXAMPLES=true PROMPT_EXAMPLES=false",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a flag for this run (repeatable)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "llm_config.txt",
        help="config file to read flags from (default: llm_config.txt)",
    )
    args = parser.parse_args(argv)

    config_file = args.config if args.config and Path(args.config).exists() else None
    config = _cli_config(args.set, config_file)

    if not (args.preview or args.blocks or args.diff or args.full or args.write or args.check):
        parser.print_help()
        return 2

    if args.blocks:
        print(describe(config))

    if args.preview:
        print("\n" + _preview_text(config), end="")

    if args.full:
        print("\n" + render_full(config, vocab_path=args.vocab), end="")

    if args.diff:
        print(_diff_text(config, args.diff[0], args.diff[1]), end="")

    if args.write:
        written = write_sheets(config)
        print(
            f"sheets up to date ({SHEET_DIR})"
            if not written
            else "regenerated: " + ", ".join(written)
        )

    if args.check:
        stale = stale_sheets(config)
        if stale:
            print(
                "stale prompt sheets: "
                + ", ".join(stale)
                + "\nregenerate with `python3 prompt_template.py --write`"
            )
            return 1
        print("prompt sheets match the configured prompt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
