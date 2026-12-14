# Prompt & output runbook

What the model is told, how to change it, and what comes back. Companion to
[`data_samples/vocab/RUNBOOK.md`](../data_samples/vocab/RUNBOOK.md), which covers the term
list this prompt injects. Issue
[atrium-nlp-enrich#6](https://github.com/ufal/atrium-nlp-enrich/issues/6).

**Nothing here needs a GPU, a model, or the Python ML stack.** `prompt_template.py`
imports only the standard library, so every command below runs in a bare checkout — which
is the point: a reviewer ruling on wording should be able to read the wording.

**One prompt, three senders.** The two batch clients over an inference service
(`openrouter_client.py`, `ollama_client.py`), the service's controlled kind
(`POST /extract_keywords`, `kind=controlled|both`) and the runner on local weights (`llm_run.py`)
render this template under the same `llm_config.txt`, through `llm_client_shared.py` and
`prompt_template.py`. `llm_client_shared.py` until 2026-10-07 carried a prompt literal of its own
(llm-enrich's copy, without the M11/M12 guardrail, the flags, the ids or the qualifier stripping).
A test holds its untruncated prompt byte-identical to `prompt_full.txt`. `llm_run.py` measures the
prompt with the model's own tokenizer instead of the 4-characters-a-token estimate, so where the
window is small it may keep a different number of terms; its paradata say how many.

## What is in this directory

| File                                                         | Kind      | Written by                            |
|--------------------------------------------------------------|-----------|---------------------------------------|
| `system_prompt.txt`                                          | **input** | hand-edited — the instruction text    |
| `output_template.json`                                       | **input** | hand-edited — the output contract, §4 |
| `prompt_blocks.txt`, `prompt_preview.txt`, `prompt_full.txt` | generated | `python3 prompt_template.py --write`  |
| `RUNBOOK.md`                                                 | prose     | hand-written                          |

The three `prompt_*.txt` sheets are the prompt as a file you can open in a diff. They are
**generated, never hand-edited** — see §3.

---

## 1. `system_prompt.txt` — the instruction text

Fourteen blocks. A header is `[[name]]` alone on a line; everything to the next header is
that block's body, and **order in the file is render order**. To move a rule, move it in
the file. Lines starting with `#` *before the first block* are file comments; inside a
block everything is prompt text.

Four blocks always render: `role`, `rule.json_only` and `vocabulary.header`, without which
the prompt would not state the task, the output contract, or where the terms begin; and the
geographic guardrail, in its decided wording (§2.1). Everything else is gated by a flag.

| Block                             | Flag                        | ~tok | Says                                                                                 |
|-----------------------------------|-----------------------------|----:-|--------------------------------------------------------------------------------------|
| `role`                            | *always*                    | 47   | who the model is, and that `<target_line>` is the subject                            |
| `task.extract`                    | `PROMPT_TASK_EXTRACT`       | 53   | pull archaeological entities, not researchers or dates                               |
| `task.select`                     | `PROMPT_TASK_SELECT`        | 23   | choose the most relevant category                                                    |
| `rule.metatext`                   | `PROMPT_METATEXT_RULE`      | 79   | when to answer `Nerelevantní (meta-text)`                                            |
| `guardrail.geographic.preference` | *always*                    | 41   | geographic terms only when the line is genuinely about them                          |
| `rule.ocr_normalisation`          | `PROMPT_OCR_NORMALISATION`  | 62   | normalise OCR damage before emitting a keyword                                       |
| `rule.exact_term`                 | `PROMPT_EXACT_TERM`         | 19   | use the vocabulary's exact Czech string                                              |
| `rule.category_from_list`         | `PROMPT_CATEGORY_FROM_LIST` | 76   | the category is a `- ` entry, never a heading or a keyword                           |
| `rule.most_specific`              | `PROMPT_MOST_SPECIFIC`      | 51   | the most specific entry the line supports, else broader                              |
| `rule.confidence`                 | `PROMPT_CONFIDENCE_RUBRIC`  | 97   | what each `confidence_score` range means                                             |
| `rule.ranked_terms`               | `TERMS_PER_LINE`            | 187  | above 1: up to N − 1 more terms, more relevant first, no twins (#2)                  |
| `rule.json_only`                  | *always*                    | 23   | reply with JSON matching the schema                                                  |
| `vocabulary.header`               | *always*                    | 7    | `THEMATIC VOCABULARY:` — the terms are injected here                                 |
| `examples`                        | `PROMPT_EXAMPLES`           | 163  | two worked records, one of them the meta-text case, with their further terms above 1 |

Regenerate the table with `python3 prompt_template.py --blocks`; the same line prints in
the run banner, so a log always says what the model was told. Token figures are estimated
at 3.35 chars/token, not tokenised — read them as relative weights.

**Why the costs are on the same page as the wording.** The instructions and the term list
compete for one budget. At 8 192 tokens the whole prompt admits 397 of 4 711 terms, so
`examples` at ~146 tokens is worth roughly 40 terms there. At 128k it is free. The trade is
real only at the small end — measured term by term in
[`context_budget.csv`](https://github.com/ufal/atrium-keyword-extract/blob/research/data_samples/vocab/context_budget.csv), on the `research` branch.

### The eleven flags

All live in `llm_config.txt`, all read by `prompt_template.py`.

| Flag                                                                                                                                         | Values                          | Shipped                     | Code default |
|----------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------|-----------------------------|--------------|
| `PROMPT_TEMPLATE`                                                                                                                            | a path                          | `prompts/system_prompt.txt` | same         |
| `PROMPT_TASK_EXTRACT` · `PROMPT_TASK_SELECT` · `PROMPT_METATEXT_RULE` · `PROMPT_OCR_NORMALISATION` · `PROMPT_EXACT_TERM` · `PROMPT_EXAMPLES` | `true` / `false`                | all `true`                  | `true`       |
| `PROMPT_CATEGORY_FROM_LIST` · `PROMPT_MOST_SPECIFIC` · `PROMPT_CONFIDENCE_RUBRIC` (#2, 2026-10-16)                                           | `true` / `false`                | all `true`                  | `true`       |
| `TERMS_PER_LINE` (#2: several terms a line are the standard, 2026-12-04; renders `rule.ranked_terms` above 1)                                | `1` to `3`                      | `3`                         | `3`          |

The batch clients and the service read the config (the service: the file `LLM_CONFIG`
names), so the shipped column is what actually runs.

The geographic guardrail and the vocabulary's layout are no longer flags. The template
renders the decided `preference` wording (M11/M12) and the facet-and-sub-group layout (M2).
A config that still sets `PROMPT_GEO_GUARDRAIL` or `PROMPT_VOCAB_GROUPING` to another value
is refused; the alternatives (`strict` and `off`; `facet` and `flat`) are on the `research`
branch.

A flag naming a block the template does not define is an **error**, not a no-op: a typo that
silently rendered the default would make a comparison report a change nobody applied.

Adding a block means adding its flag to `BLOCK_FLAGS` in `prompt_template.py` — a block
with no flag and no required status would sit in the file rendering nothing, and
`tests/test_prompt_template.py::test_every_shipped_block_is_reachable` refuses it.

---

## 2. The two pairings that are unsafe to change alone

Everything else in this file is a one-line edit with local effect. These two are not.

### 2.1 The geographic guardrail ↔ the vocabulary

The guardrail's wording and `taxonomy_config.json`'s `geo_guardrail.active` are **one
decision written in two files**. The prompt says whether a country name may be selected;
the taxonomy says whether country names are in the term list at all. Set them
inconsistently and a score measures the contradiction rather than the model — the model is
offered `Malta` and told never to pick it.

The shipped state is the `preference` wording with `active: false`: M11 reinstated the
geographic, ethnic and dynastic branches and M12 accepted the relaxed wording, in one change.
The strict wording that forbade them is on the `research` branch.

`prompt_markers` in `taxonomy_config.json` is how the build recognises a wording that forbids
the terms (`"country name"`, `"language name"`, `"geographic region name"`). `vocab_build.py`
renders the prompt and refuses to build a vocabulary that disagrees with it, so a template
edited to forbid them again, with `active` still `false`, is refused. The batch clients and
the service run the same check before sending anything
(`llm_client_shared.prompt_contradictions`), for a run whose template differs from the one the
build read: a client exits 1, and the service does not start its controlled kind, saying why
in `/info` `controlled.detail`. `test_the_decided_wording_carries_none_of_the_markers_of_a_ban`
holds the shipped wording clear of the markers.

### 2.2 The vocabulary ↔ the committed sheets

`prompt_full.txt` contains every term. Any taxonomy change makes it stale, and no
vocabulary command rewrites it. Run `--write` (§3) in the same commit.

---

## 3. `prompt_template.py` — read, compare, regenerate

```bash
python3 prompt_template.py --blocks       # which rules are on, and what each costs
python3 prompt_template.py --preview      # the instruction text, term list elided
python3 prompt_template.py --full         # the whole prompt: instructions + all 4 712 labels
python3 prompt_template.py --diff PROMPT_EXAMPLES=true PROMPT_EXAMPLES=false
python3 prompt_template.py --write        # regenerate the three committed sheets
python3 prompt_template.py --check        # exit 1 if a sheet is out of date
```

Modifiers: `--set KEY=VALUE` (repeatable) overrides a flag for one command without editing
`llm_config.txt`; `--config PATH` reads flags from a different file; `--vocab PATH` renders
a different build.

`--full` prints **4 712** bullets — the 4 711 vocabulary terms plus
`Nerelevantní (meta-text)`, which is injected at index 0 and is not part of the vocabulary.
It is the *untruncated* prompt: what a model with room for everything sees. At a tighter
window the clients and the service drop a tail of terms, estimating 4 characters per token
(`LLM_CONTEXT_WINDOW`); the instruction half is identical either way. The service records a
cut in the paradata as a `vocab_prompt_budget_tokens` note; the batch clients print it.

**`--diff` is the form a wording decision actually takes:** it prints what changes between
two settings. The whole M11/M12 guardrail change was two lines:

```
-NEVER select a country name, language name, or geographic region name as the teater_category …
+Select a geographic, ethnic or dynastic term only when the line is genuinely about it; …
```

### The committed sheets, and why they are gated

`prompt_blocks.txt`, `prompt_preview.txt` and `prompt_full.txt` are the output of the
first three commands. They exist so a
domain reviewer can read the prompt in a pull-request diff without running Python.

That makes them generated files derived from things that keep moving — the exact shape
this repository has already let go stale twice with `union_nested.json` (`a5e3c8a`,
`d4c46b2`). So:

* `--write` regenerates them and reports only what changed;
* `--check` exits 1 and names the stale files;
* `.github/workflows/vocab-drift.yml` runs `--check` on every PR touching the prompt, the
  config, the vocabulary or the sheets, **and** a negative test proving the gate still
  fails on a tampered sheet;
* `tests/test_prompt_template.py` asserts the same thing offline.

Hand-editing a sheet is discarded on the next `--write`. Edit `system_prompt.txt` or a
flag instead.

### The vocabulary's layout

The terms are listed under `--- Facet / Subgroup ---` headers: both curated levels, each
facet's sub-groups contiguous. @motyc asked
([26 August](https://github.com/ufal/atrium-nlp-enrich/issues/6#issuecomment-5424905539)) to
check empirically how much the grouping affects the results; the comparison layouts (`facet`,
`flat`) and the measurement they need (A2-grouping) are on the
[`research` branch](https://github.com/ufal/atrium-keyword-extract/blob/research/prompts/RUNBOOK.md).

---

## 4. The output contract

`output_template.json` is the committed shape of one `<doc_id>_enriched.json`, so a
consumer can read the contract without running the pipeline. The file the pipeline writes
is a JSON **array** of records; the template documents that array. The batch clients write
the same file; the service returns the same `enrichment` fields per line, as the items of the
record's `enrichment` block (with `page`, `line` and a `citation`; `service/README.md`).

| Field                                                                | From                                                                                                                                                                                |
|----------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `file_id`, `page`, `line`, `categ`, `quality_score`, `original_text` | the input CSV, carried through                                                                                                                                                      |
| `enrichment.extracted_keywords_cs`                                   | the model — Czech terms found *in the line*                                                                                                                                         |
| `enrichment.extracted_keywords_en`                                   | the model — same length and order as the Czech list                                                                                                                                 |
| `enrichment.teater_category`                                         | the model — one label from the vocabulary, or the meta-text sentinel                                                                                                                |
| `enrichment.confidence_score`                                        | the model — float in [0, 1]                                                                                                                                                         |
| `enrichment.teater_category_ids`                                     | **attached after inference**, not generated (M7/M9)                                                                                                                                 |
| `enrichment.additional_categories`                                   | the model, with `TERMS_PER_LINE` above 1 (3 by default): up to N − 1 more labels, the more relevant first, never the first again, the meta-text sentinel or a twin of a label given |
| `enrichment.additional_category_ids`                                 | **attached after inference**: the id sets of those labels, in their order (M7/M9)                                                                                                   |

The model returns exactly the `enrichment` fields not marked as attached, because `build_schema`
turns the surviving term list into a constrained enum and those fields into a schema it must match.
Three tests hold the schema, this template and the prompt's own examples in step, so the
three statements of the contract cannot drift apart.

### Several terms a line (#2)

A line gets up to `TERMS_PER_LINE` vocabulary terms, 3 by default and 1 to 3: the most relevant in
`teater_category` and the others in `additional_categories`, the more relevant first. That holds on every
path, the service and its record included (atrium-keyword-extract#2: one term a line was the wrong
requirement, 4 December). AMČR stores up to three terms a line, each with its concept IDs; the first term
ranks the others, it does not make them wrong (atrium-project#84, 13 December), so 4 and 5 are refused. The rule forbids twins: a term already given in another spelling or word order,
or a broader or narrower form of it. A repeat of a term and the meta-text label are dropped before the
count; more further terms than asked for, or one outside the vocabulary, fail the line. A meta-text line has
no further term, and `confidence_score` stays about `teater_category`.

The vocabulary comparison of 13 November (AMČR alone, TEATER alone, the union) and its scoring against the
gold annotations are experiments. They live on this repository's `research` branch (motyc, 4 December), not
here.

### `teater_category_ids` — the id passthrough

@motyc asked to keep the id connection through dedup
([`5426147439`](https://github.com/ufal/atrium-nlp-enrich/issues/6#issuecomment-5426147439));
@david-spacil's point was that a correct `kostel` could not be linked back to anything,
because it exists three times across the two sources. So every emitted label carries the
full set of `{source, id}` records it stands for — its own, plus every record dedup
absorbed onto it.

Set `EMIT_CATEGORY_IDS=false` in `llm_config.txt` to drop the field from a batch run's own result
files; that is M7's *"drop it if it will create some issues"*. A record always carries every term's
ids, whatever the key says, and so does the service's answer: AMČR stores each term with its concept
IDs (atrium-project#84, 13 December). The prompt is identical either way — ids never enter it.

### Bracketed qualifiers are stripped back off

A homonym split (M8/M13) makes the *prompt* offer `zámek (sídlo elity)`, so the model can
tell the château from the lock. The emitted `teater_category` is rewritten back to `zámek`
— the qualifier is a disambiguation device for the enum, not a keyword — while
`teater_category_ids` still says which sense was meant. A qualifier never leaks downstream.

### When a document fails

The batch clients and the service stop a document after `LLM_MAX_CONSECUTIVE_ERRORS`
consecutive inference errors (10 by default) and say so in their stats — `aborted`,
`unprocessed` — and the service in a `stopped` note. A stopped document is incomplete by
construction — do not score it as a low result.

### Provenance

Each run's paradata records which vocabulary it used: the artifact's `tool_version` and
term count, the sha256 of both taxonomy files, and per-source record counts including
TEATER's pinned commit — read from the `*.meta.json` sidecar beside `VOCAB_PATH` (D3).
Both sources are CC0 (atrium-project#6; earlier paradata says CC BY-NC 4.0) and declared
*conditional* in `para_config.txt`, so the run
logs a component per source actually present in the build; an AMČR-only artifact does not
claim TEATER data. A vocabulary with no sidecar logs nothing and does not fail the run.

---

## 5. Order of operations after a prompt change

```bash
$EDITOR prompts/system_prompt.txt          # or a PROMPT_* flag in llm_config.txt
python3 prompt_template.py --preview       # 1. read what you just wrote
python3 prompt_template.py --diff PROMPT_EXAMPLES=true PROMPT_EXAMPLES=false
                                           #    (or any two settings you are weighing)
python3 vocab_build.py --from-flat --check # 2. only if you touched the guardrail — §2.1
python3 prompt_template.py --write         # 3. refresh the committed sheets
python3 -m pytest -q                       # 4. all gates
git add prompts llm_config.txt && git commit
```

Step 2 is the one that catches a half-made guardrail change. If it exits 1, the prompt and
the vocabulary now disagree about geographic terms and the fix is to move the other half in
the same commit — not to skip the check.

Coming the other way, **after a vocabulary change**, step 3 is the one that matters:
`prompt_full.txt` holds every term, and no vocabulary command rewrites it. The vocabulary
runbook's own order of operations includes it for that reason.

## Where a prompt or output decision gets recorded

| Decision                                  | Goes in                                                                                                    |
|-------------------------------------------|------------------------------------------------------------------------------------------------------------|
| The wording of a rule                     | `prompts/system_prompt.txt`, inside its `[[block]]`                                                        |
| Whether a rule reaches the model at all   | the block's `PROMPT_*` flag in `llm_config.txt`                                                            |
| Where a rule sits in the prompt           | its position in `system_prompt.txt` — file order is render order                                           |
| A new rule                                | a new `[[block]]` **plus** its flag in `BLOCK_FLAGS` (`prompt_template.py`), or the build refuses it       |
| Whether geographic terms may be chosen    | `guardrail.geographic.preference` **and** `taxonomy_config.json` → `geo_guardrail.active`, together — §2.1 |
| Which vocabulary build is used            | `VOCAB_PATH` in `llm_config.txt`                                                                           |
| Whether a facet reaches the prompt at all | `taxonomy_config.json` → that facet's `in_prompt`                                                          |
| Whether ids are emitted                   | `EMIT_CATEGORY_IDS`                                                                                        |
| Which halves of composite terms count     | `data_samples/vocab/composite_halves.csv` → `verdict`; `ACCEPT_COMPOSITE_HALVES` switches them off         |
| What one output record looks like         | `prompts/output_template.json` — and the schema and prompt examples move with it                           |
| Nothing                                   | `prompts/prompt_*.txt` — generated; edit the template or a flag, then `--write`                            |
