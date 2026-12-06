# Vocabulary management runbook

Every script that reads or writes the controlled vocabulary, what it does, when to run
it, and what must **not** be run blindly. Companion to
[`prompts/RUNBOOK.md`](../../prompts/RUNBOOK.md), which covers the prompt this term list
is injected into and the records the run writes back. Issue
[atrium-nlp-enrich#6](https://github.com/ufal/atrium-nlp-enrich/issues/6).

`vocab_build.py` writes this directory, all but `composite_halves.csv`. The review tools and
what they produce are on the
[`research` branch](https://github.com/ufal/atrium-keyword-extract/blob/research/data_samples/vocab/RUNBOOK.md):
`vocab_review.py` (the reviewer sheets: collisions, composite pairs, exclusion impact, the
TEATER sub-branches, reinstatement previews, specificity pairs, the context budget, the facet
census), `corpus_review.py` (evidence from the documents, with its gold workbook) and the two
decision packages built from them (`6.O3O4`, `6.D-eval`).

### What is in this directory

18 files, three kinds. Only the first kind is input; everything else is generated and is
overwritten without warning by the command in its row.

| Files                                                | Kind                                                                                                       | Written by                                                                                    |
|------------------------------------------------------|------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| `{amcr,teater}_flat.{json,csv}`                      | **harvest** — every field the source gave us, 16 per record                                                | `vocab_build.py --source both` (network)                                                      |
| `{amcr,teater,union}_nested.json`                    | the vocabulary itself, grouped into facets                                                                 | `vocab_build.py --from-flat`                                                                  |
| `{amcr,teater,union}_nested.meta.json`               | provenance sidecar: source endpoints, record counts, `tool_version`, and the sha256 of both taxonomy files | `vocab_build.py --from-flat`                                                                  |
| `{amcr,teater,union}_placement_audit.csv`            | one row per term: which rule placed it, and where                                                          | `vocab_build.py --from-flat`                                                                  |
| `vocabulary.csv`                                     | the union as one flat spreadsheet, for reading outside the repo                                            | `vocab_build.py --from-flat`                                                                  |
| `union.skos.ttl`                                     | the SKOS view: every harvested concept as `skos:Concept`, under the SOURCES' own URIs (5.2 MB)             | `vocab_build.py --from-flat --skos`                                                           |
| `composite_halves.csv`                               | the halves of composite labels a category may take (#2), with the reviewer's `verdict`                     | `vocab_review.py --composite-halves`, on the `research` branch; reviewed, then committed here |
| `RUNBOOK.md`, `LICENSE`                              | prose; `LICENSE` is the vocabularies' CC0                                                                  | hand-written                                                                                  |

**`union_nested.json` is the one the pipeline reads** (`VOCAB_PATH` in `llm_config.txt`).
The per-source `amcr_nested.json` / `teater_nested.json` are the same nesting applied to
one source alone: what each contributes. The pipeline never reads them; the comparison runs of #2
over them are on this repository's `research` branch.

---

## 1. `vocab_build.py` — build the vocabulary itself

Two stages. Stage 1 (harvest) is the only thing that touches the network; stage 2
(nesting) is pure and offline.

```bash
# Everyday case: re-nest from the committed flat harvests after editing the taxonomy.
python3 vocab_build.py --from-flat            # rewrites data_samples/vocab/*
python3 vocab_build.py --from-flat --skos     # ...and the SKOS view (what CI builds)
python3 vocab_build.py --from-flat --skos --check   # exit 0 = artifacts match the config
python3 vocab_build.py --from-flat --stats    # per-facet counts + which rule placed what

# Refresh the source data (needs api.aiscr.cz + raw.githubusercontent.com).
python3 vocab_build.py --source both --teater-mode snapshot
```

**The rule that matters:** any edit to `taxonomy_config.json` or
`taxonomy_overrides.json` must be followed by `--from-flat`, in the same commit.
Config and artifacts moving separately is exactly what commit `a5e3c8a` did — the
config dissolved the `Documentation` facet while the shipped vocabulary still offered
all 107 of its terms to the model, and nothing failed. `--from-flat --check` is the
gate; it runs in CI (`.github/workflows/vocab-drift.yml`) and as
`tests/test_vocab_build.py::test_committed_artifacts_match_a_fresh_build`.

`--skos` additionally writes `union.skos.ttl` — the SKOS serialisation of every harvested
concept (issue atrium-project#51). Three things about it are deliberate and worth knowing
before editing it:

* **It is built from the raw harvest, not from the nested artifacts.** The nesting stage
  deduplicates by label (622 collisions on the current build) and drops the `__exclude__`
  lists; both are right for a prompt glossary and are data loss for a concept graph, where
  each of those terms has its own URI. Curation stays in the nested files.
* **No URI is minted for a source concept.** Subjects are `https://api.aiscr.cz/id/HES-…`
  and `https://teater.aiscr.cz/id/…` — the identifiers AMČR and TEATER already publish, and
  the ones that become PID references when the SKOSification project ships. The only
  ATRIUM-minted URIs in the file are the two `skos:ConceptScheme`s describing the harvest.
* **AMČR's `hierarchie_vyse` is emitted as `skos:related`, not `skos:broader`.** All 1,176
  edges cross heslář boundaries — `obývání`, an activity, declares 22 `areal` "parents" — so
  it is associative, not hierarchical. TEATER's chain is a real hierarchy, but the field holds
  the whole root-first ancestry, so only its last element is `skos:broader` and the rest are
  `skos:broaderTransitive`. Neither mistake would fail a validator; both would be false.

It is drift-gated like everything else here: `--from-flat --skos --check` is what CI runs, so
regenerate it in the same commit as any taxonomy change. Full rationale in the hub's
[`docs/skos_strategy.md`](https://github.com/ufal/atrium-project/blob/test/docs/skos_strategy.md).

`--update-legacy` additionally writes `data_samples/teater_nested_vocab.json` (the
pre-union path). The refresh workflow does not pass it, so that file keeps diverging;
do not rely on it.

**`vocab_build.py` is the only thing here that writes to this directory.** `python3
vocab_manager.py` is a read-only inspector — it prints a prompt preview and the per-facet
counts and says so on exit. (It was not always: it used to run the legacy AMČR-only sync
against `union_nested.json` and save the result, which sent every term to `Other` and left
the pipeline injecting an empty vocabulary. Looking at the vocabulary destroyed it.)

## The A1-facets call — ruled 2026-10-08

@david-spacil owns where the terms M11 reinstated live. He kept the proposed layout, two
facets at `priority: 0`, both last in render order, with two changes (comment 6057405985):
`teater:1` (Theory and approaches, archaeology's own terms) renders under `Methods`, and
`heslar:jazyk` (the language a document is written in: metadata, not content) is excluded.

| Facet                           | Terms | Holds                                                                           |
|---------------------------------|-----:-|---------------------------------------------------------------------------------|
| `Cultural & Geographic Context` | 965   | Q1 without `heslar:jazyk` — countries, ethnic groups, regions, dynasties        |
| `Related Disciplines & Society` | 1 571 | Q2 without `teater:1` — cross-disciplinary, professions, society, battles, wars |

`latina` stays offered, by TEATER 2770, which dedup had folded into the excluded AMČR
record. Moving `teater:1` up costs space at the small end: at 32k the last 60 terms of
`Cultural & Geographic Context` are now cut as well; from 128k nothing is.

`facet_census.csv`, on the [`research` branch](https://github.com/ufal/atrium-keyword-extract/blob/research/data_samples/vocab/facet_census.csv), is the
sheet for the next such call: `top_rules` names exactly the map values a different layout
would flip, and `cumulative_tokens` shows what each facet costs where it sits.

### The move, and what catches a mistake

```bash
$EDITOR data_samples/taxonomy_config.json    # 1. change teater_branch_map values;
                                             #    declare any NEW facet with priority + in_prompt,
                                             #    and list it in tie_break
python3 vocab_build.py --from-flat           # 2. rebuild
python3 prompt_template.py --write           # 3. prompt_full.txt contains every term
python3 -m pytest -q                         # 4. all gates
```

Four things are checked for you, and each reports rather than guesses:

| Mistake                                                                    | Caught by                                                                                       |
|----------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| Facet name typo in a map value                                             | `validate_settings` — *undeclared facet*                                                        |
| A renamed facet still named in `tie_break`, `heslar_labels` or an override | `validate_settings` — every stale reference, all at once                                        |
| A new facet sharing a priority but missing from `tie_break`                | `validate_settings` — render order would be decided by fallback, not by you                     |
| Config edited, artifacts or sheets not regenerated                         | `vocab_build.py --from-flat --check`, `prompt_template.py --check`                              |

**Priority is the load-bearing part, not the facet name.** Render order *is* truncation
order: the prompt keeps the largest fitting *prefix*, so a facet's position decides
whether a 32k model sees it at all. Q2 sitting last is M11's *evaluate later if problems
arise* made concrete — it is the first thing a tight budget drops, and retiring it is one
map value. Move it up the order and that property is gone; that is a decision worth
making deliberately, which is why the tie_break guard exists.

**What is *not* checked:** whether the grouping is *right*. No test knows that `bitvy`
belongs with professions rather than with chronology. That is the ruling.

## Order of operations after a taxonomy change

```bash
$EDITOR data_samples/taxonomy_config.json      # or taxonomy_overrides.json
python3 vocab_build.py --from-flat             # 1. rebuild the vocabulary
python3 vocab_build.py --from-flat --check     # 2. must exit 0
python3 prompt_template.py --write             # 3. refresh the committed prompt sheets
python3 -m pytest -q                           # 4. all gates
git add data_samples/vocab data_samples/taxonomy_*.json prompts && git commit
```

Step 3 is not optional when the vocabulary moved: `prompts/prompt_full.txt` contains every
term, so any taxonomy change makes it stale, and `prompt_template.py --check` fails in CI.
The same applies to a `PROMPT_*` flag or a `prompts/system_prompt.txt` edit, where steps
1–2 change nothing but step 3 does.

## Where a decision gets recorded

Every decision below is a config edit. None of them needs a code change, and the build
refuses rather than guesses when an edit would not do what it says (`validate_settings`
reports every problem at once, not one per rebuild).

| Decision                                       | Goes in                                                                                                                                                                                                                                                                                        |
|------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| A whole AMČR list / TEATER branch in or out    | `taxonomy_config.json` → `heslar_map` / `teater_branch_map`, **plus** a `_exclusions` entry stating `status` and `reason` when the value is `__exclude__`                                                                                                                                      |
| Whether an exclusion is still an open question | `_exclusions[rule].status` — `settled`, `open_geo_ethnic` (Q1), `open_other` (Q2). Drives the `status` column of the exclusion review (on `research`)                                                                                                                                          |
| One term's facet                               | `taxonomy_overrides.json` → `facet`, keyed on `(source, id)` — never on the bare label                                                                                                                                                                                                         |
| One term's sub-header                          | `taxonomy_overrides.json` → `sub`. Give the rendered Czech label (`druh objektu`, not `objekt_druh`), and prefer one the target facet already uses                                                                                                                                             |
| One term out, inside a list worth keeping      | `taxonomy_overrides.json` → `facet: "__exclude__"`. Applied before dedup, so a term another kept record also offers survives under that record                                                                                                                                                 |
| A bracketed homonym qualifier                  | `taxonomy_overrides.json` → `qualifier_cs`. Only after a human has confirmed the split — most same-label collisions are one concept (the collision review, on `research`)                                                                                                                      |
| Two entries mean the same thing / do not       | `taxonomy_overrides.json` → `same_as` / `same_as_suppress`. Shows up as `link_status` in the composite review (on `research`); neither changes what the prompt offers                                                                                                                          |
| Reinstating a geographic branch                | in **one** change: `geo_guardrail.active` false and the branch flipped, under a guardrail wording that does not forbid it (the template's `preference`). Either alone fails the build. Done for Q1+Q2 under M11                                                                                |
| What splits a composite `X/Y` label            | `taxonomy_config.json` → `composite_separators`                                                                                                                                                                                                                                                |
| Which keys reach the prompt payload            | `taxonomy_config.json` → `nested_keep`. `discarded_ids` and `bare_cs` are read back by the enrichment output, so dropping either changes behaviour                                                                                                                                             |
| What counts as boilerplate for truncation      | `taxonomy_config.json` → `admin_stop_words`. Sorts matching terms to the back of their facet, which decides what a small-context model still sees                                                                                                                                              |
| Facet order and priority                       | `taxonomy_config.json` → per-facet `priority`, `tie_break`. Load-bearing: the prompt truncates a *prefix* of the flattened term list, so position decides what a small-context model sees. Every facet sharing a priority with another **must** be listed in `tie_break`, or the build refuses |
| Which instruction reaches the model at all     | `prompts/system_prompt.txt` holds the text as `[[blocks]]` in render order; `llm_config.txt`'s `PROMPT_*` flags choose which render. The run banner prints the on/off list                                                                                                                     |
| The geographic guardrail's wording             | `prompts/system_prompt.txt` → `[[guardrail.geographic.preference]]`, always rendered, paired with `taxonomy_config.json` → `geo_guardrail.active`. `vocab_build.py` renders it and refuses a build where the two disagree                                                                      |
| What one enrichment record looks like          | `prompts/output_template.json` — the committed shape of `<doc_id>_enriched.json`, held in step with the schema and the prompt's own examples by test                                                                                                                                           |
| **Reading the prompt without a model**         | `python3 prompt_template.py --blocks` (what is on) · `--preview` (instructions, terms elided) · `--full` (the whole prompt, all 4 711 terms) · `--diff KEY=A KEY=B` (what a flag change does to the wording). Three are committed under `prompts/`                                             |
| **A committed sheet after any prompt change**  | `python3 prompt_template.py --write`, then commit `prompts/prompt_*.txt`. `--check` is the gate, and `vocab-drift.yml` runs it on every PR, so a stale sheet fails CI rather than misleading a reviewer                                                                                        |
| **Whether a model can still hold it**          | `context_budget.csv` (on `research`) — per context window and facet, how much survives truncation. At 32k the two probation facets are cut (`Related Disciplines & Society` whole, the last 83 terms of `Cultural & Geographic Context`); at 8k 397 of 4 711 terms reach the model             |
| **Which facet a reinstated branch lands in**   | `taxonomy_config.json` → the `teater_branch_map` value, **plus** the facet's own `priority` / `in_prompt` block if it is a new one. `facet_census.csv` (on `research`) is the evidence: contents, feeding rules, cost and cut point, one row per facet. This is **A1-facets**                  |
| Nothing                                        | a generated CSV. Every sheet in this directory is rebuilt from the two files above; hand-editing one is discarded on the next run.                                                                                                                                                             |
