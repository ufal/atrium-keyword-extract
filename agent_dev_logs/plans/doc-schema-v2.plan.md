# Strategy — [atrium-project#84](https://github.com/ufal/atrium-project/issues/84) (doc-schema-v2): atrium-keyword-extract's part

> _**Refreshed 2026-12-06 (evening)**: `llm_run.py` and `dm_run.py`, named below, are on the `research` branch since #21; the record contract is unchanged._
> _**Refreshed 2026-11-30** (Status — 11-30: a failed extraction fails the call and the run; the paradata file names)._
>
> _**Refreshed 2026-11-29**: Status — 11-29 (the command line aligned with the service once more, #11; the skill branch, #12; in review)._
> _**Refreshed 2026-11-28**: Status — 11-28 (merged and released as `v2.0.0-beta`; the hub's lanes, the chain sample at the tags and `doc-schema-v2` next)._
> _**Refreshed 2026-11-27 (evening)**: Status — 11-27 (evening) (ARÚP's answers on atrium-project#84, comment 7; the PR adjusted)._
> _**Refreshed 2026-11-27**: Status — 11-27 (the non-A options of atrium-project#84 prepared, not pushed)._
> _**Refreshed 2026-11-25**: Status — 11-25 (the v2.0.0-beta release prep)._
> _**Refreshed 2026-11-22**: the CI schedules gone with #8 (atrium-project#79 and #40); the pins at `fbffe25`.
> **Refreshed 2026-11-19**: "Status — 11-19": #6 and the live lane's fix on `test`; AMČR's storage contract; #1's pair
> removed._
> _**Refreshed 2026-11-14 (afternoon)**: "Status — round 6 (11-14)": the hub merged, the pins moved, round 6._
> _**Refreshed 2026-11-14**: "Status — PR (11-14)": the PR's checks and round 5's fixes._
> _**Refreshed 2026-11-13**: "Status — round 2" (the code, pushed 11-13 to `doc-schema-v2`) and round 4's notes. The file keeps
> the name `doc-schema-v2.plan.md` (it was `84.plan.md` on 11-12 and 11-13)._
> _**Refreshed 2026-11-12** on ARÚP's output contract of 12 November and atrium-project#84 (motyc, 11-12); code read
> at `0c91740` (= `test`). The change as a whole is the hub's:
> [plan](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md) ·
> [digest](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/digests/84.digest.md) ·
> contract digest.
> This file is this repository's slice only; its 11-11 version was written before the
> issue existed. The section "2026-11-12" is the current reading; where the 11-11 text below differs, it is
> superseded._

**Status (2026-12-14)**: 🟡 **ARÚP's answers of 13 December (atrium-project#84), built here (not pushed): up to three terms a line (`TERMS_PER_LINE` 1–3), every term's IDs in every record and answer (`EMIT_CATEGORY_IDS=false` for a batch's own file only); `original_name` on both operations. The pins move after the hub merges. See DEVLOG 12-14.**

**Status (2026-11-30)**: 🟡 **Prepared for v2.0.1-beta (not pushed): a YAKE or KeyBERT error fails the call (500) and the run's documents instead of giving an empty keyword list; paradata file names that cannot collide. See "Status — 11-30".**

**Status (2026-11-29)**: 🟡 **After the release, the command line aligned with the service once more on record 2.0 and
paradata 3.0 (atrium-project#84, atrium-project#10): the statistical settings in `config` and `parameters` on both
sides; KER without lemmas and a document without text fail that document; `--per-page` on by default; the LLM command
lines write nothing for a failed document and exit 1; vocabulary terms in `components`. In review: #11 (`v2-beta-post`
→ `test`), then #12 (`agent-skill-v2-beta` → `agent-skill`); the `gh-pages` card deployed. No release in this round (a
v2.0.1-beta to be proposed after the merges); `doc-schema-v2` waits for motyc on #84.**

**Status (2026-11-28)**: 🟢 **Released as `v2.0.0-beta` (`e93cc67`, 11-28): #10 squash-merged (`7fb2a58`, atrium-project#84's decisions 1, 2) after the re-pin to the hub's `ff0a8ea` (`v1`), with no samples to make again; the release run is green and the images are certified. Next, in the hub: the chain sample re-run at this tag, both E2E lanes on the `2.0.0-beta` images, and `doc-schema-v2`'s tag (motyc is asked on atrium-project#84). See the DEVLOG entry of 11-28.** _(superseded 11-29: the alignment after the release)_

**Status (2026-11-27, evening)**: 🟡 **ARÚP answered atrium-project#84 (comment 7). #10 is adjusted: `config` keeps settings and models; the documents, the vocabulary, the prompt template and the composite halves are input entries and the outputs output entries, by name and SHA-512 (decisions 1, 2); `prompt.sha512` and the vocabulary sidecar's SHA-256s leave the paradata. See the DEVLOG entry of 11-27 (evening).** _(superseded 11-28: merged and released)_

**Status (2026-11-27)**: 🟡 **The non-A options of atrium-project#84 prepared (not pushed; ARÚP has not answered): the batch command lines' paradata name the files and folders of `llm_config.txt`, the vocabulary and the outputs, never their paths (decision 1), and the prompt's fingerprint is `prompt.sha512` (decision 2). One PR, after the hub's. See the DEVLOG entry of 11-27.** _(superseded 11-27 evening: ARÚP answered)_

**Status (2026-11-22)**: 🟢 **As on 11-19, now pinned to `fbffe25` since atrium-project#79's merge (11-22, #8 `dcfd190`). The schedules of `controlled-live.yml`, `vocab-refresh.yml` and `scheduled-smoke.yml` are gone on `test`: the live check runs on pull requests into `test` that touch its files, and by dispatch. On `master` they run until the release merge (atrium-project#77).** _(superseded 11-25: the release prep)_

**Status (2026-11-25)**: 🟢 **v2.0.0-beta release prep in #9 (`v2-beta-prep` → `test`), CI green; no samples to regenerate. Tag 26 November after the merge; doc-schema-v2's tag waits for the full chain run.** _(superseded 11-28: tagged `v2.0.0-beta` on 11-28, after ARÚP's answers)_

**Status (2026-11-19)**: 🟢 **This repository's part is on `test` (#5, #6, `46f6e72`), pinned to `02cbd01`; the live
controlled lane is green on record 2.0. AMČR's storage contract (11-19) keeps both keyword groups here, with KeyBERT
the default, as `keywords.py:88` has it. Left: the release (`v2.0.0-beta`) with the batch (atrium-project#77).** _(superseded 11-25: the release prep)_

**Status (2026-11-14, afternoon)**: 🟡 **The hub's PR is merged and this repository is pinned to it: drift is green.
Round 6 completes this repository's part where no answer is pending; see "Status — round 6". The release (v2.0.0-beta)
is cut at K4TEL's cadence.** _(superseded 11-19: all on `test`)_

**Status (2026-11-14)**: 🟡 **[atrium-keyword-extract#5](https://github.com/ufal/atrium-keyword-extract/pull/5) is open
(`doc-schema-v2` into `test`); see "Status — PR". Drift clears once the hub's PR merges and the pins move; the
record-major check clears at this tool's next release, which raises its major version.** _(superseded 11-14 afternoon)_

**Status (2026-11-13)**: 🟡 **Implemented, pushed 11-13 to `doc-schema-v2`; see "Status — round 2". Deferred items are listed there.** _(superseded 11-14: the PR is open)_

**Status (2026-11-12)**: 📋 **Planned, not started. Little changes for keyword-extract: no run data at all in the
record (not even a per-block `run_uuid`), the paradata `result` names the blocks and fields it writes, and its
`entities[].pid` sits on NameTag's entities, so it is not published until atrium-project#78 is settled (D35).
Separately, atrium-project#16 (11-12): the real document text in `data_samples/` is not approved (its #2 plan).**

## 2026-11-12 — what the contract of 12 November changes here

- **Q1 answered:** no per-block `run_uuid` (D1 extended; #84 §2). Task 2 below goes; which run wrote `enrichment`,
  `keywords` and `entities[].pid` is named by each run's paradata `result`.
- **`result` names blocks and fields** (#84 §4): `enrichment` (`items`, `summary`, `topics`), `keywords`
  (`document`, `pages`), `entities` (`pid`). The record version read is in `object` by SHA-512.
- **Lines:** `categ` holds the five categories only (rule 2); `_ALWAYS_SKIP_CATEG` (`llm_client_shared.py:191`) then
  reduces to `Trash` and `Empty` through the hub's `UNTRUSTWORTHY_LINE_CATEGORIES`. The decode flag lives in docproc,
  which this tool does not read. Task 3 stands.
- **Fields the record loses** (`tables[]`, `content.reading_order`, `lines[].group_id`, `style`, page verdicts):
  this tool reads none of them (grep, 11-12).
- **D35:** `entities[].pid` links NameTag's entities to the vocabulary; it is held with the entities until #78.
  Not a code change.
- **Unchanged:** tasks 1, 3–7; Q6 (the vocabulary fit) is still open on the hub list.
- **Shared code:** `service/atrium_service.py`'s `ocr_text_layer` code (185-246) is the hub's shared module and goes
  with digital-convert's refusal (hub task 5).

**Status (2026-11-11)**: _(superseded 11-12)_ 📋 **Planned, not started. keyword-extract reads the record and writes three blocks; in v2
it stops writing run data into the record, reads lines by `categ` only, fails a job on a limit that skips, trims or
stops, and names what it reads and writes by distribution and SHA-512. Code follows the hub's shared modules.**

## Its fields

| Record node                                 | In v2         | Note                                                                                                                                                                                                                          |
|---------------------------------------------|---------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `enrichment` (`items`, `summary`, `topics`) | written       | the controlled kind                                                                                                                                                                                                           |
| `keywords` (`document`, `pages`)            | written       | the statistical kind (atrium-project#73)                                                                                                                                                                                      |
| `entities[].pid`                            | written       | one field in nlp-enrich's block (`llm_client_shared.py:1436-1444`)                                                                                                                                                            |
| `lines[]`                                   | read          | filtered by `categ` only: `Trash` and `Empty` skipped, `Non-text` by config; `Garbage` and `Inverted` leave the vocabulary of `categ` (D17, D18) and become digital-convert's `decode` markers, which this tool does not read |
| `derived_from.enriched`                     | stops (D1)    | `llm_client_shared.py:1450-1452`                                                                                                                                                                                              |
| `regenerable.markdown`                      | stops (D1)    | `llm_client_shared.py:1454-1462` (the recipe id at `:1233`)                                                                                                                                                                   |
| `provenance` licence detail                 | stops (D2)    | passed from `service/api.py:800` through `llm_client_shared.py:1464-1465`                                                                                                                                                     |
| `forms`                                     | removed (D19) | granted to this tool, never written                                                                                                                                                                                           |

## Tasks (next rounds)

1. **No run data in the record** (D1, D2): drop `derived_from.enriched`, `regenerable.markdown` and the licence
   detail at the locations above. Contributors and stamps go with the hub's `_provenance()`/`_stamp()` (hub task 1).
2. ~~**One `run_uuid` per block**~~ _(superseded 11-12: none; the paradata `result` names blocks and fields)_ for `enrichment` and `keywords`, in the shape Q1 settles; `entities[].pid` sits in
   nlp-enrich's block, so Q1 also settles which run it names.
3. **Lines by `categ` only:** `_ALWAYS_SKIP_CATEG` (`llm_client_shared.py:186-191`) follows the hub's
   `UNTRUSTWORTHY_LINE_CATEGORIES` (hub task 5), and its comment stops naming digital-convert. The re-banding from
   `quality_score` in `should_process_line()` (`llm_client_shared.py:216-222`: below 0.40 `Trash`, below 0.70
   `Noisy`) is a second banding rule beside ocr-postprocess's; it leaves the record path.
4. **Paradata in the stored form** (§5.5): the `file_entity` calls (`service/api.py:829-842`, `:1130-1142`,
   `:1177`) take SHA-512 and the distribution names that come with the job (hub task 3). The result names record
   blocks only; `<doc_id>.keywords.json` and `<doc_id>.enrichment.json` (`:829-842`; the hub's
   `docs/rocrate_export.md` calls them `results.json`) are not stored outputs and leave it.
5. **A limit that skips, trims or stops fails the job** (D13), with no partial `enrichment` or `keywords`: replies
   cut at `LLM_MAX_NEW_TOKENS` (`service/api.py:737-742`, `skipped`); the consecutive-error stop (`:745-750`,
   `stopped`); KeyBERT chunks longer than the encoder's window (`keywords.py:864-873`, `trimmed`). KeyBERT's
   chunking (`keywords.py:855-862`, `split`) stays a recorded limit. The vocabulary fit waits on Q6 (below).
6. **Components as facts** (D2): `para_config.txt` keeps its rows with their terms; no effective licence (hub
   task 2). The controlled kind's LLM has no row today; it is listed with its terms like the others.
7. **Tests** that pin the dropped nodes and the licence block (`tests/test_document_record.py`,
   `tests/test_service_document_json.py` and others) move with the code; the shared ones come re-vendored.

## Paradata

One action per call in `paradata/atrium/document-json`, as the meeting digest gives it:

- **object:** the record version read (SHA-512);
- **result:** the record blocks written: `enrichment`, `keywords`, `entities` (its `pid`);
- **parameters:** the LLM model; the vocabulary versions (the asset and the build);
- **limits:** `split` (KeyBERT chunks) and the vocabulary fit as a note until Q6 is answered;
- **components:** the model in use and the vocabularies (AMČR thesaurus, TEATER) with their terms, and the
  statistical method's software and model; facts only, never merged.
- **Internal hashes stay SHA-256** (`vocab_build.py:65`, `llm_run.py:511`, `dm_run.py:150`): not AMČR file identities.
  `dm_run.py` moved to SHA-512 on 2026-11-29 (#3: the tree's inputs and digest, atrium-project#84 decision 2).

## Status — round 2 (11-13)

Local branch from `test`, on the re-vendored shared modules (record 2.0, paradata 3.0,
`ContentLimitError`); delivered as an archive with the commands to run; pushed 11-13 (below). Nothing posted.

- **Tasks 1, 6:** no `derived_from`, `regenerable` or licence in the record; `write_document_record` returns
  `written()`. The controlled kind's LLM has a `para_config.txt` row.
- **Task 3:** lines skipped by `categ` only (`Trash`, `Empty`); the `quality_score` re-banding left the record path.
- **Task 4, paradata:** `object`: the record read, or a text upload as `original`; `result`: the record's fields
  written; parameters: kind, method, model, vocabulary versions. `keywords.json` / `enrichment.json` left out.
- **Task 5, D13:** a reply cut at `LLM_MAX_NEW_TOKENS` and the consecutive-error stop fail the job, so no partial
  `enrichment`. KeyBERT and the LLM context now run in windows over the whole text (`split`); the vocabulary prompt
  budget is `sampled`.
- **Deviation:** `kind=both` with a failed controlled kind now fails the call (502 or 422) instead of returning the
  statistical half.
- **Tests:** 1014 passed.
- **Pushed** to `doc-schema-v2` (11-13). Round 4 re-vendors the addendum's shared files; the suite then passes
  (1014).

## Status — PR (11-14)

[atrium-keyword-extract#5](https://github.com/ufal/atrium-keyword-extract/pull/5), head `9218faf`. Failing checks:
check-drift (canonical), because the callers read the hub at `v1` (`4435ffb`) while the copies are v2; api-contract,
because the record schema went from 1.0 to 2.0 without a major version. The causes across all seven PRs:
[hub plan of #84](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md),
"Status — PRs".

Round 5 (not pushed):

- `atrium_rocrate.py` and `tests/test_atrium_rocrate.py` re-vendored: a crate root that asserts no licence names
  `#no-licence-asserted` again (RO-Crate 1.2 requires a root licence; atrium-project#6, motyc 11-12). The hub's PR
  failed its RO-Crate check without it.

The suite passes: 1016. After the hub's PR merges, `v1` moves to its merge commit and
`scripts/pin_hub_reusables.py --sha` pins this repository's callers to it: drift clears. The record-major check stays
red until the release, which raises the major version in `para_config.txt` (`v1.6.5-beta` now), `CITATION.cff` and
`service/openapi.json`'s `info.version`, and the vocabulary sidecars (`python vocab_build.py --from-flat --skos`:
release.yml checks their `tool_version`).

## Status — round 6 (11-14)

The hub's PR (atrium-project#86) merged; `v1` moved to it and K4TEL pinned this repository's callers: drift green. Round
6 (local, delivered as an archive):

- `atrium_document.py`, its schema and `tests/test_document_originators.py` re-vendored: rows may carry
  `lines[].unit: "block"` (rule 5, written by ocr-postprocess only), and `quality_summary.lines` counts them as
  `block_units`. `v2.0.0-beta` as the unreleased version: `para_config.txt`, `CITATION.cff`, `service/openapi.json`
  (re-exported) and a CONTRIBUTING.md row marked Unreleased; api-contract passes with it.
- The vocabulary sidecars re-stamped with `v2.0.0-beta` (`vocab_build.py --from-flat --skos`; `--check` up to date):
  release.yml checks their `tool_version`.

The suite passes: 1017. Next: the hub's second PR for #84 (the E2E lanes, rule 5's mark), then `v1` and the pins again;
then this PR. Hub:
[plan of #84](https://github.com/ufal/atrium-project/blob/test/agent_dev_logs/plans/84.plan.md),
"Status — round 6".

## Status — the meeting's follow-ups (11-16 night)

atrium-project#84 round 8 (comment 3's update): `forms` gone, decode verdicts apart, one line key, the services' JSON in the record's names. Paradata per distribution waits for the next meeting (Q23). Not pushed.

- **One line key.** `enrichment_block(..., line_keys)` with `record_line_keys()`: an item keeps `line` only when it names one of the record's `lines[]` (CLI and service), so an item of a file sent beside a record, or of a record without lines, keeps its page only.
- Re-vendored shared modules; `service/openapi.json`; service README, CONTRIBUTING.
- **Checked:** 980 passed.
- **Next:** the hub's PR first; then this repository's, with the pins moved to it.

## Status — 11-19: on `test`; the storage contract

- **On `test`:** #6 (round 8, 11-16); `46f6e72` (11-16, direct push: the live controlled test sends a 2.0 record and
  reads `result` and `components`), green since ([run](https://github.com/ufal/atrium-keyword-extract/actions/runs/43953120630));
  #7 (11-19, the samples synthetic). `master` = `test`.
- **AMČR's storage contract** (aiscr-webamcr `9e62a43`, 11-19): the statistical and the controlled keywords both come
  from this repository; KeyBERT is the default method, which `keywords.py:88` already is.
- **aiscr-docs-pipeline#6** (this step) still has the statistical keywords in nlp-enrich: a question for the meeting.
- **Ronald's answers (11-17):** nothing for this step.
- **The tag:** after the pilot run on the cluster.

## Status — 11-30: fail-fast and file names (v2.0.1-beta)

- `keywords.py`: `KeywordExtractionError`, apart from `KeywordBackendError` (a method that cannot load). `_yake_from_text`
  and `_keybert_from_texts` raise it where they printed a warning and returned `[]`: an empty list read as "no
  keywords" and was written into the record (D13).
- `service/api.py`: 500 "The <method> method failed; no keywords are returned or written: …", no record written; the
  slot is released.
- The command line: a failed batch's documents get no row and no record, are listed as skipped in the paradata, and
  the run exits 1 (the existing task handling, now reached).
- `tests/test_extraction_failure.py` (7; 5 fail on the old code); `docs/usage.md` and `service/README.md`.
- `atrium_paradata.py`: byte-identical to the hub's canonical module with `ParadataLogger.file_stem`; two runs in one
  second wrote one paradata file before. The hub-ref pin moves after the hub's PR merges.

## Status — 12-17: v1b statistical keywords; the re-vendor

- **atrium-project#77 (motyc, 12-17):** the first pilot run (v1b) uses statistical keywords only, so the local-weights
  runner (`llm_run.py`) is not needed yet; it stays in the release as ARÚP asked on 12-13. The README says so.
- **Re-vendored:** `atrium_assemble.py` and its test (aiscr-docs-pipeline#13), with the `ruff.toml` lines.
- **`research`:** #36 merged 12-16 with its Docker smoke red on Docker Hub's rate limit (HTTP 429), before any build;
  a re-run of the failed jobs shows it green.

## Depends on

_(11-19: the hub tasks are on `test`; Q6 still waits for the meeting.)_

- Hub tasks 1 (grants, `_migrate_1_to_2()`), 2 (no licence block), 3 (`file_entity` with SHA-512), 4 (the limit
  effects), 5 (one line-category originator); then re-vendoring.
- **Q1:** the shape of the per-block `run_uuid`. _(answered 11-12: none)_
- **Q6:** the prompt carries only the vocabulary that fits the model's context (`service/api.py:524-531`, noted
  `trimmed`; 8,192 → 397 terms, `../digests/2.digest.md`). Whether that is the trimming D13 forbids is for the
  meeting. Until then it is recorded as a `limits` note and the behaviour does not change; it must not go through
  the raising path that hub task 4 gives `trimmed`.
- The distribution names: aiscr-docs-pipeline#13 (the store step's list of outputs).

## Superseded in this repository's logs

Open issues (marked in place, 11-11):

- `digests/2.digest.md:192`, `plans/2.plan.md:13-14`: `controlled-live.yml` on every push, the weekly live lane →
  atrium-project#81; also the CI row, `digests/2.digest.md:262`.
- `digests/2.digest.md:256`: the vocabulary trimmed to the context budget → Q6.
- `digests/2.digest.md:259`: the vocabulary build's sha256s in the paradata → stored files by SHA-512; internal
  hashes unchanged.
- `digests/3.digest.md:28`, `:148`, `plans/3.plan.md:303`: runs that can start now → parked during the pilot
  phase.
- `digests/3.digest.md:130-131`, `plans/3.plan.md:295-297`: the tree's SHA-256 in the paradata → moot while parked.

Closed #1 (listed, not edited; its pair removed 11-19, the issue keeps the history):

- `digests/1.digest.md:34`, `:52`, `:249`, `plans/1.plan.md:17`, `:29`: an output or run-level licence → none is
  computed; the model is a component with its terms (D2).
- `digests/1.digest.md:45`: `controlled-live.yml` weekly and on `test` pushes → atrium-project#81.
- `plans/1.plan.md:70`: `Garbage` and `Inverted` among the untrustworthy categories → they leave `categ` (D17, D18).

## Not in scope

- #2 (research, deferred past the pilot phase) and #3 (parked with atrium-project#83).
- The cluster research runs (`llm_run.py`, its `trimmed` notes at `:538` and `:665`): not pipeline outputs.
- CI schedules: atrium-project#81, CI on pull requests and releases only, security updates excepted. The schedules
  of `controlled-live.yml`, `vocab-refresh.yml` and `scheduled-smoke.yml` go (done on `test`, #8, 11-22); `codeql.yml`
  and `security.yml` keep theirs; `gpu-inference.yml` has no active schedule, and its commented-out "restore" note goes.
- The document's licence: AMČR's RO-Crate only.
- `plans/teitok_conformance_plan.md` (a copy of nlp-enrich's; left as it is).
