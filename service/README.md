# Keyword extraction API service

This service is the keyword step of the AMČR pipeline, after nlp-enrich. The document record after
[nlp-enrich](https://github.com/ufal/atrium-nlp-enrich), a file (nlp-enrich's CoNLL-U or TEITOK, a line table, a
`.txt`) or a plain text goes in. Two kinds of keywords come out, chosen by `kind` and always kept apart, plus the
run's **paradata** (a Process Run Crate `CreateAction`). The service version is read from `para_config.txt`
(`[tool] version`).

| Kind                          | What it is                                                                                                                                                                                                      | Needs                                                                                |
|-------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------|
| `statistical` *(the default)* | the keywords of the document and of each page, every one with its method, score and rank: KeyBERT (the default), YAKE, or the legacy KER method — the methods of this repository's `keywords.py`                | nothing                                                                              |
| `controlled`                  | per line, up to three AMČR/TEATER vocabulary terms that describe it (as AMČR stores them), the most relevant first, and the keywords found in it, chosen by a language model, with entity links to AMČR and AAT | an LLM backend (`LLM_BACKEND`); without one, `kind=controlled` and `kind=both` → 501 |

The response's `document_json` is the record sent, with keyword-extract's blocks written and every other block as it
came. The `keywords` block is written when the statistical kind ran: the same document and page lists as the
response, every keyword with its method, score and rank. The `enrichment` block (with `entities[].pid`) is written
when the controlled kind contributed. The two kinds are never merged into one list, and a re-run replaces each block
whole.

## Start

**At a glance:**

| Image                                               | CPU / GPU                                      | Memory       | Volumes                                         | Calls out to                                                                                                                                          | Ready after                                                                                                                                                              |
|-----------------------------------------------------|------------------------------------------------|--------------|-------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ghcr.io/ufal/atrium-keyword-extract-api:<version>` | CPU only; KeyBERT uses a GPU when there is one | not measured | `/cache/huggingface`, the KeyBERT model's cache | huggingface.co at start (the KeyBERT model, unless `DEFAULT_KW_METHOD=yake`); for the controlled kind, OpenRouter or an Ollama server on each request | from a checkout, about 3 s with YAKE and about 20 s with KeyBERT, its model (458 MB) fetched over a fast link; the image's health check allows 180 s for the first start |

The published image first: it is what a deployment runs, and it needs no checkout. Nothing answers, not even
`/health`, until the start-up has finished: the KeyBERT model loaded (when it is the default) and the controlled
kind built (when it is configured).

```bash
docker run -d --name atrium-keyword-extract -p 8000:8000 -v hf-cache:/cache/huggingface \
  ghcr.io/ufal/atrium-keyword-extract-api:<version>      # 2.0.0-beta or later
until curl -fsS http://localhost:8000/ready >/dev/null 2>&1; do sleep 2; done
```

From a checkout, with compose (`docker compose --profile api up -d`) or in a virtual environment, for development:

```bash
pip install -r requirements.txt -r service/requirements.txt
python -m service.api                  # honours PORT/HOST; default 0.0.0.0:8000; leave it running
```

Then, from another terminal:

```bash
# a text, YAKE (no model to load)
curl -s -X POST localhost:8000/extract_keywords_text -H 'Content-Type: application/json' \
  -d '{"text": "Archeologický výzkum odkryl zahloubený objekt se sídlištní keramikou.", "method": "yake", "kind": "statistical"}'

# the record after nlp-enrich, per document and per page
curl -s -X POST localhost:8000/extract_keywords \
  -F "document_json=@<doc>.document.json;type=application/json" -F kind=statistical
```

Stop the container with `docker rm -f atrium-keyword-extract`.

The controlled kind, with OpenRouter (or `LLM_BACKEND=ollama OLLAMA_MODEL=…` for a local Ollama). Start the service
with the backend configured, and leave it running:

```bash
OPENROUTER_API_KEY=sk-... OPENROUTER_MODEL=openai/gpt-4o-mini python -m service.api
```

Then, from another terminal:

```bash
curl -s localhost:8000/info | jq .controlled        # ready: true, the model, the vocabulary, the prompt
curl -s -X POST localhost:8000/extract_keywords \
  -F "document_json=@<doc>.document.json;type=application/json" -F kind=both
```

## Models and caches

| What                                 | From where                                         | Revision                      | Into                                          | Without egress                                                                                                   |
|--------------------------------------|----------------------------------------------------|-------------------------------|-----------------------------------------------|------------------------------------------------------------------------------------------------------------------|
| KeyBERT embedding model              | huggingface.co, `KEYBERT_MODEL` in `kw_config.txt` | not pinned (the model's head) | `HF_HOME` (`/cache/huggingface` in the image) | fill the volume once where there is egress; otherwise `keybert` answers 500 and `yake` still works               |
| The vocabulary (AMČR, TEATER)        | in the image (`data_samples/vocab/`)               | this release                  | —                                             | nothing needed                                                                                                   |
| The controlled kind's language model | the deployment's OpenRouter model or Ollama server | the provider's                | —                                             | `kind=controlled` and `kind=both` answer 501 (no backend) or 502 (a call failed); `kind=statistical` still works |

## Endpoints

| Method | Path                     | Purpose                                                                                                                                                                                                                                        |
|--------|--------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GET    | `/info`                  | service id, endpoints, the methods (default, descriptions, the KeyBERT model), the kinds available, `controlled` (ready or why not, backend, model, vocabulary, prompt), `limits` and `limits_meta`, `openapi_sha256`                          |
| GET    | `/health`                | liveness — 200 once the service has started, even mid-shutdown; nothing answers during the start-up                                                                                                                                            |
| GET    | `/ready`                 | readiness — 200 while serving, 503 the instant `SIGTERM` arrives; like `/health`, it answers only once the start-up (the KeyBERT model when it is the default; the controlled kind's vocabulary and prompt when it is configured) has finished |
| POST   | `/extract_keywords`      | **the entry point** — the record (`document_json`), a file (`file`), or both: statistical keywords per document and per page, controlled keywords per line, and the record with its `keywords` and `enrichment` blocks                         |
| POST   | `/extract_keywords_text` | the same on a plain text in a JSON body (no pages, no record)                                                                                                                                                                                  |

### `POST /extract_keywords` (multipart form)

| Field           | Default       | Notes                                                                                                                                                                                                                                                                                                                                                                                      |          |                                                                                                                                                                        |
|-----------------|---------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `document_json` | *optional*    | the ATRIUM document record. Its `lines[].text` are read per page (lines with `categ` `Trash` or `Empty` are left out); `content.text` when there are no lines. Not openable → 422 `invalid_record`. Send it, `file`, or both                                                                                                                                                               |          |                                                                                                                                                                        |
| `file`          | *optional*    | the text as a file, read as `keywords.py` reads it (`kw_inputs.py`): nlp-enrich's CoNLL-U (no pages), a TEITOK file (pages by `<pb/>`), a line table `.csv` (`text`, `page_num`, `categ`), or `.txt` (a form feed starts a page); another kind → 415. With `document_json`, the keywords of the file go into that record                                                                   |          |                                                                                                                                                                        |
| `kind`          | `statistical` | `statistical`, `controlled` or `both`. `controlled` and `both` need the LLM backend (`/info` `controlled.ready`); without it they are answered 501 and nothing is returned or written                                                                                                                                                                                                      |          |                                                                                                                                                                        |
| `method`        | server's      | `keybert` \                                                                                                                                                                                                                                                                                                                                                                                | `yake` \ | `legacy`; absent → the server's default: `kw_config.txt` `METHOD` (`keybert`), or `DEFAULT_KW_METHOD` when set (`/info` `methods.default`). The spec's default is null |
| `num_keywords`  | `20`          | per statistical list (the default is `kw_config.txt` `NUM_KEYWORDS`, as on the command line); at most `MAX_KEYWORDS`                                                                                                                                                                                                                                                                       |          |                                                                                                                                                                        |
| `lang`          | `cs`          | Czech only (YAKE's stop words)                                                                                                                                                                                                                                                                                                                                                             |          |                                                                                                                                                                        |
| `paradata_job`  | *optional*    | the document's **job crate** (atrium-project#84): the call adds its run to keyword-extract's block and returns the crate as `paradata_job`, every other block as sent. Not a job crate → 422 `invalid_paradata_job`, before any work; a re-run of this step on the same inputs follows `ATRIUM_PARADATA_JOB_ON_RERUN` (`fail`: 409)                                                        |          |                                                                                                                                                                        |
| `original_name` | *optional*    | the original file's AMČR distribution name, as the workflow stores it (atrium-project#84, 13 December): the paradata name the `file` (or the text) by it, unchanged, and by `original` without one. A name with whitespace, a control character or `://`, over 128 characters, or another AMČR distribution's → 422 `invalid_original_name`; `/extract_keywords_text` takes it as a member |          |                                                                                                                                                                        |
| `per_page`      | `true`        | also extract per page, from `lines[].page` or the file's pages (statistical); `keywords.py --per-page`                                                                                                                                                                                                                                                                                     |          |                                                                                                                                                                        |

`POST /extract_keywords_text` takes the same options as a JSON body (`text`, `doc_id`, `kind`,
`method`, `num_keywords`, `lang`, and the job crate as the member `paradata_job`); the controlled kind reads the
text's non-empty lines as one page.

### The methods

| `method`  | What it is                                                                           | Score                                     | Needs                                                                                                                                          |
|-----------|--------------------------------------------------------------------------------------|-------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| `keybert` | embedding-based; best quality, uses a GPU when there is one                          | cosine similarity, [0, 1]                 | the embedding model (first use)                                                                                                                |
| `yake`    | unsupervised statistical, CPU only (**AGPL-3.0**: a run that uses it is declared so) | inverted YAKE score, normalised to [0, 1] | —                                                                                                                                              |
| `legacy`  | KER: counts the lemmas of nouns, proper nouns and adjectives                         | an occurrence count                       | lemmas: a CoNLL-U or TEITOK `file`, or a record's `lines[].lemma`/`upos` (nlp-enrich writes one per line, its head word's); without them → 422 |

Scores mean different things per method, so compare them only within one method and one list; every
keyword carries `method` and `rank`.

### The controlled kind

Each line the quality filter keeps (not `Trash` or `Empty`, and long enough to read) is sent
to the model on its own. It is marked inside its neighbours on the same page, with the document's first lines and the
current heading as context. The model answers in a JSON schema whose terms are an enum of the
vocabulary's terms, so it cannot invent one. A line gets up to `TERMS_PER_LINE` terms (`llm_config.txt`: 3, and at most
3: AMČR stores up to three a line, each with its concept IDs; atrium-project#84, 13 December), the most relevant first, each as valid as the first; `/info` `controlled.prompt.terms_per_line` says how many. It can, however, land on an unrelated term (see
[Known limits](#known-limits)):

| Field                     | What it is                                                                                                                                                                                                                                                                                                |
|---------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `teater_category`         | the most relevant vocabulary term of the line, or `Nerelevantní (meta-text)` for a line that is not archaeology. A homonym the vocabulary build qualified (`zámek (sídlo elity)`) comes back bare (`zámek`); its ids tell the senses apart                                                                |
| `teater_category_ids`     | every AMČR/TEATER record the term stands for (`{source, id}`): its own and those of the same label the build merged into it. Always written: `EMIT_CATEGORY_IDS=false` concerns a batch's own result files                                                                                                |
| `additional_categories`   | the further terms the line supports, the more relevant first, at most `TERMS_PER_LINE` − 1; empty when no other term applies and on a meta-text line. Never `teater_category` again, the meta-text label, or a twin of a term already given (another spelling, word order, or a broader or narrower form) |
| `additional_category_ids` | the records behind each of them, one list per term in the same order, as `teater_category_ids`; always written                                                                                                                                                                                            |
| `extracted_keywords_cs`   | the archaeological terms found in the line, in Czech; empty for meta-text                                                                                                                                                                                                                                 |
| `extracted_keywords_en`   | their English translations, in the same order                                                                                                                                                                                                                                                             |
| `confidence_score`        | the model's confidence in `teater_category`, 0–1                                                                                                                                                                                                                                                          |

The prompt is the batch clients' too: `prompts/system_prompt.txt` with the blocks the `PROMPT_*` flags
of `llm_config.txt` select, then the vocabulary under facet and sub-group headers, then the examples. `python3 prompt_template.py --preview` prints it, and `prompts/RUNBOOK.md` explains
every block and flag. The vocabulary is `data_samples/vocab/union_nested.json` (4711 terms, built by
`vocab_build.py`; `data_samples/vocab/RUNBOOK.md`). A service whose template's guardrail wording
contradicts the vocabulary (against `taxonomy_config.json`'s `geo_guardrail`), or whose config asks
for a guardrail wording or a layout the template no longer has (`PROMPT_GEO_GUARDRAIL`,
`PROMPT_VOCAB_GROUPING`; their alternatives are on the `research` branch), does not start the
controlled kind, and `/info` `controlled.detail` says why.

A category given as one half of a composite term (`jímka` of `jáma odpadní/jímka`) is recorded as that term
when `data_samples/vocab/composite_halves.csv` accepts the half (`ACCEPT_COMPOSITE_HALVES`,
`COMPOSITE_HALVES_PATH` in `llm_config.txt`; the sheet comes from `vocab_review.py --composite-halves` on
the `research` branch, reviewed per row). With the switch on and no sheet at the path, the controlled kind does not start, and
`/info` `controlled.detail` names the fix. `/info` `controlled.prompt` reports `blocks`, the prompt blocks in
force, `composite_halves`, how many halves are accepted, and `terms_per_line`.

The entity links: `entities[]` rows of the record (nlp-enrich's) whose lemma or surface is a vocabulary
term get a `pid` with the term's AMČR URI and its AAT exact match (`vocab_manager.resolve_pid`). A vocabulary
that cannot be consulted for them, such as a flat file beside it that cannot be read, fails the call (500), and no
record comes back.

### JSON response

```jsonc
{
  "doc_id": "CTX000000001",
  "kind": "both",
  "method_requested": "keybert",
  "method_used": "keybert",
  "keywords": [{"keyword": "sídlištní keramika", "score": 0.61, "method": "keybert", "rank": 1}],
  "pages": [{"page": "1", "keywords": [{"keyword": "keramika", "score": 0.58, "method": "keybert", "rank": 1}]}],
  "kinds": [
    {"kind": "statistical", "status": "ok", "detail": null},
    {"kind": "controlled", "status": "ok", "detail": null}
  ],
  "words": 412,
  "enrichment": {"items": [{
    "page": "2", "line": 1,
    "extracted_keywords_cs": ["základy", "gotický kostel"], "extracted_keywords_en": ["foundations", "Gothic church"],
    "teater_category": "kostel",
    "teater_category_ids": [{"source": "amcr", "id": "HES-000021"}, {"source": "teater", "id": "1333"}],
    "confidence_score": 0.92, "citation": "[Source: CTX000000001, Page 2]"
  }]},
  "controlled": {"backend": "openrouter", "model": "openai/gpt-4o-mini", "outcome": "contributed",
                 "stats": {"processed": 37, "attempted": 37, "skipped_filter": 5, "skipped_error": 0, "truncated": 0, "aborted": 0}},
  "document_json": { "doc_id": "CTX000000001", "lines": ["…"], "enrichment": {"items": ["…"]},
                     "keywords": {"document": ["…"], "pages": ["…"]}, "…": "…" },
  "paradata": { "@type": "CreateAction", "…": "…" },
  "limits_applied": []
}
```

`kinds` has one entry per kind asked for, each `ok`: it ran. A kind that was asked for and cannot run here (501),
or that ran and failed, fails the whole call: no keywords and no record come back ([Errors](#errors)).

An `enrichment` item's `page` and `line` are the record's line key: an item keeps its `line` only
when it names one of the record's `lines[]`, so an item of a `file` sent beside a record, or of a record without
lines, carries its page only.

`controlled.outcome` separates a model that was asked and found nothing from one that was never asked. With `empty`,
an `enrichment` block with no items is still written. With `not-asked`, no line passed the filter and no `enrichment`
is written. `document_json` is absent only when neither kind wrote a block. `document_json_schema_error` appears when
the returned record does not validate, and only ever because the record sent did not.

`paradata` is the run's Process Run Crate `CreateAction` (paradata schema 3.0). Its `@id` is the
run's `run_uuid`. `object` names what the call read by AMČR distribution name and SHA-512: the record version
(`atrium/document-json`), and a `file` or a text as `original`. `result` is the record written, with the blocks and
fields the run wrote (`recordFields`); a call that returns no record has an empty `result`. The returned keywords
and `enrichment` are not stored outputs and are not named. `paradataRecord` is the paradata itself: the kind, the method, the number of keywords and, for the
controlled kind, the backend and the model in `parameters`; the methods and, when the controlled kind contributed, the
vocabularies as `components`, each with its own terms. No licence of the output is computed. The record itself carries no run data.
`paradata_job`, only when the request sent one, is the document's job crate with this call's run in keyword-extract's
block (`atrium_service.job_with_action`; the hub's `docs/rocrate_export.md` §5.4).

`limits_applied` lists the limits that sampled or split the input (the same notes as the paradata's `limits`):

- a KeyBERT document chunked (`keybert_chunk_words`, `split`), or a chunk over the encoder's window embedded in
  further pieces (`keybert_max_seq_tokens`, `split`);
- vocabulary terms left out of the prompt (`vocab_prompt_budget_tokens`, `sampled`).

A limit that would trim, skip or stop content fails the call instead ([Errors](#errors)).

## Errors

Every error has one JSON body, the same in every ATRIUM service (`ErrorBody` in [`openapi.json`](openapi.json)):
`{"status": <int>, "reason": <code or null>, "detail": "<text>"}`. `detail` is always a string. A limit
refusal adds `limit` (`{key, env, value, observed, unit}`, and `effect` when content was cut); a request validation error adds FastAPI's list
of problems as `errors`.

| Code | `reason`                | Meaning                                                                                                                                                                                                        | What to do                                                                                                                                 |
|------|-------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|
| 413  | `limit_exceeded`        | over `MAX_UPLOAD_MB` or `MAX_DOCUMENT_WORDS`                                                                                                                                                                   | split the input, or raise the setting `limit.env` names                                                                                    |
| 422  | `invalid_record`        | the `document_json` sent cannot be opened (not UTF-8 JSON, not an object, a newer `schema_version` major), or its `entities` is not a list of objects (the controlled kind adds `pid` to them)                 | send the record the previous stage wrote; update this service if the record is newer                                                       |
| 422  | `limit_exceeded`        | `num_keywords` over `MAX_KEYWORDS`; a reply cut at `LLM_MAX_NEW_TOKENS`; a document given up after `LLM_MAX_CONSECUTIVE_ERRORS` failed lines in a row once some lines were answered (`limit.effect` `stopped`) | ask for fewer keywords, or raise the setting `limit.key` names                                                                             |
| 422  | `null`                  | a record or text with nothing to read, an upload that is not UTF-8, the legacy method without lemmas, a value outside the spec's enums or bounds                                                               | fix the field `errors` or `detail` names; the legacy method needs lemmas                                                                   |
| 409  | `invalid_paradata_job`  | the `paradata_job` already holds a run of this step on the same inputs, and `ATRIUM_PARADATA_JOB_ON_RERUN` is `fail`                                                                                           | send the job crate as the last step returned it, or change the policy                                                                      |
| 422  | `invalid_paradata_job`  | the `paradata_job` sent is not a job crate (not JSON, not an RO-Crate, or edited outside its blocks)                                                                                                           | send the job crate as the last step returned it                                                                                            |
| 422  | `invalid_original_name` | `original_name` cannot be the original's: whitespace, a control character or `://`, over 128 characters, or another AMČR distribution's name                                                                   | send the name AMČR stores the original under, or none                                                                                      |
| 429  | `busy`                  | every extraction slot taken; retry after `Retry-After` seconds                                                                                                                                                 | retry after `Retry-After`; add replicas if it persists                                                                                     |
| 500  | `null`                  | a method's package or the KeyBERT model could not be loaded, the method failed mid-extraction (nothing is returned or written), or the record this service built is invalid; the detail names the cause        | install the package `detail` names, or fill `HF_HOME` ([Models and caches](#models-and-caches)); report repeated failures, invalid records |
| 500  | `null`                  | the vocabulary could not be consulted for `entities[].pid` (a flat file beside it cannot be read); nothing is returned or written                                                                              | fix or rebuild the vocabulary files the detail names (`vocab_build.py`)                                                                    |
| 501  | `null`                  | `kind=controlled` or `kind=both` in a deployment without a working LLM backend — the detail says what is missing (`/info` `controlled.detail`); nothing is returned or written                                 | configure the LLM backend `/info` `controlled.detail` names, or ask for `kind=statistical`                                                 |
| 502  | `null`                  | the controlled kind ran (alone or with `kind=both`) and a call to the LLM backend failed — the detail carries the first failure; no partial result comes back                                                  | check the LLM backend (key, model, server); retry later                                                                                    |

## Limits

Every limit is an environment setting, declared in `tool_limits.py`. `GET /info` reports each current value
(`limits`), and `limits_meta` says which variable sets it and whether the value came from the environment,
`llm_config.txt` or the default. A malformed value stops the service at startup, naming the variable. An input over
a limit is refused with the [JSON error body](#errors). A limit that samples or splits the input is named in
`limits_applied`; one that would trim, skip or stop content fails the call. `tests/test_limits_contract.py` checks this table against `tool_limits.py` and `.env.example`.

| Key (`/info`)                | Variable                                                            | Default | Unit     | Over the limit                                                                                                                                                                                                                                |
|------------------------------|---------------------------------------------------------------------|---------|----------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max_upload_mb`              | `MAX_UPLOAD_MB`                                                     | 10      | MB       | 413 `limit_exceeded` — each uploaded part (`document_json`, `file`), and the whole `/extract_keywords_text` body                                                                                                                              |
| `max_document_words`         | `MAX_DOCUMENT_WORDS`                                                | 200000  | words    | 413 `limit_exceeded` — the words read from the record, the file or the text                                                                                                                                                                   |
| `max_keywords`               | `MAX_KEYWORDS`                                                      | 100     | keywords | 422 `limit_exceeded` — `num_keywords` over it                                                                                                                                                                                                 |
| `max_concurrent_requests`    | `MAX_CONCURRENT_REQUESTS`                                           | 2       | requests | 429 `busy` with `Retry-After: 15`                                                                                                                                                                                                             |
| `keybert_chunk_words`        | `KEYBERT_CHUNK_WORDS`                                               | 400     | words    | a longer document is embedded in overlapping chunks and its keywords merged — `split` note                                                                                                                                                    |
| `keybert_chunk_overlap`      | `KEYBERT_CHUNK_OVERLAP`                                             | 50      | words    | the words two consecutive KeyBERT chunks share                                                                                                                                                                                                |
| `keybert_max_seq_tokens`     | — (derived from the KeyBERT model, `kw_config.txt` `KEYBERT_MODEL`) | —       | tokens   | a longer chunk is halved until each piece fits, and the pieces' keywords merged — `split` note; 128 for the default model, `null` until it is loaded                                                                                          |
| `llm_context_window`         | `LLM_CONTEXT_WINDOW`                                                | 128000  | tokens   | sizes the vocabulary prompt: terms that do not fit are left out — standing `sampled` note. The default depends on the backend — 128000 `openrouter`, 32000 `ollama` — after `CONTEXT_WINDOW` in `llm_config.txt`; sent to Ollama as `num_ctx` |
| `llm_max_new_tokens`         | `LLM_MAX_NEW_TOKENS`                                                | 2048    | tokens   | a reply cut at it fails the call: 422 `limit_exceeded`. OpenRouter `max_tokens`, Ollama `num_predict`                                                                                                                                         |
| `llm_timeout`                | `LLM_TIMEOUT`                                                       | 300     | s        | the call is retried (`LLM_MAX_RETRIES`)                                                                                                                                                                                                       |
| `llm_max_retries`            | `LLM_MAX_RETRIES`                                                   | 3       | attempts | only a timeout, a connection error, HTTP 429 or 5xx is retried; once they run out the line is an error                                                                                                                                        |
| `llm_max_consecutive_errors` | `LLM_MAX_CONSECUTIVE_ERRORS`                                        | 10      | errors   | the document is given up: 422 `limit_exceeded` (`stopped`) once some lines were answered, else 502; no partial result                                                                                                                         |
| `vocab_prompt_budget_tokens` | — (derived: `LLM_CONTEXT_WINDOW` − `LLM_MAX_NEW_TOKENS` − 512)      | —       | tokens   | vocabulary terms past it are left out of the prompt — standing `sampled` note, and a warning at startup                                                                                                                                       |

`KEYBERT_CHUNK_WORDS` stays 400 until an evaluation says otherwise: with the default encoder's 128-token
window, most 400-word chunks are embedded in further pieces, and `limits_applied` says how many. Token
counts of the controlled kind are estimates at 4 characters per token
(`llm_client_shared.approx_token_count`): the whole vocabulary prompt is about 40000, so it fits the
OpenRouter default whole and is cut at Ollama's. There is no per-request time limit: the work runs in a
thread that cannot be stopped, and each LLM call has its own (`LLM_TIMEOUT`).

## Partial results

There are none: a 200 carries everything that was asked for, or the call fails. Read these before using the
result:

- `kinds` lists each kind asked for, and each one ran (`ok`): a kind that cannot run here fails the call (501).
- `limits_applied` lists the sampling and splitting the result rests on.
- Every line the quality filter kept has its `enrichment` item. `controlled.outcome` tells `empty` (asked,
  nothing found) from `not-asked`.

## Known limits

- **Forced labels.** The enum keeps `teater_category` inside the vocabulary, not on topic. A model that
  starts a word that is no term is finished as a term sharing its start: `zvonice` (a bell tower) for
  Bell Beaker vessels, `Pentelikon` (a mountain) for *peníz* (a coin). The prompt rules and the accepted composite
  halves reduce it. In the third round of research runs (`data_samples/KW_PER_DOC_LLM_R3_*` on the
  [`research` branch](https://github.com/ufal/atrium-keyword-extract/tree/research/data_samples)), Qwen3.8-27B had none
  left, while the Qwen3.6 models still gave `zvonice` and `prahory`. With OpenRouter and Ollama the reply is checked
  after it arrives, so only a provider that decodes under the schema can be forced; `llm_run.py` always decodes
  under it.
- **`confidence_score` is not calibrated.** Most lines get one of two values (0.95, 0.85): do not rank or
  filter on it.
- **Research output.** No category has been checked against a reviewed answer yet
  (the gold workbook on the `research` branch has no `gold_category`). Treat the categories as suggestions
  ([atrium-keyword-extract#2](https://github.com/ufal/atrium-keyword-extract/issues/2)).
- **The KeyBERT model is fetched at startup** into `HF_HOME`, not shipped in the image: see
  [Configuration](#configuration-environment). Until it is loaded the service answers nothing, so a slow first
  download can outlast the image's health check (180 s); fill the cache volume first.

## Configuration (environment)

| Variable                       | Default                                | Meaning                                                                                                                                                                                                    |
|--------------------------------|----------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `PORT`                         | `8000`                                 | port the service **binds**, and the one `service/healthcheck.py` probes                                                                                                                                    |
| `HOST`                         | `0.0.0.0`                              | bind address; see the note below                                                                                                                                                                           |
| `GRACEFUL_SHUTDOWN_S`          | `20`                                   | seconds uvicorn waits for in-flight requests on shutdown                                                                                                                                                   |
| `RELOAD`                       | `false`                                | filesystem auto-reload — development only                                                                                                                                                                  |
| `LOG_LEVEL`                    | `INFO`                                 | root logger level for the `python -m service.api` start path                                                                                                                                               |
| `ALLOWED_ORIGINS`              | `*`                                    | CORS origins                                                                                                                                                                                               |
| `DEFAULT_KW_METHOD`            | `keybert`                              | default statistical method                                                                                                                                                                                 |
| `LLM_BACKEND`                  | `openrouter`                           | the controlled kind's backend: `openrouter` or `ollama`                                                                                                                                                    |
| `LLM_CONFIG`                   | `llm_config.txt`                       | config file for what the environment does not set: the `PROMPT_*` flags, `VOCAB_PATH`, `EMIT_CATEGORY_IDS`, the line filter, `ACCEPT_COMPOSITE_HALVES` and `COMPOSITE_HALVES_PATH`                         |
| `OPENROUTER_API_KEY`           | —                                      | **secret**, required for the controlled kind with `openrouter`                                                                                                                                             |
| `OPENROUTER_MODEL`             | —                                      | required with it — an OpenRouter model id                                                                                                                                                                  |
| `OLLAMA_HOST`                  | `http://localhost:11434`               | the Ollama server (compose supplies the host's: `http://host.docker.internal:11434`)                                                                                                                       |
| `OLLAMA_MODEL`                 | —                                      | required for the controlled kind with `ollama` — an Ollama model tag                                                                                                                                       |
| `VOCAB_PATH`                   | `data_samples/vocab/union_nested.json` | the built vocabulary (and, beside it, the flat files that resolve `entities[].pid`)                                                                                                                        |
| `ATRIUM_PARADATA_JOB_ON_RERUN` | `replace`                              | a re-run of a step on the same inputs in a `paradata_job`: `keep` the earlier run, `fail` with 409                                                                                                         |
| `HF_HOME`                      | `/cache/huggingface` (image)           | the KeyBERT model's cache: fetched from huggingface.co at startup, not in the image. Mount a volume (compose: `hf-cache`); without egress, fill it once elsewhere, or `keybert` answers 500 (`yake` works) |

Every limit — `MAX_UPLOAD_MB`, `MAX_DOCUMENT_WORDS`, `MAX_KEYWORDS`, `MAX_CONCURRENT_REQUESTS`, the
KeyBERT chunk settings and the LLM settings — is listed under [Limits](#limits).

`PORT` and `HOST` are read by `service/api.py`'s `__main__` block, which is what the `api` image's
`ENTRYPOINT` (`python -m service.api`) runs.

> **Note:** `HOST=127.0.0.1` yields a container that reports **healthy** and serves nobody.
> `service/healthcheck.py` always probes loopback by design and never reads `HOST`, so a loopback bind
> passes every probe while being unreachable from outside the container.

## How it works

The record's lines are joined per page and per document (`Trash` and `Empty` lines left out). One call runs the chosen method over the document and, with `per_page`, over each page —
KeyBERT in one batch — in a worker thread, inside one of `MAX_CONCURRENT_REQUESTS` slots. The batch CLI
(`keywords.py`) reads the same inputs with the same code (`kw_inputs.py`) and runs the same methods. What only one of
them does: [the command line and the service](../docs/usage.md#the-command-line-and-the-service).

The KeyBERT model is loaded at startup when it is the default, so the first request does not pay for it; the port
opens only after that. A model that does not load does not stop the service: the first request that needs it answers
500 with the cause.

The controlled kind is built once at startup when `LLM_BACKEND` and its model are configured. The vocabulary is
loaded, the prompt rendered and the JSON schema built, and the backend's chat function bound (`llm_client_shared.py`
with `openrouter_client.py` or `ollama_client.py`, the clients the batch runs use). A request then makes one call per
qualifying line, in the same slot as its statistical kind. Each call is bounded by `LLM_TIMEOUT` and retried
`LLM_MAX_RETRIES` times, and a long record takes as many calls as it has lines. The image carries no model: the weights
stay in the inference service. To run the controlled kind on a model's own weights, on GPUs, without an inference
service, use the batch runner `llm_run.py` (the `llm` image, built locally): it sends the same prompt and writes the
same `enrichment` block into the record ([usage](../docs/usage.md#controlled-keywords-on-local-weights-gpu)).

## Shutdown behaviour

The `api` image declares `HEALTHCHECK` (shallow `GET /health`, via the vendored `service/healthcheck.py`)
and `STOPSIGNAL SIGTERM`, and sets `ENV GRACEFUL_SHUTDOWN_S=20`, which `service/api.py`'s `__main__` block
passes to uvicorn as `timeout_graceful_shutdown`.

On `SIGTERM` the service flips `GET /ready` to **503** immediately, so an orchestrator stops routing new
requests here. `GET /health` deliberately stays 200: a liveness probe that failed mid-shutdown would get the
container killed before it finished draining. Uvicorn then drains in-flight HTTP requests, for up to 20 s.

Every request is synchronous, so there is no background work to wait for. A controlled-kind request over a long
record can outlast the drain, so give such a deployment a longer `GRACEFUL_SHUTDOWN_S` and grace period.

The container exits **143** (128 + SIGTERM) after a clean shutdown, not 0: uvicorn re-raises the captured signal on
purpose, so a supervisor sees the real cause. That is a normal stop, not a crash. The hub's `docs/k8s_deployment.md`
has the full grace-period budget and the Kubernetes probe contract.

## OpenAPI (the typed contract)

The service's OpenAPI document is committed as [`service/openapi.json`](openapi.json) and attached to every release as
`openapi.json` with its `openapi.json.sha256`. It is what a client is generated from. Every request and response field
is typed: the response as `ExtractResponse`, the returned record as `AtriumDocument`, and `paradata` as the
`CreateAction`. Every error response is the body above, and the registered `reason` codes are listed in
`x-atrium-reason-codes`. `GET /info` reports `openapi_sha256`, the digest of the spec the running image serves. It
equals the release's `openapi.json.sha256` for an image built from that tag.

- **After an API change**, regenerate and commit it:
  `python atrium_openapi.py export --app service.api:app --out service/openapi.json`.
  `tests/test_openapi_contract.py` fails while it is stale, and when any setting (`DEFAULT_KW_METHOD`, every
  limit) changes it.
- **Compatibility.** Each release compares its spec with the previous release's (`release.yml`,
  `atrium_openapi.py compare` with oasdiff). A breaking change fails the release unless the major version went
  up, and a removed reason code always fails. The spec declares `info.x-atrium-service-previous`
  (`atrium-nlp-enrich`), the id of the service the statistical keywords came from.
- **fastapi and pydantic are pinned** exactly (`service/requirements.txt`, `requirements-test.txt`): the spec is
  generated by them. Bump both by hand and regenerate.

## Tests

```bash
pip install -r requirements.txt -r service/requirements.txt -r requirements-test.txt
pytest -m "not slow"
```

- `tests/test_api_service.py` drives the endpoints in-process. YAKE and the legacy method run for real; KeyBERT is
  stubbed.
- `tests/test_service_document_json.py` drives the controlled kind against a stubbed LLM backend: the record returned,
  the ids, the outcomes, 501 and 502.
- `tests/test_api_contract.py` holds every response, refusals included, to the schema the published spec declares
  for it.

To check a controlled-kind backend end to end in two calls, set the variables from [Start](#start) and run
`ATRIUM_LIVE_BACKEND=1 pytest -rs tests/test_controlled_live.py`. The workflow `.github/workflows/controlled-live.yml`
runs it on pull requests into `test` that touch the controlled kind, and on demand.
