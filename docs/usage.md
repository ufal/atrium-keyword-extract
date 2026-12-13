# Using keyword-extract

How to install keyword-extract, run the service, run the batch command line for the statistical kind, run the
controlled kind from the command line, and use the Docker images. What each kind does:
[how it works](how-it-works.md).

**On this page:**

- [Set it up](#set-it-up)
- [Run the service](#run-the-service)
- [Extract keywords from a folder](#extract-keywords-from-a-folder), and [which setting wins](#which-setting-wins)
- [Run the controlled kind from the command line](#run-the-controlled-kind-from-the-command-line)
- [Run the Docker images](#run-the-docker-images)
- [The command line and the service](#the-command-line-and-the-service): where they differ

## Set it up

```bash
git clone https://github.com/ufal/atrium-keyword-extract.git
cd atrium-keyword-extract
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt                      # KeyBERT, YAKE, the shared contract
pip install -r service/requirements.txt              # + the service (fastapi, uvicorn)
```

KeyBERT downloads its embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) from the Hugging Face Hub on first
use; set `HF_HOME` to keep the cache. A GPU is used when `torch` finds one. The environment of the service is
[`.env.example`](../.env.example).

## Run the service

[`service/README.md`](../service/README.md) is the reference: the endpoints, the options, the response, the limits,
the errors and the OpenAPI contract. In short:

```bash
python -m service.api                  # PORT / HOST; default 0.0.0.0:8000; leave it running
```

Then, from another terminal, the statistical keywords of a record nlp-enrich wrote:

```bash
curl -s -X POST localhost:8000/extract_keywords \
  -F "document_json=@<doc>.document.json;type=application/json" \
  -F kind=statistical -F method=keybert -F num_keywords=10
```

Both kinds need the controlled one's backend configured when the service starts:

```bash
OPENROUTER_API_KEY=sk-... OPENROUTER_MODEL=openai/gpt-4o-mini python -m service.api   # leave it running
```

```bash
curl -s -X POST localhost:8000/extract_keywords \
  -F "document_json=@<doc>.document.json;type=application/json" -F kind=both
```

## Extract keywords from a folder

> [!NOTE]
> `keywords.py` is the command-line form of the statistical kind, for a whole collection at once. It reads what the
> [service](#run-the-service) reads, with the same code (`kw_inputs.py`): the CoNLL-U and TEITOK files
> [nlp-enrich](https://github.com/ufal/atrium-nlp-enrich) writes, ATRIUM records (`*.document.json`), line tables
> (`.csv`) and plain text (`.txt`). It writes CSV tables and, when asked, the records. Both run the same three methods.

Run `keywords.py` on a directory of such files; other files are passed over.

### Which setting wins

`keywords.py` takes its settings from three places, from the highest priority to the lowest:

1. **Command-line flags** (e.g., `-m yake`, `-w 3`) always override everything else.
2. **`kw_config.txt`** (the `[DEFAULTS]` section) is read automatically if placed next to the script.
3. **Hardcoded fallbacks** are used if no config file or flags are provided.

So once your settings are in `kw_config.txt`, you can simply run:

```bash
python3 keywords.py
```

### Choose a method

| Flag value            | Method                                                   | Dependencies                                | Score semantics                       | Best for                                  |
|-----------------------|----------------------------------------------------------|---------------------------------------------|---------------------------------------|-------------------------------------------|
| `legacy`              | NOUN/PROPN/ADJ lemma frequency, named after KER          | none (stdlib only)                          | raw occurrence count                  | reproducing original ATRIUM results       |
| `yake`                | YAKE — unsupervised statistical, CPU-only (**AGPL-3.0**) | `pip install yake`                          | normalised inverse YAKE score, [0, 1] | fast CPU runs, no model download          |
| `keybert` *(default)* | KeyBERT — embedding-based, GPU-accelerated               | `pip install keybert sentence-transformers` | cosine similarity, [0, 1]             | highest semantic quality, GPU recommended |

You can override any `kw_config.txt` setting via the command line:

```bash
python3 keywords.py -i <input_dir> -m <method> -l <lang> -w <integer> \
                    -n <integer> -d <output_dir> -o <output_file>.csv
```

All available flags:

| Flag | Long form                     | Default in `kw_config.txt`                     | Description                                                                                  |
|------|-------------------------------|------------------------------------------------|----------------------------------------------------------------------------------------------|
| `-i` | `--input_dir`                 | `data_samples/UDP`                             | The folder to read: CoNLL-U, TEITOK, records, line tables, `.txt`                            |
| `-m` | `--method`                    | `keybert`                                      | Backend: `legacy`, `yake`, or `keybert`                                                      |
| `-l` | `--lang`                      | `cs`                                           | Language code for YAKE stopwords (`cs`, `en`, `de`, …). Ignored by `legacy` and `keybert`    |
| `-w` | `--max_words`                 | `3`                                            | Maximum words per keyword phrase (n-gram upper bound)                                        |
| `-n` | `--num_keywords`              | `20`                                           | Number of keywords to extract per document                                                   |
| `-d` | `--per_doc_out_dir`           | `data_samples/KW_PER_DOC_{METHOD}`             | Output directory for per-document CSV files (`{METHOD}`: `L`, `Y` or `KB`)                   |
| `-o` | `--output_file`               | `data_samples/keywords_summary_{method}.csv`   | Master keywords CSV (`{method}`: `l`, `y` or `kb`)                                           |
|      | `--per-page`, `--no-per-page` | *(on)*                                         | Also extract each page's keywords, for inputs with pages (the service's `per_page`, also on) |
| `-p` | `--per_page_out_dir`          | `data_samples/KW_PER_PAGE_{METHOD}`            | Output directory for the per-page CSV files (`page`, `keyword`, `score`)                     |
|      | `--document-json-out-dir`     | *(none)*                                       | Write each document's record with its `keywords` block here, as the service writes it        |
|      | `--document-json-dir`         | *(none)*                                       | Baselines `<doc_id>.document.json` for inputs that are not records themselves                |
|      | `--paradata-dir`              | `PARADATA_DIR`, else `<input_dir>/../paradata` | Where the run's paradata file goes                                                           |
|      | `--keybert-model`             | `paraphrase-multilingual-MiniLM-L12-v2`        | Sentence-Transformer model name (KeyBERT only)                                               |
|      | `--no-mmr`                    | *(False)*                                      | Disable Maximal Marginal Relevance diversification (KeyBERT only)                            |
|      | `--diversity`                 | `0.5`                                          | MMR diversity parameter, 0 = max relevance → 1 = max diversity (KeyBERT only)                |
|      | `--batch_size`                | `16`                                           | Documents per KeyBERT batch (KeyBERT only)                                                   |
|      | `--workers`                   | `0` *(Auto / CPU count)*                       | Parallel worker processes. Auto-forced to 1 for KeyBERT + GPU                                |

Examples:

**YAKE** — Czech, up to 3-word phrases, 20 keywords per document

```bash
python3 keywords.py -i OUTPUT_DIR/UDP -m yake -l cs -w 3 -n 20 \
        -o keywords_summary.csv -d KW_PER_DOC
```

**KeyBERT** — multilingual model, GPU-accelerated (the default)

```bash
python3 keywords.py -i OUTPUT_DIR/UDP -m keybert -w 3 -n 20 \
        --keybert-model paraphrase-multilingual-MiniLM-L12-v2 \
        -o keywords_summary.csv -d KW_PER_DOC
```

**Legacy (KER)** — (English/Czech) the original ATRIUM lemma-frequency approach, no extra dependencies. It is named
after ÚFAL's KER but, unlike KER, does not weight lemmas by IDF ([licences](reference/licences.md#licences))

```bash
python3 keywords.py -i OUTPUT_DIR/UDP -m legacy -n 20 \
        -o keywords_summary.csv -d KW_PER_DOC
```

**The record** — per-page keywords into the records, as the service writes them:

```bash
python3 keywords.py -i records/ -m yake --per-page --document-json-out-dir records_kw/
```

> [!WARNING]
> For **KeyBERT with a GPU**, the script automatically forces `--workers 1` to
> prevent competing CUDA context initialisation across subprocesses.  On CPU,
> any worker count is safe.

## Run the controlled kind from the command line

The three paths and what they read and write are in [how it works](how-it-works.md#the-controlled-kind-and-the-vocabulary).

```bash
pip install -r requirements_remote.txt
export OPENROUTER_API_KEY=sk-...
python openrouter_client.py --input <doc>.document.json --model openai/gpt-4o-mini \
  --document-json-out <doc>.kw.document.json
python ollama_client.py --input data_samples/DOC_LINE_CATEG --model qwen2.5:14b
```

With either client, a document whose inference failed in part writes nothing: a line that failed, or, for a whole
`.md` or `.txt` document, an item of the reply that had to be dropped because its category is not in the vocabulary.
The run then exits 1, and its paradata say `failed`. So does a run with `--document-json-out` that has no record to
hand back.

### Controlled keywords on local weights (GPU)

`llm_run.py` runs the model itself, from its weights, on the GPUs of the machine. No inference service and no API key
are needed: use it where the documents must not leave the machine, or where no OpenRouter account or Ollama server is
available. It sends the same prompt and writes the same results and record as the two clients; only the decoding
differs: the answer is held to the vocabulary's labels while the model writes it, through vLLM's structured outputs
or lm-format-enforcer.

```bash
pip install -r requirements.txt -r requirements_llm.txt   # vLLM brings its own torch pin
$EDITOR llm_config.txt         # MODEL_KEY (from the model registry in llm_utils.py)
python llm_run.py --download   # where huggingface.co is reachable: MODEL_KEY into the HF cache
python llm_run.py --input records/ --document-json-dir records/       # a folder of records, in place
python llm_run.py --input <doc>.document.json --document-json-out <doc>.kw.document.json
```

- **Inputs:** a record (`*.document.json`), a line table (CSV) or a TEITOK file (`*.teitok.xml`), one file or a folder
  (`--input`, else `INPUT_DIR`). The lines are read, filtered and framed by the same code as in the service
  (`llm_client_shared.read_input_rows`); a record's `categ` is taken as it is. The whole-document mode of the clients
  (`.md`, `.txt`) has no local path.
- **Outputs:** `<OUTPUT_DIR>_<model>/<doc_id>_enriched.json` per document (`--output-dir` to change it), and with
  `--document-json-dir` (or `--document-json`/`--document-json-out` for one file) the record with keyword-extract's
  `enrichment` block, written by the clients' writer (`llm_client_shared.write_document_record`); other tools' blocks
  pass through. A document whose output already exists is skipped, so a stopped job resumes.
- **Failures:** a document with a line the model did not answer in the vocabulary writes nothing, no record included,
  and gets `<doc_id>_enriched.abort.json` after ten consecutive errors. The run exits 1, and its paradata say
  `failed`. An input it cannot read, or a one-file record option given several inputs, stops the run before the model
  loads.
- **Paradata:** a record in `PARADATA_DIR`, as for the clients: `config` holds the settings of `llm_config.txt` (with
  `MODEL_KEY` and the inference settings), the vocabulary build and the prompt's settings, never a file or a folder or
  a token; the files read and written are entries by name and SHA-512. `ATRIUM_PARADATA_JOB` adds the run to a job
  crate, as for `keywords.py`.

A GPU node without internet access (`HF_HUB_OFFLINE=1`) loads a model only from the Hugging Face cache. Fetch it first
on a machine that has access, into the same `HF_HOME`; `--download KEY ...` takes several keys. The download fetches
what a run reads (configs, tokenizer, weights; not README or LICENSE) and skips files already cached. A run whose model
files are not all cached stops before loading and names what is missing.

The whole prompt is about 58k tokens. A model served with a smaller window sees only a prefix of the vocabulary, and
the paradata record it as `sampled`, with how many terms were left out. A line whose prompt is still over the window
is sent with fewer neighbouring lines as context (`llm_context_window`, `split`); a line that does not fit even alone
fails its document. The large vLLM models do this at their default `MAX_MODEL_LEN` of 16384. To keep the run fast and
within memory:

- vLLM computes the prompt's shared part once and reuses it (prefix caching). So does `BACKEND=transformers` with
  `REUSE_PROMPT_CACHE=true`; without it, every line reads the whole prompt again.
- `PREFILL_CHUNK_SIZE` keeps the transformers prefill within a 24 GB card.
- Hybrid models (Qwen3.5, Qwen3.6) need `flash-linear-attention`, which `requirements_llm.txt` lists.

Which model to run is a choice, not a result: the controlled kind is not evaluated yet
([atrium-keyword-extract#2](https://github.com/ufal/atrium-keyword-extract/issues/2)). The comparison of 22 models made
with this runner, and its `--vocab` option over three vocabularies, are on the
[`research` branch](https://github.com/ufal/atrium-keyword-extract/tree/research/data_samples).

## Run the Docker images

The Dockerfile has three targets. A release publishes the first two; the `llm` image is built locally:

| Target | Image                                     | What it is                                                          |
|--------|-------------------------------------------|---------------------------------------------------------------------|
| `api`  | `ghcr.io/ufal/atrium-keyword-extract-api` | the service, both kinds — **the production image** (no LLM weights) |
| `base` | `ghcr.io/ufal/atrium-keyword-extract`     | the batch CLI (`keywords.py`)                                       |
| `llm`  | `atrium-keyword-extract-llm:local`        | `llm_run.py`, the controlled kind on local weights, GPU             |

The batch image passes its arguments to `keywords.py` (`docker run IMAGE -i /data/UDP -m yake`). Its entry point,
the hub-canonical `container_entrypoint.py`, names `keywords.py` by its absolute path: a first argument that names a
shell or Python runs that program instead (`docker run IMAGE /bin/sh job.sh`), so a job script can run in the image.
Only those interpreters run, so an input folder that happens to be called `sh`
is still a folder; the `llm` image does the same for `llm_run.py`.

```bash
docker compose --profile api up                       # the service on :8000
docker compose run --rm kw -i /data/UDP -m yake       # the batch CLI
docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml --profile llm run --rm kw-llm \
  llm_config.txt --input /data/records --document-json-dir /data/records   # local weights, GPU
```

The `llm` image carries no sample inputs, and whatever it writes outside `/data` goes with the container: point
`PARADATA_DIR` (and `INPUT_DIR`, `OUTPUT_DIR` if you use them) under `/data` in the `llm_config.txt` the compose file
mounts. `llm-image.yml`, run by hand, checks that the target still builds; no workflow publishes it.

## The command line and the service

`keywords.py` and `POST /extract_keywords` read every input through [kw_inputs.py](../kw_inputs.py). They run the same
methods (`keywords.extract_from_texts`) and write the record's `keywords` block through the same writer
(`llm_client_shared.write_document_record`). So the same input gives the same keywords, per document and per page,
and the same components in the paradata; [tests/test_cli_service_parity.py](../tests/test_cli_service_parity.py)
checks this. Both take their defaults from `kw_config.txt`: `METHOD` and `NUM_KEYWORDS` (the service's
`DEFAULT_KW_METHOD` setting overrides its method), and the KeyBERT model, `MAX_WORDS`, MMR and diversity. Where they
differ:

| What                         | Command line                                                              | Service                                                           | Why they differ                                                                                              |
|------------------------------|---------------------------------------------------------------------------|-------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| How much per run             | a folder                                                                  | one document per request                                          | the service is stateless                                                                                     |
| The record                   | `*.document.json` in the folder; `--document-json-out-dir`                | `document_json`                                                   |                                                                                                              |
| CoNLL-U, TEITOK, CSV, `.txt` | files in the folder                                                       | the `file` part (with `document_json`, the record gets the block) |                                                                                                              |
| Lines as JSON                | none; write them to a `.txt`                                              | `POST /extract_keywords_text`                                     | an HTTP convenience                                                                                          |
| Per page                     | `--per-page` (on by default; `--no-per-page`)                             | `per_page` (on by default)                                        | the same                                                                                                     |
| Pages of a CoNLL-U file      | none                                                                      | none                                                              | CoNLL-U carries no pages: send the record or the TEITOK file                                                 |
| KER without lemmas           | the document fails: no row, no record, listed as skipped; the run exits 1 | 422, the same message                                             | the same: an empty block would read as "no keywords" (D13)                                                   |
| A document with no text      | the document fails, as above                                              | 422                                                               | the same                                                                                                     |
| A file that cannot be read   | the document fails, as above (a CoNLL-U, text or CSV file not in UTF-8)   | 422                                                               | the same: their bad bytes used to be dropped or replaced without a word                                      |
| A CSV that cannot be written | the document fails, as above, and none of its CSV files is kept           | —                                                                 | the service writes no tables                                                                                 |
| A method that fails          | the documents of its batch fail, as above                                 | 500, naming the method and the cause                              | the same: before #84 the error gave an empty list and a warning (D13)                                        |
| Language                     | `-l`: any language YAKE has stop words for                                | `lang`: `cs` only                                                 | the service takes Czech only                                                                                 |
| KeyBERT and YAKE settings    | `-w`, `--keybert-model`, `--no-mmr`, `--diversity`, `--batch_size`        | `kw_config.txt` in the image                                      | deployment settings, not request fields                                                                      |
| Limits                       | none                                                                      | `MAX_DOCUMENT_WORDS` (413), `MAX_KEYWORDS` (422), `MAX_UPLOAD_MB` | the service bounds what one request may cost                                                                 |
| The controlled kind          | `openrouter_client.py`, `ollama_client.py`; `llm_run.py` on a GPU         | `kind=controlled\|both`                                           | the LLM backend is configured per deployment in the service                                                  |
| Outputs                      | CSV tables, the records                                                   | JSON, with the record                                             |                                                                                                              |
| Paradata                     | a file in `--paradata-dir` (program `keyword-extract`)                    | the response's `paradata`, a `CreateAction`                       | the service keeps no files; the same settings in `config` and `parameters` (`keywords.statistical_settings`) |

A run in which a document failed exits 1, and its paradata say `failed`.

KER (`legacy`) counts lemmas, and where they come from depends on the input. CoNLL-U and TEITOK give every noun's,
proper noun's and adjective's lemma. A record gives one lemma per line at most: `lines[].lemma`, which nlp-enrich
sets to the lemma of the line's head word, counted when its `upos` is a noun, a proper noun or an adjective. So KER
counts fewer lemmas in a record than in the CoNLL-U or TEITOK file of the same document. A CSV or a `.txt` gives
none. The pages' lemmas come from a record only.
