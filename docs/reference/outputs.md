# The batch command line: outputs and scores

What `keywords.py` writes, and how to read each method's score. The service's response is described in
[service/README.md](../../service/README.md#json-response).

## Inputs and outputs

* **Input:** a directory of per-document files: CoNLL-U (nlp-enrich's `UDP/`), `*.teitok.xml`, ATRIUM records
  (`*.document.json`), line tables (`.csv`) or plain text (`.txt`), read by `kw_inputs.py` as the service reads them.
  A `.txt` or `.csv` that is not UTF-8 fails its document.
* **Output 1:** Master table with keywords per document (e.g., `keywords_summary.csv`).
* **Output 2:** Per-document CSV files (e.g., `KW_PER_DOC/`).
* **Output 3** (`--per-page`): per-document CSV files of the pages' keywords, `page`, `keyword`, `score`
  (e.g., `KW_PER_PAGE_Y/`), for inputs with pages.
* **Output 4** (`--document-json-out-dir`): each document's record with its `keywords` block (`document`, `pages`;
  each keyword with its `score`, `method` and `rank`), as `POST /extract_keywords` returns it. The record (schema 2.0)
  carries no run data.
* **Paradata:** `<run_id>-<8 hex>_keyword-extract.json` in `--paradata-dir` (named `nlp-enrich` before v1.5.0-beta). Schema
  3.0: each record read is an input and each record written an output (`atrium/document-json`, by SHA-512), with the
  blocks and fields written. Its `config` holds the command line's settings only; the documents read and outputs 1-3
  written are `inputs`/`outputs` entries by file name and SHA-512, `stored: false` (atrium-project#84 decision 1). A
  record read is the distribution `atrium/document-json`, named once by its SHA-512, never also as a file. With
  `ATRIUM_PARADATA_JOB` set, the run is also added to keyword-extract's block of that job crate.

```
KW_PER_DOC/
├── <docname1>_keywords.csv
├── <docname2>_keywords.csv
└── ...
```

Each per-document file contains two columns — **keyword** and **score** — sorted
by score in descending order.  The master summary uses the same column structure
as the original pipeline (`document_id`, `kw-1`, `score-1`, `kw-2`, `score-2`, …).

## Score interpretation by backend

**`legacy`** — raw lemma count; higher = more frequent in the document. Examples in directory: [KW_PER_DOC_L](../../data_samples/KW_PER_DOC_L) and summary file
[keywords_summary_l.csv](../../data_samples/keywords_summary_l.csv).

| Score range | Interpretation                                           |
|-------------|----------------------------------------------------------|
| 1–5         | Common functional nouns, low informativeness             |
| 5–20        | Topic-representative vocabulary                          |
| > 20        | Dominant terms, likely named entities or domain headings |

**`yake`** — normalised inverse YAKE score, [0, 1] per document. Examples in directory: [KW_PER_DOC_Y](../../data_samples/KW_PER_DOC_Y) and summary file
[keywords_summary_y.csv](../../data_samples/keywords_summary_y.csv).

| Score range | Semantic category | Interpretation                               |
|-------------|-------------------|----------------------------------------------|
| 0.0–0.2     | Noise floor       | Common words, low local relevance            |
| 0.2–0.6     | Context layer     | General vocabulary defining the broad topic  |
| 0.6–0.9     | Topic layer       | Specific nouns and verbs central to the text |
| 0.9–1.0     | Entity layer      | Rare terms, neologisms, named entities       |

**`keybert`** — cosine similarity to document centroid, [0, 1]. Examples in directory: [KW_PER_DOC_KB](../../data_samples/KW_PER_DOC_KB) and summary file
[keywords_summary_kb.csv](../../data_samples/keywords_summary_kb.csv).

| Score range | Interpretation                   |
|-------------|----------------------------------|
| < 0.3       | Weakly related phrases           |
| 0.3–0.6     | Contextually relevant terms      |
| > 0.6       | Highly representative keyphrases |
