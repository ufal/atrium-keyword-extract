# Sample inputs and outputs

> Every document here is invented: `CTX000000001`–`3`, the report of the made-up site Hradiště u Horní Mezí that the
> other ATRIUM tools use too. No AMČR document is shipped
> ([atrium-project#16](https://github.com/ufal/atrium-project/issues/16)).

| Folder or file                                     | What it holds                                                                                                                 |
|----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| `RECORD/`                                          | the ATRIUM document record of `CTX000000003` with nlp-enrich's lemmas, the pipeline's input to this tool                      |
| `UDP/`                                             | nlp-enrich's CoNLL-U (`<doc>.conllu`) and line tables (`<doc>.rows.tsv`) of the three documents                               |
| `DOC_LINE_CATEG/`                                  | ocr-postprocess's line tables of the same documents (`<doc>.csv`), read as plain text                                         |
| `KW_PER_DOC_Y/`, `KW_PER_DOC_KB/`, `KW_PER_DOC_L/` | statistical keywords per document with YAKE, KeyBERT and the legacy method                                                    |
| `keywords_summary_y.csv`, `_kb.csv`, `_l.csv`      | the same keywords, one row per document                                                                                       |
| `paradata/`                                        | the paradata 3.0 files of the three runs over `UDP/` that made these keyword tables, one per method                           |
| `KW_PER_DOC_LLM_*/`                                | the controlled kind's research runs, one folder per language model (`<doc>_enriched.json`)                                    |
| `taxonomy_config.json`, `taxonomy_overrides.json`  | how the vocabulary is nested into a tree                                                                                      |
| `vocab/`                                           | the AMČR and TEATER vocabularies (flat lists, nested trees, SKOS) and the build's review sheets ([RUNBOOK](vocab/RUNBOOK.md)) |

**On the `research` branch** since 2.1.0-beta: the 22 GPU model runs `KW_PER_DOC_LLM_*` (`llm_run.py`'s keywords per
document), the vocabulary review and corpus sheets with the two decision packages in `vocab/`, and
`vocab/dedup_candidates.csv` ([`data_samples/` there](https://github.com/ufal/atrium-keyword-extract/tree/research/data_samples)).

The record in `RECORD/` is the synthetic one-page document the hub's end-to-end test runs, as nlp-enrich writes it.
Extract its keywords with the service started as in the [README](../README.md#quick-start):

```bash
curl --fail-with-body -sS -X POST localhost:8000/extract_keywords \
  -F "document_json=@data_samples/RECORD/CTX000000003.document.json;type=application/json" \
  -F kind=statistical -F method=yake
```

## Licences

- **The vocabularies are CC0 1.0** ([vocab/LICENSE](vocab/LICENSE)): the AMČR and TEATER flat lists, the nested
  trees, `union.skos.ttl` and their `*.meta.json` sidecars. AMČR, their rights holder, stated it for both
  ([atrium-project#6](https://github.com/ufal/atrium-project/issues/6#issuecomment-5867861653)).
- **Everything else here is CC BY-NC 4.0** ([LICENSE](LICENSE)): the invented documents, the keywords made from them,
  the taxonomy files, and the vocabulary build's audits, review sheets and corpus evidence.
