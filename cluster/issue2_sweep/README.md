# The controlled-vocabulary sweep of #2 (ÚFAL cluster)

Runs `llm_run.py` over the AMČR vocabulary alone, TEATER alone and their union, as asked on
[#2](https://github.com/ufal/atrium-keyword-extract/issues/2) on 13 November, for the five models the thread kept
(the R3 re-run of 19 October), and changes one prompt setting at a time against the release defaults. Research only:
nothing here is in an image or a release.

| Runs | Models                                                                                        | Vocabularies                           | Setup                                                                                                                                 |
|------|-----------------------------------------------------------------------------------------------|----------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| 15   | `qwen-3.8-27b-it`, `qwen-3.8-27b-fp8`, `qwen-3.6-35b-moe-fp8`, `qwen-3.6-27b-it`, `qwen3-14b` | `amcr`, `teater`, `union`              | `base`: `llm_config.txt` as released (3 terms a line, `preference`, `facet_sub`, halves on)                                           |
| 60   | the same five                                                                                 | the same three                         | `grpfacet`, `grpflat` (`PROMPT_VOCAB_GROUPING`), `geooff` (`PROMPT_GEO_GUARDRAIL=off`), `halvesoff` (`ACCEPT_COMPOSITE_HALVES=false`) |
| 1    | `eurollm-22b-it-2512`                                                                         | `amcr` (its 32k window holds no other) | `base`                                                                                                                                |
| 3    | `prelude-9b-sft`                                                                              | all three                              | `base`                                                                                                                                |

`strict` is not a variant: the vocabulary has the geographic branches reinstated, and `llm_run.py` refuses a prompt
that forbids them. TEATER offers 5 of the 80 composite halves, so `halvesoff` changes little there.

## Files

| File             | Runs on                            | Does                                                                                                                                                                                                                         |
|------------------|------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `setup.sh`       | the login node                     | checks the checkout and every prompt, links the inputs (`CTX*.csv` only), writes a config per run, `manifest.tsv` (79) and `manifest_smoke.tsv` (7), fetches missing weights, writes `submit_smoke.sh` and `submit_sweep.sh` |
| `job.sh`         | a GPU node, one array task per run | runs `llm_run.py` for its manifest row; fails on a failed document, an abort marker, a missing import or a vocabulary cut to fit the window                                                                                  |
| `score.sh`       | a CPU node, after the array        | `score_categories.py` over the runs with output, then `sweep_table.py`                                                                                                                                                       |
| `sweep_table.py` | anywhere                           | one row per model × vocabulary × variant, each variant against its `base`, agreement between models                                                                                                                          |

## Commands

From a `research` checkout on the cluster, for example a worktree beside the main clone:

```bash
cd /lnet/work/projects/atrium/GITHUB/atrium-keyword-extract && git fetch origin research
```

```bash
git worktree add --detach ../_wt/atrium-keyword-extract-research origin/research
```

```bash
cd ../_wt/atrium-keyword-extract-research
```

```bash
HF_HOME=<the HF cache of the October runs> HF_TOKEN=<token> PARTITION=<partition> CONSTRAINT=<constraint> bash cluster/issue2_sweep/setup.sh
```

```bash
bash /lnet/work/projects/atrium/ARUP/kwe_issue2_sweep_<date>/submit_smoke.sh
```

After the smoke runs end with `scores_smoke/sweep_table.md` showing 7 complete runs:

```bash
bash /lnet/work/projects/atrium/ARUP/kwe_issue2_sweep_<date>/submit_sweep.sh
```

## Variables

| Variable                              | Default                                                   | Note                                                                                                                 |
|---------------------------------------|-----------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| `HF_HOME`                             | none: required                                            | the cache the GPU nodes read offline                                                                                 |
| `HF_TOKEN`                            | —                                                         | only to fetch the gated EuroLLM; its account must have accepted the model's terms                                    |
| `SAMPLES`                             | `/lnet/work/projects/atrium/ARUP/samples`                 | the line tables; `stats_*.csv` are left out                                                                          |
| `RUN_ROOT`                            | `/lnet/work/projects/atrium/ARUP/kwe_issue2_sweep_<date>` | outside every checkout: the outputs hold AMČR text (atrium-project#16)                                               |
| `VENV`                                | `<GITHUB>/atrium-keyword-extract/venv-ke`                 | needs `torch`, `transformers`, `lm-format-enforcer`, `bitsandbytes`, `accelerate`, and `vllm` for the two FP8 models |
| `PARTITION`, `CONSTRAINT`             | `gpu-ms,gpu-troja`, none                                  | as the October runs had them: 2 GPUs of 24 GB a task                                                                 |
| `SCORE_PARTITION`                     | `cpu-ms,cpu-troja`                                        | the score job                                                                                                        |
| `MAX_PARALLEL`, `TIME`, `MEM`, `CPUS` | `6`, `12:00:00`, `96G`, `8`                               | per array                                                                                                            |
| `NEW_MODELS`                          | `1`                                                       | `0` leaves out EuroLLM and Prelude                                                                                   |
| `DOWNLOAD`                            | `1`                                                       | `0` skips fetching weights                                                                                           |
| `ALLOW_DIRTY`                         | `0`                                                       | `1` runs from a checkout with local changes and records them in `SWEEP_INFO.txt`                                     |
| `SMOKE_DOC`                           | `CTX199405706`                                            | the one-document smoke set                                                                                           |
| `GOLD`                                | —                                                         | given to `submit_sweep.sh` (or `score.sh`), adds the ranked gold of 9 November                                       |

Only `RUN_ROOT/scores` and `RUN_ROOT/scores_smoke` may leave the cluster: they name runs, labels and counts, never a
line's text.
