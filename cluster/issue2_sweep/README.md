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

| File             | Runs on                            | Does                                                                                                                                                                                                                                     |
|------------------|------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `setup.sh`       | the login node                     | checks the checkout, the caches and every prompt, links the inputs (`CTX*.csv` only), writes a config per run, `manifest.tsv` (79) and `manifest_smoke.tsv` (7), fetches missing weights, writes `submit_smoke.sh` and `submit_sweep.sh` |
| `job.sh`         | a GPU node, one array task per run | checks the node's GPUs, then runs `llm_run.py` for its manifest row; fails on a failed document, an abort marker, a missing import or a vocabulary cut to fit the window; writes how it ended to `status/<run>.json`                     |
| `score.sh`       | a CPU node, after the array        | `score_categories.py` over the runs with output, then `sweep_table.py`                                                                                                                                                                   |
| `sweep_table.py` | anywhere                           | one row per model × vocabulary × variant, each variant against its `base`, agreement between models, and `rerun_tasks.txt`                                                                                                               |
| `cache_env.sh`   | sourced by `setup.sh` and `job.sh` | every cache under `CACHE_ROOT`, never `$HOME`                                                                                                                                                                                            |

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
HF_TOKEN=<token> bash cluster/issue2_sweep/setup.sh
```

```bash
bash /lnet/work/projects/atrium/ARUP/kwe_issue2_sweep_<date>/submit_smoke.sh
```

After the smoke runs end with `scores_smoke/sweep_table.md` showing 7 complete runs:

```bash
bash /lnet/work/projects/atrium/ARUP/kwe_issue2_sweep_<date>/submit_sweep.sh
```

## Re-running what failed

`score.sh` writes `scores/rerun_tasks.txt`: the task numbers of the runs that are not complete (no output, an abort
marker, missing lines, a task cancelled or out of time). Re-run `setup.sh` with `RUN_ROOT` set to the same folder, then
submit just those; a run's documents with output are skipped, and an earlier attempt's abort markers are moved to
`logs/aborts/`:

```bash
cd /lnet/work/projects/atrium/ARUP/kwe_issue2_sweep_<date> && ARRAY=$(cat scores/rerun_tasks.txt) bash submit_sweep.sh
```

`job.sh` records how each task ended in `status/<run>.json`. A run whose only failures are the model's own unreadable
answers (`model_failed`: a line's generation ran to the token cap and its JSON never closed, so `llm_run.py` wrote
nothing for that document) is not listed: decoding is greedy, and a re-run gives the same answer. `sweep_table.md`
names it under "Runs not re-run" with the document it lost; its other documents are scored.

## GPUs and nodes

A task takes 2 GPUs of compute capability 8.0, 8.6 or 8.9 (`CONSTRAINT=gpu_cc8.0|gpu_cc8.6|gpu_cc8.9`: A30, A100, A40,
L40, RTX 3090), the kernels and bitsandbytes build the models need. `sinfo -p gpu-troja,gpu-ms -o "%N %f"` lists each
node's features, to narrow it by memory too.

Before the model loads, `job.sh` checks the node, in 5 minutes at most:
- torch sees the GPUs Slurm gave the task, each with `MIN_GPU_GB` or more;
- a copy between the two GPUs finishes in seconds;
- a bitsandbytes model can quantize on the GPU.

A node that fails names itself in the log. Leave it out with `EXCLUDE=<node>` in `setup.sh`. By default `dll-4gpu3` and
`tdll-3gpu1` are left out: on 16-17 December the first loaded bitsandbytes' CPU-only build and showed vLLM one GPU of
two, and on the second the two GPUs crawled (about 5,400 s a line) and vLLM's ranks timed out. The jobs set
`GLOO_SOCKET_IFNAME` and `NCCL_SOCKET_IFNAME` to `lo`: the two ranks of a vLLM engine talk on one node. The pending tasks
of an array already submitted take new exclusions with `scontrol update JobId=<array job> ExcNodeList=<nodes>`.

## Variables

| Variable                              | Default                                                   | Note                                                                                                                                              |
|---------------------------------------|-----------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| `CACHE_ROOT`                          | `/lnet/work/projects/atrium/cache`                        | every cache: the weights (`hub/`), Triton, Inductor, vLLM, FlashInfer, CUDA, XDG (`cache_env.sh`); never under `$HOME`, whose quota a sweep fills |
| `HF_HOME`                             | `CACHE_ROOT`                                              | the weights the GPU nodes read offline; an exported value is kept                                                                                 |
| `HF_TOKEN`                            | —                                                         | only to fetch the gated EuroLLM; its account must have accepted the model's terms                                                                 |
| `SAMPLES`                             | `/lnet/work/projects/atrium/ARUP/samples`                 | the line tables; `stats_*.csv` are left out                                                                                                       |
| `RUN_ROOT`                            | `/lnet/work/projects/atrium/ARUP/kwe_issue2_sweep_<date>` | outside every checkout: the outputs hold AMČR text (atrium-project#16); set it to an earlier folder to continue there                             |
| `VENV`                                | `<GITHUB>/atrium-keyword-extract/venv-ke`                 | needs `torch`, `transformers`, `lm-format-enforcer`, `bitsandbytes`, `accelerate`, and `vllm` for the two FP8 models                              |
| `PARTITION`                           | `gpu-troja,gpu-ms`                                        | 2 GPUs a task                                                                                                                                     |
| `CONSTRAINT`                          | `gpu_cc8.0\|gpu_cc8.6\|gpu_cc8.9`                         | Slurm features; passed to `sbatch` as one argument; `CONSTRAINT=` for none                                                                        |
| `EXCLUDE`                             | `dll-4gpu3,tdll-3gpu1`                                    | nodes to leave out (`sbatch --exclude`); `EXCLUDE=` for none                                                                                      |
| `MIN_GPU_GB`                          | `22`                                                      | the least memory a GPU may have (GiB)                                                                                                             |
| `ARRAY`                               | all tasks                                                 | given to `submit_*.sh`: the tasks to submit, as `--array` takes them                                                                              |
| `SCORE_PARTITION`                     | `cpu-ms,cpu-troja`                                        | the score job                                                                                                                                     |
| `MAX_PARALLEL`, `TIME`, `MEM`, `CPUS` | `6`, `12:00:00`, `96G`, `8`                               | per array                                                                                                                                         |
| `NEW_MODELS`                          | `1`                                                       | `0` leaves out EuroLLM and Prelude                                                                                                                |
| `DOWNLOAD`                            | `1`                                                       | `0` skips fetching weights                                                                                                                        |
| `ALLOW_DIRTY`                         | `0`                                                       | `1` runs from a checkout with local changes and records them in `SWEEP_INFO.txt`                                                                  |
| `SMOKE_DOC`                           | `CTX199405706`                                            | the one-document smoke set                                                                                                                        |
| `GOLD`                                | —                                                         | given to `submit_sweep.sh` (or `score.sh`), adds the ranked gold of 9 November                                                                    |

Only `RUN_ROOT/scores` and `RUN_ROOT/scores_smoke` may leave the cluster: they name runs, labels and counts, never a
line's text.
