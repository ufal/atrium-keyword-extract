#!/usr/bin/env bash
#SBATCH -J kwe-i2-sweep
#SBATCH --gres=gpu:2
# =============================================================================
# atrium-keyword-extract#2 — controlled-vocabulary sweep: ONE RUN PER ARRAY TASK
# =============================================================================
# Submitted by RUN_ROOT/submit_smoke.sh or RUN_ROOT/submit_sweep.sh (written by setup.sh
# beside this script), which pass the partition, memory, time and these variables: RUN_ROOT,
# WT (the research checkout), VENV, CACHE_ROOT, HF_HOME, MANIFEST.
#
# Task N runs manifest row N: llm_run.py with the row's config and vocabulary, into the row's
# output folder, with every cache under CACHE_ROOT (cache_env.sh). The task fails, so that the
# run is not scored as a result, when:
#   - a cache would land under $HOME, or cannot be written;
#   - the node's GPUs fail the check below: torch sees fewer GPUs than Slurm gave the task, or
#     bitsandbytes cannot quantize on the GPU (its CPU-only build loaded). The message names
#     the node, to leave out with EXCLUDE= in setup.sh;
#   - the venv lacks what the model's backend imports;
#   - llm_run.py exits non-zero (a document failed: llm_run.py writes nothing for it);
#   - the vocabulary was cut to fit the window ("exceeds budget" / "Truncated to"): the run
#     would compare a partial vocabulary with whole ones;
#   - a document left an abort marker (*.abort.json).
# Resubmitting the same task is safe: llm_run.py skips documents whose output exists, and the
# abort markers of an earlier attempt are moved to RUN_ROOT/logs/aborts/ before the run.
# =============================================================================
set -euo pipefail

: "${RUN_ROOT:?}" "${WT:?}" "${VENV:?}"
MANIFEST=${MANIFEST:-$RUN_ROOT/manifest.tsv}
TASK=${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}
JOB=${SLURM_ARRAY_JOB_ID:-local}

die() { echo "[job] ERROR: $*" >&2; exit 1; }

row=$(awk -F'\t' -v i="$TASK" 'NR > 1 && $1 == i' "$MANIFEST")
[ -n "$row" ] || die "no row $TASK in $MANIFEST"
IFS=$'\t' read -r _idx run model vocab variant cfg outdir indir <<<"$row"

# shellcheck source=cluster/issue2_sweep/cache_env.sh
source "$WT/cluster/issue2_sweep/cache_env.sh"
check_cache_env || die "the caches are not usable (cache_env.sh)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# shellcheck disable=SC1091  # the venv is the cluster's
source "$VENV/bin/activate"
cd "$WT"

echo "[job] task $TASK: $run"
echo "[job]   model=$model vocab=$vocab variant=$variant"
echo "[job]   config=$cfg"
echo "[job]   input=$indir -> $outdir"
echo "[job]   research $(git rev-parse --short HEAD) on $(hostname), job ${JOB}_$TASK"
echo "[job]   caches under $CACHE_ROOT (HF_HOME=$HF_HOME)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# What this model's backend needs, and whether this node's GPUs serve it, before the model loads.
python - "$model" "${SLURM_GPUS_ON_NODE:-2}" <<'PY' || die "the GPU or venv check failed on $(hostname) (above); rerun elsewhere with EXCLUDE=$(hostname)"
import importlib, os, socket, sys
import llm_utils
model, want = sys.argv[1], int(sys.argv[2])
infer, _ = llm_utils.get_inference_defaults(model, {})
spec = llm_utils.MODEL_REGISTRY[model]
backend = infer["BACKEND"]
mods = ["torch", "transformers", "lmformatenforcer"] + (["vllm"] if backend == "vllm" else ["bitsandbytes", "accelerate"])
for name in mods:
    mod = importlib.import_module(name)
    print(f"[job]   {name} {getattr(mod, '__version__', '?')}")
print(f"[job]   backend {backend}")
import torch
host = socket.gethostname()
print(f"[job]   CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}, torch CUDA {torch.version.cuda}")
seen = torch.cuda.device_count() if torch.cuda.is_available() else 0
if seen < want:
    sys.exit(f"[job] {host}: torch sees {seen} GPU(s), Slurm gave this task {want}")
print(f"[job]   torch sees {seen} GPU(s)")
if backend == "transformers" and spec.get("load_in_4bit"):
    import bitsandbytes.functional as bnbf
    try:
        bnbf.quantize_4bit(torch.zeros(4096, dtype=torch.bfloat16, device="cuda:0"), quant_type="nf4")
    except Exception as exc:  # the CPU-only build: "not available in CPU-only version of bitsandbytes"
        sys.exit(f"[job] {host}: bitsandbytes cannot quantize on the GPU: {exc}")
    print("[job]   bitsandbytes quantizes on the GPU")
PY

mkdir -p "$outdir" "$RUN_ROOT/logs"
# An earlier attempt's abort markers would fail this one below: keep them as its record.
shopt -s nullglob
stale=("$outdir"/*.abort.json)
shopt -u nullglob
if [ "${#stale[@]}" -gt 0 ]; then
    keep="$RUN_ROOT/logs/aborts/$run.before_${JOB}_$TASK"
    mkdir -p "$keep" && mv "${stale[@]}" "$keep/"
    echo "[job]   ${#stale[@]} abort marker(s) of an earlier attempt moved to $keep"
fi

log="$RUN_ROOT/logs/$run.${JOB}_$TASK.llm_run.log"
set +e
python llm_run.py "$cfg" --vocab "$vocab" --input "$indir" --output-dir "$outdir" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
set -e

if grep -qE "exceeds budget|Truncated to [0-9]+ terms" "$log"; then
    die "$run: the vocabulary was cut to fit the window (see $log); not a valid run"
fi
shopt -s nullglob
aborts=("$outdir"/*.abort.json)
shopt -u nullglob
[ "${#aborts[@]}" -eq 0 ] || die "$run: abort marker(s) ${aborts[*]}"
[ "$status" -eq 0 ] || die "$run: llm_run.py exited $status (see $log)"
echo "[job] $run done: $(find "$outdir" -maxdepth 1 -name '*_enriched.json' | wc -l) documents written"
