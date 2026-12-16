#!/usr/bin/env bash
#SBATCH -J kwe-i2-sweep
#SBATCH --gres=gpu:2
# =============================================================================
# atrium-keyword-extract#2 — controlled-vocabulary sweep: ONE RUN PER ARRAY TASK
# =============================================================================
# Submitted by RUN_ROOT/submit_smoke.sh or RUN_ROOT/submit_sweep.sh (written by setup.sh
# beside this script), which pass the partition, memory, time and these variables: RUN_ROOT,
# WT (the research checkout), VENV, HF_HOME, MANIFEST.
#
# Task N runs manifest row N: llm_run.py with the row's config and vocabulary, into the row's
# output folder. The task fails, so that the run is not scored as a result, when:
#   - the venv lacks what the model's backend imports;
#   - llm_run.py exits non-zero (a document failed: llm_run.py writes nothing for it);
#   - the vocabulary was cut to fit the window ("exceeds budget" / "Truncated to"): the run
#     would compare a partial vocabulary with whole ones;
#   - a document left an abort marker (*.abort.json).
# Resubmitting the same task is safe: llm_run.py skips documents whose output exists.
# =============================================================================
set -euo pipefail

: "${RUN_ROOT:?}" "${WT:?}" "${VENV:?}" "${HF_HOME:?}"
MANIFEST=${MANIFEST:-$RUN_ROOT/manifest.tsv}
TASK=${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}

die() { echo "[job] ERROR: $*" >&2; exit 1; }

row=$(awk -F'\t' -v i="$TASK" 'NR > 1 && $1 == i' "$MANIFEST")
[ -n "$row" ] || die "no row $TASK in $MANIFEST"
IFS=$'\t' read -r _idx run model vocab variant cfg outdir indir <<<"$row"

export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# shellcheck disable=SC1091  # the venv is the cluster's
source "$VENV/bin/activate"
cd "$WT"

echo "[job] task $TASK: $run"
echo "[job]   model=$model vocab=$vocab variant=$variant"
echo "[job]   config=$cfg"
echo "[job]   input=$indir -> $outdir"
echo "[job]   research $(git rev-parse --short HEAD) on $(hostname), job ${SLURM_ARRAY_JOB_ID:-?}_$TASK"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# What this model's backend needs, before any GPU work (llm_run.py checks too, later).
python - "$model" <<'PY' || die "the venv cannot run $model"
import importlib, sys
import llm_utils
infer, _ = llm_utils.get_inference_defaults(sys.argv[1], {})
mods = ["torch", "transformers", "lmformatenforcer"] + (["vllm"] if infer["BACKEND"] == "vllm" else ["bitsandbytes", "accelerate"])
for name in mods:
    mod = importlib.import_module(name)
    print(f"[job]   {name} {getattr(mod, '__version__', '?')}")
print(f"[job]   backend {infer['BACKEND']}")
PY

mkdir -p "$outdir" "$RUN_ROOT/logs"
log="$RUN_ROOT/logs/$run.${SLURM_ARRAY_JOB_ID:-local}_$TASK.llm_run.log"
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
