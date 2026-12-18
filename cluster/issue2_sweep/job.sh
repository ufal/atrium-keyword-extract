#!/usr/bin/env bash
#SBATCH -J kwe-i2-sweep
#SBATCH --gres=gpu:2
# =============================================================================
# atrium-keyword-extract#2 — controlled-vocabulary sweep: ONE RUN PER ARRAY TASK
# =============================================================================
# Submitted by RUN_ROOT/submit_smoke.sh or RUN_ROOT/submit_sweep.sh (written by setup.sh
# beside this script), which pass the partition, constraint, exclusions, memory, time and these
# variables: RUN_ROOT, WT (the research checkout), VENV, CACHE_ROOT, HF_HOME, MIN_GPU_GB, MANIFEST.
#
# Task N runs manifest row N: llm_run.py with the row's config and vocabulary, into the row's
# output folder, with every cache under CACHE_ROOT (cache_env.sh). The task fails, so that the
# run is not scored as a result, when:
#   - a cache would land under $HOME, or cannot be written;
#   - the node fails the GPU check below (5 minutes at most): torch sees fewer GPUs than Slurm gave
#     the task, a GPU has less than MIN_GPU_GB, a copy between the two GPUs is slow or hangs, or
#     bitsandbytes cannot quantize on the GPU. The message names the node, for EXCLUDE= in setup.sh;
#   - the venv lacks what the model's backend imports;
#   - llm_run.py exits non-zero (a document failed: llm_run.py writes nothing for it);
#   - the vocabulary was cut to fit the window ("exceeds budget" / "Truncated to"): the run
#     would compare a partial vocabulary with whole ones;
#   - a document left an abort marker (*.abort.json).
#
# RUN_ROOT/status/<run>.json says how the task ended, for sweep_table.py: `started` (still running,
# or cancelled, or out of time), `ok`, `aborted`, `vocab_cut`, `failed`, or `model_failed`: every
# failed line was the model's own unparseable answer ("Persistent validation error", e.g. a
# generation that ran to the token cap). Decoding is greedy, so a re-run would repeat it: a
# model_failed run is reported, never re-run.
# Resubmitting the same task is safe: llm_run.py skips documents whose output exists, and the
# abort markers of an earlier attempt are moved to RUN_ROOT/logs/aborts/ before the run.
# =============================================================================
set -euo pipefail

: "${RUN_ROOT:?}" "${WT:?}" "${VENV:?}"
MANIFEST=${MANIFEST:-$RUN_ROOT/manifest.tsv}
TASK=${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}
JOB=${SLURM_ARRAY_JOB_ID:-local}
MIN_GPU_GB=${MIN_GPU_GB:-22}

die() { echo "[job] ERROR: $*" >&2; exit 1; }

row=$(awk -F'\t' -v i="$TASK" 'NR > 1 && $1 == i' "$MANIFEST")
[ -n "$row" ] || die "no row $TASK in $MANIFEST"
IFS=$'\t' read -r _idx run model vocab variant cfg outdir indir <<<"$row"

mkdir -p "$RUN_ROOT/status" "$RUN_ROOT/logs"
status_file="$RUN_ROOT/status/$run.json"
write_status() {  # state exit [failed document ...]
    local state=$1 code=$2 docs="" d
    shift 2
    for d in "$@"; do docs+="${docs:+, }\"$d\""; done
    printf '{"run": "%s", "task": %s, "job": "%s", "node": "%s", "state": "%s", "exit": %s, "failed_documents": [%s], "time": "%s"}\n' \
        "$run" "$TASK" "$JOB" "$(hostname)" "$state" "$code" "$docs" "$(date -Iseconds)" >"$status_file"
}
write_status started null

# shellcheck source=cluster/issue2_sweep/cache_env.sh
source "$WT/cluster/issue2_sweep/cache_env.sh"
check_cache_env || { write_status failed 1; die "the caches are not usable (cache_env.sh)"; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# One node, so the ranks of a 2-GPU vLLM engine talk over loopback: on a node whose hostname
# resolves to another interface, gloo timed out after 30 minutes (tdll-3gpu1, 17 December).
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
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
# Under `timeout`: a node whose GPUs hang fails here in minutes, not after hours of a stuck run.
if ! timeout 300 python - "$model" "${SLURM_GPUS_ON_NODE:-2}" "$MIN_GPU_GB" <<'PY'; then
import importlib, os, socket, sys, time
import llm_utils
model, want, min_gb = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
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
for i in range(seen):
    props = torch.cuda.get_device_properties(i)
    gb = props.total_memory / 2**30
    print(f"[job]   GPU {i}: {props.name}, compute capability {props.major}.{props.minor}, {gb:.1f} GiB")
    if gb < min_gb:
        sys.exit(f"[job] {host}: GPU {i} has {gb:.1f} GiB, the runs need {min_gb:g} (MIN_GPU_GB)")
if seen >= 2:
    # A model split over two GPUs moves data between them on every line; on a node where that
    # crawls or hangs, a run stalls for hours (tdll-3gpu1, 17 December: ~5,400 s a line).
    t0 = time.monotonic()
    x = torch.empty(64 * 2**20, dtype=torch.uint8, device="cuda:0")
    for _ in range(3):
        x = x.to("cuda:1").to("cuda:0")
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    dt = time.monotonic() - t0
    peer = torch.cuda.can_device_access_peer(0, 1)
    print(f"[job]   GPU 0 <-> GPU 1: 6 x 64 MiB in {dt:.2f} s (peer access: {peer})")
    if dt > 20:
        sys.exit(f"[job] {host}: copying between the two GPUs took {dt:.0f} s")
if backend == "transformers" and spec.get("load_in_4bit"):
    import bitsandbytes.functional as bnbf
    try:
        bnbf.quantize_4bit(torch.zeros(4096, dtype=torch.bfloat16, device="cuda:0"), quant_type="nf4")
    except Exception as exc:  # the CPU-only build: "not available in CPU-only version of bitsandbytes"
        sys.exit(f"[job] {host}: bitsandbytes cannot quantize on the GPU: {exc}")
    print("[job]   bitsandbytes quantizes on the GPU")
PY
    write_status failed 1
    die "the GPU or venv check failed on $(hostname) (above, or it ran out of its 5 minutes); rerun elsewhere with EXCLUDE=$(hostname)"
fi

mkdir -p "$outdir"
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

mapfile -t failed_docs < <(sed -n 's/.*-> nothing written for \([^:]*\): the inference failed.*/\1/p' "$log")
if grep -qE "exceeds budget|Truncated to [0-9]+ terms" "$log"; then
    write_status vocab_cut "$status"
    die "$run: the vocabulary was cut to fit the window (see $log); not a valid run"
fi
shopt -s nullglob
aborts=("$outdir"/*.abort.json)
shopt -u nullglob
if [ "${#aborts[@]}" -gt 0 ]; then
    write_status aborted "$status" "${failed_docs[@]}"
    die "$run: abort marker(s) ${aborts[*]}"
fi
if [ "$status" -ne 0 ]; then
    # The model's own answer, unparseable, on every failed line, and no failure of the run itself.
    if [ "${#failed_docs[@]}" -gt 0 ] && grep -q "Persistent validation error" "$log" \
        && ! grep -qE "Inference error P|Batch [0-9]+/[0-9]+ failed|Empty output P|^Traceback" "$log"; then
        write_status model_failed "$status" "${failed_docs[@]}"
        die "$run: the model's answer could not be read on a line of ${failed_docs[*]} (see $log); greedy decoding repeats it, so it is reported, not re-run"
    fi
    write_status failed "$status" "${failed_docs[@]}"
    die "$run: llm_run.py exited $status (see $log)"
fi
write_status ok 0
echo "[job] $run done: $(find "$outdir" -maxdepth 1 -name '*_enriched.json' | wc -l) documents written"
