#!/usr/bin/env bash
# =============================================================================
# atrium-keyword-extract#2 — controlled-vocabulary sweep on the ÚFAL cluster: SETUP
# =============================================================================
# Run on the login node, from a `research` checkout (README.md beside this script):
#
#   HF_TOKEN=<token> bash cluster/issue2_sweep/setup.sh
#
# The GPUs default to compute capability 8.0, 8.6 or 8.9 (CONSTRAINT) on gpu-troja and gpu-ms,
# without the nodes in EXCLUDE; job.sh checks each node before the model loads.
#
# Every cache, the model weights included, goes under CACHE_ROOT (cache_env.sh; default
# /lnet/work/projects/atrium/cache). A re-run sets RUN_ROOT to the earlier run's folder.
#
# What it does, stopping at the first problem:
#   1. checks the checkout it sits in: `research` (score_categories.py, llm_run.py --vocab),
#      no local changes unless ALLOW_DIRTY=1; its HEAD goes into SWEEP_INFO.txt;
#   2. the inputs: symlinks to SAMPLES/CTX*.csv (never stats_*.csv), and a one-document smoke set;
#   3. one config per run: the checkout's llm_config.txt with the run's overrides appended
#      (llm_utils.load_config keeps the last value of a key); manifest.tsv and
#      manifest_smoke.tsv, one row per Slurm array task;
#   4. a torch-free check of every vocabulary x variant prompt: no guardrail contradiction,
#      the variant's flags in force, and the AMČR prompt within EuroLLM's 32k window;
#   5. the model weights the GPU nodes (HF_HUB_OFFLINE) will need, fetched here;
#   6. RUN_ROOT/submit_smoke.sh and RUN_ROOT/submit_sweep.sh, with the sbatch lines.
#
# The run outputs hold AMČR document text: RUN_ROOT is outside every git checkout and is
# never committed (atrium-project#16). Only RUN_ROOT/scores (no line text) may leave.
# Nothing here pushes, commits or changes a branch.
# =============================================================================
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
WT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)
GITHUB_DIR=${GITHUB_DIR:-/lnet/work/projects/atrium/GITHUB}
SAMPLES=${SAMPLES:-/lnet/work/projects/atrium/ARUP/samples}
RUN_ROOT=${RUN_ROOT:-/lnet/work/projects/atrium/ARUP/kwe_issue2_sweep_$(date +%Y%m%d)}
VENV=${VENV:-$GITHUB_DIR/atrium-keyword-extract/venv-ke}
SMOKE_DOC=${SMOKE_DOC:-CTX199405706}
# 1 = also the two December 2026 models (EuroLLM 22B on AMČR, Prelude 9B on all three).
NEW_MODELS=${NEW_MODELS:-1}
# 0 = do not fetch weights (they are already in CACHE_ROOT's hub/).
DOWNLOAD=${DOWNLOAD:-1}
# 1 = run from a checkout with local changes (recorded in SWEEP_INFO.txt).
ALLOW_DIRTY=${ALLOW_DIRTY:-0}
# Slurm settings for the submit scripts.
PARTITION=${PARTITION:-gpu-troja,gpu-ms}
# Ampere and Ada (A30, A100, A40, L40, RTX 3090): the bf16 and FP8 (Marlin) kernels and the CUDA
# build of bitsandbytes the models need. job.sh also checks each GPU's memory (MIN_GPU_GB).
CONSTRAINT=${CONSTRAINT-gpu_cc8.0|gpu_cc8.6|gpu_cc8.9}
# Nodes to leave out (sbatch --exclude); EXCLUDE= keeps all. On 16-17 December dll-4gpu3 loaded
# bitsandbytes' CPU-only build and showed vLLM one GPU of two; on tdll-3gpu1 the two GPUs crawled
# (~5,400 s a line) and vLLM's ranks timed out.
EXCLUDE=${EXCLUDE-dll-4gpu3,tdll-3gpu1}
# The least memory a GPU may have (GiB); a GPU with less fails job.sh's check.
MIN_GPU_GB=${MIN_GPU_GB:-22}
SCORE_PARTITION=${SCORE_PARTITION:-cpu-ms,cpu-troja}
MAX_PARALLEL=${MAX_PARALLEL:-6}
TIME=${TIME:-12:00:00}
MEM=${MEM:-96G}
CPUS=${CPUS:-8}

die() { echo "[setup] ERROR: $*" >&2; exit 1; }
say() { echo "[setup] $*"; }

# shellcheck source=cluster/issue2_sweep/cache_env.sh
source "$SCRIPT_DIR/cache_env.sh"
check_cache_env || die "the caches are not usable (cache_env.sh)"
say "caches under $CACHE_ROOT (HF_HOME=$HF_HOME)"
# The value the earlier instructions asked for, CONSTRAINT="'a|b'", still works: quotes are
# stripped here and the option is quoted when the submit scripts are written.
CONSTRAINT=${CONSTRAINT#[\'\"]}; CONSTRAINT=${CONSTRAINT%[\'\"]}
say "GPUs: partition $PARTITION, constraint ${CONSTRAINT:-none}, excluded ${EXCLUDE:-none}, at least ${MIN_GPU_GB} GiB each"

# The five models of the R3 re-run (19 Oct), the top 5 of the #2 thread.
TOP5=(qwen-3.8-27b-it qwen-3.8-27b-fp8 qwen-3.6-35b-moe-fp8 qwen-3.6-27b-it qwen3-14b)
VOCABS=(amcr teater union)
# One factor at a time against the release defaults (base).
VARIANTS=(base grpfacet grpflat geooff halvesoff)
variant_overrides() {
    case "$1" in
        base) ;;
        grpfacet) echo "PROMPT_VOCAB_GROUPING=facet" ;;
        grpflat) echo "PROMPT_VOCAB_GROUPING=flat" ;;
        geooff) echo "PROMPT_GEO_GUARDRAIL=off" ;;
        halvesoff) echo "ACCEPT_COMPOSITE_HALVES=false" ;;
        *) die "unknown variant $1" ;;
    esac
}

[ -d "$SAMPLES" ] || die "no samples folder at $SAMPLES"
[ -x "$VENV/bin/python" ] || die "no Python at $VENV/bin/python (set VENV)"
RUN_ROOT_ABS=$(readlink -m "$RUN_ROOT")
for checkout in "$GITHUB_DIR" "$WT"; do
    case "$RUN_ROOT_ABS/" in
        "$(readlink -m "$checkout")"/*) die "RUN_ROOT ($RUN_ROOT) is under $checkout: run outputs hold AMČR text and stay out of checkouts" ;;
    esac
done

# ── 1. the checkout ──────────────────────────────────────────────────────────────
for need in llm_run.py score_categories.py vocab_manager.py; do
    [ -f "$WT/$need" ] || die "$WT has no $need: run this from a research checkout"
done
grep -q -- '"--vocab"' "$WT/llm_run.py" || die "$WT/llm_run.py has no --vocab: not the research branch"
WT_HEAD=$(git -C "$WT" rev-parse HEAD)
DIRTY=$(git -C "$WT" status --porcelain --untracked-files=no)
if [ -n "$DIRTY" ]; then
    [ "$ALLOW_DIRTY" = 1 ] || die "$WT has local changes; commit them, or ALLOW_DIRTY=1 to record them and go on:
$DIRTY"
    say "local changes allowed (ALLOW_DIRTY=1); recorded in SWEEP_INFO.txt"
fi
say "checkout $WT at $WT_HEAD"
if [ "$NEW_MODELS" = 1 ]; then
    for key in prelude-9b-sft eurollm-22b-it-2512; do
        grep -q "\"$key\"" "$WT/llm_utils.py" || die "NEW_MODELS=1 but llm_utils.py has no $key (or NEW_MODELS=0)"
    done
fi

# ── 2. inputs ────────────────────────────────────────────────────────────────────
mkdir -p "$RUN_ROOT"/{inputs,inputs_smoke,configs,runs,smoke,paradata,logs,scores}
shopt -s nullglob
docs=("$SAMPLES"/CTX*.csv)
shopt -u nullglob
[ "${#docs[@]}" -gt 0 ] || die "no CTX*.csv in $SAMPLES"
for f in "${docs[@]}"; do ln -sfn "$f" "$RUN_ROOT/inputs/$(basename "$f")"; done
[ -f "$SAMPLES/$SMOKE_DOC.csv" ] || die "smoke document $SMOKE_DOC.csv not in $SAMPLES (set SMOKE_DOC)"
ln -sfn "$SAMPLES/$SMOKE_DOC.csv" "$RUN_ROOT/inputs_smoke/$SMOKE_DOC.csv"
say "inputs: ${#docs[@]} documents (stats_*.csv left out); smoke: $SMOKE_DOC"

# ── 3. configs and manifests ─────────────────────────────────────────────────────
BASE_CFG="$WT/llm_config.txt"
# "base" means the release defaults: refuse a config that has moved them.
for kv in TERMS_PER_LINE=3 PROMPT_GEO_GUARDRAIL=preference PROMPT_VOCAB_GROUPING=facet_sub ACCEPT_COMPOSITE_HALVES=true; do
    grep -qx "$kv" "$BASE_CFG" || die "$BASE_CFG does not set $kv: the base variant would not be the release default"
done

write_config() {  # run model variant -> config path
    local run=$1 model=$2 variant=$3 cfg="$RUN_ROOT/configs/$1.txt"
    {
        cat "$BASE_CFG"
        echo
        echo "# ---- atrium-keyword-extract#2 sweep: $run (later keys win) ----"
        echo "MODEL_KEY=$model"
        echo "PARADATA_DIR=$RUN_ROOT/paradata/$run"
        variant_overrides "$variant"
    } >"$cfg"
    echo "$cfg"
}

MANIFEST="$RUN_ROOT/manifest.tsv"
SMOKE_MANIFEST="$RUN_ROOT/manifest_smoke.tsv"
HEADER=$'idx\trun\tmodel\tvocab\tvariant\tconfig\toutput_dir\tinput_dir'
echo "$HEADER" >"$MANIFEST"
echo "$HEADER" >"$SMOKE_MANIFEST"
n=0
add_run() {  # model vocab variant
    local model=$1 vocab=$2 variant=$3 suffix run cfg
    suffix=${model//./}; suffix=${suffix//-/_}
    run="KW_PER_DOC_LLM_${vocab}_${variant}_${suffix}"
    cfg=$(write_config "$run" "$model" "$variant")
    n=$((n + 1))
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$run" "$model" "$vocab" "$variant" "$cfg" \
        "$RUN_ROOT/runs/$run" "$RUN_ROOT/inputs" >>"$MANIFEST"
}
for vocab in "${VOCABS[@]}"; do
    for variant in "${VARIANTS[@]}"; do
        for model in "${TOP5[@]}"; do add_run "$model" "$vocab" "$variant"; done
    done
done
MODELS=("${TOP5[@]}")
if [ "$NEW_MODELS" = 1 ]; then
    add_run eurollm-22b-it-2512 amcr base   # 32k window: the AMČR vocabulary only
    for vocab in "${VOCABS[@]}"; do add_run prelude-9b-sft "$vocab" base; done
    MODELS+=(eurollm-22b-it-2512 prelude-9b-sft)
fi
N_RUNS=$n

# Smoke: every model once, base x amcr, on the one-document set.
s=0
for model in "${MODELS[@]}"; do
    suffix=${model//./}; suffix=${suffix//-/_}
    run="SMOKE_amcr_base_${suffix}"
    cfg=$(write_config "$run" "$model" base)
    s=$((s + 1))
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$s" "$run" "$model" amcr base "$cfg" \
        "$RUN_ROOT/smoke/$run" "$RUN_ROOT/inputs_smoke" >>"$SMOKE_MANIFEST"
done
say "manifest: $N_RUNS runs ($MANIFEST); smoke: $s runs ($SMOKE_MANIFEST)"

# ── 4. prompt checks (torch-free) ────────────────────────────────────────────────
(
    cd "$WT"
    "$VENV/bin/python" - "$MANIFEST" <<'PY'
import csv, sys
import llm_client_shared as lcs
import prompt_template as pt
from vocab_manager import VOCAB_VARIANTS, VocabularyManager

EXPECT = {
    "base": {}, "grpfacet": {"grouping": "facet"}, "grpflat": {"grouping": "flat"},
    "geooff": {"guardrail": "off"}, "halvesoff": {"halves": 0},
}
# EuroLLM's 32k window less CONTEXT_RESERVED (2,560); the char estimate is ~0.7 of Qwen's count.
EUROLLM_BUDGET = 32768 - 2560
problems, seen = [], {}
with open(sys.argv[1], encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh, delimiter="\t"))
for row in rows:
    cfg = lcs.load_config(row["config"])
    key = (row["vocab"], row["variant"])
    if key not in seen:
        vm = VocabularyManager(vocab_path=VOCAB_VARIANTS[row["vocab"]], config_path=lcs.TAXONOMY_CONFIG)
        terms = pt.vocabulary_terms(vm.load(auto_sync=False), lcs.excluded_prompt_themes(vm))
        header, footer = pt.render(cfg)
        grouping = pt.resolve_grouping(cfg)
        prompt = header + pt.vocabulary_block(terms, grouping) + footer
        halves = lcs.offered_composite_halves([t["cs"] for t in terms], lcs.composite_halves_from_config(cfg))
        got = {"grouping": grouping, "guardrail": cfg.get("PROMPT_GEO_GUARDRAIL"), "halves": len(halves)}
        for flag, want in EXPECT[row["variant"]].items():
            if got[flag] != want:
                problems.append(f"{row['run']}: {flag} is {got[flag]!r}, the variant wants {want!r}")
        problems += [f"{row['run']}: {c}" for c in lcs.prompt_contradictions(vm, cfg)]
        seen[key] = (len(terms), lcs.approx_token_count(prompt), len(halves), pt.resolve_terms_per_line(cfg))
        print(f"[check] {row['vocab']:6} {row['variant']:9} terms={seen[key][0]:5} "
              f"~tokens={seen[key][1]:6} halves={seen[key][2]:3} terms/line={seen[key][3]}")
    if row["model"].startswith("eurollm") and seen[key][1] / 0.7 > EUROLLM_BUDGET:
        problems.append(f"{row['run']}: ~{seen[key][1]} tokens may not fit EuroLLM's 32k window")
if problems:
    print("\n".join(f"[check] PROBLEM {p}" for p in problems), file=sys.stderr)
    sys.exit(1)
print(f"[check] {len(rows)} runs, {len(seen)} prompts: no contradiction, every variant in force")
PY
) || die "prompt check failed"

# ── 5. model weights (the GPU nodes are offline) ─────────────────────────────────
if [ "$DOWNLOAD" = 1 ]; then
    # llm_utils may print notes when it loads: the answer is the MISSING: line.
    missing=$(cd "$WT" && "$VENV/bin/python" - "${MODELS[@]}" <<'PY' | sed -n 's/^MISSING://p'
import sys
import llm_utils
print("MISSING:" + " ".join(k for k in sys.argv[1:] if llm_utils.cached_model_problem(k)))
PY
)
    if [ -n "$missing" ]; then
        if [[ " $missing " == *" eurollm-22b-it-2512 "* ]] && [ -z "${HF_TOKEN:-}" ]; then
            die "eurollm-22b-it-2512 is gated: set HF_TOKEN (its account must have accepted the model's terms)"
        fi
        say "fetching into $HF_HOME: $missing"
        # shellcheck disable=SC2086  # one argument per model key
        (cd "$WT" && env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "$VENV/bin/python" llm_run.py --download $missing)
    else
        say "every model is already in $HF_HOME"
    fi
fi

# ── 6. what to submit ────────────────────────────────────────────────────────────
# Each value is shell-quoted where the submit scripts are written: a constraint such as
# gpuram48G|gpuram40G is one argument to sbatch, not a pipe.
gpu_opts=(-p "$PARTITION" --gres=gpu:2 --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME")
[ -z "$CONSTRAINT" ] || gpu_opts+=(--constraint="$CONSTRAINT")
[ -z "$EXCLUDE" ] || gpu_opts+=(--exclude="$EXCLUDE")
SB_GPU=$(printf '%q ' "${gpu_opts[@]}")
EXPORTS=$(printf '%q' "ALL,RUN_ROOT=$RUN_ROOT,WT=$WT,VENV=$VENV,CACHE_ROOT=$CACHE_ROOT,HF_HOME=$HF_HOME,MIN_GPU_GB=$MIN_GPU_GB")
JOB=$(printf '%q' "$WT/cluster/issue2_sweep/job.sh")
SCORE=$(printf '%q' "$WT/cluster/issue2_sweep/score.sh")
LOGS=$(printf '%q' "$RUN_ROOT/logs")
Q_SMOKE_MANIFEST=$(printf '%q' "$SMOKE_MANIFEST")
Q_MANIFEST=$(printf '%q' "$MANIFEST")
Q_SCORES=$(printf '%q' "$RUN_ROOT/scores")
Q_SCORES_SMOKE=$(printf '%q' "$RUN_ROOT/scores_smoke")
Q_SCORE_PARTITION=$(printf '%q' "$SCORE_PARTITION")
cat >"$RUN_ROOT/submit_smoke.sh" <<EOF
#!/usr/bin/env bash
# atrium-keyword-extract#2 sweep, smoke — written by the setup at $(date -Iseconds); research $WT_HEAD
# ARRAY=<task list> submits only those tasks (unset: all $s; an empty list submits nothing).
set -euo pipefail
smoke=\$(sbatch --parsable -J kwe-i2-smoke --array="\${ARRAY-1-$s}" $SB_GPU-o $LOGS/%x-%A_%a.out \\
    --export=$EXPORTS,MANIFEST=$Q_SMOKE_MANIFEST $JOB)
sbatch -J kwe-i2-smoke-score --dependency=afterany:\$smoke -p $Q_SCORE_PARTITION \\
    --cpus-per-task=2 --mem=8G --time=1:00:00 -o $LOGS/%x-%j.out \\
    --export=$EXPORTS,MANIFEST=$Q_SMOKE_MANIFEST,SCORES=$Q_SCORES_SMOKE $SCORE
echo "smoke array \$smoke submitted"
EOF
cat >"$RUN_ROOT/submit_sweep.sh" <<EOF
#!/usr/bin/env bash
# atrium-keyword-extract#2 sweep — the $N_RUNS runs, after a clean smoke; GOLD=<file> adds the ranked gold.
# ARRAY=<task list> submits only those tasks, e.g. ARRAY=\$(cat $Q_SCORES/rerun_tasks.txt);
# an empty list (nothing to re-run) makes sbatch refuse rather than submit all.
set -euo pipefail
sweep=\$(sbatch --parsable -J kwe-i2-sweep --array="\${ARRAY-1-$N_RUNS}%$MAX_PARALLEL" $SB_GPU-o $LOGS/%x-%A_%a.out \\
    --export=$EXPORTS,MANIFEST=$Q_MANIFEST $JOB)
sbatch -J kwe-i2-score --dependency=afterany:\$sweep -p $Q_SCORE_PARTITION \\
    --cpus-per-task=2 --mem=16G --time=2:00:00 -o $LOGS/%x-%j.out \\
    --export=$EXPORTS,MANIFEST=$Q_MANIFEST,SCORES=$Q_SCORES\${GOLD:+,GOLD=\$GOLD} $SCORE
echo "sweep array \$sweep submitted"
EOF
chmod +x "$RUN_ROOT/submit_smoke.sh" "$RUN_ROOT/submit_sweep.sh"
{
    echo "research_head=$WT_HEAD"
    echo "checkout=$WT"
    echo "samples=$SAMPLES documents=${#docs[@]}"
    echo "runs=$N_RUNS smoke=$s new_models=$NEW_MODELS"
    if [ -n "$DIRTY" ]; then
        echo "local_changes (ALLOW_DIRTY=1), git diff HEAD sha512=$(git -C "$WT" diff HEAD | sha512sum | cut -c1-32)…:"
        echo "$DIRTY"
    fi
} >"$RUN_ROOT/SWEEP_INFO.txt"

say "done. Next:"
say "  bash $RUN_ROOT/submit_smoke.sh   # smoke: $s one-document runs, then their scores"
say "  bash $RUN_ROOT/submit_sweep.sh   # after a clean smoke: $N_RUNS runs, at most $MAX_PARALLEL at once"
say "  a re-run of the failed runs only: ARRAY=\$(cat $RUN_ROOT/scores/rerun_tasks.txt) bash $RUN_ROOT/submit_sweep.sh"
