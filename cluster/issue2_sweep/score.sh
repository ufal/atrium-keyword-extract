#!/usr/bin/env bash
#SBATCH -J kwe-i2-score
# =============================================================================
# atrium-keyword-extract#2 — controlled-vocabulary sweep: SCORES (CPU, after the array)
# =============================================================================
# Submitted with --dependency=afterany on the array by RUN_ROOT/submit_*.sh. Variables:
# RUN_ROOT, WT, VENV, MANIFEST, SCORES (output folder) and, optionally, GOLD (the ranked gold
# CSV of 2026-11-09's format: file_id, page, line, is_vocab_term_present, term_extracted_1..3).
#
#   1. lists the manifest runs that have no output (a failed or unfinished task);
#   2. score_categories.py over the runs that do: coverage against the inputs, meta-text,
#      forced labels, no-shared-word picks, confidence spread, agreement (and the ranked gold
#      with GOLD);
#   3. the sweep table: one row per model x vocabulary x variant (sweep_table.md/.csv).
# Neither output copies a line's text: SCORES may leave the cluster (atrium-project#16).
# =============================================================================
set -euo pipefail

: "${RUN_ROOT:?}" "${WT:?}" "${VENV:?}"
MANIFEST=${MANIFEST:-$RUN_ROOT/manifest.tsv}
SCORES=${SCORES:-$RUN_ROOT/scores}
GOLD=${GOLD:-}

die() { echo "[score] ERROR: $*" >&2; exit 1; }

# shellcheck disable=SC1091  # the venv is the cluster's
source "$VENV/bin/activate"
cd "$WT"
mkdir -p "$SCORES"

runs=()
missing=()
input_dir=""
while IFS=$'\t' read -r _idx run _model _vocab _variant _cfg outdir indir; do
    input_dir=$indir
    if compgen -G "$outdir/*_enriched.json" >/dev/null; then
        runs+=("$outdir")
    else
        missing+=("$run")
    fi
done < <(tail -n +2 "$MANIFEST")
[ "${#runs[@]}" -gt 0 ] || die "no run in $MANIFEST has output yet"
printf '%s\n' "${missing[@]}" >"$SCORES/runs_without_output.txt"
echo "[score] ${#runs[@]} runs with output; ${#missing[@]} without (runs_without_output.txt)"

gold_args=()
if [ -n "$GOLD" ]; then
    [ -f "$GOLD" ] || die "GOLD=$GOLD is not a file"
    gold_args=(--gold "$GOLD")
fi

python score_categories.py --runs "${runs[@]}" --input-dir "$input_dir" \
    --config "$WT/llm_config.txt" --out "$SCORES" "${gold_args[@]}"

python "$WT/cluster/issue2_sweep/sweep_table.py" \
    --manifest "$MANIFEST" --scores "$SCORES" --out "$SCORES"

echo "[score] done: $SCORES/report.md, $SCORES/sweep_table.md"
