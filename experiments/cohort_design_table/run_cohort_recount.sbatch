#!/bin/bash
# Counts of the public cohort from the input stores and the run folders (cohort_recount.py).
# Submit with an absolute log path:
#   sbatch --output=<logs>/%x_%j.out --export=ALL,HERE=<this folder>,CONFIGS=<configs>,ROOT=<cohort root>,OUT=<folder> run_cohort_recount.sbatch
# Optional: FOV_SUMMARY (fov_summary.csv of the aggregate), FIG1C (figure1c_slide_metrics.csv).
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch command or
# set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. PY is the Python interpreter (default: BISTRO_PYTHON,
# else python on PATH).
#SBATCH --job-name=cohort_fov_recount
#SBATCH --time=01:00:00
#SBATCH --mem=40G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
set -euo pipefail
: "${HERE:?set HERE to the folder of this script}"
: "${CONFIGS:?set CONFIGS to the folder of the pipeline configs}"
: "${ROOT:?set ROOT to the cohort output root}"
: "${OUT:?set OUT to the output folder}"
PY="${PY:-${BISTRO_PYTHON:-python}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
args=(--configs-dir "$CONFIGS" --cohort-root "$ROOT" --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}")
[ -n "${FOV_SUMMARY:-}" ] && args+=(--fov-summary "$FOV_SUMMARY")
[ -n "${FIG1C:-}" ] && args+=(--fig1c "$FIG1C")
echo "$(date +%FT%T) $PY $HERE/cohort_recount.py ${args[*]}"
"$PY" "$HERE/cohort_recount.py" "${args[@]}"
echo "$(date +%FT%T) done"
