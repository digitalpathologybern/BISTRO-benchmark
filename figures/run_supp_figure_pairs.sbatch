#!/bin/bash
# Cache step of Supplementary Figures 2 to 4 (supp_figure_pairs.py prepare): one slide per array task.
# Submit with absolute paths; RUNS lists the run folders, the array index picks one:
#   sbatch --array=0-<n-1> --output=<logs>/%x_%A_%a.out \
#     --export=ALL,HERE=<this folder>,CACHE=<cache folder>,DATA_ROOT=<data root>,PIPELINE_UTILS=<utils folder>,RUNS="<run> <run> ..." \
#     run_supp_figure_pairs.sbatch
# EXTRA passes further options to prepare (EXTRA=--image-only rebuilds the image of a cached slide).
# The draw step is light and runs without a job:
#   python supp_figure_pairs.py draw --cache <cache folder> --out <figures folder> --svg-text svg_text.py
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch command or
# set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. PY is the Python interpreter (default: BISTRO_PYTHON,
# else python on PATH).
#SBATCH --job-name=supp_pairs_prepare
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
set -euo pipefail
: "${HERE:?set HERE to the folder of this script}"
: "${CACHE:?set CACHE to the cache folder}"
: "${DATA_ROOT:?set DATA_ROOT to the data root}"
: "${PIPELINE_UTILS:?set PIPELINE_UTILS to the utils folder of the BISTRO code}"
: "${RUNS:?set RUNS to the run folders, separated by spaces}"
read -r -a runs <<< "$RUNS"
RUN="${runs[${SLURM_ARRAY_TASK_ID:-0}]}"
PY="${PY:-${BISTRO_PYTHON:-python}}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_$$"
echo "$(date +%FT%T) prepare $RUN"
env -u PYTHONPATH "$PY" "$HERE/supp_figure_pairs.py" prepare --run "$RUN" --cache "$CACHE" \
    --data-root "$DATA_ROOT" --pipeline-utils "$PIPELINE_UTILS" ${EXTRA:-}
echo "$(date +%FT%T) done"
