#!/bin/bash
# Per-slide values of Supplementary Figure 1 (supp_figure_snr.py compute), one array task per slide
# (task i is RUNS[i] of display_names.py). Submit with an absolute log path:
#   sbatch --array=0-20 --output=<logs>/%x_%A_%a.out --export=ALL,HERE=<this folder>,OUT=<values folder> run_supp_figure_snr.sbatch
# supp_figure_snr.py reads the cohort root from BISTRO_OUTPUT_ROOT and the run configurations from
# <BISTRO_DIR>/sample_configs: export both, or give COHORT and CONFIGS.
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch command or
# set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. PY is the Python interpreter (default: BISTRO_PYTHON,
# else python on PATH).
#SBATCH --job-name=supp_fig1_snr
#SBATCH --time=02:00:00
#SBATCH --mem=80G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --requeue
set -euo pipefail
: "${HERE:?set HERE to the folder of this script}"
: "${OUT:?set OUT to the folder of the per-slide values}"
PY="${PY:-${BISTRO_PYTHON:-python}}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_$$"
unset PYTHONPATH
RUN=$("$PY" -c "import sys; sys.path.insert(0, '$HERE'); from display_names import RUNS; print(RUNS[${SLURM_ARRAY_TASK_ID}])")
echo "$(date +%FT%T) task ${SLURM_ARRAY_TASK_ID}: $RUN"
args=(--run "$RUN" --out "$OUT")
[ -n "${COHORT:-}" ] && args+=(--cohort "$COHORT")
[ -n "${CONFIGS:-}" ] && args+=(--configs "$CONFIGS")
"$PY" -W ignore "$HERE/supp_figure_snr.py" compute "${args[@]}"
status=$?
echo "$(date +%FT%T) done"
exit $status
