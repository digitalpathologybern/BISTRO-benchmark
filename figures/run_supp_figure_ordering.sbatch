#!/bin/bash
# Values of Supplementary Figure 7 (supp_figure_ordering.py compute) from the simulated slides.
# Submit with an absolute log path:
#   sbatch --output=<logs>/%x_%j.out --export=ALL,HERE=<this folder>,OUT=<values folder> run_supp_figure_ordering.sbatch
# Optional: SIMS (simulation root; default: BISTRO_SIM_ZARR_ROOT), N_SIMS (simulations per platform, default 50).
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch command or
# set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. PY is the Python interpreter (default: BISTRO_PYTHON,
# else python on PATH).
#SBATCH --job-name=supp_fig7_ordering
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --requeue
set -euo pipefail
: "${HERE:?set HERE to the folder of this script}"
: "${OUT:?set OUT to the folder of the values}"
PY="${PY:-${BISTRO_PYTHON:-python}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_$$"
unset PYTHONPATH
args=(--out "$OUT" --n-sims "${N_SIMS:-50}" --workers "${SLURM_CPUS_PER_TASK:-8}")
[ -n "${SIMS:-}" ] && args+=(--sims "$SIMS")
echo "$(date +%FT%T) $PY $HERE/supp_figure_ordering.py compute ${args[*]}"
"$PY" -W ignore "$HERE/supp_figure_ordering.py" compute "${args[@]}"
status=$?
echo "$(date +%FT%T) done"
exit $status
