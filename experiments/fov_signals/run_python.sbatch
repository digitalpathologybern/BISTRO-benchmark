#!/bin/bash
# Runs one script of experiments/fov_signals as a SLURM job or array task.
#
#   sbatch --account=... --partition=... --qos=... --time=... --mem=... --cpus-per-task=... \
#          --output=<absolute log path> [--array=1-21] \
#          --export=ALL,FOV_SIGNALS_PYTHON=<python> \
#          run_python.sbatch <script.py> [arguments]
#
# Inside an array the scripts read SLURM_ARRAY_TASK_ID as the row of the run list (datasets.csv).
# Python runs isolated (-I): the downloaded image archives are data, and nothing next to them or in
# the working directory may be imported. The job ends with the exit code of the script.
#
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -uo pipefail
PY="${FOV_SIGNALS_PYTHON:-python}"
N="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$N" OPENBLAS_NUM_THREADS="$N" MKL_NUM_THREADS="$N" NUMEXPR_NUM_THREADS="$N"

echo "job ${SLURM_JOB_ID:-none} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname), started $(date '+%Y-%m-%d %H:%M:%S')"
echo "command: $PY -I -u $*"
cd "${TMPDIR:-/tmp}" || exit 1
"$PY" -I -u "$@"
rc=$?
echo "finished $(date '+%Y-%m-%d %H:%M:%S') with exit code $rc"
exit $rc
