#!/bin/bash
#SBATCH --job-name=bistro_be_sctransform_refit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# The scTransform layer of the simulation study refitted on the bounded per-cell
# mean residual (sctransform_refit.py), one job for the 1,200 simulation folders.
#
#   sbatch --output=<logs>/sctransform_refit_%j.out --error=<logs>/sctransform_refit_%j.err \
#       --export=ALL,REFIT_BISTRO=<frozen BISTRO checkout>,REFIT_OUT=<output folder>,REFIT_CODE=<folder of this script>,REFIT_ROOT=<simulation output root>[,REFIT_LAYER=<layer, default scTransform>] \
#       sctransform_refit.sbatch
#
# Account, partition and QOS are site settings: pass them to sbatch (--account, --partition, --qos) or set
# SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. BISTRO_PYTHON names the interpreter of the pipeline's
# Python environment (default: python on PATH).
# A preempted job restarts from the first folder (the whole job takes minutes).
set -uo pipefail
: "${REFIT_BISTRO:?}" "${REFIT_OUT:?}" "${REFIT_CODE:?}"
ROOT="${REFIT_ROOT:-${BISTRO_SIM_OUTPUT_ROOT:?REFIT_ROOT or BISTRO_SIM_OUTPUT_ROOT: the simulation output root}}"
PY="${BISTRO_PYTHON:-python}"

echo "${REFIT_LAYER:-scTransform} refit: job ${SLURM_JOB_ID:-none} on $(hostname), $(date '+%Y-%m-%d %H:%M:%S')"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

"$PY" "$REFIT_CODE/sctransform_refit.py" --root "$ROOT" --out "$REFIT_OUT" \
    --bistro "$REFIT_BISTRO" --layer "${REFIT_LAYER:-scTransform}" --workers "${SLURM_CPUS_PER_TASK:-8}"
rc=$?
echo "finished with exit code $rc, $(date '+%Y-%m-%d %H:%M:%S')"
exit $rc
