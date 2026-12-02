#!/bin/bash
#SBATCH --job-name=bistro_be_layer_classes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# The class of the layers of Figure 2N in every simulation, by the batch-effect stage's gate
# (layer_classes.py). No model is fitted.
#
#   sbatch --output=<logs>/layer_classes_%j.out --error=<logs>/layer_classes_%j.err \
#       --export=ALL,REFIT_BISTRO=<frozen BISTRO checkout>,REFIT_OUT=<output folder>,REFIT_CODE=<folder of this script>,REFIT_ROOT=<simulation output root>[,REFIT_LAYERS=<comma list, default scran>] \
#       layer_classes.sbatch
#
# Account, partition and QOS are site settings: pass them to sbatch (--account, --partition, --qos) or set
# SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. BISTRO_PYTHON names the interpreter of the pipeline's
# Python environment (default: python on PATH).
set -uo pipefail
: "${REFIT_BISTRO:?}" "${REFIT_OUT:?}" "${REFIT_CODE:?}"
ROOT="${REFIT_ROOT:-${BISTRO_SIM_OUTPUT_ROOT:?REFIT_ROOT or BISTRO_SIM_OUTPUT_ROOT: the simulation output root}}"
PY="${BISTRO_PYTHON:-python}"
echo "layer classes: job ${SLURM_JOB_ID:-none} on $(hostname), $(date '+%Y-%m-%d %H:%M:%S')"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
"$PY" "$REFIT_CODE/layer_classes.py" --root "$ROOT" --out "$REFIT_OUT" --bistro "$REFIT_BISTRO" \
    --layers "${REFIT_LAYERS:-scran}" --workers "${SLURM_CPUS_PER_TASK:-8}"
rc=$?
echo "finished with exit code $rc, $(date '+%Y-%m-%d %H:%M:%S')"
exit $rc
