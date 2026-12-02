#!/bin/bash
#SBATCH --job-name=bistro_be_optimizer_check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# The stopping error of the Powell optimizer at its default tolerances on one run (optimizer_check.py).
# Environment: OPT_RUN (run folder name), OPT_OUT (output root), OPT_BISTRO (frozen BISTRO
# checkout), OPT_CODE (folder of optimizer_check.py); optional OPT_ROOT (cohort output
# root), OPT_LAYERS (comma separated, default none,scTransform), OPT_CONFIG.
# Account, partition and QOS are site settings: pass them to sbatch (--account, --partition, --qos) or set
# SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. BISTRO_PYTHON names the interpreter of the pipeline's
# Python environment (default: python on PATH).
set -uo pipefail
: "${OPT_RUN:?}" "${OPT_OUT:?}" "${OPT_BISTRO:?}" "${OPT_CODE:?}"
echo "optimizer check: job ${SLURM_JOB_ID:-none} on $(hostname), $(date '+%Y-%m-%d %H:%M:%S'), run $OPT_RUN"
PY="${BISTRO_PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
ARGS=(--run "$OPT_RUN" --out "$OPT_OUT" --bistro "$OPT_BISTRO" --layers "${OPT_LAYERS:-none,scTransform}")
[ -n "${OPT_ROOT:-}" ] && ARGS+=(--root "$OPT_ROOT")
[ -n "${OPT_CONFIG:-}" ] && ARGS+=(--config "$OPT_CONFIG")
"$PY" "$OPT_CODE/optimizer_check.py" "${ARGS[@]}"
rc=$?
echo "finished with exit code $rc, $(date '+%Y-%m-%d %H:%M:%S')"
exit $rc
