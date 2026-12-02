#!/bin/bash
# Checks that the FOV partition of the seven slides is the same for two commits of the tool
# repository (check_assignment_unchanged.py).
# Submit with an absolute log path, for example:
#   sbatch --output=<out root>/logs/%x_%j.out \
#          --export=ALL,OUT=<out root>,HERE=<this folder>,ROOT=<cohort root>,TOOL_REPO=<BISTRO repository>,REF_B=<commit> run_check_assignment.sbatch
# REF_B is the commit the runs under ROOT were made from. Optional: REF_A (default main),
# OUT_NAME (default assignment_check). Reads git objects of TOOL_REPO; nothing is checked out.
# Time limit: three of the four MERSCOPE slides took 10 min on a loaded node, hence 30 min.
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch command or
# set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. PY is the Python interpreter (default: BISTRO_PYTHON,
# else python on PATH).
#SBATCH --job-name=fov_check_assignment
#SBATCH --time=00:30:00
#SBATCH --mem=3G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
set -euo pipefail
: "${OUT:?set OUT to the output root}"
: "${ROOT:?set ROOT to the cohort output root (no default)}"
: "${TOOL_REPO:?set TOOL_REPO to the BISTRO repository}"
: "${REF_B:?set REF_B to the commit the runs under ROOT were made from}"
HERE="${HERE:?set HERE to the folder of this script}"
PY="${PY:-${BISTRO_PYTHON:-python}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
args=(--root "$ROOT" --tool-repo "$TOOL_REPO" --out "$OUT/${OUT_NAME:-assignment_check}")
[ -n "${REF_A:-}" ] && args+=(--ref-a "$REF_A")
args+=(--ref-b "$REF_B")
echo "$(date +%FT%T) $PY $HERE/check_assignment_unchanged.py ${args[*]}"
"$PY" "$HERE/check_assignment_unchanged.py" "${args[@]}"
echo "$(date +%FT%T) done"
