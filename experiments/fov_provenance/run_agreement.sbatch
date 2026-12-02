#!/bin/bash
# Agreement between pseudo-FOVs and vendor FOVs on the seven slides (agreement.py).
# Submit with an absolute log path, for example:
#   sbatch --output=<out root>/logs/%x_%j.out \
#          --export=ALL,OUT=<out root>,HERE=<this folder>,ROOT=<cohort root> run_agreement.sbatch
# ROOT (the cohort root with the vendor FOVs) has no default here. PSEUDO_ROOT (the root with
# the pseudo-FOV metadata) defaults to BISTRO_OUTPUT_ROOT inside agreement.py. TILE_GEOMETRY
# (tile_geometry.csv of straddle_recount.py) and OUT_NAME (subfolder of OUT, default
# agreement) are optional.
# Measured on the seven slides: 44 s, 0.4 GB.
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch command or
# set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. PY is the Python interpreter (default: BISTRO_PYTHON,
# else python on PATH).
#SBATCH --job-name=fov_agreement
#SBATCH --time=00:05:00
#SBATCH --mem=2G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
set -euo pipefail
: "${OUT:?set OUT to the output root}"
: "${ROOT:?set ROOT to the cohort output root (no default)}"
HERE="${HERE:?set HERE to the folder of this script}"
PY="${PY:-${BISTRO_PYTHON:-python}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
args=(--root "$ROOT" --out "$OUT/${OUT_NAME:-agreement}")
[ -n "${TILE_GEOMETRY:-}" ] && args+=(--tile-geometry "$TILE_GEOMETRY")
[ -n "${PSEUDO_ROOT:-}" ] && args+=(--pseudo-root "$PSEUDO_ROOT")
echo "$(date +%FT%T) $PY $HERE/agreement.py ${args[*]}"
"$PY" "$HERE/agreement.py" "${args[@]}"
echo "$(date +%FT%T) done"
