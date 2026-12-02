#!/bin/bash
# Recount of the Xenium cells with transcripts in more than one tile (straddle_recount.py).
# Submit with an absolute log path, for example:
#   sbatch --output=<out root>/logs/%x_%j.out \
#          --export=ALL,OUT=<out root>,HERE=<this folder>,ROOT=<cohort root> run_straddle_recount.sbatch
# ROOT (the cohort root whose fov_info.json files name the tile maps) has no default here.
# The script stops when the root does not hold the five slides with a tile map.
# OUT_NAME (subfolder of OUT, default straddle) is optional.
# Measured on the five slides, without the count at a quality value of 20 or more: 107 s, 0.5 GB.
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch command or
# set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. PY is the Python interpreter (default: BISTRO_PYTHON,
# else python on PATH).
#SBATCH --job-name=fov_straddle_recount
#SBATCH --time=00:15:00
#SBATCH --mem=3G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
: "${OUT:?set OUT to the output root}"
: "${ROOT:?set ROOT to the cohort output root (no default)}"
HERE="${HERE:?set HERE to the folder of this script}"
PY="${PY:-${BISTRO_PYTHON:-python}}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 ARROW_NUM_THREADS=2
args=(--root "$ROOT" --out "$OUT/${OUT_NAME:-straddle}")
echo "$(date +%FT%T) $PY $HERE/straddle_recount.py ${args[*]}"
"$PY" "$HERE/straddle_recount.py" "${args[@]}"
echo "$(date +%FT%T) done"
