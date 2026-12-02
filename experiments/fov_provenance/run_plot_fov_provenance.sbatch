#!/bin/bash
# The pseudo-FOV grid against the vendor FOVs as a figure (plot_fov_provenance.py).
# Submit with an absolute log path, for example:
#   sbatch --output=<out root>/logs/%x_%j.out \
#          --export=ALL,OUT=<out root>,HERE=<this folder>,ROOT=<cohort root>,AGREEMENT=<agreement.csv>,TAG=<tag> run_plot_fov_provenance.sbatch
# ROOT (the cohort root with the vendor FOVs) and TAG have no default here: a figure never
# falls back to BISTRO_OUTPUT_ROOT or to the name "final" by omission.
# Without PREVIEW=1 the figure is the final one: plot_fov_provenance.py stops unless the vendor side
# of panel C is the batch-effect model with layer classes and bootstrap intervals on all seven slides.
# Optional: PREVIEW=1, PSEUDO_ROOT (default: BISTRO_OUTPUT_ROOT, inside plot_fov_provenance.py),
# MODEL_ROOT (folder with <run>/*_batch_effect_summary.csv of the model with layer classes),
# TILE_GEOMETRY, NOTE, OUT_NAME (subfolder of OUT, default fov_provenance), STEM (file names),
# SVG_TEXT (svg_text.py).
# Measured: 16 s; the largest input is a 150 MB metadata file read on three columns.
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch command or
# set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS. PY is the Python interpreter (default: BISTRO_PYTHON,
# else python on PATH).
#SBATCH --job-name=fov_provenance_plot
#SBATCH --time=00:05:00
#SBATCH --mem=2G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
set -euo pipefail
: "${OUT:?set OUT to the output root}"
: "${ROOT:?set ROOT to the cohort output root (no default)}"
: "${AGREEMENT:?set AGREEMENT to agreement.csv}"
: "${TAG:?set TAG to the suffix of the output files (no default)}"
HERE="${HERE:?set HERE to the folder of this script}"
PY="${PY:-${BISTRO_PYTHON:-python}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_$$"
args=(--agreement "$AGREEMENT" --root "$ROOT" --out "$OUT/${OUT_NAME:-fov_provenance}" --tag "$TAG")
[ "${PREVIEW:-0}" = "1" ] && args+=(--preview)
[ -n "${PSEUDO_ROOT:-}" ] && args+=(--pseudo-root "$PSEUDO_ROOT")
[ -n "${MODEL_ROOT:-}" ] && args+=(--model-root "$MODEL_ROOT")
[ -n "${TILE_GEOMETRY:-}" ] && args+=(--tile-geometry "$TILE_GEOMETRY")
[ -n "${NOTE:-}" ] && args+=(--note "$NOTE")
[ -n "${STEM:-}" ] && args+=(--stem "$STEM")
[ -n "${SVG_TEXT:-}" ] && args+=(--svg-text "$SVG_TEXT")
echo "$(date +%FT%T) $PY $HERE/plot_fov_provenance.py ${args[*]}"
"$PY" "$HERE/plot_fov_provenance.py" "${args[@]}"
echo "$(date +%FT%T) done"
