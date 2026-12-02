#!/bin/bash
# Collects the per-run tables, summarizes them and draws the figure.
#
#   sbatch [SLURM options] --export=ALL,FOV_SIGNALS_PYTHON=<python>,FOV_SIGNALS_CODE=<this folder> \
#          collect_and_plot.sbatch <configs folder> <obs folder> <fits folder> <figure folder>
#
# FOV_SIGNALS_ROOT and FOV_SIGNALS_BATCH_EFFECT_ROOT, if set, are the --root and --batch-effect-root of
# per_fov_signals.py: they locate the per-FOV summary of the batch-effect stage that fills mean_ls where
# the per-run table has none. FOV_SIGNALS_SVG_TEXT, if set, is the folder that holds svg_text.py
# (default: the figures folder of this repository).
#
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -uo pipefail
CFG="${1:?configs folder}"; OBS="${2:?obs folder}"; FITS="${3:?fits folder}"; FIG="${4:?figure folder}"
ROOT="${FOV_SIGNALS_ROOT:-}"; BE="${FOV_SIGNALS_BATCH_EFFECT_ROOT:-}"; SVG="${FOV_SIGNALS_SVG_TEXT:-}"
PY="${FOV_SIGNALS_PYTHON:-python}"
HERE="${FOV_SIGNALS_CODE:?set FOV_SIGNALS_CODE to the experiments/fov_signals folder}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${TMPDIR:-/tmp}" || exit 1
"$PY" -I -u "$HERE/per_fov_signals.py" --collect --configs "$CFG" --out "$OBS" \
  ${ROOT:+--root "$ROOT"} ${BE:+--batch-effect-root "$BE"} || exit 1
"$PY" -I -u "$HERE/fit_signal_drift.py" --collect --configs "$CFG" --out "$FITS" || exit 1
"$PY" -I -u "$HERE/summarize_results.py" --fits "$FITS" --out "$FITS" || exit 1
"$PY" -I -u "$HERE/../../figures/supp_figure_fov_signals.py" --fits "$FITS" --out "$FIG" \
  ${SVG:+--svg-text-dir "$SVG"} || exit 1
echo "finished $(date '+%Y-%m-%d %H:%M:%S')"
exit 0
