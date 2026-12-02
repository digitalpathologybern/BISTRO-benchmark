#!/usr/bin/env bash
# The custom add-on gene analysis in one command: the gene-set export (once per output folder),
# the tables, and the figure (the selection the run made, the 85 human genes alone, and the raw
# dispersion ranking as a comparison).
#
#   bash run_all.sh --root <cohort output root> --out <output folder> \
#        --expect-masks normalized_dispersion|raw_dispersion [--data-root <vendor folders>]
#        [--selection-reported masks|normalized_dispersion|raw_dispersion]
#        [--figures-dir <folder of svg_text.py>]
#
# --root, --out and --expect-masks are required. --expect-masks names the ranking the HVG masks
# of the runs under --root must follow: normalized_dispersion for a run whose HVG selection ranks
# by the normalized dispersion, as the Methods of the paper state, raw_dispersion for a run that
# ranks by the raw dispersion. When a run does not follow it, the tables are written, the script
# stops with an error and no figure is drawn, so a wrong root or a run made with another rule
# cannot pass unnoticed.
# --selection-reported overrides the selection the figure and the supplementary table report (by
# default the masks when they follow the normalized dispersion, the recomputed normalized
# dispersion otherwise).
# --data-root defaults to BISTRO_DATA_ROOT (the default of custom_genes.py).
# --figures-dir names the folder that holds svg_text.py (default: figures/ of this repository).
# PYTHON and RSCRIPT name the interpreters (defaults: python, Rscript); the R session needs
# msigdbr with its cache filled (see README.md). Everything runs on one core in about a minute.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root=""; out=""; data_root=""; expect=""; reported=""; figures_dir=""
while [ $# -gt 0 ]; do
  case "$1" in
    --root) root="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    --data-root) data_root="$2"; shift 2 ;;
    --expect-masks) expect="$2"; shift 2 ;;
    --selection-reported) reported="$2"; shift 2 ;;
    --figures-dir) figures_dir="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [ -z "$root" ] || [ -z "$out" ] || [ -z "$expect" ]; then
  echo "usage: bash run_all.sh --root <cohort output root> --out <output folder> --expect-masks normalized_dispersion|raw_dispersion [--data-root <folder>] [--selection-reported <selection>] [--figures-dir <folder>]" >&2
  exit 2
fi
PYTHON="${PYTHON:-python}"
RSCRIPT="${RSCRIPT:-Rscript}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$out/logs"

if ! ls "$out"/msigdb_sets_msigdbr-*.csv >/dev/null 2>&1; then
  "$RSCRIPT" "$here/export_msigdb_sets.R" "$out" 2>&1 | tee "$out/logs/export_msigdb_sets.log"
fi
args=(--root "$root" --out "$out" --expect-masks "$expect")
[ -n "$data_root" ] && args+=(--data-root "$data_root")
[ -n "$reported" ] && args+=(--selection-reported "$reported")
"$PYTHON" "$here/custom_genes.py" "${args[@]}" 2>&1 | tee "$out/logs/custom_genes.log"
fig=(--tables "$out" --out "$out")
[ -n "$figures_dir" ] && fig+=(--figures-dir "$figures_dir")
# The figure of the paper: panel C on the selection the manifest reports.
"$PYTHON" "$here/plot_custom_genes.py" "${fig[@]}" 2>&1 | tee "$out/logs/plot_custom_genes.log"
# The same with panel C on the 85 human genes only, and the comparison on the raw dispersion.
"$PYTHON" "$here/plot_custom_genes.py" "${fig[@]}" --targets human_genes 2>&1 | tee -a "$out/logs/plot_custom_genes.log"
"$PYTHON" "$here/plot_custom_genes.py" "${fig[@]}" --ranking raw_dispersion 2>&1 | tee -a "$out/logs/plot_custom_genes.log"
