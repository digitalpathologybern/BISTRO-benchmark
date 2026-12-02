"""Figure 3, panels e, g and h, each drawn alone at its printed size (panel_canvas.py).

  e  75 x 90 mm    per-gene mean expression of the raw counts, one box per slide and one for the pooled
                   scRNA-seq (single-cell RNA sequencing) datasets; every point beyond the whiskers is a
                   vector mark (figure3_cohort.plot_dynamic_range)
  g  140 x 105 mm  Spearman correlation between the per-gene mean and the absolute loading on the first
                   principal component (PC1), one plot per transformation on two rows: one point per
                   slide or scRNA-seq dataset, the median with its 95 percent bootstrap interval, and a
                   grey band on the normalization whose median is closest to zero; the key takes the
                   place of the last plot
  h  57 x 150 mm   binned coefficient of variation (CV) of the per-gene variance as ridges, for raw,
                   log(x + 1) and square root (figure3_cohort.plot_ridges_cv), the key at the top right

Inputs:
  BISTRO_TABLES_DIR           gene_mean_variance.csv (e), pc1_mean_correlation.csv (g), binned_cv.csv (h),
                              written by aggregate/aggregate_runs.py
  BISTRO_SCRNASEQ_STATS_DIR   cohort.csv and the per-gene statistics of the scRNA-seq datasets (scrnaseq/)

Outputs in --out (default <BISTRO_FIGURES_DIR>/panels): figure3e, figure3g and figure3h as .pdf, .svg and
.png, with the drawn values as figure3e_source_data.csv (box statistics per row), figure3g_source_data.csv
(median and interval per normalization and transformation) and figure3h_source_data.csv with
figure3h_source_data_scrnaseq.csv (binned CV per slide and per scRNA-seq dataset).

Usage: python figures/figure3_cohort_panels.py [--panels e g h] [--out DIR] [--size-mm PANEL WIDTH HEIGHT]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cbook
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from panel_canvas import (LABEL, MM, SMALL, STYLE, check_arial, grid_boxes, kept, key_over_data, place,
                          rebuild_key, save, set_canvas)

SIZES = {"e": (75.0, 90.0), "g": (140.0, 105.0), "h": (57.0, 150.0)}      # canvas of each panel, mm
# Margins of the axes in mm (left, right, bottom, top) and gaps between plots.
E_MARGINS = (25.5, 5.0, 9.5, 1.5)
G_MARGINS, G_GAPS = (20.5, 1.5, 9.5, 4.5), (1.5, 8.5)          # gaps: between columns, between rows
H_MARGINS, H_KEY = (1.5, 27.0, 9.0, 1.5), 20.8                 # H_KEY: width kept for the key at the right
G_COLUMNS = 5
H_TRANSFORMATIONS = ["raw", "log(x+1)", "sqrt"]


def panel_e(out, cohort, stats_dir, size=SIZES["e"]):
    """Box plots of figure3_cohort.plot_dynamic_range on the canvas of the panel, every mark as vector."""
    spatial = cohort.load_spatial_data()
    scrnaseq = cohort.load_scrnaseq_data(stats_dir, merge=True)
    with kept(cohort, "save_figure") as (calls, _):
        cohort.plot_dynamic_range(spatial, scrnaseq, savepath=os.path.join(out, "figure3e.svg"))
    fig = calls[0][0]
    ax = fig.axes[0]
    for artist in fig.findobj():
        artist.set_rasterized(False)
    left, right, bottom, top = E_MARGINS
    set_canvas(fig, size)
    place(fig, ax, left, bottom, size[0] - left - right, size[1] - bottom - top)
    # one tick and one grid line per decade, a plain number at every second decade
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda value, position: f"{value:g}" if int(round(np.log10(value))) % 2 == 1 else ""))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", labelsize=SMALL)
    ax.tick_params(axis="x", which="major", length=2.5)
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.xaxis.label.set_size(LABEL)
    for text in ax.texts:
        text.set_fontsize(SMALL)
    key = rebuild_key(ax, ax.get_legend(), loc="upper left", fontsize=SMALL, handlelength=1.2, handletextpad=0.4,
                      borderpad=0.3, labelspacing=0.25)
    if key_over_data(fig, ax, key):
        sys.exit("figure3e: the key covers a box")
    both = pd.concat([spatial, scrnaseq], ignore_index=True)
    rows = []
    for name in [label.get_text() for label in ax.get_yticklabels()]:
        values = both.loc[both["dataset"] == name, "mean"].to_numpy()
        stats = cbook.boxplot_stats(values[np.isfinite(values)])[0]
        rows.append({"row": name, "technology": both.loc[both["dataset"] == name, "technology"].iloc[0],
                     "n_genes": int(np.isfinite(values).sum()), "whisker_low": stats["whislo"], "q1": stats["q1"],
                     "median": stats["med"], "q3": stats["q3"], "whisker_high": stats["whishi"],
                     "n_points_beyond_whiskers": len(stats["fliers"]), "minimum": np.nanmin(values),
                     "maximum": np.nanmax(values)})
    base = os.path.join(out, "figure3e")
    pd.DataFrame(rows).to_csv(base + "_source_data.csv", index=False)
    save(fig, base)


def panel_g(out, cohort, corr_all, corr_scrnaseq, size=SIZES["g"], ncols=G_COLUMNS):
    """One plot per transformation of figure3_cohort.DOT_TRANSFORMS, row by row; the key takes the place of
    the plot after the last one.

    corr_all: one row per slide, normalization and transformation (columns run, technology, normalization,
    transformation, correlation); corr_scrnaseq: one row per scRNA-seq dataset and transformation."""
    rows = cohort.NORM_ORDER + ["scRNAseq"]
    transforms = cohort.DOT_TRANSFORMS
    nrows = int(np.ceil((len(transforms) + 1) / ncols))
    with mpl.rc_context(STYLE):
        fig, grid = plt.subplots(nrows, ncols, figsize=(size[0] * MM, size[1] * MM), sharey=True, squeeze=False)
        boxes = grid_boxes(size, G_MARGINS, nrows, ncols, G_GAPS)
        for r in range(nrows):
            for c in range(ncols):
                place(fig, grid[r][c], *boxes[r][c])
        axes = grid.ravel()
        rng = np.random.default_rng(7)
        src = []
        for ax, tr in zip(axes, transforms):
            meds, drawn = {}, []
            for i, norm in enumerate(rows):
                if norm == "scRNAseq":
                    sub = corr_scrnaseq[corr_scrnaseq.transformation == tr]
                else:
                    sub = corr_all[(corr_all.normalization == norm) & (corr_all.transformation == tr)]
                if len(sub) < 2:
                    continue
                if norm == "scRNAseq":
                    ax.scatter(sub.correlation, i + rng.uniform(-0.22, 0.22, len(sub)), s=4, color="#999999",
                               edgecolor="none", zorder=3)
                else:
                    for plat, ps in sub.groupby("technology"):
                        ax.scatter(ps.correlation, i + rng.uniform(-0.22, 0.22, len(ps)), s=4,
                                   marker=cohort.PLATFORM_MARKERS_3[plat], color=cohort.PLATFORM_COLORS_3[plat],
                                   edgecolor="none", alpha=0.85, zorder=3)
                med, lo, hi = cohort._boot_median(sub.correlation.values)
                ax.plot([lo, hi], [i, i], color="black", linewidth=0.9, zorder=4, solid_capstyle="butt")
                ax.plot([med, med], [i - 0.33, i + 0.33], color="black", linewidth=0.9, zorder=5)
                drawn.append(i)
                src.append({"normalization": norm, "transformation": tr, "n": len(sub), "median": med, "ci_lo": lo,
                            "ci_hi": hi, "n_boot": 1000, "seed": 20261105, "closest_to_zero": False})
                if norm != "scRNAseq":
                    meds[i] = (med, len(src) - 1)
            shaded = list(meds)
            for k in cohort.closest_to_zero([meds[j][0] for j in shaded]):
                best = shaded[k]
                ax.axhspan(best - 0.45, best + 0.45, color="#E4E4E4", zorder=0, linewidth=0)
                src[meds[best][1]]["closest_to_zero"] = True
            ax.plot([0, 0], [min(drawn) - 0.5, max(drawn) + 0.5], color="#888888", linewidth=0.4, linestyle="--",
                    zorder=1)
            ax.set_xlim(-1.05, 1.05)
            ax.set_xticks([-1, 0, 1])
            ax.set_xticklabels(["−1", "0", "1"])
            # the outer labels end at their ticks, so that those of neighbouring plots stay apart
            for label, align in zip(ax.get_xticklabels(), ["left", "center", "right"]):
                label.set_horizontalalignment(align)
            ax.set_title(cohort.TRANSFORM_LABELS.get(tr, tr), fontsize=LABEL, pad=2.5)
            ax.axhline(len(rows) - 1.5, color="#CCCCCC", linewidth=0.4)
        for row in grid:
            row[0].set_yticks(range(len(rows)))
            row[0].set_yticklabels([cohort.DOT_LABELS[r] for r in rows])
        axes[0].set_ylim(len(rows) - 0.4, -0.6)
        last_row = boxes[-1][:len(transforms) - ncols * (nrows - 1)]
        centre = (last_row[0][0] + last_row[-1][0] + last_row[-1][2]) / 2
        fig.text(centre / size[0], 1.2 / size[1], "Spearman ρ (per-gene mean, |PC1 loading|)", fontsize=LABEL,
                 ha="center", va="bottom")
        handles = [Line2D([], [], linestyle="none", marker=cohort.PLATFORM_MARKERS_3[p], markersize=3,
                          color=cohort.PLATFORM_COLORS_3[p], label=p) for p in cohort.PLATFORM_COLORS_3]
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=3, color="#999999", label="scRNA-seq"))
        handles.append(Line2D([], [], color="black", linewidth=0.9, label="median, 95% CI"))
        handles.append(Patch(color="#E4E4E4", label="closest to 0"))
        for ax in axes[len(transforms):]:
            ax.axis("off")
        axes[len(transforms)].legend(handles=handles, loc="center", frameon=False, fontsize=SMALL, handlelength=1.2,
                                     handletextpad=0.5, labelspacing=0.7, borderaxespad=0.0)
        base = os.path.join(out, "figure3g")
        cohort.with_names(pd.DataFrame(src)).to_csv(base + "_source_data.csv", index=False)
        save(fig, base)


def load_correlations(cohort, stats_dir):
    """The correlation of every slide (pc1_mean_correlation.csv) and of every scRNA-seq dataset, on the raw
    and on the log-normalized statistics."""
    columns = ["run", "dataset", "technology", "normalization", "transformation", "correlation"]
    corr_all = cohort.load_table("pc1_mean_correlation.csv")[columns]
    corr_scrnaseq = pd.concat([
        cohort.compute_scrnaseq_correlations(stats_dir, file_suffix="counts_stats", pc_col="pc1"),
        cohort.compute_scrnaseq_correlations(stats_dir, file_suffix="logcounts_stats", pc_col="pc1"),
    ], ignore_index=True)
    return corr_all, corr_scrnaseq


def panel_h(out, cohort, stats_dir, size=SIZES["h"]):
    """Ridges of figure3_cohort.plot_ridges_cv for the transformations H_TRANSFORMATIONS."""
    from scrnaseq_inputs import validate_scrnaseq_inputs
    expected = set(validate_scrnaseq_inputs(stats_dir).dataset)
    cv_all = cohort.load_table("binned_cv.csv")
    cv_spatial = cv_all.rename(columns={"cv_capped5": "cv"})[["normalization", "transformation", "dataset", "cv"]]
    cv_scrnaseq = pd.concat([cohort.compute_scrnaseq_cv(stats_dir, file_suffix="counts_stats"),
                             cohort.compute_scrnaseq_cv(stats_dir, file_suffix="logcounts_stats")], ignore_index=True)
    for transformation in ("raw", "log(x+1)"):
        selected = cv_scrnaseq.loc[cv_scrnaseq.transformation == transformation]
        if set(selected.dataset) != expected or len(selected) != len(expected):
            raise ValueError(f"incomplete scRNA-seq reference: {transformation}")
    fig = cohort.plot_ridges_cv(cv_spatial, cv_scrnaseq, trans_subset=H_TRANSFORMATIONS, width_mm=size[0],
                                height_mm=size[1], draw_legend=True, margins_mm=H_MARGINS,
                                legend_mm=(size[0] - H_KEY, H_MARGINS[3]), facet_size=LABEL, label_size=LABEL,
                                tick_size=SMALL, legend_size=SMALL)
    base = os.path.join(out, "figure3h")
    source = cv_all[["run", "dataset", "technology", "normalization", "transformation", "binned_cv", "cv_capped5"]]
    source = source.assign(method_name=source["normalization"].map(cohort.DOT_LABELS),
                           slide_name=source["run"].map(cohort.slide_name))
    source[source["transformation"].isin(H_TRANSFORMATIONS)].to_csv(base + "_source_data.csv", index=False)
    cv_scrnaseq.rename(columns={"cv": "cv_capped5"}).assign(method_name=cohort.DOT_LABELS["scRNAseq"]).to_csv(
        base + "_source_data_scrnaseq.csv", index=False)
    save(fig, base)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panels", nargs="+", default=list(SIZES), choices=list(SIZES))
    ap.add_argument("--out", default=None, help="folder of the panels (default <BISTRO_FIGURES_DIR>/panels)")
    ap.add_argument("--size-mm", nargs=3, action="append", default=[], metavar=("PANEL", "WIDTH", "HEIGHT"),
                    help="canvas of one panel, for example --size-mm e 75 90")
    args = ap.parse_args()
    sizes = dict(SIZES)
    for panel, width, height in args.size_mm:
        if panel not in sizes:
            ap.error(f"--size-mm: unknown panel {panel}")
        sizes[panel] = (float(width), float(height))
    check_arial()
    import figure3_cohort as cohort
    from bistro_benchmark_paths import SCRNASEQ_STATS_DIR, figure_path

    out = args.out or figure_path("panels")
    os.makedirs(out, exist_ok=True)
    if "e" in args.panels:
        panel_e(out, cohort, SCRNASEQ_STATS_DIR, sizes["e"])
    if "g" in args.panels:
        panel_g(out, cohort, *load_correlations(cohort, SCRNASEQ_STATS_DIR), sizes["g"])
    if "h" in args.panels:
        panel_h(out, cohort, SCRNASEQ_STATS_DIR, sizes["h"])


if __name__ == "__main__":
    main()
