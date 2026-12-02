"""Figure 3, panels a to d: mean-variance relationship of the per-gene statistics.

  a  raw counts of the human scRNA-seq (single-cell RNA sequencing) datasets
  b  raw counts of the iST (image-based spatial transcriptomics) slides, by platform
  c  log-normalized expression of the scRNA-seq datasets
  d  log(x + 1) counts of the iST slides, by platform

Every dataset (a, c) or slide (b, d) gives one curve: a LOWESS (locally weighted scatterplot smoothing,
fraction LOWESS_FRACTION) of the per-gene variance on the per-gene mean, fitted on log10 of both for the
raw counts and on the values themselves otherwise. The curves of one group (all scRNA-seq datasets, or the
slides of one platform) are evaluated on a grid of GRID_POINTS means spanning the range of the group, and
each curve is kept only inside the range of means of its own dataset or slide. The thick line is the
pointwise median of the curves and the band their 2.5th to 97.5th percentiles. Dashed lines: the Poisson
relationship (variance = mean) and, on the raw counts, a negative binomial curve
(variance = mean + alpha * mean ** 2): alpha = NB_ALPHA_SCRNASEQ in a, and in b the median over slides of
the alpha fitted to the genes of each slide.

Inputs:
  BISTRO_SCRNASEQ_STATS_DIR   cohort.csv and the per-gene statistics of the scRNA-seq datasets
                              (<dataset>_counts_stats.csv, <dataset>_logcounts_stats.csv; scrnaseq/)
  BISTRO_TABLES_DIR           gene_mean_variance.csv (aggregate/aggregate_runs.py), layers none and
                              none-log(x+1)

Outputs in --out (default <BISTRO_FIGURES_DIR>/panels), each panel on a canvas of 60 x 44 mm with the axes
at the same place (panel_canvas.py): figure3a.pdf, .svg, .png to figure3d.*; the drawn curves as
figure3a_curves_scRNA-seq.csv, figure3c_curves_scRNA-seq.csv and figure3b_curves_<platform>.csv,
figure3d_curves_<platform>.csv (one column per dataset or slide, then mean, summary_of_curves,
percentile_low, percentile_high); figure3abcd_summary.csv (numbers of datasets and slides, alpha).

Usage: python figures/figure3_mean_variance.py [--panels a b c d] [--out DIR] [--size-mm WIDTH HEIGHT]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import curve_fit
from statsmodels.nonparametric.smoothers_lowess import lowess

import display_names as names
from panel_canvas import MM, SMALL, STYLE, check_arial, place, place_key, plain_ticks, save, y_label_below_corner

SIZE = (60.0, 44.0)                 # canvas of each panel, mm
MARGINS = (13.5, 3.0, 8.5, 1.5)     # of the axes: left, right, bottom, top, mm
LOWESS_FRACTION = 0.6
GRID_POINTS = 200
BAND = (2.5, 97.5)
NB_ALPHA_SCRNASEQ = 1.886
POISSON_STYLE = {"color": "#999999", "linestyle": "--", "linewidth": 0.75}
NB_STYLE = {"color": "#D62728", "linestyle": "-.", "linewidth": 0.9}
SUMMARY_WIDTH = 1.0
SCRNASEQ_LAYERS = {"a": "counts", "c": "logcounts"}
SPATIAL_LAYERS = {"b": "none", "d": "none-log(x+1)"}
RAW_PANELS = ("a", "b")
KEY_PLACES = ("upper left", "lower right", "upper right", "lower left", "center right")
KEY_STYLE = dict(fontsize=SMALL, handlelength=2.0, handletextpad=0.5, labelspacing=0.25, borderpad=0.2,
                 borderaxespad=0.3)


def nb_alpha(mean, variance):
    """Overdispersion of variance = mean + alpha * mean ** 2, fitted on the log10 scale (NaN for fewer than
    50 genes of positive mean and variance)."""
    keep = (mean > 0) & (variance > 0)
    mu, var = mean[keep], variance[keep]
    if len(mu) < 50:
        return np.nan

    def log_nb(log_mu, alpha):
        m = 10 ** log_mu
        return np.log10(m + alpha * m ** 2)

    popt, _ = curve_fit(log_nb, np.log10(mu), np.log10(var), p0=[0.1], bounds=(1e-8, np.inf), maxfev=5000)
    return float(popt[0])


def group_curves(table, by, raw):
    """LOWESS curve of every member (column by) of one group on the grid spanning the range of means of the
    group; a curve is NaN outside the range of means of its own member. Genes of positive mean and variance
    enter. Returns the grid, the curves (members x grid points) and the member names in sorted order."""
    valid = table[(table["mean"] > 0) & (table["variance"] > 0)]
    lo, hi = valid["mean"].min(), valid["mean"].max()
    grid = np.geomspace(lo, hi, GRID_POINTS) if raw else np.linspace(lo, hi, GRID_POINTS)
    curves, members = [], []
    for member, data in valid.groupby(by, sort=True):
        x, y = data["mean"].to_numpy(), data["variance"].to_numpy()
        if raw:
            curve = 10 ** lowess(np.log10(y), np.log10(x), xvals=np.log10(grid), frac=LOWESS_FRACTION)
        else:
            curve = lowess(y, x, xvals=grid, frac=LOWESS_FRACTION)
        if not np.isfinite(curve).all():
            raise ValueError(f"non-finite LOWESS values for {member}")
        curves.append(np.where((grid >= x.min()) & (grid <= x.max()), curve, np.nan))
        members.append(member)
    return grid, np.asarray(curves), members


def summarize(curves):
    """Pointwise median and percentiles BAND of the curves, over the curves that reach each grid point."""
    lower, upper = np.nanpercentile(curves, BAND, axis=0)
    return np.nanmedian(curves, axis=0), lower, upper


def curve_table(grid, curves, columns):
    median, lower, upper = summarize(curves)
    return pd.DataFrame(curves.T, columns=columns).assign(
        mean=grid, summary_of_curves=median, percentile_low=lower, percentile_high=upper)


def new_axes(size):
    left, right, bottom, top = MARGINS
    fig = plt.figure(figsize=(size[0] * MM, size[1] * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    place(fig, ax, left, bottom, size[0] - left - right, size[1] - bottom - top)
    return fig, ax


def finish(fig, ax, handles, base):
    plain_ticks(ax)
    place_key(fig, ax, handles, KEY_PLACES, **KEY_STYLE)
    y_label_below_corner(fig, ax)
    save(fig, base)


def draw_scrnaseq(panel, statistics, out, size=SIZE):
    """Panel a or c from the per-gene statistics of the scRNA-seq datasets (columns dataset, mean, variance)."""
    raw = panel in RAW_PANELS
    grid, curves, datasets = group_curves(statistics, "dataset", raw)
    median, lower, upper = summarize(curves)
    rows = []
    with mpl.rc_context(STYLE):
        fig, ax = new_axes(size)
        for curve in curves:
            ax.plot(grid, curve, color="#777777", alpha=0.30, linewidth=0.4)
        ax.fill_between(grid, lower, upper, color="#9B9B9B", alpha=0.20, linewidth=0)
        ax.plot(grid, median, color="#202020", linewidth=SUMMARY_WIDTH)
        ax.plot(grid, grid, **POISSON_STYLE, zorder=5)
        handles = [Line2D([], [], color="#777777", alpha=0.5, linewidth=0.4, label="Individual datasets"),
                   Line2D([], [], **POISSON_STYLE, label="Poisson reference (y = x)")]
        if raw:
            ax.plot(grid, grid + NB_ALPHA_SCRNASEQ * grid ** 2, **NB_STYLE, zorder=6)
            handles.append(Line2D([], [], **NB_STYLE, label="Negative binomial"))
            ax.set(xscale="log", yscale="log", xlabel="Mean count", ylabel="Count variance")
            rows.append({"panel": panel, "quantity": "nb_alpha_reference", "value": NB_ALPHA_SCRNASEQ,
                         "n_slides": np.nan})
        else:
            ax.set(xlabel="Mean log-normalized expression", ylabel="Variance of log-normalized\nexpression",
                   ylim=(0, None))
        handles.extend([Patch(facecolor="#9B9B9B", alpha=0.20, edgecolor="none", label="95% percentile range"),
                        Line2D([], [], color="#202020", linewidth=SUMMARY_WIDTH, label="Median LOWESS")])
        rows.append({"panel": panel, "quantity": "scrnaseq_datasets", "value": len(datasets), "n_slides": np.nan})
        curve_table(grid, curves, datasets).to_csv(
            os.path.join(out, f"figure3{panel}_curves_scRNA-seq.csv"), index=False)
        finish(fig, ax, handles, os.path.join(out, f"figure3{panel}"))
    return rows


def draw_spatial(panel, table, out, size=SIZE):
    """Panel b or d from the rows of one layer of gene_mean_variance.csv (columns run, mean, variance)."""
    raw = panel in RAW_PANELS
    table = table.assign(platform=table["run"].map(names.platform_of))
    rows = []
    with mpl.rc_context(STYLE):
        fig, ax = new_axes(size)
        positive = table[(table["mean"] > 0) & (table["variance"] > 0)]
        lo, hi = positive["mean"].min(), positive["mean"].max()
        reference = np.geomspace(lo, hi, GRID_POINTS) if raw else np.linspace(lo, hi, GRID_POINTS)
        ax.plot(reference, reference, **POISSON_STYLE, zorder=1)
        handles = [Line2D([], [], **POISSON_STYLE, label="Poisson reference (y = x)")]
        if raw:
            alphas = [nb_alpha(d["mean"].to_numpy(), d["variance"].to_numpy()) for _, d in table.groupby("run")]
            alpha = float(np.nanmedian(alphas))
            ax.plot(reference, reference + alpha * reference ** 2, **NB_STYLE, zorder=6)
            handles.append(Line2D([], [], **NB_STYLE, label="Negative binomial"))
            rows.append({"panel": panel, "quantity": "nb_alpha_median_over_slides", "value": alpha,
                         "n_slides": int(np.isfinite(alphas).sum())})
        for platform in names.PLATFORMS:
            color = names.PLATFORM_COLORS[platform]
            grid, curves, runs = group_curves(table[table["platform"] == platform], "run", raw)
            median, lower, upper = summarize(curves)
            for curve in curves:
                ax.plot(grid, curve, color=color, linewidth=0.3, alpha=0.30, zorder=2)
            ax.fill_between(grid, lower, upper, color=color, alpha=0.18, linewidth=0, zorder=3)
            ax.plot(grid, median, color=color, linewidth=SUMMARY_WIDTH, zorder=5)
            handles.append(Line2D([], [], color=color, linewidth=SUMMARY_WIDTH, label=platform))
            curve_table(grid, curves, [names.slide_name(r) for r in runs]).to_csv(
                os.path.join(out, f"figure3{panel}_curves_{platform}.csv"), index=False)
            rows.append({"panel": panel, "quantity": f"slides_{platform}", "value": len(runs),
                         "n_slides": len(runs)})
        if raw:
            ax.set(xscale="log", yscale="log", xlabel="Mean count", ylabel="Count variance")
        else:
            ax.set(xlabel="Mean of log(x + 1) counts", ylabel="Variance of log(x + 1) counts", ylim=(0, None))
        finish(fig, ax, handles, os.path.join(out, f"figure3{panel}"))
    return rows


def main():
    from bistro_benchmark_paths import SCRNASEQ_STATS_DIR, figure_path, load_table
    from scrnaseq_inputs import load_scrnaseq_statistics

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panels", nargs="+", default=["a", "b", "c", "d"], choices=["a", "b", "c", "d"])
    ap.add_argument("--out", default=None, help="folder of the panels (default <BISTRO_FIGURES_DIR>/panels)")
    ap.add_argument("--size-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"), default=SIZE,
                    help="canvas of each panel")
    args = ap.parse_args()
    check_arial()
    out = args.out or figure_path("panels")
    os.makedirs(out, exist_ok=True)
    size = tuple(args.size_mm)
    rows = []
    for panel in sorted(set(args.panels) & set(SCRNASEQ_LAYERS)):
        rows += draw_scrnaseq(panel, load_scrnaseq_statistics(SCRNASEQ_STATS_DIR, SCRNASEQ_LAYERS[panel]), out, size)
    spatial_panels = sorted(set(args.panels) & set(SPATIAL_LAYERS))
    if spatial_panels:
        spatial = load_table("gene_mean_variance.csv")
        for panel in spatial_panels:
            rows += draw_spatial(panel, spatial[spatial["layer"] == SPATIAL_LAYERS[panel]], out, size)
    pd.DataFrame(rows).to_csv(os.path.join(out, "figure3abcd_summary.csv"), index=False)


if __name__ == "__main__":
    main()
