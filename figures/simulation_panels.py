#!/usr/bin/env python3
"""Panels drawn from the simulated slides: Figure 2l and Figure 3f, each at its printed size.

Steps (first argument):
  moments  per-gene mean and variance of every simulated count matrix, on raw counts and after
           log(x + 1); one file per source of the simulation parameters (moments_<source>.npz)
  3f       mean-variance trends of the simulated data, read from those files: one plot on raw counts
           (logarithmic axes), one after log(x + 1) (linear axes), one key for both plots; the drawn
           curves are written as <name>_source_data.csv
  2l       cells of one simulated slide as discs coloured by domain, on the grid of the FOVs (fields of
           view), with an arrow beside the square from the first to the last line of FOVs, the direction
           along which the simulated degradation grows (--no-gradient leaves the arrow out); the cells are
           written as <name>_source_data.csv

The simulated slides are read from BISTRO_SIM_ZARR_ROOT (--simulations): one folder per source of the
simulation parameters (SOURCES: CosMx, Xenium, MERSCOPE and scRNA-seq, single-cell RNA sequencing), each
simulation a folder sim_XXXX with sim_XXXX_raw.zarr (no degradation) and sim_XXXX_degraded.zarr; the cell
table is the group tables/filtered of the archive.

Trend of one simulation (3f): LOWESS (locally weighted scatterplot smoothing, fraction LOWESS_FRACTION) of
the variance on the mean over its genes, fitted on the natural logarithm of both for the raw counts and on
the values themselves after log(x + 1), evaluated on a grid shared by the simulations of one source. The
line is the median over the simulations and the band their 2.5th to 97.5th percentiles.

Usage:
  python figures/simulation_panels.py moments [--simulations DIR] [--out DIR] [--workers 8] [--overwrite]
  python figures/simulation_panels.py 3f [--moments DIR] [--out DIR] [--name figure3f] [--width 140]
  python figures/simulation_panels.py 2l [--layout <sim_XXXX_degraded.zarr>] [--out DIR] [--name figure2l]
                                         [--no-gradient]

Panels are written as <name>.pdf, <name>.svg and <name>.png (300 dpi) on a canvas of exactly the given
size (3f: --width x 42 mm; 2l: 50 x 50 mm), in --out (default <BISTRO_FIGURES_DIR>/panels); the axes are
placed by margins in millimetres. Text is Arial (PDF font type 42, SVG text as text); the top-left corner
of the canvas (4.5 x 4 mm) holds no text.
"""
import argparse
import glob
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullFormatter, NullLocator

import display_names as names
from svg_text import save_figure

MM = 1 / 25.4
PT_PER_MM = 72 / 25.4

# Source of the simulation parameters: (name in the key, folder of its simulations).
SOURCES = [("CosMx", "PRODUCTION_RUN_CosMx"), ("Xenium", "PRODUCTION_RUN_Xenium"),
           ("MERSCOPE", "PRODUCTION_RUN_MERFISH"), ("scRNA-seq", "PRODUCTION_RUN_SC_4")]
SCRNASEQ_COLOR = "#999999"          # TECH_COLORS["scRNAseq"] of figure3_cohort.py
REFERENCE_STYLE = {"color": "#555555", "linestyle": (0, (3, 2)), "linewidth": 0.6}

GRID_POINTS = 200
LOWESS_FRACTION = 0.2
BAND = (2.5, 97.5)
MIN_GENES = 20                      # a simulation with fewer genes of positive mean and variance has no trend
MIN_SHARE = 0.5                     # grid points covered by fewer than this share of the trends are not drawn

# Simulated slide of panel 2l (relative to the folder of the simulations) and its drawing.
LAYOUT = os.path.join("PRODUCTION_RUN_CosMx", "sim_0000", "sim_0000_degraded.zarr")
DOMAIN_COLORS = {"Immune": "#1B9E77", "Stroma": "#D95F02", "Tumor": "#7570B3"}
DOMAIN_LABELS = {"Immune": "Immune", "Stroma": "Stroma", "Tumor": "Tumour"}
FOV_SIZE = 500.0                    # side of one FOV, in the units of the cell coordinates
DISC_DIAMETER = 52.0                # diameter of one disc in the same units
MAX_CELLS = 50000                   # largest number of discs drawn as vector marks

RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 6,
    "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.labelpad": 2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": True, "text.color": "black", "axes.labelcolor": "black",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.default": "regular",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
    "savefig.transparent": True, "legend.frameon": False,
}


# ---------------------------------------------------------------------------
# Canvas, checks and files
# ---------------------------------------------------------------------------
def check_arial():
    from matplotlib import font_manager
    try:
        path = font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError:
        path = ""
    if "arial" not in os.path.basename(path).lower():
        sys.exit("Arial is not found by matplotlib: install the font and rebuild the font cache of matplotlib")


def panel(width_mm, height_mm):
    """Figure of exactly this size, without a background patch."""
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    fig.patch.set_visible(False)
    return fig


def add_axes_mm(fig, left, top, width, height):
    """Axes placed by the distance of its left and top edges from the top-left corner of the canvas (mm)."""
    w, h = fig.get_figwidth() / MM, fig.get_figheight() / MM
    ax = fig.add_axes((left / w, 1 - (top + height) / h, width / w, height / h))
    ax.patch.set_visible(False)
    return ax


def ink_boxes(fig):
    """Bounding box of every drawn text and key of the figure, in mm from the top-left corner."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    height = fig.get_figheight() / MM
    outside = set()                 # labels of ticks beyond the axis limits exist but are not drawn
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = hi - lo
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 * span <= tick.get_loc() <= hi + 1e-9 * span:
                    outside.update((tick.label1, tick.label2))
    boxes = []
    to_mm = 25.4 / fig.dpi
    for artist in fig.findobj(lambda a: isinstance(a, (mpl.text.Text, mpl.legend.Legend))):
        is_text = isinstance(artist, mpl.text.Text)
        if not artist.get_visible() or artist in outside or (is_text and not artist.get_text().strip()):
            continue
        box = artist.get_window_extent(renderer)
        boxes.append((box.x0 * to_mm, height - box.y1 * to_mm, box.x1 * to_mm, height - box.y0 * to_mm, artist))
    return boxes


def check_canvas(fig, corner=(4.5, 4.0)):
    """Stop if a text or key leaves the canvas or enters its top-left corner (width, height in mm)."""
    width, height = fig.get_figwidth() / MM, fig.get_figheight() / MM
    for x0, y0, x1, y1, artist in ink_boxes(fig):
        name = artist.get_text() if isinstance(artist, mpl.text.Text) else "key"
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            sys.exit(f"'{name}' leaves the canvas: {x0:.2f}, {y0:.2f} to {x1:.2f}, {y1:.2f} mm")
        if x0 < corner[0] and y0 < corner[1]:
            sys.exit(f"'{name}' enters the top-left corner of the canvas: starts at {x0:.2f}, {y0:.2f} mm")


def save(fig, base):
    """Write base.pdf, base.svg (explicit Arial attributes) and base.png."""
    check_canvas(fig)
    fig.savefig(base + ".pdf")
    save_figure(fig, base + ".svg")
    fig.savefig(base + ".png", dpi=300)
    plt.close(fig)
    print("saved", base)


# ---------------------------------------------------------------------------
# moments: per-gene mean and variance of every simulation
# ---------------------------------------------------------------------------
def read_counts(archive):
    """Count matrix (cells x genes, dense) of the group tables/filtered of one simulation archive."""
    import zarr
    from anndata.experimental import read_elem
    from scipy import sparse
    counts = read_elem(zarr.open(os.path.join(archive, "tables", "filtered"), mode="r")["X"])
    return np.asarray(counts.todense()) if sparse.issparse(counts) else np.asarray(counts)


def gene_moments(archive):
    """Name of the archive, number of cells, and per-gene mean and variance of the counts and of log(x + 1)."""
    counts = read_counts(archive)
    logged = np.log1p(counts)
    return (os.path.basename(archive), counts.shape[0],
            counts.mean(axis=0), counts.var(axis=0), logged.mean(axis=0), logged.var(axis=0))


def step_moments(args):
    os.makedirs(args.out, exist_ok=True)
    for name, folder in SOURCES:
        target = os.path.join(args.out, f"moments_{name}.npz")
        if os.path.isfile(target) and not args.overwrite:
            print("kept", target)
            continue
        archives = sorted(glob.glob(os.path.join(args.simulations, folder, "sim_*", "sim_*_raw.zarr")))
        if not archives:
            sys.exit(f"no sim_*/sim_*_raw.zarr in {os.path.join(args.simulations, folder)}")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(gene_moments, archives))
        genes = {len(r[2]) for r in results}
        if len(genes) != 1:
            sys.exit(f"{name}: simulations with different numbers of genes: {sorted(genes)}")
        np.savez_compressed(
            target, simulation=np.array([r[0] for r in results]), cells=np.array([r[1] for r in results]),
            mean_raw=np.vstack([r[2] for r in results]), variance_raw=np.vstack([r[3] for r in results]),
            mean_log=np.vstack([r[4] for r in results]), variance_log=np.vstack([r[5] for r in results]))
        print(f"saved {target}: {len(results)} simulations, {genes.pop()} genes")


# ---------------------------------------------------------------------------
# 3f: mean-variance trends
# ---------------------------------------------------------------------------
def trends(means, variances, logarithmic):
    """Summary of the LOWESS trends of the simulations of one source.

    means, variances: arrays simulations x genes. Genes of positive mean and variance enter the fit.
    logarithmic: the trend is fitted on the natural logarithm of both quantities and returned on the
    count scale; otherwise it is fitted on the quantities themselves.
    Returns grid, median, lower and upper percentile (NaN where fewer than MIN_SHARE of the trends
    reach) and the number of simulations with a trend.
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess
    positive = means[means > 0]
    lo, hi = positive.min(), positive.max()
    grid = np.geomspace(lo, hi, GRID_POINTS) if logarithmic else np.linspace(lo, hi, GRID_POINTS)
    curves = []
    for mean, variance in zip(means, variances):
        keep = (mean > 0) & (variance > 0)
        if keep.sum() < MIN_GENES:
            continue
        x, y = mean[keep], variance[keep]
        at = grid
        if logarithmic:
            x, y, at = np.log(x), np.log(y), np.log(grid)
        fit = lowess(y, x, frac=LOWESS_FRACTION, return_sorted=True)
        curve = np.interp(at, fit[:, 0], fit[:, 1], left=np.nan, right=np.nan)
        if logarithmic:
            curve = np.exp(curve)
        curves.append(curve)
    curves = np.vstack(curves)
    covered = np.isfinite(curves).sum(axis=0) >= MIN_SHARE * len(curves)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # grid points that no trend reaches
        median = np.nanmedian(curves, axis=0)
        lower, upper = np.nanpercentile(curves, BAND, axis=0)
    for values in (median, lower, upper):
        values[~covered] = np.nan
    return grid, median, lower, upper, len(curves)


def decade_ticks(ax):
    """Plain numbers on logarithmic axes, one tick every two decades (0.001, 0.1, 10, ...), no minor
    ticks: the tick values of the mean-variance panels of the slides (figure3_mean_variance.py)."""
    formatter = FuncFormatter(lambda value, position: f"{value:g}")
    for axis in (ax.xaxis, ax.yaxis):
        lo, hi = axis.get_view_interval()
        decades = np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi)) + 1)
        axis.set_major_locator(FixedLocator(list(10.0 ** decades[decades % 2 == 1])))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(formatter)
        axis.set_minor_formatter(NullFormatter())


def step_3f(args):
    colors = dict(names.PLATFORM_COLORS, **{"scRNA-seq": SCRNASEQ_COLOR})
    os.makedirs(args.out, exist_ok=True)
    stem = args.name
    width, height = args.width, 42.0
    key_top, axes_top, axes_height = 0.9, 5.0, 30.0
    left, between, right = 12.8, 9.7, 1.5
    axes_width = (width - left - between - right) / 2.0
    lefts = (left, left + axes_width + between)
    # the widest trend is drawn first and the narrowest last, so that each one shows where they coincide
    order = ["scRNA-seq", "MERSCOPE", "CosMx", "Xenium"]

    rows, drawn = [], {}
    for name, _ in SOURCES:
        data = np.load(os.path.join(args.moments, f"moments_{name}.npz"))
        for scale, logarithmic in (("raw counts", True), ("log(x + 1)", False)):
            suffix = "raw" if logarithmic else "log"
            grid, median, lower, upper, n = trends(data[f"mean_{suffix}"], data[f"variance_{suffix}"], logarithmic)
            keep = np.isfinite(median)
            drawn[name, scale] = (grid[keep], median[keep], lower[keep], upper[keep])
            rows.append(pd.DataFrame({
                "source": name, "scale": scale, "simulations": n, "genes_per_simulation": data["mean_raw"].shape[1],
                "mean": grid[keep], "median_variance": median[keep],
                "percentile_2.5": lower[keep], "percentile_97.5": upper[keep]}))
            print(f"{name:10s} {scale:11s} n={n} mean {grid[keep].min():.4g} to {grid[keep].max():.4g}, "
                  f"variance {median[keep].min():.4g} to {median[keep].max():.4g}")

    with mpl.rc_context(RC):
        check_arial()
        fig = panel(width, height)
        axes = [add_axes_mm(fig, left, axes_top, axes_width, axes_height) for left in lefts]
        for ax, scale in zip(axes, ("raw counts", "log(x + 1)")):
            reach = np.concatenate([drawn[name, scale][0] for name, _ in SOURCES])
            lo, hi = reach.min(), reach.max()
            reference = np.geomspace(lo, hi, 50) if scale == "raw counts" else np.linspace(lo, hi, 50)
            ax.plot(reference, reference, zorder=1, **REFERENCE_STYLE)
            for name in order:
                grid, median, lower, upper = drawn[name, scale]
                ax.fill_between(grid, lower, upper, color=colors[name], alpha=0.15, linewidth=0, zorder=2)
                ax.plot(grid, median, color=colors[name], linewidth=1.0, zorder=3, solid_capstyle="butt")
            ax.set_xlabel("Mean expression")
            if scale == "raw counts":
                ax.set(xscale="log", yscale="log")
                ax.set_ylabel("Variance (raw counts)")
                decade_ticks(ax)
            else:
                ax.set_ylabel("Variance, log(x + 1)")
                ax.xaxis.set_major_locator(MultipleLocator(1))
                ax.yaxis.set_major_locator(MultipleLocator(1))
        handles = [Line2D([], [], color=colors[name], linewidth=1.0, label=name) for name, _ in SOURCES]
        handles.append(Line2D([], [], label="Var = Mean", **REFERENCE_STYLE))
        key_center = (lefts[0] + lefts[1] + axes_width) / 2
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=6,
                   bbox_to_anchor=(key_center / width, 1 - key_top / height), borderaxespad=0, borderpad=0,
                   handlelength=2.0, handletextpad=0.5, columnspacing=1.6)
        save(fig, os.path.join(args.out, stem))
    pd.concat(rows).to_csv(os.path.join(args.out, f"{stem}_source_data.csv"), index=False)
    print("saved", os.path.join(args.out, f"{stem}_source_data.csv"))


# ---------------------------------------------------------------------------
# 2l: simulated tissue layout
# ---------------------------------------------------------------------------
def read_layout(archive):
    """Coordinates and domain of the cells of one simulation (group tables/filtered/obs)."""
    import zarr
    from anndata.experimental import read_elem
    cells = read_elem(zarr.open(os.path.join(archive, "tables", "filtered"), mode="r")["obs"])
    return cells[["x", "y", "cell_type"]].astype({"cell_type": str})


def step_2l(args):
    os.makedirs(args.out, exist_ok=True)
    cells = read_layout(args.layout)
    domains = sorted(cells["cell_type"].unique())
    unknown = set(domains) - set(DOMAIN_COLORS)
    if unknown:
        sys.exit(f"domains without a colour: {sorted(unknown)}")
    if len(cells) > MAX_CELLS:
        sys.exit(f"{len(cells)} cells: more than a vector layer holds")
    columns = int(np.ceil(cells["x"].max() / FOV_SIZE))
    lines = int(np.ceil(cells["y"].max() / FOV_SIZE))
    if cells["x"].min() < 0 or cells["y"].min() < 0:
        sys.exit("cell coordinates below zero")
    extent_x, extent_y = columns * FOV_SIZE, lines * FOV_SIZE

    width, height = 50.0, 50.0
    side, left, top = 44.5, 5.0, 0.5
    square_height = side * extent_y / extent_x
    with mpl.rc_context(RC):
        check_arial()
        fig = panel(width, height)
        ax = add_axes_mm(fig, left, top, side, square_height)
        ax.set(xlim=(0, extent_x), ylim=(0, extent_y))
        ax.set_axis_off()
        ground = Rectangle((0, 0), extent_x, extent_y, facecolor="black", edgecolor="none", linewidth=0, zorder=0)
        ax.add_patch(ground)
        diameter_pt = DISC_DIAMETER / extent_x * side * PT_PER_MM
        for domain in domains:
            part = cells[cells["cell_type"] == domain]
            ax.scatter(part["x"], part["y"], s=diameter_pt ** 2, color=DOMAIN_COLORS[domain], linewidths=0,
                       zorder=2, clip_on=True)
        for k in range(1, columns):
            ax.plot([k * FOV_SIZE] * 2, [0, extent_y], color="white", linewidth=0.35, zorder=3,
                    solid_capstyle="butt")
        for k in range(1, lines):
            ax.plot([0, extent_x], [k * FOV_SIZE] * 2, color="white", linewidth=0.35, zorder=3,
                    solid_capstyle="butt")
        handles = [Line2D([], [], linestyle="none", marker="o", markersize=3.2, markeredgewidth=0,
                          markerfacecolor=DOMAIN_COLORS[d], label=DOMAIN_LABELS[d]) for d in domains]
        if not args.no_gradient:
            # FOVs are numbered line by line from y = 0; the degradation grows with that number
            x = (left - 1.6) / width
            y0, y1 = 1 - (top + square_height) / height, 1 - (top + 5.0) / height
            fig.add_artist(mpl.patches.FancyArrowPatch(
                (x, y0), (x, y1), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=5,
                linewidth=0.5, color="black", shrinkA=0, shrinkB=0))
            fig.text((left - 2.4) / width, (y0 + y1) / 2, "Degradation", rotation=90, ha="right", va="center",
                     fontsize=6)
        key_y = top + square_height + 1.3
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=6,
                   bbox_to_anchor=((left + side / 2) / width, 1 - key_y / height), borderaxespad=0, borderpad=0,
                   handlelength=0.8, handletextpad=0.3, columnspacing=2.0)
        save(fig, os.path.join(args.out, args.name))
    counts = cells["cell_type"].value_counts()
    print(f"{len(cells)} cells, {columns} x {lines} FOVs of side {FOV_SIZE:g}; "
          + ", ".join(f"{d}: {counts[d]}" for d in domains))
    cells.rename(columns={"cell_type": "domain"}).to_csv(os.path.join(args.out, f"{args.name}_source_data.csv"),
                                                        index_label="cell")
    print("saved", os.path.join(args.out, f"{args.name}_source_data.csv"))


def main():
    from bistro_benchmark_paths import FIGURES_DIR, SIM_ZARR_ROOT
    panels = os.path.join(FIGURES_DIR, "panels")
    moments = os.path.join(panels, "figure3f_moments")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("moments")
    p.add_argument("--simulations", default=SIM_ZARR_ROOT,
                   help="folder with one folder of simulations per source (default BISTRO_SIM_ZARR_ROOT)")
    p.add_argument("--out", default=moments, help="default <BISTRO_FIGURES_DIR>/panels/figure3f_moments")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(run=step_moments)
    p = steps.add_parser("3f")
    p.add_argument("--moments", default=moments,
                   help="folder with the moments_<source>.npz files (default <BISTRO_FIGURES_DIR>/panels/figure3f_moments)")
    p.add_argument("--out", default=panels, help="default <BISTRO_FIGURES_DIR>/panels")
    p.add_argument("--name", default="figure3f")
    p.add_argument("--width", type=float, default=140.0, help="canvas width in mm (the height is 42 mm)")
    p.set_defaults(run=step_3f)
    p = steps.add_parser("2l")
    p.add_argument("--layout", default=os.path.join(SIM_ZARR_ROOT, LAYOUT),
                   help="one simulation archive, sim_XXXX_degraded.zarr (default: LAYOUT under BISTRO_SIM_ZARR_ROOT)")
    p.add_argument("--out", default=panels, help="default <BISTRO_FIGURES_DIR>/panels")
    p.add_argument("--name", default="figure2l")
    p.add_argument("--no-gradient", action="store_true",
                   help="leave out the arrow along the direction in which the degradation grows")
    p.set_defaults(run=step_2l)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
