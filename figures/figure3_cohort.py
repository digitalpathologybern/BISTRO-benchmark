"""Figure 3 panels drawn from the benchmark cohort tables, and Supplementary Fig. 10.

  E   dynamic_range_comparison       per-gene mean expression of the raw counts, one box per slide in the
                                     slide order of Figure 1C, and of the pooled scRNA-seq reference
  G   pc1_correlation_heatmap        mean Spearman correlation between per-gene mean and |PC1 loading|
  H   cv_ridge_main (+ _legend)      binned coefficient of variation (CV) of per-gene variance,
                                     raw, log(x+1) and square root
  S10 Supplementary Fig. 10: supp-figure10/supp_fig10_cv_ridge, the binned CV for every transformation

The plotting functions are those of figure3.ipynb (cells 4 and 6). Tables are read from
BISTRO_TABLES_DIR, the scRNA-seq statistics from BISTRO_SCRNASEQ_STATS_DIR. Every panel is written as
SVG (editable Arial text), PDF and PNG (300 dpi), with the plotted values as CSV.

Usage: python figures/figure3_cohort.py [--subdir cohort] [--panels E G GP H S10]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")

import svg_text
from bistro_benchmark_paths import SCRNASEQ_STATS_DIR, load_table, figure_path
from display_names import PLATFORMS, SLIDE_ORDER, method_name, platform_of, slide_name
from scrnaseq_inputs import validate_scrnaseq_inputs


def save_figure(fig, savepath, **kwargs):
    """Write the figure as SVG, PDF and PNG under the name of savepath."""
    base = os.path.splitext(savepath)[0]
    svg_text.save_figure(fig, base + ".svg", **kwargs)
    kw = {k: v for k, v in kwargs.items() if k != "dpi"}
    fig.savefig(base + ".pdf", dpi=kwargs.get("dpi", 300), **kw)
    fig.savefig(base + ".png", dpi=300, **kw)
    plt.close(fig)
    print("saved", base)


# =====================================================================
# Panel E (figure3.ipynb, cell 4)
# =====================================================================
"""
Dynamic range of mean gene expression across spatial transcriptomics
and scRNA-seq datasets.

Nature Methods style, single-column (89 mm) or double-column (183 mm).

Inputs
------
1. Spatial transcriptomics: gene_mean_variance.csv of the aggregated
   tables (columns: run, dataset, technology, layer, geneID, mean, variance).

2. scRNA-seq: per-dataset CSV files with columns 'mean' and 'variance'.
   Loaded from BISTRO_SCRNASEQ_STATS_DIR. Each file contributes one boxplot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ──────────────────────────────────────────────────────────────────────
# Nature Methods style (consistent with mean-variance plots)
# ──────────────────────────────────────────────────────────────────────
MM_TO_INCH = 1 / 25.4
SINGLE_COL = 89 * MM_TO_INCH
DOUBLE_COL = 183 * MM_TO_INCH

mpl.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size":         7,
    "axes.titlesize":    8,
    "axes.labelsize":    7,
    "xtick.labelsize":   6,
    "ytick.labelsize":   6,
    "legend.fontsize":   6,
    "axes.linewidth":    0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size":  3,
    "ytick.major.size":  3,
    "lines.linewidth":   1.0,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
    "svg.fonttype":      "none",
    "savefig.dpi":       300,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ──────────────────────────────────────────────────────────────────────
# Colour palette: muted, colourblind-friendly, print-safe
# ──────────────────────────────────────────────────────────────────────
TECH_COLORS = {
    "CosMx":    "#32866C",   # platform colours of display_names.PLATFORM_COLORS
    "Xenium":   "#387DAA",
    "MERSCOPE": "#C67836",
    "scRNAseq": "#999999",   # neutral gray
}
SCRNASEQ_LABEL = "scRNA-seq"


# ──────────────────────────────────────────────────────────────────────
# Data loading helpers
# ──────────────────────────────────────────────────────────────────────
def load_spatial_data(table: str = "gene_mean_variance.csv") -> pd.DataFrame:
    """
    Per-gene mean expression of the raw counts layer ('none') of every
    benchmark run, from the aggregated table (aggregate/aggregate_runs.py).
    Returns DataFrame with columns: run, dataset (slide name of display_names), mean, technology.
    """
    combined = load_table(table)
    combined = combined[combined["layer"] == "none"].copy()
    combined["dataset"] = combined["run"].map(slide_name)
    combined = combined[["run", "dataset", "mean", "technology"]]
    print(f"Spatial data: {combined['dataset'].nunique()} datasets, "
          f"{len(combined):,} gene-level rows")
    return combined


def load_scrnaseq_data(data_dir: str, merge: bool = True) -> pd.DataFrame:
    """
    Load per-dataset scRNA-seq CSVs (columns: mean, variance).
    Each CSV becomes one dataset. Only 'counts_stats' files are used.

    Parameters
    ----------
    data_dir : folder containing per-dataset CSV files.
    merge : if True, all scRNA-seq datasets get label 'scRNAseq';
            if False, each keeps its filename as dataset name.
    """
    frames = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".csv"):
            continue
        # Only raw counts (skip logcounts)
        if "logcounts_stats" in fname:
            continue
        if "counts_stats" not in fname:
            continue

        df = pd.read_csv(os.path.join(data_dir, fname))
        df = df.dropna(subset=["mean"])
        df = df[np.isfinite(df["mean"])]

        dataset_name = fname.replace("_counts_stats.csv", "").replace(".csv", "")
        df["dataset"] = SCRNASEQ_LABEL if merge else dataset_name
        df["technology"] = "scRNAseq"
        frames.append(df[["dataset", "mean", "technology"]])
        print(f"  scRNAseq loaded: {fname}  ({len(df)} genes)")

    combined = pd.concat(frames, ignore_index=True)
    print(f"scRNAseq data: {combined['dataset'].nunique()} group(s), "
          f"{len(combined):,} gene-level rows\n")
    return combined


# ──────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────
def plot_dynamic_range(
    df_spatial: pd.DataFrame,
    df_scrnaseq: pd.DataFrame,
    *,
    title: str = "",
    savepath: str = "",
):
    """
    Horizontal boxplot of mean gene expression per slide, coloured by platform, x-axis on log
    scale. Slides in the order of Figure 1C (display_names.SLIDE_ORDER), the scRNA-seq reference
    last; a bracket with the platform name at the right of each group of slides.

    Parameters
    ----------
    df_spatial : DataFrame with columns [run, dataset, mean, technology]; dataset is the slide name.
    df_scrnaseq : DataFrame with columns [dataset, mean, technology].
    """

    # ── Combine ───────────────────────────────────────────────────
    combined = pd.concat([df_spatial, df_scrnaseq], ignore_index=True)

    # ── Order: slide order of Figure 1C, then the scRNA-seq reference ─
    combined["_rank"] = combined["run"].map(SLIDE_ORDER).fillna(len(SLIDE_ORDER))
    dataset_order = (
        combined[["dataset", "technology", "_rank"]]
        .drop_duplicates()
        .sort_values(["_rank", "dataset"])
    )
    if dataset_order["dataset"].duplicated().any():
        raise ValueError("one row label for two slides")
    ordered_datasets = dataset_order["dataset"].tolist()

    # Map dataset -> technology for colouring
    dataset_to_tech = dict(
        zip(dataset_order["dataset"], dataset_order["technology"])
    )

    # ── Figure size: scale height with number of datasets ─────────
    n_datasets = len(ordered_datasets)
    row_height = 0.28  # inches per boxplot row
    fig_height = max(2.0, n_datasets * row_height + 0.8)
    fig, ax = plt.subplots(figsize=(SINGLE_COL, fig_height))

    # ── Draw boxplots manually for per-box colour control ─────────
    box_data = []
    for ds in ordered_datasets:
        vals = combined.loc[combined["dataset"] == ds, "mean"].values
        box_data.append(vals[np.isfinite(vals)])

    bp = ax.boxplot(
        box_data,
        positions=range(n_datasets),
        vert=False,
        widths=0.6,
        patch_artist=True,
        showfliers=True,
        flierprops=dict(
            marker=".", markersize=1.5, markerfacecolor="#aaaaaa",
            markeredgecolor="none", alpha=0.5,
        ),
        medianprops=dict(color="#2c2c2c", linewidth=0.9),
        whiskerprops=dict(color="#555555", linewidth=0.6),
        capprops=dict(color="#555555", linewidth=0.6),
        boxprops=dict(linewidth=0.6),
    )

    # After creating the boxplot, rasterize just the flier artists
    for flier in bp["fliers"]:
        flier.set_rasterized(True)

    # Colour each box by technology
    for i, (patch, ds) in enumerate(zip(bp["boxes"], ordered_datasets)):
        tech = dataset_to_tech.get(ds, "scRNAseq")
        colour = TECH_COLORS.get(tech, "#cccccc")
        patch.set_facecolor(colour)
        patch.set_edgecolor("#444444")
        patch.set_alpha(0.80)

    # ── Axis formatting ───────────────────────────────────────────
    ax.set_yticks(range(n_datasets))
    ax.set_yticklabels(ordered_datasets)
    ax.set_xscale("log")
    ax.set_xlabel("Mean gene expression ($\\mu$)")
    ax.set_ylabel("")
    ax.invert_yaxis()  # first dataset at top

    if title:
        ax.set_title(title, fontweight="bold", loc="left", pad=6)

    # Light horizontal grid (subtle, behind boxes)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, which="major", linewidth=0.3, color="#e0e0e0")
    ax.xaxis.grid(True, which="minor", linewidth=0.15, color="#f0f0f0")
    ax.yaxis.grid(False)

    # ── Platform of each group of slides: bracket and name right of the axes ─
    rows_of = {}
    for i, ds in enumerate(ordered_datasets):
        rows_of.setdefault(dataset_to_tech.get(ds, "scRNAseq"), []).append(i)
    ytrans = ax.get_yaxis_transform()
    for plat in PLATFORMS:
        if plat not in rows_of:
            continue
        lo, hi = min(rows_of[plat]) - 0.32, max(rows_of[plat]) + 0.32
        ax.plot([1.02, 1.035, 1.035, 1.02], [lo, lo, hi, hi], color=TECH_COLORS[plat], linewidth=0.6,
                transform=ytrans, clip_on=False, solid_capstyle="butt")
        ax.text(1.06, (lo + hi) / 2, plat, transform=ytrans, rotation=270, ha="center", va="center",
                fontsize=6, color=TECH_COLORS[plat], clip_on=False)

    # ── Legend: one entry per technology ───────────────────────────
    seen_techs = []
    for ds in ordered_datasets:
        t = dataset_to_tech.get(ds, "scRNAseq")
        if t not in seen_techs:
            seen_techs.append(t)

    legend_handles = [
        mpatches.Patch(
            facecolor=TECH_COLORS.get(t, "#cccccc"),
            edgecolor="#444444", linewidth=0.5,
            label=SCRNASEQ_LABEL if t == "scRNAseq" else t, alpha=0.80,
        )
        for t in seen_techs
    ]
    # Key in the empty upper-left corner (no box reaches below 0.02 there)
    ax.legend(
        handles=legend_handles,
        frameon=False, loc="upper left",
        handlelength=1.2, handletextpad=0.4,
        borderpad=0.3, labelspacing=0.25,
    )

    ax.tick_params(axis="y", length=0)  # no tick marks on y
    # tick labels 10^k: 7.2 pt, so that the exponent (0.7 of the size) is 5 pt; one major tick per decade
    ax.tick_params(axis="x", direction="out", labelsize=7.2)
    ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=20))
    ax.xaxis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=20))

    fig.tight_layout(pad=0.4)

    if savepath:
        save_figure(fig, savepath, bbox_inches="tight", pad_inches=0.02, dpi = 600)
        print(f"Saved: {savepath}")
    plt.show()




# =====================================================================
# Panels G and H, Supplementary Fig. 10 (figure3.ipynb, cell 6)
# =====================================================================
"""
PC1-Mean expression correlation across normalizations and transformations.
Nature Methods style.

Figure A (main):   Heatmap of mean Spearman r per normalization x transformation.
Figure B (suppl):  Faceted strip plot showing per-dataset distributions.

Both include scRNA-seq as a reference.
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import pearsonr, spearmanr, gaussian_kde


# ──────────────────────────────────────────────────────────────────────
# Nature Methods style
# ──────────────────────────────────────────────────────────────────────
MM_TO_INCH = 1 / 25.4
SINGLE_COL = 89 * MM_TO_INCH
DOUBLE_COL = 183 * MM_TO_INCH

mpl.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size":         7,
    "axes.titlesize":    8,
    "axes.labelsize":    7,
    "xtick.labelsize":   6,
    "ytick.labelsize":   6,
    "legend.fontsize":   5.5,
    "axes.linewidth":    0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size":  3,
    "ytick.major.size":  3,
    "lines.linewidth":   1.0,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
    "svg.fonttype":      "none",
    "savefig.dpi":       300,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ──────────────────────────────────────────────────────────────────────
# Wong (2011) colorblind-safe palette (Nature Methods)
# ──────────────────────────────────────────────────────────────────────
WONG = {
    "orange":     "#E69F00",
    "sky_blue":   "#56B4E9",
    "green":      "#009E73",
    "yellow":     "#F0E442",
    "blue":       "#0072B2",
    "vermillion": "#D55E00",
    "pink":       "#CC79A7",
    "black":      "#000000",
}

NORM_COLORS = {
    "none":        WONG["black"],
    "cpm":         WONG["sky_blue"],
    "scran":       WONG["blue"],
    "deseq2":      WONG["green"],
    "tmm":         WONG["orange"],
    "areaNorm":    WONG["vermillion"],
    "scTransform": WONG["pink"],
    "spanorm":     WONG["yellow"],
    "cp100":       "#8C8C8C",
    "cp10k":       "#BBBBBB",
}

SCRNASEQ_COLOR = "#888888"


# ──────────────────────────────────────────────────────────────────────
# Data helpers
# ──────────────────────────────────────────────────────────────────────
COMPOUND_NORMS = {"spanorm-logpac", "spanorm-pearson"}


def parse_layer(layer: str):
    """
    Parse a layer string into (normalization, transformation).

    Handles compound norms like 'spanorm-logpac' which contain a dash
    that is part of the norm name, not a norm-transform separator.

    Examples
    --------
    'none'                  -> ('none', 'raw')
    'cpm-log(x+1)'         -> ('cpm', 'log(x+1)')
    'spanorm-logpac'        -> ('spanorm.logpac', 'raw')
    'spanorm-logpac-sqrt'   -> ('spanorm.logpac', 'sqrt')
    'scTransform'           -> ('scTransform', 'raw')
    """
    layer = str(layer)

    # Check compound norms first (order matters: longest match)
    for cn in sorted(COMPOUND_NORMS, key=len, reverse=True):
        if layer == cn:
            return cn.replace("-", "."), "raw"
        if layer.startswith(cn + "-"):
            trans = layer[len(cn) + 1:]
            return cn.replace("-", "."), trans

    # Standard case
    if "-" not in layer:
        return layer, "raw"

    norm, trans = layer.split("-", 1)
    return norm, trans


def compute_correlations(df: pd.DataFrame, pc_col: str = "PC1") -> pd.DataFrame:
    """
    Spearman r(mean, |PC1|) per dataset x layer for spatial data.
    """
    records = []
    for (layer, dataset), grp in df.groupby(["layer", "dataset"]):
        sub = grp[["mean", pc_col]].dropna()
        sub = sub[np.isfinite(sub["mean"]) & np.isfinite(sub[pc_col])]
        if len(sub) < 10:
            continue

        norm, trans = parse_layer(layer)
        if norm == "spanorm" or ("spanorm" in norm and trans != "raw"):
            continue
        if norm == "scTransform" and trans != "raw":
            continue

        try:
            r, _ = spearmanr(sub["mean"].values, np.abs(sub[pc_col].values))
            records.append({
                "normalization": norm,
                "transformation": trans,
                "dataset": dataset,
                "correlation": r,
            })
        except Exception:
            continue
    return pd.DataFrame(records)


def compute_scrnaseq_correlations(
    data_dir: str,
    file_suffix: str = "counts_stats",
    pc_col: str = "pc1",
) -> pd.DataFrame:
    """
    Spearman r(mean, |PC1|) per scRNA-seq dataset CSV.
    """
    records = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".csv"):
            continue
        if file_suffix == "counts_stats" and "logcounts_stats" in fname:
            continue
        if file_suffix not in fname:
            continue

        df = pd.read_csv(os.path.join(data_dir, fname))
        if pc_col not in df.columns or "mean" not in df.columns:
            continue

        sub = df[["mean", pc_col]].dropna()
        sub = sub[np.isfinite(sub["mean"]) & np.isfinite(sub[pc_col])]
        if len(sub) < 10:
            continue

        ds_name = fname.replace(f"_{file_suffix}.csv", "").replace(".csv", "")
        trans_label = "raw" if file_suffix == "counts_stats" else "log(x+1)"

        try:
            r, _ = spearmanr(sub["mean"].values, np.abs(sub[pc_col].values))
            records.append({
                "normalization": "scRNAseq",
                "transformation": trans_label,
                "dataset": ds_name,
                "correlation": r,
            })
        except Exception:
            continue
    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────────────
# Canonical ordering
# ──────────────────────────────────────────────────────────────────────
TRANSFORM_ORDER = [
    "raw", "log(x+0.01)", "log(x+0.1)",
    "log(x+0.5)", "log(x+1)", "log(x+10)", "sqrt",
]

NORM_ORDER = [
    "none", "cpm", "cp100", "cp10k", "scran",
    "deseq2", "tmm", "areaNorm", "spanorm.logpac", "spanorm.pearson", "scTransform",
]
# Facet labels of the transformations in the ridge plots and the heat map.
TRANSFORM_LABELS = {"sqrt": "square root", "pearson_residuals": "Pearson residuals"}
# Row labels: the normalization methods as display_names prints them, and the scRNA-seq reference.
NORM_LABELS = {**{n: method_name(n.replace("spanorm.", "spanorm-")) for n in NORM_ORDER}, "scRNAseq": SCRNASEQ_LABEL}


def _get_orders(corr_df):
    """Return (trans_list, norm_list) filtered to what exists in data."""
    trans_present = corr_df["transformation"].unique()
    norm_present = corr_df["normalization"].unique()
    trans = [t for t in TRANSFORM_ORDER if t in trans_present]
    # append any extras not in the canonical list
    for t in sorted(trans_present):
        if t not in trans:
            trans.append(t)
    norms = [n for n in NORM_ORDER if n in norm_present]
    for n in sorted(norm_present):
        if n not in norms and n != "spanorm":
            norms.append(n)
    return trans, norms


def _get_norm_color(norm: str) -> str:
    """Resolve colour, including partial-match fallback."""
    if norm in NORM_COLORS:
        return NORM_COLORS[norm]
    for key, color in NORM_COLORS.items():
        if key in norm.lower():
            return color
    return "#aaaaaa"


# ══════════════════════════════════════════════════════════════════════
# FIGURE A: Heatmap (main figure)
# ══════════════════════════════════════════════════════════════════════
def two_decimals(value: float) -> str:
    """Value with two decimals and a minus sign (U+2212); a value that rounds to zero is printed without a sign."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text.replace("-", "−")


# Values within this distance of the one closest to zero are marked with it (the precision of the printed values).
CLOSEST_TOLERANCE = 0.01


def closest_to_zero(values, tolerance=CLOSEST_TOLERANCE) -> list:
    """Positions of the finite values whose absolute value is at most tolerance above the smallest one."""
    a = np.abs(np.asarray(values, dtype=float))
    finite = np.isfinite(a)
    if not finite.any():
        return []
    return [int(i) for i in np.flatnonzero(finite & (a <= np.nanmin(a) + tolerance))]


def plot_heatmap(
    corr_spatial: pd.DataFrame,
    corr_scrnaseq: pd.DataFrame | None = None,
    *,
    title: str = "",
    cmap=None,
    vmin: float = -1.0,
    vmax: float = 1.0,
    highlight_best: bool = True,
    savepath: str = "",
):
    """
    Heatmap of mean Spearman(mean, |PC1|) on a single shared sequential
    scale from -1 to 1 for spatial and scRNA-seq correlations.
    Outlines mark, per transformation, the correlation closest to zero and
    every correlation within CLOSEST_TOLERANCE of it.
    """
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Patch

    trans_order, norm_order = _get_orders(corr_spatial)

    pivot = (
        corr_spatial
        .groupby(["normalization", "transformation"])["correlation"]
        .mean().unstack(fill_value=np.nan)
    )
    has_sc = corr_scrnaseq is not None and len(corr_scrnaseq) > 0
    if has_sc:
        sc_med = corr_scrnaseq.groupby("transformation")["correlation"].mean()
        sc_row = pd.DataFrame({t: [sc_med.get(t, np.nan)] for t in pivot.columns},
                              index=["scRNAseq"])
        pivot = pd.concat([pivot, sc_row])
        row_order = norm_order + ["scRNAseq"]
    else:
        row_order = norm_order

    col_order = [c for c in trans_order if c in pivot.columns]
    row_order = [r for r in row_order if r in pivot.index]
    pivot = pivot.reindex(index=row_order, columns=col_order)
    nrows, ncols = pivot.shape
    sc_start = row_order.index("scRNAseq") if has_sc else nrows

    # Shared diverging scale for signed correlations.
    if cmap is None:
        cmap = plt.cm.RdBu_r
    cnorm = Normalize(vmin=vmin, vmax=vmax)

    def _txt(rgba):
        lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        return "#FFFFFF" if lum < 0.5 else "#222222"

    # Spatial cells closest to zero in each column.
    best = {}
    if highlight_best:
        for j in range(ncols):
            best[j] = closest_to_zero(pivot.iloc[:sc_start, j].values)

    GAP = 0.5
    y_pos = [float(i) + (GAP if i >= sc_start else 0.0) for i in range(nrows)]
    total_h = y_pos[-1] + 1

    cell_w, cell_h = 0.47, 0.3
    fig, ax = plt.subplots(figsize=(ncols * cell_w + 2.4, total_h * cell_h + 1.1))

    for i in range(nrows):
        y = y_pos[i]
        for j in range(ncols):
            val = pivot.values[i, j]
            if np.isnan(val):
                ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor="#F2F2F2",
                             edgecolor="#FFFFFF", linewidth=0.6, zorder=1))
                ax.text(j + 0.5, y + 0.5, "–", ha="center", va="center",
                        fontsize=6, color="#BBBBBB")
                continue
            rgba = cmap(cnorm(val))
            ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor=rgba,
                         edgecolor="#FFFFFF", linewidth=0.6, zorder=1))
            ax.text(j + 0.5, y + 0.5, two_decimals(val), ha="center", va="center",
                    fontsize=6, color=_txt(rgba), fontweight="medium")
            if highlight_best and i in best.get(j, []):
                ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor="none",
                             edgecolor="#111111", linewidth=1.5, zorder=5))

    ax.set_xlim(0, ncols)
    ax.set_ylim(total_h, 0)
    ax.set_xticks([j + 0.5 for j in range(ncols)])
    ax.set_xticklabels([TRANSFORM_LABELS.get(c, c) for c in col_order], rotation=30, ha="left", fontsize=6)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_yticks([y + 0.5 for y in y_pos])
    ax.set_yticklabels([NORM_LABELS.get(r, r) for r in row_order], fontsize=6)
    if has_sc:                                   # mark the reference row
        ax.get_yticklabels()[sc_start].set_style("italic")
        ax.get_yticklabels()[sc_start].set_color("#444444")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=3)

    # colorbar (the value scale)
    sm = ScalarMappable(norm=cnorm, cmap=cmap); sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.03, aspect=20)
    cbar.set_label("Spearman ρ (per-gene mean, |PC1 loading|)", fontsize=6)
    cbar.ax.tick_params(labelsize=5.5, length=2)
    cbar.outline.set_linewidth(0.4)

    if highlight_best:
        ax.legend(handles=[Patch(facecolor="none", edgecolor="#111111",
                  linewidth=1.5, label="correlation closest to zero")],
                  loc="lower right", bbox_to_anchor=(1.0, -0.12),
                  frameon=False, fontsize=5.5, handlelength=1.2)

    if title:
        ax.set_title(title, fontsize=8, fontweight="bold", loc="center", pad=12)

    fig.tight_layout(pad=0.4)
    if savepath:
        save_figure(fig, savepath, bbox_inches="tight", pad_inches=0.05)
        print(f"Saved: {savepath}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════
# FIGURE B: Faceted strip plot (supplementary)
# ══════════════════════════════════════════════════════════════════════
def plot_strip(
    corr_spatial: pd.DataFrame,
    corr_scrnaseq: pd.DataFrame | None = None,
    *,
    title: str = "",
    savepath: str = "",
):
    """
    Faceted horizontal strip plot: one column per transformation,
    rows = normalization, dots = individual datasets.
    scRNA-seq shown as IQR band + dashed median.
    """
    trans_order, norm_order = _get_orders(corr_spatial)
    n_trans = len(trans_order)

    fig, axes = plt.subplots(
        1, n_trans,
        figsize=(DOUBLE_COL, DOUBLE_COL * 0.45),
        sharey=True,
        gridspec_kw={"wspace": 0.25},
    )
    if n_trans == 1:
        axes = [axes]

    rng = np.random.default_rng(42)

    for col_idx, trans in enumerate(trans_order):
        ax = axes[col_idx]
        trans_data = corr_spatial[corr_spatial["transformation"] == trans]

        # scRNA-seq reference band
        if corr_scrnaseq is not None:
            sc_sub = corr_scrnaseq[corr_scrnaseq["transformation"] == trans]
            if len(sc_sub) > 0:
                sc_lo = np.percentile(sc_sub["correlation"], 25)
                sc_hi = np.percentile(sc_sub["correlation"], 75)
                sc_med = np.median(sc_sub["correlation"])
                ax.axvspan(sc_lo, sc_hi, color=SCRNASEQ_COLOR, alpha=0.10, zorder=0)
                ax.axvline(sc_med, color=SCRNASEQ_COLOR, lw=0.7, ls="--", zorder=1)

        # Normalizations present in this transformation
        norms_in_panel = [n for n in norm_order
                          if n in trans_data["normalization"].values]

        for row_idx, norm in enumerate(norms_in_panel):
            norm_data = trans_data[trans_data["normalization"] == norm]
            vals = norm_data["correlation"].values
            color = _get_norm_color(norm)

            y_pos = norm_order.index(norm)
            y_jitter = y_pos + rng.uniform(-0.22, 0.22, size=len(vals))

            ax.scatter(
                vals, y_jitter,
                c=color, s=8, alpha=0.70,
                edgecolors="white", linewidths=0.2, zorder=3,
            )
            # Median tick
            ax.scatter(
                [np.median(vals)], [y_pos],
                c=color, s=30, marker="|", linewidths=1.2, zorder=4,
            )

        ax.set_title(trans, fontsize=6, pad=3)
        ax.set_xlim(-1.05, 1.05)
        ax.axvline(0, color="#dddddd", lw=0.4, zorder=0)

        if col_idx == 0:
            # Use full norm_order for y-tick labels so all panels align
            ax.set_yticks(range(len(norm_order)))
            ax.set_yticklabels(norm_order)
            ax.set_ylabel("Normalization")
        else:
            ax.tick_params(axis="y", length=0)

        ax.set_axisbelow(True)
        ax.xaxis.grid(True, which="major", linewidth=0.2, color="#eeeeee")
        ax.tick_params(axis="x", labelsize=5)

    # Shared x-label at the centre panel
    axes[n_trans // 2].set_xlabel("Spearman ρ (mean, |PC1|)")

    # Title
    if title:
        fig.suptitle(
            title, fontweight="bold", fontsize=8,
            x=0.01, ha="left", y=1.02,
        )

    # Legend: normalization colours + scRNAseq
    legend_handles = []
    for norm in norm_order:
        legend_handles.append(
            mpatches.Patch(
                facecolor=_get_norm_color(norm),
                edgecolor="white", linewidth=0.3,
                label=norm, alpha=0.80,
            )
        )
    if corr_scrnaseq is not None and len(corr_scrnaseq) > 0:
        legend_handles.append(
            mpatches.Patch(
                facecolor=SCRNASEQ_COLOR, edgecolor="none",
                label="scRNAseq (IQR)", alpha=0.25,
            )
        )

    axes[-1].legend(
        handles=legend_handles,
        frameon=False, loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        handlelength=1.0, handletextpad=0.3,
        borderpad=0.2, labelspacing=0.2,
        fontsize=5,
    )

    fig.subplots_adjust(left=0.11, right=0.85, bottom=0.18, top=0.88)
    if savepath:
        save_figure(fig, savepath, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved: {savepath}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════
# FIGURE C: Cleveland dot plot
# ══════════════════════════════════════════════════════════════════════
def plot_cleveland(
    corr_spatial: pd.DataFrame,
    corr_scrnaseq: pd.DataFrame | None = None,
    *,
    title: str = "",
    savepath: str = "",
):
    """
    Faceted Cleveland dot plot: one panel per transformation.
    Dot = median Spearman r, horizontal bar = IQR.
    scRNA-seq shown as vertical IQR band + dashed median.
    """
    trans_order, norm_order = _get_orders(corr_spatial)
    n_trans = len(trans_order)

    # Compute summary: median + IQR per norm x trans
    summary = (
        corr_spatial
        .groupby(["normalization", "transformation"])["correlation"]
        .agg(
            median="median",
            q25=lambda x: np.percentile(x, 25),
            q75=lambda x: np.percentile(x, 75),
        )
        .reset_index()
    )

    # Grid layout: 2 rows, enough columns to fit all transformations
    n_cols = (n_trans + 1) // 2
    n_rows = 2 if n_trans > 4 else 1

    if n_rows == 1:
        n_cols = n_trans

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(DOUBLE_COL, DOUBLE_COL * 0.28 * n_rows),
        sharey=True, sharex=True,
        gridspec_kw={"wspace": 0.10, "hspace": 0.30},
    )
    axes_flat = np.atleast_1d(axes).flatten()

    for idx, trans in enumerate(trans_order):
        ax = axes_flat[idx]
        sub = summary[summary["transformation"] == trans].copy()

        # Reindex to canonical norm order, keep only present norms
        sub = sub.set_index("normalization").reindex(norm_order).dropna(subset=["median"])
        norms_present = list(sub.index)
        y_positions = np.arange(len(norm_order))

        # scRNA-seq reference band
        if corr_scrnaseq is not None:
            sc_sub = corr_scrnaseq[corr_scrnaseq["transformation"] == trans]
            if len(sc_sub) > 0:
                sc_lo = np.percentile(sc_sub["correlation"], 25)
                sc_hi = np.percentile(sc_sub["correlation"], 75)
                sc_med = np.median(sc_sub["correlation"])
                ax.axvspan(
                    sc_lo, sc_hi, color=SCRNASEQ_COLOR,
                    alpha=0.10, zorder=0,
                )
                ax.axvline(
                    sc_med, color=SCRNASEQ_COLOR, lw=0.7, ls="--", zorder=1,
                    label="scRNAseq" if idx == 0 else None,
                )

        # IQR bars + median dots
        for norm in norms_present:
            i = norm_order.index(norm)
            row = sub.loc[norm]
            color = _get_norm_color(norm)

            # IQR bar
            ax.plot(
                [row["q25"], row["q75"]], [i, i],
                color=color, lw=2.2, solid_capstyle="round", zorder=3,
            )
            # Median dot
            ax.scatter(
                [row["median"]], [i],
                c=color, s=22, zorder=4,
                edgecolors="white", linewidths=0.4,
            )

        ax.set_yticks(y_positions)
        if idx % n_cols == 0:
            ax.set_yticklabels(norm_order)
        else:
            ax.tick_params(axis="y", length=0)

        ax.set_title(trans, fontsize=6.5, pad=3)
        ax.set_xlim(-1.05, 1.05)
        ax.axvline(0, color="#dddddd", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, which="major", linewidth=0.2, color="#eeeeee")
        ax.set_ylim(len(norm_order) - 0.5, -0.5)

    # Hide unused panels
    for idx in range(n_trans, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    # Title
    if title:
        fig.suptitle(
            title, fontweight="bold", fontsize=8,
            x=0.01, ha="left", y=1.02,
        )

    fig.supxlabel("Spearman ρ (mean, |PC1|)", fontsize=7, y=-0.01)

    # Legend: norm colours + scRNAseq
    legend_handles = []
    # Collect norms that actually appear in any panel
    norms_used = sorted(corr_spatial["normalization"].unique())
    norms_ordered = [n for n in norm_order if n in norms_used]
    for n in norms_used:
        if n not in norms_ordered:
            norms_ordered.append(n)

    for norm in norms_ordered:
        legend_handles.append(
            mpatches.Patch(
                facecolor=_get_norm_color(norm),
                edgecolor="white", linewidth=0.3,
                label=norm, alpha=0.80,
            )
        )
    if corr_scrnaseq is not None and len(corr_scrnaseq) > 0:
        legend_handles.append(
            mpatches.Patch(
                facecolor=SCRNASEQ_COLOR, edgecolor="none",
                label="scRNAseq (IQR)", alpha=0.25,
            )
        )

    # Place legend in the last visible axes or to the right
    last_ax = axes_flat[min(n_trans - 1, len(axes_flat) - 1)]
    last_ax.legend(
        handles=legend_handles,
        frameon=False, loc="center left",
        bbox_to_anchor=(1.05, 0.5),
        handlelength=1.0, handletextpad=0.3,
        borderpad=0.2, labelspacing=0.2,
        fontsize=5,
    )

    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.12, top=0.88)
    if savepath:
        save_figure(fig, savepath, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved: {savepath}")
    plt.show()

# ══════════════════════════════════════════════════════════════════════
# FIGURE D: Ridgeline (per-dataset PC1-mean correlation distribution)
# ══════════════════════════════════════════════════════════════════════
def plot_ridges(
    corr_spatial: pd.DataFrame,
    corr_scrnaseq: pd.DataFrame | None = None,
    *,
    trans_subset=None,
    title: str = "",
    savepath: str = "",
    width_mm: float = 45.0,
    height_mm: float = 176.0,
    draw_legend: bool = True,
):
    """
    Ridgeline of per-dataset Spearman r(mean, |PC1|): one facet per
    transformation (vertical stack), one ridge per normalization, with
    scRNA-seq overlaid in grey. The plotting area is width_mm x height_mm;
    the legend (draw_legend=True) is placed outside that box.
    """
    trans_order, norm_order = _get_orders(corr_spatial)
    if trans_subset is not None:
        keep = list(trans_subset)
        trans_order = [t for t in trans_order if t in keep] or keep

    if corr_scrnaseq is not None and len(corr_scrnaseq) > 0:
        combined = pd.concat([corr_spatial, corr_scrnaseq], ignore_index=True)
        all_norms = norm_order + ["scRNAseq"]
    else:
        combined = corr_spatial.copy()
        all_norms = norm_order

    n_trans, n_all, overlap = len(trans_order), len(all_norms), 1.0
    fig, axes = plt.subplots(
        n_trans, 1, sharex=True,
        figsize=(width_mm * MM_TO_INCH, height_mm * MM_TO_INCH),
        gridspec_kw={"hspace": 0.12},
    )
    if n_trans == 1:
        axes = [axes]

    x_lo, x_hi = -1.05, 1.05
    x_eval = np.linspace(x_lo, x_hi, 300)
    handles, seen = [], set()

    for idx, trans in enumerate(trans_order):
        ax = axes[idx]
        tdata = combined[combined["transformation"] == trans]
        present = set(tdata["normalization"].unique())

        for row_idx, norm in enumerate(all_norms):
            base = row_idx * overlap
            color = "#888888" if norm == "scRNAseq" else _get_norm_color(norm)
            vals = tdata.loc[tdata["normalization"] == norm,
                             "correlation"].dropna().values
            if norm not in present or len(vals) < 2:
                ax.plot([x_lo, x_hi], [base, base], color="#eeeeee",
                        lw=0.25, zorder=0)
                continue
            try:
                kde = gaussian_kde(vals, bw_method=0.4)
                d = kde(x_eval); d = d / d.max() * 0.85
            except Exception:
                continue
            ax.fill_between(x_eval, base, base + d, color=color, alpha=0.55,
                            lw=0, zorder=n_all - row_idx)
            ax.plot(x_eval, base + d, color=color, lw=0.45,
                    zorder=n_all - row_idx + 1)
            ax.plot([np.median(vals)] * 2, [base, base + 0.14],
                    color=color, lw=0.7, zorder=n_all + 2)
            if norm not in seen:
                handles.append(mpatches.Patch(facecolor=color, edgecolor="white",
                               linewidth=0.3, alpha=0.85, label=norm))
                seen.add(norm)

        ax.axvline(0, color=WONG["blue"], lw=0.6, ls="--", alpha=0.7, zorder=0)
        ax.text(1.015, 0.5, trans, transform=ax.transAxes, ha="left",
                va="center", fontsize=5, fontweight="medium", color="#444444")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-0.15, n_all * overlap + 0.9)
        ax.set_yticks([])
        for sp in ("left", "top", "right"):
            ax.spines[sp].set_visible(False)
        if idx < n_trans - 1:
            ax.tick_params(axis="x", labelbottom=False, length=0)
            ax.spines["bottom"].set_visible(False)
        else:
            ax.set_xlabel("Spearman ρ (mean, |PC1|)", fontsize=5.5)
            ax.set_xticks([-1, 0, 1])
            ax.tick_params(axis="x", labelsize=4.5, direction="out")

    if title:
        axes[0].set_title(title, fontsize=6.5, fontweight="bold", loc="left", pad=4)

    # margins: keep the axes block inside the width x height box,
    # reserve the right strip for the transformation labels
    fig.subplots_adjust(left=0.04, right=0.80, top=0.97, bottom=0.05)

    if draw_legend:
        fig.legend(handles=handles, frameon=False, fontsize=5,
                   loc="upper left", bbox_to_anchor=(0.82, 0.99),
                   handlelength=1.0, handletextpad=0.3, labelspacing=0.3)
        save_kw = dict(bbox_inches="tight", pad_inches=0.02)
    else:
        save_kw = {}  # exact width_mm x height_mm canvas, no legend

    if savepath:
        save_figure(fig, savepath, **save_kw)
        print(f"Saved: {savepath}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════
# Binned-CV variants (clone of the PC1 ridge, metric = binned CV)
# ══════════════════════════════════════════════════════════════════════
def _compute_binned_cv(mean_vals, var_vals, n_bins=20):
    """CV of median per-gene variance across equal-count mean-expression bins."""
    order = np.argsort(mean_vals)
    var_sorted = var_vals[order]
    bin_medians = np.array([np.median(b) for b in np.array_split(var_sorted, n_bins)
                            if len(b) > 0])
    bin_medians = bin_medians[bin_medians > 0]
    if len(bin_medians) < 3:
        return np.nan
    return np.std(bin_medians) / np.mean(bin_medians)


def compute_cv(df: pd.DataFrame, n_bins: int = 20, cap: float = 5.0) -> pd.DataFrame:
    """Binned CV per dataset x layer (same filtering as compute_correlations)."""
    records = []
    for (layer, dataset), grp in df.groupby(["layer", "dataset"]):
        sub = grp[["mean", "variance"]].dropna()
        sub = sub[np.isfinite(sub["mean"]) & np.isfinite(sub["variance"])]
        sub = sub[(sub["mean"] > 0) & (sub["variance"] > 0)]
        if len(sub) < 20:
            continue
        norm, trans = parse_layer(layer)
        if norm == "spanorm" or ("spanorm" in norm and trans != "raw"):
            continue
        if norm == "scTransform" and trans != "raw":
            continue
        cv = _compute_binned_cv(sub["mean"].values, sub["variance"].values, n_bins)
        if not np.isfinite(cv):
            continue
        records.append({"normalization": norm, "transformation": trans,
                        "dataset": dataset, "cv": min(cv, cap)})
    return pd.DataFrame(records)


def compute_scrnaseq_cv(data_dir: str, file_suffix: str = "counts_stats",
                        n_bins: int = 20, cap: float = 5.0) -> pd.DataFrame:
    """Binned CV per scRNA-seq dataset CSV (uses mean + variance columns)."""
    records = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".csv"):
            continue
        if file_suffix == "counts_stats" and "logcounts_stats" in fname:
            continue
        if file_suffix not in fname:
            continue
        df = pd.read_csv(os.path.join(data_dir, fname))
        if "mean" not in df.columns or "variance" not in df.columns:
            continue
        sub = df[["mean", "variance"]].dropna()
        sub = sub[np.isfinite(sub["mean"]) & np.isfinite(sub["variance"])]
        sub = sub[(sub["mean"] > 0) & (sub["variance"] > 0)]
        if len(sub) < 20:
            continue
        cv = _compute_binned_cv(sub["mean"].values, sub["variance"].values, n_bins)
        if not np.isfinite(cv):
            continue
        ds = fname.replace(f"_{file_suffix}.csv", "").replace(".csv", "")
        trans_label = "raw" if file_suffix == "counts_stats" else "log(x+1)"
        records.append({"normalization": "scRNAseq", "transformation": trans_label,
                        "dataset": ds, "cv": min(cv, cap)})
    return pd.DataFrame(records)


SCRNASEQ_EDGE = "#333333"
SCRNASEQ_DASH = (0, (2.4, 1.3))
HATCH_COLOR = "#8F8300"     # darker shade of the SpaNorm yellow
HATCHED_NORMS = {"spanorm.pearson": "//////"}


def _ridge_style(norm):
    """Fill, outline and hatching of one ridge: the scRNA-seq reference unfilled with a dashed dark
    outline; SpaNorm-pearson hatched over the SpaNorm yellow; the others filled in their colour."""
    if norm == "scRNAseq":
        return {"face": "white", "alpha": 1.0, "edge": SCRNASEQ_EDGE, "ls": SCRNASEQ_DASH, "lw": 0.5,
                "hatch": None}
    color = _get_norm_color(norm)
    return {"face": color, "alpha": 0.55, "edge": color, "ls": "-", "lw": 0.45, "hatch": HATCHED_NORMS.get(norm)}


def _ridge_handle(norm):
    """Key entry drawn like the ridge of norm."""
    st = _ridge_style(norm)
    label = DOT_LABELS.get(norm, norm)
    if norm == "scRNAseq":
        return mpatches.Patch(facecolor="white", edgecolor=SCRNASEQ_EDGE, linestyle=(0, (2.0, 1.0)), linewidth=0.5,
                              label=label)
    if st["hatch"]:
        return mpatches.Patch(facecolor=mpl.colors.to_rgba(st["face"], 0.7), edgecolor=HATCH_COLOR,
                              hatch=st["hatch"], linewidth=0, label=label)
    return mpatches.Patch(facecolor=st["face"], edgecolor="white", linewidth=0.3, alpha=0.85, label=label)


def plot_ridges_cv(
    cv_spatial: pd.DataFrame,
    cv_scrnaseq: pd.DataFrame | None = None,
    *,
    trans_subset=None,
    title: str = "",
    savepath: str = "",
    width_mm: float = 45.0,
    height_mm: float = 176.0,
    draw_legend: bool = True,
    cap: float = 5.0,
    right: float = 0.80,
    legend_x: float = 0.82,
    hspace: float = 0.12,
    margins_mm=None,
    legend_mm=None,
    facet_size: float = 5,
    label_size: float = 5.5,
    tick_size: float = 5,
    legend_size: float = 5,
):
    """
    Ridgeline of per-dataset binned CV of variance: one facet per
    transformation, one ridge per normalization, the scRNA-seq reference
    unfilled with a dashed outline. Identical layout to plot_ridges;
    metric = CV, dashed line at CV = 1.

    With margins_mm (left, right, bottom, top) the facets fill the page between these distances
    from its edges and the file keeps exactly width_mm x height_mm; legend_mm is then the distance
    of the upper left corner of the key from the left and top edges of the page. facet_size,
    label_size, tick_size and legend_size are the text sizes in points. Without savepath the
    figure is returned and nothing is written.
    """
    mpl.rcParams["hatch.linewidth"] = 0.35
    trans_order, norm_order = _get_orders(cv_spatial)
    if trans_subset is not None:
        keep = list(trans_subset)
        trans_order = [t for t in trans_order if t in keep] or keep

    if cv_scrnaseq is not None and len(cv_scrnaseq) > 0:
        combined = pd.concat([cv_spatial, cv_scrnaseq], ignore_index=True)
        all_norms = norm_order + ["scRNAseq"]
    else:
        combined = cv_spatial.copy()
        all_norms = norm_order

    n_trans, n_all, overlap = len(trans_order), len(all_norms), 1.0
    fig, axes = plt.subplots(
        n_trans, 1, sharex=True,
        figsize=(width_mm * MM_TO_INCH, height_mm * MM_TO_INCH),
        gridspec_kw={"hspace": hspace},
    )
    if n_trans == 1:
        axes = [axes]

    x_lo = -0.15
    x_hi = min(cap + 0.15, float(np.nanmax(combined["cv"])) + 0.3)
    x_eval = np.linspace(x_lo, x_hi, 300)
    handles, seen = [], set()

    for idx, trans in enumerate(trans_order):
        ax = axes[idx]
        tdata = combined[combined["transformation"] == trans]
        present = set(tdata["normalization"].unique())

        for row_idx, norm in enumerate(all_norms):
            base = row_idx * overlap
            st = _ridge_style(norm)
            vals = tdata.loc[tdata["normalization"] == norm, "cv"].dropna().values
            if norm not in present or len(vals) < 2:
                ax.plot([x_lo, x_hi], [base, base], color="#eeeeee",
                        lw=0.25, zorder=0)
                continue
            try:
                kde = gaussian_kde(vals, bw_method=0.4)
                d = kde(x_eval); d = d / d.max() * 0.85
            except Exception:
                continue
            ax.fill_between(x_eval, base, base + d, facecolor=st["face"], alpha=st["alpha"],
                            lw=0, zorder=n_all - row_idx)
            if st["hatch"]:
                ax.fill_between(x_eval, base, base + d, facecolor="none", edgecolor=HATCH_COLOR,
                                hatch=st["hatch"], lw=0, zorder=n_all - row_idx + 0.5)
            ax.plot(x_eval, base + d, color=st["edge"], lw=st["lw"], linestyle=st["ls"],
                    zorder=n_all - row_idx + 1)
            ax.plot([np.median(vals)] * 2, [base, base + 0.14],
                    color=st["edge"], lw=0.7, zorder=n_all + 2)
            if norm not in seen:
                handles.append(_ridge_handle(norm))
                seen.add(norm)

        ax.axvline(1.0, color=WONG["blue"], lw=0.6, ls="--", alpha=0.7, zorder=0)
        ax.text(1.015, 0.5, TRANSFORM_LABELS.get(trans, trans), transform=ax.transAxes, ha="left",
                va="center", fontsize=facet_size, fontweight="medium", color="#444444")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-0.15, n_all * overlap + 0.9)
        ax.set_yticks([])
        for sp in ("left", "top", "right"):
            ax.spines[sp].set_visible(False)
        if idx < n_trans - 1:
            ax.tick_params(axis="x", labelbottom=False, length=0)
            ax.spines["bottom"].set_visible(False)
        else:
            ax.set_xlabel("Binned CV of variance", fontsize=label_size)
            ax.set_xticks(np.arange(0, np.floor(x_hi) + 1, 1))
            ax.tick_params(axis="x", labelsize=tick_size, direction="out")

    if title:
        axes[0].set_title(title, fontsize=6.5, fontweight="bold", loc="left", pad=4)

    if margins_mm is None:
        fig.subplots_adjust(left=0.04, right=right, top=0.97, bottom=0.05)
        legend_kw = dict(bbox_to_anchor=(legend_x, 0.97))
    else:
        left_mm, right_mm, bottom_mm, top_mm = margins_mm
        fig.subplots_adjust(left=left_mm / width_mm, right=1 - right_mm / width_mm,
                            bottom=bottom_mm / height_mm, top=1 - top_mm / height_mm)
        key_x, key_y = legend_mm if legend_mm is not None else (width_mm - right_mm, top_mm)
        legend_kw = dict(bbox_to_anchor=(key_x / width_mm, 1 - key_y / height_mm), borderpad=0.0,
                         borderaxespad=0.0)

    save_kw = {}
    if draw_legend:
        # key entries in the top-to-bottom order of the ridges
        fig.legend(handles=handles[::-1], frameon=False, fontsize=legend_size,
                   loc="upper left", handlelength=1.0, handletextpad=0.3, labelspacing=0.3, **legend_kw)
        if margins_mm is None:
            save_kw = dict(bbox_inches="tight", pad_inches=0.02)

    if not savepath:
        return fig
    save_figure(fig, savepath, **save_kw)
    print(f"Saved: {savepath}")








# =====================================================================
# Alternative display of panel G: one point per slide
# =====================================================================
PLATFORM_COLORS_3 = {"CosMx": "#32866C", "Xenium": "#387DAA", "MERSCOPE": "#C67836"}
PLATFORM_MARKERS_3 = {"CosMx": "o", "Xenium": "s", "MERSCOPE": "^"}
DOT_TRANSFORMS = ["raw", "log(x+0.01)", "log(x+0.1)", "log(x+0.5)", "log(x+1)", "log(x+10)", "sqrt", "acosh",
                  "pearson_residuals"]
DOT_LABELS = NORM_LABELS


def with_names(table):
    """Copy of a Source Data table with the printed slide name beside run and the printed method name beside
    normalization."""
    table = table.copy()
    if "run" in table.columns:
        table.insert(table.columns.get_loc("run") + 1, "slide_name", table["run"].map(slide_name))
    if "normalization" in table.columns:
        table.insert(table.columns.get_loc("normalization") + 1, "method_name",
                     table["normalization"].map(lambda n: NORM_LABELS.get(n, n)))
    return table


def _boot_median(v, n_boot=1000, seed=20261105):
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    med = np.median(v[rng.integers(0, len(v), size=(n_boot, len(v)))], axis=1)
    return float(np.median(v)), float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def plot_pc1_dotplot(corr_all, corr_scrnaseq, savepath):
    """Spearman r(mean, |PC1|) per slide, one panel per transformation, median and 95 percent bootstrap
    interval over slides; in each panel the row with the median closest to zero is shaded, with every row
    within CLOSEST_TOLERANCE of it. The key is one row below the panels."""
    rows = NORM_ORDER + ["scRNAseq"]
    fig, axes = plt.subplots(1, len(DOT_TRANSFORMS), figsize=(176 * MM_TO_INCH, 76 * MM_TO_INCH), sharey=True)
    rng = np.random.default_rng(7)
    src = []
    for ax, tr in zip(axes, DOT_TRANSFORMS):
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
                               marker=PLATFORM_MARKERS_3[plat], color=PLATFORM_COLORS_3[plat], edgecolor="none",
                               alpha=0.85, zorder=3)
            med, lo, hi = _boot_median(sub.correlation.values)
            ax.plot([lo, hi], [i, i], color="black", linewidth=0.9, zorder=4, solid_capstyle="butt")
            ax.plot([med, med], [i - 0.33, i + 0.33], color="black", linewidth=0.9, zorder=5)
            drawn.append(i)
            src.append({"normalization": norm, "transformation": tr, "n": len(sub), "median": med,
                        "ci_lo": lo, "ci_hi": hi, "n_boot": 1000, "seed": 20261105, "closest_to_zero": False})
            if norm != "scRNAseq":
                meds[i] = (med, len(src) - 1)
        shaded = list(meds)
        for k in closest_to_zero([meds[j][0] for j in shaded]):
            best = shaded[k]
            ax.axhspan(best - 0.45, best + 0.45, color="#E4E4E4", zorder=0, linewidth=0)
            src[meds[best][1]]["closest_to_zero"] = True
        ax.plot([0, 0], [min(drawn) - 0.5, max(drawn) + 0.5], color="#888888", linewidth=0.4, linestyle="--",
                zorder=1)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xticks([-1, 0, 1])
        ax.set_xticklabels(["\u22121", "0", "1"])
        for label, align in zip(ax.get_xticklabels(), ["left", "center", "right"]):
            label.set_horizontalalignment(align)
        ax.set_title(tr.replace("pearson_residuals", "Pearson\nresiduals").replace("sqrt", "square root"),
                     fontsize=6, pad=3)
        ax.tick_params(labelsize=5.5)
        ax.axhline(len(rows) - 1.5, color="#CCCCCC", linewidth=0.4)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([DOT_LABELS[r] for r in rows], fontsize=6)
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.9, bottom=0.2, wspace=0.12)
    left, right = axes[0].get_position(), axes[-1].get_position()
    centre = (left.x0 + right.x1) / 2
    fig.text(centre, left.y0 - 0.075, "Spearman \u03c1 (per-gene mean, |PC1 loading|)", fontsize=6.5, ha="center",
             va="top")
    handles = [mpl.lines.Line2D([], [], linestyle="none", marker=PLATFORM_MARKERS_3[p], markersize=3,
                                color=PLATFORM_COLORS_3[p], label=p) for p in PLATFORM_COLORS_3]
    handles.append(mpl.lines.Line2D([], [], linestyle="none", marker="o", markersize=3, color="#999999",
                                    label="scRNA-seq"))
    handles.append(mpl.lines.Line2D([], [], color="black", linewidth=0.9, label="median, 95% CI"))
    handles.append(mpl.patches.Patch(color="#E4E4E4", label="closest to 0"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(centre, left.y0 - 0.125), ncol=len(handles),
               frameon=False, fontsize=5.5, handlelength=1.2, handletextpad=0.4, columnspacing=1.4, borderaxespad=0.1)
    save_figure(fig, savepath, bbox_inches="tight", pad_inches=0.03)
    base = os.path.splitext(savepath)[0]
    with_names(pd.DataFrame(src)).to_csv(base + "_source_data.csv", index=False)
    with_names(corr_all).to_csv(base + "_source_data_per_slide.csv", index=False)
    with_names(corr_scrnaseq).to_csv(base + "_source_data_scrnaseq.csv", index=False)
    with open(base + "_caption.txt", "w") as fh:
        fh.write(CAPTION_3G.strip() + "\n")


CAPTION_3G = (
    "g. Spearman correlation between per-gene mean expression and the absolute value of the PC1 loading for each "
    "normalization-transformation combination: one panel per transformation, one row per normalization method where "
    "the combination exists, one point per iST slide (n = 21 slides; colour and symbol give the platform) and the "
    "median across slides with its 95% bootstrap interval over slides (1,000 resamples); the scRNA-seq reference is "
    "drawn as a separate row (grey; n = 24 datasets). High values indicate that the first principal component is "
    "dominated by expression magnitude. In each panel the row whose median is closest to zero is shaded, and so is "
    "any row whose median is within 0.01 of it (Source Data, column closest_to_zero). The matrix "
    "of the medians is given in Supplementary Fig. 22.")


CAPTION_3E = (
    "e. Dynamic range of mean gene expression: distribution of the per-gene mean expression (\u03bc) of the raw "
    "counts for each of the 21 iST slides (colored by platform) and for the scRNA-seq reference, pooled over the "
    "{n_sc} human scRNA-seq datasets (gray). Rows follow the slide order of Figure 1C, and a bracket at the right "
    "names the platform of each group of slides. Each box spans the interquartile range of the per-gene means, with "
    "the median as a vertical line; whiskers reach the most extreme gene within 1.5 times the interquartile range, "
    "and dots mark the genes beyond. The x axis is logarithmic.")

CAPTION_3H = (
    "h. Ridgeline plot of the binned coefficient of variation (CV) of per-gene variance across 20 equal-count bins of "
    "mean expression, one value per slide, for each normalization-transformation combination. Only 3 representative "
    "transformations are shown (raw, log(x+1), square root). Each ridge represents the distribution of CV values "
    "across the 21 iST slides (16 for SpaNorm-pearson) for a given normalization method (color-coded; SpaNorm-pearson "
    "is hatched, since it shares its color with SpaNorm-logpac). Lower CV indicates more uniform variance "
    "stabilization. The distribution over the {n_sc} human scRNA-seq datasets is drawn unfilled with a dashed outline "
    "in the raw and log(x+1) panels. The short vertical tick on each ridge marks its median, and a thin gray line "
    "without a ridge marks a combination that was not computed. The vertical dashed line marks CV = 1. The binned CV "
    "of SpaNorm-pearson rests on 16 slides and, on each, only on the genes with a positive mean residual (20 to 140 "
    "genes, median 59).")


CAPTION_S10 = (
    "Ridgeline plot of the binned coefficient of variation (CV) of per-gene variance, computed across 20 bins of mean "
    "expression, for every normalization-transformation combination. Each panel corresponds to one transformation "
    "(from top to bottom: raw, log(x+0.01), log(x+0.1), log(x+0.5), log(x+1), log(x+10), square root, acosh and "
    "Pearson residuals); within each panel, every ridge shows the distribution of CV values across the 21 public iST "
    "slides for one normalization method. A ridge rests on fewer slides where fewer than 20 genes keep a positive "
    "transformed mean: {n_min} to {n_max} slides per ridge in the panels log(x+0.01) to log(x+0.5) (Source Data). The "
    "scRNA-seq reference distribution ({n_sc} datasets; raw and log(x+1) panels only) is drawn unfilled with a dashed "
    "outline. The key lists the methods in the top-to-bottom order of the ridges; SpaNorm-pearson is hatched, since it "
    "shares its colour with SpaNorm-logpac. The short vertical tick on each ridge marks the median of its distribution. A thin grey "
    "line without a ridge marks a combination without values: not computed, or with fewer than 20 genes of positive "
    "transformed mean on every slide. Lower CV indicates more uniform variance across the expression range (better "
    "stabilization); the vertical dashed line marks CV = 1, and values are capped at 5 (no slide reached the cap). "
    "Model-based methods (scTransform, SpaNorm-logpac, SpaNorm-pearson) account for the mean-variance relationship "
    "internally and therefore appear only in the untransformed (raw) panel; the acosh and Pearson-residual "
    "transformations were applied to the raw counts only. This figure is the full-transformation companion to Figure "
    "3H, which shows a representative subset (raw, log(x+1), square root). The SpaNorm-pearson ridge rests on 16 "
    "slides and, on each, only on the genes with a positive mean residual (20 to 140 per slide), since the binned CV "
    "requires at least 20 genes with a positive mean and variance.")


# =====================================================================
# Driver
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subdir", default="cohort",
                    help="subfolder of figure3/ for the panels")
    ap.add_argument("--supp-dir", default="supp-figure10", help="folder of Supplementary Fig. 10")
    ap.add_argument("--proposal-only", action="store_true",
                    help="draw only the dot plot of panel G (figure3/<subdir>/proposal/)")
    ap.add_argument("--panels", nargs="*", default=["E", "G", "GP", "H", "S10"],
                    help="panels to draw: E, G (heat map), GP (dot plot of G), H, S10 (Supplementary Fig. 10)")
    args = ap.parse_args()
    out = figure_path("figure3", args.subdir)
    out_supp = figure_path(args.supp_dir)
    cohort = validate_scrnaseq_inputs(SCRNASEQ_STATS_DIR)
    if args.proposal_only:
        corr_cols = ["run", "dataset", "technology", "normalization", "transformation", "correlation"]
        corr_scrnaseq = pd.concat([
            compute_scrnaseq_correlations(SCRNASEQ_STATS_DIR, file_suffix="counts_stats", pc_col="pc1"),
            compute_scrnaseq_correlations(SCRNASEQ_STATS_DIR, file_suffix="logcounts_stats", pc_col="pc1"),
        ], ignore_index=True)
        plot_pc1_dotplot(load_table("pc1_mean_correlation.csv")[corr_cols], corr_scrnaseq,
                         os.path.join(figure_path("figure3", args.subdir, "proposal"), "pc1_correlation_dotplot.svg"))
        return

    if "E" in args.panels:
        # E: dynamic range of the per-gene mean expression
        df_spatial = load_spatial_data()
        df_scrnaseq = load_scrnaseq_data(SCRNASEQ_STATS_DIR, merge=True)
        plot_dynamic_range(df_spatial, df_scrnaseq, savepath=os.path.join(out, "dynamic_range_comparison.svg"))
        gm = load_table("gene_mean_variance.csv")
        gm = gm[gm["layer"] == "none"][["run", "dataset", "technology", "geneID", "mean"]]
        gm.insert(1, "slide_name", gm["run"].map(slide_name))
        gm.to_csv(os.path.join(out, "dynamic_range_comparison_source_data.csv"), index=False)
        both = pd.concat([df_spatial, df_scrnaseq], ignore_index=True).rename(columns={"dataset": "slide_name"})
        both["run"] = both["run"].fillna("")
        summ = both.groupby(["run", "slide_name", "technology"])["mean"].describe(percentiles=[0.25, 0.5, 0.75])
        summ["orders_of_magnitude"] = np.log10(summ["max"] / summ["min"])
        summ = summ.reset_index()
        summ["_rank"] = summ["run"].map(SLIDE_ORDER).fillna(len(SLIDE_ORDER))
        summ.sort_values("_rank").drop(columns="_rank").to_csv(
            os.path.join(out, "dynamic_range_comparison_source_data_summary.csv"), index=False)
        with open(os.path.join(out, "dynamic_range_comparison_caption.txt"), "w") as fh:
            fh.write(CAPTION_3E.format(n_sc=cohort["dataset"].nunique()) + "\n")

    # G: Spearman correlation between per-gene mean and |PC1 loading|
    corr_cols = ["run", "dataset", "technology", "normalization", "transformation", "correlation"]
    corr_all = load_table("pc1_mean_correlation.csv")[corr_cols]
    corr_spatial = corr_all[["normalization", "transformation", "dataset", "correlation"]]
    corr_scrnaseq = pd.concat([
        compute_scrnaseq_correlations(SCRNASEQ_STATS_DIR, file_suffix="counts_stats", pc_col="pc1"),
        compute_scrnaseq_correlations(SCRNASEQ_STATS_DIR, file_suffix="logcounts_stats", pc_col="pc1"),
    ], ignore_index=True)
    if "G" in args.panels:
        plot_heatmap(corr_spatial, corr_scrnaseq, savepath=os.path.join(out, "pc1_correlation_heatmap.svg"))
        cells = (corr_spatial.groupby(["normalization", "transformation"])["correlation"]
                 .agg(mean="mean", sd="std", minimum="min", maximum="max", n_slides="count").reset_index())
        sc_cells = (corr_scrnaseq.groupby("transformation")["correlation"]
                    .agg(mean="mean", sd="std", minimum="min", maximum="max", n_slides="count").reset_index())
        cells["outlined_closest_to_zero"] = False
        for _, idx in cells.groupby("transformation").groups.items():
            marked = [idx[k] for k in closest_to_zero(cells.loc[idx, "mean"].values)]
            cells.loc[marked, "outlined_closest_to_zero"] = True
        sc_cells.insert(0, "normalization", "scRNAseq")
        sc_cells = sc_cells.rename(columns={"n_slides": "n_datasets"})
        with_names(pd.concat([cells, sc_cells], ignore_index=True)).to_csv(
            os.path.join(out, "pc1_correlation_heatmap_source_data.csv"), index=False)
        with_names(corr_all).to_csv(os.path.join(out, "pc1_correlation_heatmap_source_data_per_slide.csv"), index=False)
        with_names(corr_scrnaseq).to_csv(os.path.join(out, "pc1_correlation_heatmap_source_data_scrnaseq.csv"),
                                         index=False)
    if "GP" in args.panels:
        plot_pc1_dotplot(corr_all, corr_scrnaseq, os.path.join(figure_path("figure3", args.subdir, "proposal"),
                                                               "pc1_correlation_dotplot.svg"))

    if "H" in args.panels or "S10" in args.panels:
        # H and Supplementary Fig. 10: binned CV of the per-gene variance
        cv_all = load_table("binned_cv.csv")
        cv_spatial = cv_all.rename(columns={"cv_capped5": "cv"})[["normalization", "transformation", "dataset", "cv"]]
        cv_scrnaseq = pd.concat([
            compute_scrnaseq_cv(SCRNASEQ_STATS_DIR, file_suffix="counts_stats"),
            compute_scrnaseq_cv(SCRNASEQ_STATS_DIR, file_suffix="logcounts_stats"),
        ], ignore_index=True)
        expected = set(cohort.dataset)
        for reference, metric in [(corr_scrnaseq, "correlation"), (cv_scrnaseq, "cv")]:
            for transformation in ["raw", "log(x+1)"]:
                selected = reference.loc[reference.transformation == transformation]
                if set(selected.dataset) != expected or len(selected) != len(expected):
                    raise ValueError(f"Incomplete scRNA-seq reference: {metric}, {transformation}")
        subset = ["raw", "log(x+1)", "sqrt"]
        cv_src = cv_all[["run", "dataset", "technology", "normalization", "transformation", "binned_cv", "cv_capped5"]]
        cv_src = cv_src.assign(method_name=cv_src["normalization"].map(DOT_LABELS),
                               slide_name=cv_src["run"].map(slide_name))
        sc_src = cv_scrnaseq.rename(columns={"cv": "cv_capped5"}).assign(method_name=DOT_LABELS["scRNAseq"])
        if "H" in args.panels:
            plot_ridges_cv(cv_spatial, cv_scrnaseq, trans_subset=subset, width_mm=45, height_mm=176,
                           draw_legend=False, right=0.75, savepath=os.path.join(out, "cv_ridge_main.svg"))
            plot_ridges_cv(cv_spatial, cv_scrnaseq, trans_subset=subset, width_mm=45, height_mm=176,
                           draw_legend=True, right=0.62, legend_x=0.80,
                           savepath=os.path.join(out, "cv_ridge_main_legend.svg"))
            cv_src[cv_src["transformation"].isin(subset)].to_csv(
                os.path.join(out, "cv_ridge_main_source_data.csv"), index=False)
            sc_src.to_csv(os.path.join(out, "cv_ridge_main_source_data_scrnaseq.csv"), index=False)
            with open(os.path.join(out, "cv_ridge_main_caption.txt"), "w") as fh:
                fh.write(CAPTION_3H.format(n_sc=cv_scrnaseq.loc[cv_scrnaseq.transformation == "raw", "dataset"].nunique())
                         + "\n")
        if "S10" in args.panels:
            plot_ridges_cv(cv_spatial, cv_scrnaseq, width_mm=90, height_mm=181, hspace=0.07, draw_legend=True,
                           right=0.62, legend_x=0.80, savepath=os.path.join(out_supp, "supp_fig10_cv_ridge.svg"))
            n_narrow = cv_src[cv_src["transformation"].isin(["log(x+0.01)", "log(x+0.1)", "log(x+0.5)"])].groupby(
                ["normalization", "transformation"])["run"].nunique()
            with open(os.path.join(out_supp, "supp_fig10_cv_ridge_caption.txt"), "w") as fh:
                fh.write(CAPTION_S10.format(n_sc=cv_scrnaseq["dataset"].nunique(), n_min=n_narrow.min(),
                                            n_max=n_narrow.max()) + "\n")
            cv_src.to_csv(os.path.join(out_supp, "supp_fig10_cv_ridge_source_data.csv"), index=False)
            sc_src.to_csv(os.path.join(out_supp, "supp_fig10_cv_ridge_source_data_scrnaseq.csv"), index=False)


if __name__ == "__main__":
    main()
