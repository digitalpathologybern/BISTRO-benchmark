"""Shared settings of the HVG (highly variable gene) and transformation figures.

Tables are read from BISTRO_TABLES_DIR (aggregate/aggregate_runs.py), figures
are written under BISTRO_FIGURES_DIR. Every panel is saved as SVG with
editable Arial text, PDF and PNG (300 dpi), with its plotted values as CSV.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bistro_benchmark_paths import FIGURES_DIR, TABLES_DIR, load_table
from display_names import method_name
from svg_text import save_figure

MM = 1 / 25.4

# Normalization layers in the row order of these figures; names from display_names.
METHODS = ["none", "cpm", "cp10k", "cp100", "scran", "tmm", "deseq2", "areaNorm",
           "scTransform", "spanorm-logpac", "spanorm-pearson"]
METHOD_LABELS = {m: method_name(m) for m in METHODS}
# Method colours of the Figure 4 panels.
METHOD_COLORS = {
    "scTransform": "#D55E00", "spanorm-logpac": "#1F9E6E", "spanorm-pearson": "#7E6FB0",
    "scran": "#E59517", "deseq2": "#E7298A", "tmm": "#66A61E", "cpm": "#3670A0",
    "cp10k": "#5A8FBF", "cp100": "#7AAFDF", "areaNorm": "#A6761D", "none": "#999999",
}
PLATFORMS = ["CosMx", "Xenium", "MERSCOPE"]
PLATFORM_COLORS = {"CosMx": "#32866C", "Xenium": "#387DAA", "MERSCOPE": "#C67836"}
PLATFORM_MARKERS = {"CosMx": "o", "Xenium": "s", "MERSCOPE": "^"}
PLATFORM_HATCH = {"CosMx": "", "Xenium": "////", "MERSCOPE": "...."}
FRACTIONS = [0.10, 0.25, 0.50, 0.75]

# Slides whose tissue regions come from spatial-domain clustering; the others
# carry a curated tissue annotation.
DOMAIN_CLUSTERED_RUNS = [
    "CosMx-NormalPancreas-18k", "MERFISH-Brain-1K", "MERFISH-ColonCancer-500-P1",
    "MERFISH-LiverCancer-500-P1", "MERFISH-LungCancer-500-P1",
]

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.4, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.dpi": 150, "savefig.dpi": 300, "figure.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False,
}


def apply_style():
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(RC)


def panel_letter(ax, letter, x=-0.02, y=1.0, **kw):
    """Bold lower-case panel letter (8 pt) at the top left of an axes, in axes coordinates."""
    return ax.text(x, y, letter.lower(), transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right",
                   va="bottom", **kw)


def threshold_label(fraction):
    """Facet label of an HVG threshold, for example 'Top 10% HVGs'."""
    return f"Top {int(round(fraction * 100))}% HVGs"


def norm_key(name):
    """Layer name with a hyphen (the HVG tables write spanorm-logpac, the
    transformation and annotation tables spanorm.logpac)."""
    return str(name).replace("spanorm.", "spanorm-")


def out_dir(*parts):
    path = os.path.join(FIGURES_DIR, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def save_all(fig, folder, name, source=None, caption=None, tight=True):
    """Write name.svg, name.pdf and name.png in folder, the plotted values as
    name_source_data.csv and an optional caption file."""
    kw = dict(bbox_inches="tight", pad_inches=0.03) if tight else {}
    base = os.path.join(folder, name)
    save_figure(fig, base + ".svg", **kw)
    fig.savefig(base + ".pdf", **kw)
    fig.savefig(base + ".png", dpi=300, **kw)
    if source is not None:
        source.to_csv(base + "_source_data.csv", index=False)
    if caption:
        with open(base + "_caption.txt", "w") as fh:
            fh.write(caption.strip() + "\n")
    plt.close(fig)
    print("saved", base)
    return base


def bootstrap_median(values, n_boot=1000, seed=20261105):
    """Median with a 95 percent percentile bootstrap interval over the values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    med = np.median(v[idx], axis=1)
    lo, hi = np.percentile(med, [2.5, 97.5])
    return float(np.median(v)), float(lo), float(hi)


def platform_of_runs():
    """Platform of every run in the aggregated tables."""
    ds = load_table("dataset_summary.csv")
    return dict(zip(ds["run"], ds["technology"]))
