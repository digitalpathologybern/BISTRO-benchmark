#!/usr/bin/env python
"""Panels of the in-house CRC TMA (colorectal cancer tissue microarray): data panels of Figure 5 and
Supplementary Figures 14 (a to d), 16 and 17.

The keys of --panels and the file names carry the letters of the script, which are not the panel letters of the
manuscript. Key, content, panel of the manuscript, key of the same panel at its printed size:

  5B              core intercepts against the FOV (field of view) index       Figure 5b   (5b of
                                                                              figures/batch_effect_figures.py)
  5C              binned CV against spatial coherence and against the CCC     Figure 5d   5d-tradeoff
  5C-slides       the values of the left plot of 5C per slide and layer
  5D              CCC with the H&E (hematoxylin and eosin) proportions        Figure 5e   5e-ccc
  5E              annotation maps of the normal colon core                    Figure 5f   5f-annotation, 5f-maps
  5F              composition of the cores                                    Figure 5g   5g-composition
  5G              proximity between every pair of cell types, as a matrix     (Figure 5i shows three pairs as
                                                                              points: figures/point_summaries.py)
  5h-proportions  proportions of six cell types by group                      Figure 5h
  S14, S16, S17   Supplementary Figures 14 (a to d), 16 and 17

CV: coefficient of variation. CCC: Lin's concordance correlation coefficient. 5-celltype-key draws the key of the
cell types shared by Figure 5f and 5g.

Every panel is drawn from tables that other scripts wrote, and from the run folder of the TMA:

  --composition   folder of application/tma_composition.py (holds hvg_<fraction>/)
  --morphology    folder of application/tma_morphology_ccc.py (holds hvg_<fraction>/)
  --umap          folder of application/tma_marker_umap.py (holds hvg_<fraction>/)
  --batch-effect  folder with the batch-effect tables of the TMA run (*_random_intercepts.csv)
  --tables        folder of the aggregated cohort tables (transformation_summary.csv, hvg_benchmark.csv)
  --root, --run   cohort output root and name of the TMA run folder (BISTRO_TMA_RUN)

The panels are written to <out>/figure5, <out>/supp-figure14, <out>/supp-figure16 and
<out>/supp-figure17 as SVG with editable text, PDF and PNG (300 dpi), each with the plotted
values beside it as CSV. No table, label or file name carries a patient, block, core or FOV
identifier: patients appear as colours or unlabelled points.

Example
  export BISTRO_TMA_RUN=...   # the run folder name, never recorded here
  python figures/figure_tma.py --root /path/to/cohort --composition ... --morphology ... \\
      --umap ... --batch-effect ... --tables ... --out figures/output
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "application"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

import tma_common as tc
from display_names import TMA_NAME, method_name, slide_name
from svg_text import save_figure

MM = 1 / 25.4
ZERO_GREY = "#D0D0D0"   # start of the colour scale of Supplementary Figure 17a (the value 0)
INK = "#222222"
GRID = "#D0D0D0"

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "text.color": INK,
    "axes.labelsize": 7, "axes.titlesize": 7, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "xtick.color": INK, "ytick.color": INK,
    "legend.fontsize": 6, "legend.frameon": False,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "savefig.facecolor": "white",
}

# Display names of the eleven normalization layers (figures/display_names.py), under the keys of the TMA tables.
METHOD_LABELS = {key: method_name(key.replace(".", "-")) for key in (
    "spanorm.pearson", "scTransform", "none", "cpm", "cp10k", "areaNorm", "cp100", "spanorm.logpac", "tmm", "scran",
    "deseq2")}
# The two pipelines the text follows are drawn in colour in the trade-off panels.
SPOTLIGHT = {"scTransform": "#D55E00", "spanorm.pearson": "#1F9E6E"}
NEUTRAL = "#7E7E7E"
# Label offsets (points) of the trade-off panels (key 5C), for the clusters too tight for the search. In the left
# panel every grey label lies off the error bars with a line to its point: scran above the cluster, CP10K below it and
# CPM to its right; the two coloured labels sit at the end of an error bar of their own colour, without a line.
LABELS_5C_LEFT = {"SpaNorm-logpac": (-4, 4), "CP100": (-9, 4), "Area": (-9, 0), "DESeq2": (-6, -7),
                  "Raw counts": (-6, -17), "scran": (4.3, 31.2), "CPM": (20.1, 8.8), "CP10K": (-6.5, -33.2, "left"),
                  "scTransform": (0, -21, "center", False), "SpaNorm-pearson": (-2.0, 36.0, "right", False),
                  "TMM": (-4, 4)}
LABELS_5C_RIGHT = {"Raw counts": (-4.5, 4.5), "Area": (-4.5, 0), "CP100": (-4.5, -2), "SpaNorm-logpac": (0, -13),
                   "scran": (4.5, -1), "CP10K": (-4, 14), "CPM": (4.5, 0)}
# Label offsets (points) of the same two plots at their printed size (panel d, labels at 6 pt): every label lies off
# the points, the error bars and the other labels.
LABELS_5D_PAGE_LEFT = {"TMM": (-3, 3), "SpaNorm-logpac": (-3.5, 4.5), "SpaNorm-pearson": (-1.9, 30.0, "right", False),
                       "scran": (-8.9, 11.3), "CP100": (-6.2, 4.9), "Area": (-11.4, 2.3),
                       "DESeq2": (-24.5, -17.6), "Raw counts": (-15.4, -20.8, "center"),
                       "CP10K": (11.5, -21.8, "right"), "CPM": (17.2, 13.4), "scTransform": (0, -22.7, "center", False)}
LABELS_5D_PAGE_RIGHT = {"TMM": (4.5, 0), "DESeq2": (4.5, 0), "SpaNorm-pearson": (-4.5, 0),
                        "scTransform": (0, -4.5, "center"), "Raw counts": (-5.5, 1.0), "Area": (-5.5, -1.0),
                        "CP100": (-6.5, -2.1), "SpaNorm-logpac": (0, 14.7, "right"), "scran": (-0.65, -7.3, "center"),
                        "CP10K": (4.05, -6.6), "CPM": (4.5, 0)}
# Layers that stabilize the variance themselves enter the binned CV untransformed.
SELF_TRANSFORMED = ("scTransform", "spanorm.logpac", "spanorm.pearson")
TRANSFORMATION = "log(x+1)"

CLASS_COLORS = {"Immune": "#1F9E6E", "Epithelial": "#2E6CA4", "Stromal": "#E08B00"}
CLASS_ORDER = ["Immune", "Epithelial", "Stromal"]

CELLTYPE_COLORS = {
    "B cells": "#86bcde",
    "Cholangiocytes": "#bab0ac",
    "Endothelial cells": "#f28e2b",
    "Epithelial/Tumor cells": "#e15759",
    "Erythroid": "#30ee0a",
    "Hepatic-Stellate-Cells": "#76b7b2",
    "Hepatocytes": "#9c755f",
    "Myeloid cells": "#b07aa1",
    "Plasma cells": "#edc949",
    "Stromal cells": "#59a14f",
    "T/NK cells": "#ff9da7",
}
CELLTYPE_LABELS = {
    "Epithelial/Tumor cells": "Epithelial/tumour cells",
    "Erythroid": "Erythroid cells",
    "Hepatic-Stellate-Cells": "Hepatic stellate cells",
}
CELLTYPES = list(CELLTYPE_COLORS)

SITE_COLORS = {"Primary tumor": "#4C72B0", "Metastasis": "#DD8452", "Normal": "#55A868"}
SITE_LABELS = {"Primary tumor": "Primary tumour", "Metastasis": "Metastasis", "Normal": "Normal"}
ORIGIN_COLORS = {"Right": "#0072B2", "Left (Descending)": "#D55E00", "Rectum": "#F0E442", "Liver": "#999999"}
GROUP_COLORS = dict(tc.GROUP_COLORS)
GROUP_MARKERS = {"Right colon": "o", "Left / Rectum": "s", "Liver metastasis": "^",
                 "Metastasis-R": "o", "Metastasis-L": "s"}
PATIENT_COLORS = ["#4E79A7", "#A0CBE8", "#F28E2B", "#FFBE7D", "#59A14F", "#8CD17D", "#B6992D",
                  "#F1CE63", "#499894", "#86BCB6", "#E15759", "#FF9D9A", "#79706E", "#BAB0AC",
                  "#D37295", "#FABFD2", "#B07AA1", "#D4A6C8", "#9D7660", "#D7B5A6"]

FOV_SIDE_UM = 545.0


def signed(value, plus=True):
    """Integer tick label with a minus sign (U+2212) and, with plus, a plus sign on positive values."""
    if value == 0:
        return "0"
    return f"+{value}" if value > 0 and plus else (f"{value}" if value > 0 else f"\u2212{-value}")


def label_of(cell_type):
    return CELLTYPE_LABELS.get(cell_type, cell_type)


def save(fig, out_dir, stem, log):
    """SVG with editable text, PDF and PNG at 300 dpi."""
    os.makedirs(out_dir, exist_ok=True)
    with matplotlib.rc_context({"svg.hashsalt": f"bistro-{stem}"}):
        for ext, kwargs in (("svg", {"metadata": {"Date": None}}),
                            ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                            ("png", {"dpi": 300})):
            save_figure(fig, os.path.join(out_dir, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kwargs)
    plt.close(fig)
    log(f"figure: {os.path.join(out_dir, stem)}.svg, .pdf, .png")


def write_table(df, out_dir, name, log):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False)
    log(f"table: {path} ({len(df)} rows)")


def panel_letter(fig, ax, letter, dx=-0.0, dy=0.0):
    box = ax.get_position()
    fig.text(box.x0 + dx, box.y1 + dy, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")


def place_labels(ax, xs, ys, texts, colors, weights, fontsize=5, obstacles=None, careful=True, pinned=None):
    """Put each label near its point, at the closest position that overlaps no other label, point or obstacle.

    A label placed away from its point is tied to it with a thin line.
    With careful, the labels with the fewest free positions are placed first, no line crosses a
    label, and a position is preferred when no other point lies closer to the label than its own
    point, so that each label reads as the label of its point. Obstacles are extra data coordinates
    (for example along error bars) that a label must not cover. pinned maps a label text to its
    offset in points, for clusters too tight for the search; those labels are placed first. A pinned
    offset may add the horizontal alignment of the label and False for a label drawn without a line
    (for example at the end of the error bar of its point).
    Returns the window extent of every label, in the order of texts.
    """
    pinned = pinned or {}
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = ax.transData.transform(np.column_stack([xs, ys]))
    blocked = points if obstacles is None else np.vstack([points, ax.transData.transform(np.asarray(obstacles, dtype=float))])
    angles = np.deg2rad([0, 180, 90, 270, 45, 315, 135, 225, 22.5, 337.5, 157.5, 202.5, 67.5, 292.5, 112.5, 247.5])
    radii = (4.5, 8, 12, 16, 21, 27, 34) if careful else (4.5, 8, 12, 16, 21, 27)
    candidates = [(r, a) for r in radii for a in angles]
    px_per_pt = fig.dpi / 72.0
    boxes, segments, extents = [], [], {}

    def reach(r):
        """Fraction of the offset covered by a label line: it stops about 3 points before the label."""
        return max(0.82, 1.0 - 3.0 / r)
    axes_box = ax.get_window_extent(renderer)

    def label_box(i, dx, dy, ha=None):
        ha = ha or ("left" if dx > 1 else ("right" if dx < -1 else "center"))
        va = "bottom" if dy > 1 else ("top" if dy < -1 else "center")
        t = ax.annotate(texts[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=fontsize, color=colors[i], fontweight=weights[i], zorder=6)
        return t, t.get_window_extent(renderer).expanded(1.03, 1.15)

    def inside(bb):
        return axes_box.x0 <= bb.x0 and bb.x1 <= axes_box.x1 and axes_box.y0 <= bb.y0 and bb.y1 <= axes_box.y1

    # bold labels first, then the labels with the fewest free positions
    free = []
    for i in range(len(points)):
        n = 0
        for r, a in candidates:
            t, bb = label_box(i, r * np.cos(a), r * np.sin(a))
            n += int(inside(bb) and not any(bb.contains(px, py) for px, py in blocked))
            t.remove()
        free.append(n)
    order = sorted(range(len(points)), key=lambda k: (texts[k] not in pinned, 0 if weights[k] == "bold" else 1,
                                                       free[k] if careful else 0, k))

    def box_distance(bb, p):
        return np.hypot(max(bb.x0 - p[0], 0.0, p[0] - bb.x1), max(bb.y0 - p[1], 0.0, p[1] - bb.y1))

    def crosses(bb, seg, steps=24):
        (x0, y0), (x1, y1) = seg
        return any(bb.contains(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s) for s in np.linspace(0.0, 1.0, steps))

    def near_segment(p, seg, tol):
        (x0, y0), (x1, y1) = seg
        v = np.array([x1 - x0, y1 - y0])
        s = np.clip(np.dot(np.asarray(p) - (x0, y0), v) / max(np.dot(v, v), 1e-9), 0.0, 1.0)
        return np.hypot(*(np.asarray(p) - (x0 + s * v[0], y0 + s * v[1]))) < tol

    # level 0: every rule; level 1: the label may sit nearer another point; level 2: lines may cross labels
    for i in order:
        chosen = None
        line = True
        if texts[i] in pinned:
            dx, dy, *extra = pinned[texts[i]]
            ha = extra[0] if extra else None
            line = extra[1] if len(extra) > 1 else True
            r = float(np.hypot(dx, dy))
            t, bb = label_box(i, dx, dy, ha)
            f = reach(r)
            seg = (tuple(points[i]), (points[i][0] + dx * f * px_per_pt, points[i][1] + dy * f * px_per_pt)) if r > 6 else None
            chosen = (bb, r, dx, dy, seg)
            extents[i] = t.get_window_extent(renderer)
        for level in ((0, 1, 2) if chosen is None else ()):
            for r, a in candidates:
                dx, dy = r * np.cos(a), r * np.sin(a)
                t, bb = label_box(i, dx, dy)
                seg = None
                if r > 6:
                    f = reach(r)
                    seg = (tuple(points[i]), (points[i][0] + dx * f * px_per_pt, points[i][1] + dy * f * px_per_pt))
                clash = any(bb.overlaps(b) for b in boxes)
                clash = clash or any(bb.contains(px, py) for px, py in blocked)
                clash = clash or not inside(bb)
                if careful and level < 2 and not clash:
                    clash = any(crosses(bb, s) for s in segments) or (seg is not None and any(crosses(b, seg) for b in boxes))
                if careful and level < 1 and not clash:
                    if seg is None:
                        own = box_distance(bb, points[i])
                        clash = any(box_distance(bb, p) < own for k, p in enumerate(points) if k != i)
                    else:
                        clash = any(near_segment(p, seg, 3 * px_per_pt) for k, p in enumerate(points) if k != i)
                if not clash:
                    chosen = (bb, r, dx, dy, seg)
                    extents[i] = t.get_window_extent(renderer)
                    break
                t.remove()
            if chosen is not None:
                break
        if chosen is None:
            t = ax.annotate(texts[i], (xs[i], ys[i]), xytext=(4.5, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=fontsize, color=colors[i], fontweight=weights[i], zorder=6)
            chosen = (t.get_window_extent(renderer), 4.5, 4.5, 0, None)
            extents[i] = chosen[0]
        bb, r, dx, dy, seg = chosen
        if r > 6 and line:
            ax.annotate("", (xs[i], ys[i]), xytext=(dx * reach(r), dy * reach(r)), textcoords="offset points", zorder=5,
                        arrowprops=dict(arrowstyle="-", lw=0.3, color=colors[i], shrinkA=0, shrinkB=1.5))
        if seg is not None:
            segments.append(seg)
        boxes.append(bb)
    return [extents[i] for i in range(len(points))]


# ── Key 5B: core intercepts against the FOV index (Figure 5b) ─────────────────
def figure5b(args, out, log):
    """Core intercepts of the hierarchical batch-effect model (raw counts) against the FOV index."""
    from scipy import stats
    hits = sorted(glob.glob(os.path.join(args.batch_effect, "*_random_intercepts.csv")))
    if len(hits) != 1:
        raise FileNotFoundError("expected one *_random_intercepts.csv in --batch-effect")
    ri = pd.read_csv(hits[0])
    ri = ri[ri["layer"] == "none"].sort_values("fov")
    x = np.arange(1, len(ri) + 1, dtype=float)
    u = ri["random_intercept"].to_numpy(dtype=float)
    fit = stats.linregress(x, u)
    grid = np.linspace(x.min(), x.max(), 200)
    n = len(x)
    resid = u - (fit.intercept + fit.slope * x)
    s = np.sqrt(resid @ resid / (n - 2))
    half = stats.t.ppf(0.975, n - 2) * s * np.sqrt(1 / n + (grid - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    line = fit.intercept + fit.slope * grid

    fig, ax = plt.subplots(figsize=(49 * MM, 45 * MM))
    ax.axhline(0, color="#888888", ls=":", lw=0.7, zorder=1)
    ax.scatter(x, u, color="#4C78A8", alpha=0.55, s=9, edgecolor="none", zorder=2)
    ax.fill_between(grid, line - half, line + half, color="#D55E00", alpha=0.18, lw=0, zorder=3)
    ax.plot(grid, line, color="#D55E00", lw=1.2, zorder=4)
    percents = [-75, -50, 0, 100, 300]
    ax.set_yticks([np.log1p(p / 100) for p in percents])
    ax.set_yticklabels([signed(p) for p in percents])
    ax.set_xticks([1, 30, 60, 90, n])
    ax.set_xlabel("FOV index")
    ax.set_ylabel("Core relative bias (%)")
    save(fig, out, "figure5B", log)
    write_table(pd.DataFrame({"fov_index": x.astype(int), "core_intercept_u": u,
                              "relative_bias_percent": 100 * np.expm1(u)}), out, "figure5B_source_data.csv", log)
    write_table(pd.DataFrame([{"n_cores": n, "pearson_r": fit.rvalue, "p_value": fit.pvalue, "slope_per_core": fit.slope,
                               "slope_se": fit.stderr, "response": "core intercept u of the hierarchical model, raw counts",
                               "axis": "rank of the core along the FOV number"}]), out, "figure5B_fit.csv", log)


# ── Plots at their printed size ───────────────────────────────────────────────
# Settings of a plot drawn at the size of its place in the assembled figure: axis and facet labels 7 pt, tick
# labels and annotations 6 pt, Arial also in mathtext, nothing behind the figure or the axes.
PLOT_PAGE_RC = {
    "font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "axes.titlesize": 7, "axes.labelpad": 2, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "figure.facecolor": "none", "axes.facecolor": "none",
    "savefig.facecolor": "none", "savefig.transparent": True,
}


def plot_page(width_mm, height_mm, boxes, share=False):
    """Figure of exactly width by height (mm) with one axes per box: left, bottom, width and height in mm from the
    bottom-left corner of the figure. With share, the axes share both scales and only the first has y tick labels."""
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    axes = []
    for left, bottom, width, height in boxes:
        first = axes[0] if share and axes else None
        ax = fig.add_axes([left / width_mm, bottom / height_mm, width / width_mm, height / height_mm],
                          sharex=first, sharey=first)
        if first is not None:
            ax.tick_params(axis="y", labelleft=False)
        axes.append(ax)
    return fig, axes


def save_plot_page(fig, out_dir, stem, log):
    """SVG with editable text, PDF and PNG at 300 dpi, each at the size of the figure."""
    os.makedirs(out_dir, exist_ok=True)
    with matplotlib.rc_context({"svg.hashsalt": f"bistro-{stem}"}):
        for ext, kwargs in (("svg", {"metadata": {"Date": None}}),
                            ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                            ("png", {"dpi": 300})):
            save_figure(fig, os.path.join(out_dir, f"{stem}.{ext}"), **kwargs)
    plt.close(fig)
    log(f"figure: {os.path.join(out_dir, stem)}.svg, .pdf, .png")


def at_page_size(draw):
    """The panel function draw, run with the page settings and its page layout."""
    def run(args, out, log):
        with plt.rc_context(PLOT_PAGE_RC):
            draw(args, out, log, page=True)
    return run


def label_clashes(ax, texts, boxes, xs, ys, radius=1.5):
    """Labels that overlap another label or cover a point (a disc of radius points around it), as readable strings."""
    scale = ax.figure.dpi / 72.0
    points = ax.transData.transform(np.column_stack([xs, ys]))
    found = [f"{texts[i]} overlaps {texts[j]}" for i in range(len(boxes)) for j in range(i + 1, len(boxes))
             if boxes[i].overlaps(boxes[j])]
    for text, box in zip(texts, boxes):
        for other, (px, py) in zip(texts, points):
            if np.hypot(max(box.x0 - px, 0.0, px - box.x1), max(box.y0 - py, 0.0, py - box.y1)) < radius * scale:
                found.append(f"{text} covers the point of {other}")
    return found


# ── Key 5C: variance stabilization against two readouts (Figure 5d) ───────────
def variance_metric(table):
    is_self = table["normalization"].isin(SELF_TRANSFORMED)
    keep = ((table["transformation"] == TRANSFORMATION) & ~is_self) | ((table["transformation"] == "raw") & is_self)
    return table[keep]


def public_slides(args):
    """Per public slide and layer: the binned CV (transformation summary) and the spatial coherence (HVG benchmark at
    the panel's fraction). A point of the left panel of key 5C averages the slides that hold both (in_point)."""
    ts = pd.read_csv(os.path.join(args.tables, "transformation_summary.csv"))
    hb = pd.read_csv(os.path.join(args.tables, "hvg_benchmark.csv"))
    public_runs = sorted(r for r in set(ts["run"]) | set(hb["run"]) if r != args.run_name)
    ts = variance_metric(ts[ts["run"].isin(public_runs)])[["run", "normalization", "binned_cv"]]
    hb = hb[hb["run"].isin(public_runs) & np.isclose(hb["hvg_fraction"].astype(float), float(args.fraction))]
    hb = hb[hb["spatial_coherence"].notna()][["run", "normalization", "spatial_coherence"]].drop_duplicates(["run", "normalization"])
    slides = ts.merge(hb, on=["run", "normalization"], how="outer", indicator=True)
    slides["in_point"] = slides.pop("_merge") == "both"
    # layer of the binned CV: the transformation of the panel, or the model's own output
    slides.insert(slides.columns.get_loc("binned_cv"), "binned_cv_transformation",
                  np.where(slides["normalization"].isin(SELF_TRANSFORMED), "raw", TRANSFORMATION))
    return slides.sort_values(["normalization", "run"]).reset_index(drop=True)


def figure5c_slides_table(args, out, log, stem="figure5C"):
    """Source Data of the left panel of key 5C per slide and layer."""
    slides = public_slides(args)
    slides.insert(0, "method", slides["normalization"].map(METHOD_LABELS))
    slides.insert(slides.columns.get_loc("run") + 1, "slide_name", slides["run"].map(slide_name))
    write_table(slides, out, f"{stem}_left_source_data_per_slide.csv", log)
    return slides


def figure5c(args, out, log, page=False):
    """Variance stabilization against spatial coherence (public slides) and against the H&E agreement (TMA).

    With page, the two plots are drawn as panel d of the assembled figure: 97 by 48 mm, the axes at fixed places,
    method labels at 6 pt in regular weight, and the files named figure5d.
    """
    stem = "figure5d" if page else "figure5C"
    slides = figure5c_slides_table(args, out, log, stem)
    public = slides[slides["in_point"]].drop(columns=["method", "slide_name", "in_point"])
    agg = public.groupby("normalization").agg(binned_cv_mean=("binned_cv", "mean"), binned_cv_sd=("binned_cv", "std"),
                                              spatial_coherence_mean=("spatial_coherence", "mean"),
                                              spatial_coherence_sd=("spatial_coherence", "std"),
                                              n_slides=("run", "nunique")).reset_index()

    tma_ts = pd.read_csv(tc.find_one(args.run_dir, "evaluation", "transformation", "*_transformation_summary.csv"))
    tma_ts = variance_metric(tma_ts)[["normalization", "binned_cv"]]
    ccc = pd.read_csv(os.path.join(args.morphology, f"hvg_{args.fraction}", "figure5D_source_data.csv"))
    mean_ccc = ccc.groupby("layer", as_index=False)["ccc"].mean().rename(columns={"layer": "normalization", "ccc": "mean_ccc"})
    tma = tma_ts.merge(mean_ccc, on="normalization", how="inner")

    if page:
        fig, axes = plot_page(97, 48, [(9.0, 8.3, 37.25, 35.1), (57.25, 8.3, 37.25, 35.1)])
    else:
        fig, axes = plt.subplots(1, 2, figsize=(112 * MM, 50 * MM))
        fig.subplots_adjust(wspace=0.48)
    bar_width, label_size, title_size = (0.75, 6, 7) if page else (0.45, 5, 6.5)
    weight = {m: "bold" if m in SPOTLIGHT and not page else "normal" for m in METHOD_LABELS}
    ax = axes[0]
    for _, r in agg.iterrows():
        c = SPOTLIGHT.get(r["normalization"], NEUTRAL)
        ax.errorbar(r["binned_cv_mean"], r["spatial_coherence_mean"], xerr=r["binned_cv_sd"], yerr=r["spatial_coherence_sd"],
                    fmt="o", color=c, ecolor=c, alpha=0.9, ms=3, lw=bar_width, capsize=1.2, capthick=bar_width,
                    zorder=4 if r["normalization"] in SPOTLIGHT else 2)
    ax.set_xlabel("Binned CV")
    ax.set_ylabel("Spatial coherence")
    ax.set_title("Public benchmark", pad=3, fontsize=title_size)
    ax.invert_xaxis()
    if page:   # room for a row of labels under the error bars
        low, high = ax.get_ylim()
        ax.set_ylim(low - 0.05 * (high - low), high)
    bars = []
    for _, r in agg.iterrows():
        steps = np.linspace(-1, 1, 21)
        bars += [(r["binned_cv_mean"] + t * r["binned_cv_sd"], r["spatial_coherence_mean"]) for t in steps]
        bars += [(r["binned_cv_mean"], r["spatial_coherence_mean"] + t * r["spatial_coherence_sd"]) for t in steps]
    names = [METHOD_LABELS[m] for m in agg["normalization"]]
    boxes = place_labels(ax, agg["binned_cv_mean"].to_numpy(), agg["spatial_coherence_mean"].to_numpy(), names,
                         [SPOTLIGHT.get(m, "#555555") for m in agg["normalization"]],
                         [weight[m] for m in agg["normalization"]], fontsize=label_size, obstacles=bars,
                         careful=False, pinned=LABELS_5D_PAGE_LEFT if page else LABELS_5C_LEFT)
    clashes = label_clashes(ax, names, boxes, agg["binned_cv_mean"], agg["spatial_coherence_mean"])
    ax = axes[1]
    for _, r in tma.iterrows():
        c = SPOTLIGHT.get(r["normalization"], NEUTRAL)
        ax.scatter(r["binned_cv"], r["mean_ccc"], color=c, s=11, alpha=0.9, lw=0,
                   zorder=4 if r["normalization"] in SPOTLIGHT else 2)
    ax.set_xlabel("Binned CV")
    ax.set_ylabel("Lin's CCC against H&E")
    ax.set_title(TMA_NAME[0].upper() + TMA_NAME[1:], pad=3, fontsize=title_size)
    lo, hi = tma["mean_ccc"].min(), tma["mean_ccc"].max()
    ax.set_ylim(lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo))
    xlo, xhi = tma["binned_cv"].min(), tma["binned_cv"].max()
    ax.set_xlim(xhi + 0.15 * (xhi - xlo), xlo - 0.3 * (xhi - xlo))
    names = [METHOD_LABELS[m] for m in tma["normalization"]]
    boxes = place_labels(ax, tma["binned_cv"].to_numpy(), tma["mean_ccc"].to_numpy(), names,
                         [SPOTLIGHT.get(m, "#555555") for m in tma["normalization"]],
                         [weight[m] for m in tma["normalization"]], fontsize=label_size,
                         pinned=LABELS_5D_PAGE_RIGHT if page else LABELS_5C_RIGHT)
    clashes += label_clashes(ax, names, boxes, tma["binned_cv"], tma["mean_ccc"])
    for clash in clashes if page else ():
        log(f"labels of {stem}: {clash}")
    for ax in axes:
        ax.grid(True, lw=0.25, color=GRID, alpha=0.5)
        ax.set_axisbelow(True)
    (save_plot_page if page else save)(fig, out, stem, log)
    agg.insert(0, "method", agg["normalization"].map(METHOD_LABELS))
    write_table(agg, out, f"{stem}_left_source_data.csv", log)
    tma.insert(0, "method", tma["normalization"].map(METHOD_LABELS))
    write_table(tma.rename(columns={"mean_ccc": "mean_ccc_across_classes"}), out, f"{stem}_right_source_data.csv", log)


# ── Key 5D: CCC with the H&E proportions (Figure 5e) ──────────────────────────
def figure5d(args, out, log, page=False):
    """CCC between iST-derived and H&E-derived proportions per class and normalization, with its interval.

    With page, the panel is drawn once as panel e of the assembled figure: 101 by 48 mm, the axes at fixed places,
    the class names as facet labels in the colour of the text, and the files named figure5e.
    """
    src = pd.read_csv(os.path.join(args.morphology, f"hvg_{args.fraction}", "figure5D_source_data.csv"))
    order = (src.drop_duplicates("layer").sort_values("mean_ccc_across_classes", ascending=False)["layer"].tolist())
    ypos = {layer: len(order) - 1 - i for i, layer in enumerate(order)}
    versions = (("figure5e", False),) if page else (("figure5D", False), ("figure5D_highest_highlighted", True))
    for stem, highlight in versions:
        if page:
            fig, axes = plot_page(101, 48, [(19.2 + 27.1 * k, 8.3, 24.6, 35.1) for k in range(3)], share=True)
        else:
            fig, axes = plt.subplots(1, 3, figsize=(104 * MM, 52 * MM), sharey=True, sharex=True)
            fig.subplots_adjust(wspace=0.12)
        for ax, cls in zip(axes, CLASS_ORDER):
            d = src[src["class"] == cls].set_index("layer")
            top = d["ccc"].idxmax()
            ax.axvline(0, color="#888888", ls=":", lw=0.6, zorder=1)
            for layer in order:
                r = d.loc[layer]
                marked = highlight and layer == top
                ax.plot([r["ci_lower"], r["ci_upper"]], [ypos[layer]] * 2, lw=1.4 if marked else 0.9,
                        color=CLASS_COLORS[cls] if marked else "#A6A6A6", solid_capstyle="round", zorder=2)
                ax.scatter(r["ccc"], ypos[layer], s=16 if marked else 9, color=CLASS_COLORS[cls] if marked else "#555555",
                           edgecolor="white", lw=0.3, zorder=3)
            if page:
                ax.set_title(cls, pad=3)
            else:
                ax.set_title(cls, color=CLASS_COLORS[cls], fontweight="bold", pad=3)
            ax.set_xlabel("Lin's CCC")
            ax.grid(axis="x", lw=0.25, color=GRID, alpha=0.6)
            ax.set_axisbelow(True)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(-0.6, len(order) - 0.4)
        axes[0].set_xlim(src["ci_lower"].min() - 0.03, src["ci_upper"].max() + 0.03)
        axes[0].set_xticks([0, 0.25, 0.5, 0.75])
        axes[0].set_xticklabels(["0", "0.25", "0.5", "0.75"])
        axes[0].set_yticks([ypos[layer] for layer in order])
        axes[0].set_yticklabels([METHOD_LABELS[layer] for layer in order], fontsize=6 if page else 6.5)
        (save_plot_page if page else save)(fig, out, stem, log)
    keep = ["method", "class", "ccc", "ci_lower", "ci_upper", "ci_level", "ci_method", "unit", "n_blocks", "n_cores",
            "n_patients", "hvg_threshold", "mean_ccc_across_classes", "rank_by_mean_ccc"]
    src = src.assign(method=src["layer"].map(METHOD_LABELS))
    write_table(src[keep].sort_values(["rank_by_mean_ccc", "class"]), out,
                "figure5e_source_data.csv" if page else "figure5D_source_data.csv", log)


# ── Key 5E: annotation maps of the normal colon core (Figure 5f) ──────────────
ANNOTATION_LAYERS = [("spanorm.pearson", "SpaNorm-pearson"), ("scTransform", "scTransform")]


def annotation_core(args, layers=ANNOTATION_LAYERS):
    """Cells of the normal colon core: position from the lowest and leftmost cell (µm), disc radius and the label of
    each pipeline of layers (default: the two pipelines of the stacked maps)."""
    meta = pd.read_csv(tc.find_one(args.run_dir, "norm", "*_filtered_filtered_metadata.csv"),
                       usecols=["cell_id", "fov", "location", "x_local_um", "y_local_um", "area_um2"], low_memory=False)
    meta["cell_id"] = meta["cell_id"].astype(str)
    core = meta[meta["location"] == "Normal"]
    if core["fov"].nunique() != 1:
        raise ValueError("expected exactly one normal core after quality control")
    core = core.set_index("cell_id")
    labels = {}
    for layer, _ in layers:
        ann, _path = tc.load_annotation(args.run_dir, args.fraction, layer)
        labels[layer] = ann.reindex(core.index)
    x = core["x_local_um"].to_numpy(dtype=float)
    y = core["y_local_um"].to_numpy(dtype=float)
    x, y = x - x.min(), y - y.min()
    # circles at 0.6 of the radius of a disc with the area of the cell, so that neighbouring cells stay apart
    radius = 0.6 * np.sqrt(core["area_um2"].to_numpy(dtype=float) / np.pi)
    return x, y, radius, labels


def annotation_table(x, y, radius, labels):
    return pd.DataFrame({"x_um": x, "y_um": y, "radius_um": radius,
                         "label_spanorm_pearson": labels["spanorm.pearson"].map(label_of).to_numpy(),
                         "label_sctransform": labels["scTransform"].map(label_of).to_numpy()})


def figure5e(args, out, log):
    """Cells of the normal colon core, coloured by the annotation of two pipelines."""
    x, y, radius, labels = annotation_core(args)
    layers = ANNOTATION_LAYERS
    span = max(x.max(), y.max())

    fig, axes = plt.subplots(2, 1, figsize=(43 * MM, 92 * MM))
    fig.subplots_adjust(hspace=0.04)
    present = []
    for ax, (layer, name) in zip(axes, layers):
        lab = labels[layer].to_numpy()
        colors = [to_rgba(CELLTYPE_COLORS.get(v, "#4a4a4a")) for v in lab]
        ax.add_collection(PatchCollection([Circle((xi, yi), ri) for xi, yi, ri in zip(x, y, radius)],
                                          facecolors=colors, edgecolors="none", rasterized=True))
        ax.set_xlim(-8, span + 8)
        # a strip without cells at the bottom holds the scale bar
        ax.set_ylim(-48, span + 8)
        ax.set_aspect("equal")
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_ylabel(name, labelpad=3)
        present += [v for v in CELLTYPES if v in set(lab) and v not in present]
    axes[1].plot([span - 100, span], [-28, -28], color="white", lw=1.5, solid_capstyle="butt")
    axes[1].text(span - 112, -28, "100 µm", color="white", fontsize=6, ha="right", va="center")
    handles = [Line2D([], [], marker="o", ls="", ms=3.5, mfc=CELLTYPE_COLORS[v], mec="none", label=label_of(v))
               for v in CELLTYPES if v in present]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.10), ncol=2, fontsize=5.5,
               handletextpad=0.2, columnspacing=0.8, labelspacing=0.3)
    save(fig, out, "figure5E_annotation", log)
    write_table(annotation_table(x, y, radius, labels), out, "figure5E_source_data.csv", log)


# ── Panels at their printed size ──────────────────────────────────────────────
def page_figure(width_mm, height_mm):
    """Figure of the printed size of a panel, without a background."""
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    fig.patch.set_visible(False)
    return fig


def page_size(fig):
    """Width and height of the figure in millimetres."""
    return fig.get_size_inches() / MM


def page_axes(fig, left, top, width, height, **kwargs):
    """Axes placed in millimetres from the top-left corner of the page."""
    w, h = page_size(fig)
    return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **kwargs)


def page_overlay(fig):
    """Axes over the whole page, without frame, in millimetres from the top-left corner: holds keys."""
    w, h = page_size(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return ax


def text_width_mm(fig, text, size):
    probe = fig.text(0, 0, text, fontsize=size)
    width = probe.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi / MM
    probe.remove()
    return width


def save_page(fig, out_dir, stem, log):
    """SVG with editable text, PDF and PNG at 300 dpi of the whole canvas: the page has the size of the figure, and
    neither the figure nor a white axes area is painted."""
    os.makedirs(out_dir, exist_ok=True)
    for ax in fig.axes:
        if to_rgba(ax.get_facecolor()) == (1.0, 1.0, 1.0, 1.0):
            ax.patch.set_visible(False)
    with matplotlib.rc_context({"svg.hashsalt": f"bistro-{stem}"}):
        for ext, kwargs in (("svg", {"metadata": {"Date": None}}),
                            ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                            ("png", {"dpi": 300})):
            save_figure(fig, os.path.join(out_dir, f"{stem}.{ext}"), facecolor="none", **kwargs)
    plt.close(fig)
    log(f"figure: {os.path.join(out_dir, stem)}.svg, .pdf, .png")


def key_row(fig, ax, x, y, entries, box=1.8, pad=0.7, gap=3.0, widths=None):
    """Colour squares with their names on one line of a page overlay, from x; returns the x after the last name.
    With widths, entry k takes that width instead of the width of its name."""
    for k, (color, name) in enumerate(entries):
        ax.add_patch(Rectangle((x, y - box / 2), box, box, fc=color, ec="none"))
        ax.text(x + box + pad, y, name, fontsize=6, ha="left", va="center_baseline")
        x += box + pad + (widths[k] if widths else text_width_mm(fig, name, 6)) + gap
    return x - gap


def annotation_page(x, y, radius, labels, width_mm=47.0, height_mm=76.0):
    """The two annotation maps stacked at their printed size: one vector disc per cell, the name of the pipeline
    turned at the left of its map and one scale bar in the lower map, in the column at the right of the cells."""
    left, edge, gap = 5.0, 0.3, 0.8
    map_width, map_height = width_mm - left - edge, (height_mm - 2 * edge - gap) / 2
    span = max(x.max(), y.max())
    um_per_mm = (span + 16) / map_height
    right = -8 + map_width * um_per_mm
    fig = page_figure(width_mm, height_mm)
    for k, (layer, name) in enumerate(ANNOTATION_LAYERS):
        top = edge + k * (map_height + gap)
        ax = page_axes(fig, left, top, map_width, map_height)
        colors = [to_rgba(CELLTYPE_COLORS.get(v, "#4a4a4a")) for v in labels[layer].to_numpy()]
        ax.add_collection(PatchCollection([Circle((xi, yi), ri) for xi, yi, ri in zip(x, y, radius)],
                                          facecolors=colors, edgecolors="none"))
        ax.set_xlim(-8, right)
        ax.set_ylim(-8, span + 8)
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        fig.text((left - 2.4) / width_mm, 1 - (top + map_height / 2) / height_mm, name, rotation=90, fontsize=7,
                 ha="center", va="center")
    bar = 100.0
    ax.plot([right - 14 - bar, right - 14], [4, 4], color="white", lw=1.0, solid_capstyle="butt")
    ax.text(right - 14 - bar / 2, 12, f"{bar:.0f} µm", color="white", fontsize=6, ha="center", va="bottom")
    return fig


def celltype_key_page(width_mm=117.0, height_mm=8.0):
    """Key of the cell types for the annotation maps and the composition of the cores: every cell type of the stacks
    in their order, filled by columns in two rows."""
    fig = page_figure(width_mm, height_mm)
    ax = page_overlay(fig)
    columns = [CELLTYPES[i:i + 2] for i in range(0, len(CELLTYPES), 2)]
    widths = [max(text_width_mm(fig, label_of(c), 6) for c in column) for column in columns]
    box, pad, start = 1.8, 0.7, 4.6
    gap = min(4.0, (width_mm - 0.4 - start - sum(widths) - len(columns) * (box + pad)) / (len(columns) - 1))
    for row, y in enumerate((height_mm / 2 - 1.65, height_mm / 2 + 1.65)):
        entries = [(CELLTYPE_COLORS[column[row]], label_of(column[row])) for column in columns if len(column) > row]
        key_row(fig, ax, start, y, entries, box=box, pad=pad, gap=gap, widths=widths)
    return fig


def figure5f_annotation(args, out, log):
    """figure5f_annotation: the two annotation maps of the normal colon core at 47 x 76 mm, without a key."""
    x, y, radius, labels = annotation_core(args)
    save_page(annotation_page(x, y, radius, labels), out, "figure5f_annotation", log)
    write_table(annotation_table(x, y, radius, labels), out, "figure5f_annotation_source_data.csv", log)


def figure5_celltype_key(args, out, log):
    """figure5_celltype_key: the key of the cell types at 117 x 8 mm."""
    save_page(celltype_key_page(), out, "figure5_celltype_key", log)


# One annotation map per file, each a black square with the side of the tissue photographs it stands beside: the two
# pipelines of the stacked maps and the raw counts.
MAP_LAYERS = ANNOTATION_LAYERS + [("none", METHOD_LABELS["none"])]
SCALE_BARS_UM = (100.0, 50.0)   # lengths of the scale bar, in the order they are tried
# Scale bar of a map (mm): rise of the baseline of the length over the bar, height of the bar with its length, their
# distance to the two edges of the corner and the least distance to a disc.
BAR_RISE, BAR_BLOCK, BAR_INSET, BAR_CLEAR = 1.1, 2.8, 1.5, 0.8
# Baseline of the name of a map (mm from the top of the page): 7 pt letters, from ascender to descender, lie centred
# in the strip from 0.6 to 3.6 mm.
MAP_NAME_BASELINE = 2.72


def map_stem(layer):
    return "figure5f_map_" + layer.lower().replace(".", "-")


def map_table(x, y, radius, labels):
    """The discs of one map: position, radius and cell type."""
    return pd.DataFrame({"x_um": x, "y_um": y, "radius_um": radius, "label": pd.Series(labels).map(label_of).to_numpy()})


def square_limits(x, y, radius, side, margin=1.0):
    """Limits (µm) of a square field of side mm that shows every disc at equal aspect: the cells are centred, with
    margin mm between the discs and the field along their longer extent. Returns the x limits, the y limits and the
    scale (µm per mm)."""
    low = np.array([(x - radius).min(), (y - radius).min()])
    high = np.array([(x + radius).max(), (y + radius).max()])
    um_per_mm = (high - low).max() / (side - 2 * margin)
    centre, half = (low + high) / 2, side * um_per_mm / 2
    return (centre[0] - half, centre[0] + half), (centre[1] - half, centre[1] + half), um_per_mm


def free_corner(x, y, radius, xlim, ylim, width, height, inset, clear):
    """First corner of the field (bottom right, bottom left, top left, top right) where a box of width by height,
    inset from the two edges, lies farther than clear from every disc; every length in µm. Returns the lower-left
    point of the box, or None when no corner is free."""
    for right, top in ((True, False), (False, False), (False, True), (True, True)):
        x0 = xlim[1] - inset - width if right else xlim[0] + inset
        y0 = ylim[1] - inset - height if top else ylim[0] + inset
        dx = np.maximum(np.maximum(x0 - x, 0.0), x - (x0 + width))
        dy = np.maximum(np.maximum(y0 - y, 0.0), y - (y0 + height))
        if (np.hypot(dx, dy) - radius).min() > clear:
            return x0, y0
    return None


def annotation_map_page(x, y, radius, labels, name, width_mm=37.7, height_mm=41.6, side=36.8, left=0.45, top=4.2):
    """One annotation map at its printed size: a black square of side mm with one vector disc per cell, the name of
    the normalization centred in the strip over it, and one white scale bar with its length in a corner without
    cells, the longest of SCALE_BARS_UM that fits. Scale, place of the cells and scale bar depend only on the cells,
    so that maps of the same cells with other labels match disc for disc."""
    xlim, ylim, um_per_mm = square_limits(x, y, radius, side)
    fig = page_figure(width_mm, height_mm)
    ax = page_axes(fig, left, top, side, side)
    colors = [to_rgba(CELLTYPE_COLORS.get(v, "#4a4a4a")) for v in np.asarray(labels)]
    ax.add_collection(PatchCollection([Circle((xi, yi), ri) for xi, yi, ri in zip(x, y, radius)],
                                      facecolors=colors, edgecolors="none"))
    ax.set_facecolor("black")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text((left + side / 2) / width_mm, 1 - MAP_NAME_BASELINE / height_mm, name, fontsize=7, color="black",
             ha="center", va="baseline")
    for bar in SCALE_BARS_UM:
        text = f"{bar:.0f} µm"
        width = max(bar, text_width_mm(fig, text, 6) * um_per_mm)
        place = free_corner(x, y, radius, xlim, ylim, width, BAR_BLOCK * um_per_mm, BAR_INSET * um_per_mm,
                            BAR_CLEAR * um_per_mm)
        if place is not None:
            break
    else:
        raise ValueError("no corner of the map is free of cells for the scale bar")
    middle, line = place[0] + width / 2, place[1] + 0.5 / 72 / MM * um_per_mm
    ax.plot([middle - bar / 2, middle + bar / 2], [line, line], color="white", lw=1.0, solid_capstyle="butt")
    ax.text(middle, line + BAR_RISE * um_per_mm, text, color="white", fontsize=6, ha="center", va="baseline")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return fig


def figure5f_maps(args, out, log):
    """figure5f_map_<pipeline>: the annotation map of each pipeline of MAP_LAYERS as its own file of 37.7 x 41.6 mm,
    every cell at the same place in all of them, each map with the table of its discs."""
    x, y, radius, labels = annotation_core(args, MAP_LAYERS)
    for layer, name in MAP_LAYERS:
        save_page(annotation_map_page(x, y, radius, labels[layer], name), out, map_stem(layer), log)
        write_table(map_table(x, y, radius, labels[layer]), out, f"{map_stem(layer)}_source_data.csv", log)


# ── Key 5F: composition of the cores (Figure 5g) ──────────────────────────────
def composition_cores(args):
    """One row per core, in the order of the bars."""
    return pd.read_csv(os.path.join(args.composition, f"hvg_{args.fraction}", "figure5F_source_data.csv")).sort_values("position")


def draw_core_composition(fig, axes, src, small=6.5):
    """Cells per core, stacked cell-type fractions and the three tracks, in five axes from top to bottom that share
    the x axis. small: size of the label of the count axis and of the names of the tracks."""
    ax_n, ax, *track_axes = axes
    n = len(src)
    xs = np.arange(n)
    frac = src[[f"fraction {c}" for c in CELLTYPES]].to_numpy(dtype=float)
    patient_index = {p: i for i, p in enumerate(pd.unique(src["patient"]))}
    ax_n.bar(xs, src["n_cells"], width=0.85, color="#3A3A3A", lw=0)
    ax_n.set_ylabel("Cells (n)", fontsize=small)
    ax_n.set_yticks([1000, 2000])
    ax_n.set_ylim(0, None)
    ax_n.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_n.spines["bottom"].set_visible(False)
    bottom = np.zeros(n)
    for j, c in enumerate(CELLTYPES):
        ax.bar(xs, frac[:, j], bottom=bottom, width=0.85, color=CELLTYPE_COLORS[c], lw=0)
        bottom += frac[:, j]
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylabel("Cell-type fraction")
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    tracks = [("Location", src["location"].map(SITE_COLORS)),
              ("Patient", src["patient"].map(lambda p: PATIENT_COLORS[patient_index[p] % len(PATIENT_COLORS)])),
              ("Origin", src["origin"].map(ORIGIN_COLORS))]
    for a, (name, colors) in zip(track_axes, tracks):
        a.bar(xs, 1, width=0.85, color=list(colors), lw=0)
        a.set_ylim(0, 1)
        a.set_yticks([])
        a.tick_params(axis="x", bottom=False, labelbottom=False)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=small, labelpad=3)
    change = np.flatnonzero(src["location"].to_numpy()[1:] != src["location"].to_numpy()[:-1]) + 0.5
    for a in [ax_n, ax] + track_axes:
        for c in change:
            a.axvline(c, color="black", lw=0.8, zorder=5)


def composition_table(src):
    """The plotted values: one row per core, the Patient track as the index of its colour."""
    patient_index = {p: i for i, p in enumerate(pd.unique(src["patient"]))}
    table = pd.DataFrame({"position": np.arange(len(src)) + 1, "location": src["location"].map(SITE_LABELS).to_numpy(),
                          "origin": src["origin"].to_numpy(), "patient_colour": src["patient"].map(patient_index).to_numpy() + 1,
                          "n_cells": src["n_cells"].to_numpy()})
    for c in CELLTYPES:
        table[f"fraction {label_of(c)}"] = src[f"fraction {c}"].to_numpy(dtype=float)
    return table


def figure5f(args, out, log):
    """Cell count and cell-type fractions per core, with the site, patient and origin tracks."""
    src = composition_cores(args)

    fig = plt.figure(figsize=(180 * MM, 66 * MM))
    gs = fig.add_gridspec(5, 1, height_ratios=[0.9, 5.2, 0.28, 0.28, 0.28], hspace=0.1, left=0.07, right=0.84, top=0.86, bottom=0.04)
    ax_n = fig.add_subplot(gs[0])
    axes = [ax_n] + [fig.add_subplot(gs[k], sharex=ax_n) for k in range(1, 5)]
    draw_core_composition(fig, axes, src)
    handles = [Patch(fc=CELLTYPE_COLORS[c], ec="none", label=label_of(c)) for c in CELLTYPES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=6, fontsize=6, handlelength=1.0,
               handleheight=0.9, columnspacing=1.0, labelspacing=0.3)
    leg1 = fig.legend(handles=[Patch(fc=SITE_COLORS[k], ec="none", label=SITE_LABELS[k]) for k in SITE_COLORS],
                      title="Location", loc="upper left", bbox_to_anchor=(0.85, 0.80), fontsize=6, title_fontsize=6.5,
                      handlelength=1.0, handleheight=0.9, labelspacing=0.3, alignment="left")
    leg2 = fig.legend(handles=[Patch(fc=ORIGIN_COLORS[k], ec="none", label=k) for k in ORIGIN_COLORS],
                      title="Origin", loc="upper left", bbox_to_anchor=(0.85, 0.50), fontsize=6, title_fontsize=6.5,
                      handlelength=1.0, handleheight=0.9, labelspacing=0.3, alignment="left")
    fig.text(0.855, 0.20, "Patient: one colour\nper patient", fontsize=6, ha="left", va="top")
    save(fig, out, "figure5F", log)
    write_table(composition_table(src), out, "figure5F_source_data.csv", log)


def composition_page(src, width_mm=117.0, height_mm=70.0):
    """The composition of the cores at its printed size, without the key of the cell types: the keys of the tracks
    lie on two lines under the tracks, so that the bars take the whole width."""
    left = 10.2
    width = width_mm - left - 0.4
    count_top, count_height, track, track_gap = 4.45, 9.0, 1.9, 0.5
    key_lines = (height_mm - 5.2, height_mm - 2.1)
    tracks_top = key_lines[0] - 2.35 - 3 * track - 2 * track_gap
    stack_top = count_top + count_height + 1.2
    fig = page_figure(width_mm, height_mm)
    ax_n = page_axes(fig, left, count_top, width, count_height)
    axes = [ax_n, page_axes(fig, left, stack_top, width, tracks_top - 0.8 - stack_top, sharex=ax_n)]
    axes += [page_axes(fig, left, tracks_top + k * (track + track_gap), width, track, sharex=ax_n) for k in range(3)]
    draw_core_composition(fig, axes, src, small=6)
    for a in axes[:2]:
        a.yaxis.label.set_fontsize(7)
        a.yaxis.set_label_coords(-(left - 3.0) / width, 0.5)
        a.tick_params(axis="y", pad=2)
    for a in axes[2:]:
        a.yaxis.label.set_verticalalignment("center_baseline")
    key = page_overlay(fig)
    start = left + max(text_width_mm(fig, title, 6) for title in ("Location", "Origin")) + 2.0
    ends = []
    for y, title, entries in ((key_lines[0], "Location", [(SITE_COLORS[k], SITE_LABELS[k]) for k in SITE_COLORS]),
                              (key_lines[1], "Origin", [(ORIGIN_COLORS[k], k) for k in ORIGIN_COLORS])):
        key.text(left, y, title, fontsize=6, ha="left", va="center_baseline")
        ends.append(key_row(fig, key, start, y, entries))
    key.text(ends[0] + 6.0, key_lines[0], "Patient: one colour per patient", fontsize=6, ha="left", va="center_baseline")
    return fig


def figure5g_composition(args, out, log):
    """figure5g: the composition of the cores at 117 x 70 mm, with the keys of the tracks and without the key of the
    cell types."""
    src = composition_cores(args)
    save_page(composition_page(src), out, "figure5g", log)
    write_table(composition_table(src), out, "figure5g_source_data.csv", log)


# ── Key 5G: proximity between every pair of cell types ────────────────────────
def figure5g(args, out, log):
    """Proximity z-scores: neighbouring cell type (rows) by cell type of the centre cell within each group (columns)."""
    src = pd.read_csv(os.path.join(args.composition, f"hvg_{args.fraction}", "figure5G_source_data.csv"))
    groups = [g for g in tc.GROUP_ORDER if g in set(src["group"])]
    columns = [(g, c) for g in groups for c in CELLTYPES if ((src["group"] == g) & (src["centre_type"] == c)).any()]
    z = src.set_index(["neighbour_type", "group", "centre_type"])["zscore"]
    mat = np.array([[z.get((r, g, c), np.nan) for g, c in columns] for r in CELLTYPES])

    fig = plt.figure(figsize=(118 * MM, 62 * MM))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.045, 0.045, 1], width_ratios=[0.018, 1, 0.022], hspace=0.03, wspace=0.02,
                          left=0.21, right=0.93, top=0.93, bottom=0.10)
    ax = fig.add_subplot(gs[2, 1])
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    bounds, start = [], 0
    for g in groups:
        k = sum(1 for gg, _ in columns if gg == g)
        bounds.append((g, start, start + k))
        start += k
    for g, a, b in bounds[1:]:
        ax.axvline(a - 0.5, color="black", lw=0.8)
    for g, a, b in bounds:
        ax.text((a + b - 1) / 2, len(CELLTYPES) - 0.5 + 0.35, g, ha="center", va="top", fontsize=6.5)
    ax_rows = fig.add_subplot(gs[2, 0], sharey=ax)
    ax_rows.imshow(np.array([[to_rgba(CELLTYPE_COLORS[r])] for r in CELLTYPES]), aspect="auto", interpolation="nearest")
    ax_rows.set_xticks([])
    ax_rows.set_yticks(range(len(CELLTYPES)))
    ax_rows.set_yticklabels([label_of(r) for r in CELLTYPES], fontsize=6)
    ax_rows.tick_params(axis="y", length=0, pad=2)
    ax_rows.set_ylabel("Neighbouring cell type", fontsize=6.5, labelpad=2)
    ax.tick_params(axis="y", left=False, labelleft=False)
    for name, row, colors in (("Origin", 0, [to_rgba(GROUP_COLORS[g]) for g, _ in columns]),
                              ("Centre cell type", 1, [to_rgba(CELLTYPE_COLORS[c]) for _, c in columns])):
        a = fig.add_subplot(gs[row, 1], sharex=ax)
        a.imshow(np.array([colors]), aspect="auto", interpolation="nearest")
        a.set_yticks([])
        a.tick_params(axis="x", bottom=False, labelbottom=False)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=6, labelpad=3)
        for g, lo, hi in bounds[1:]:
            a.axvline(lo - 0.5, color="white", lw=0.8)
    cax = fig.add_axes([0.945, 0.34, 0.012, 0.34])
    cb = fig.colorbar(im, cax=cax, ticks=[-3, -2, -1, 0, 1, 2, 3])
    cb.ax.set_yticklabels([signed(t, plus=False) for t in (-3, -2, -1, 0, 1, 2, 3)])
    cb.set_label("Proximity (z-score)", fontsize=6, labelpad=2)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.5, width=0.4, length=2)
    save(fig, out, "figure5G", log)
    table = src[["group", "centre_type", "neighbour_type", "mean_neighbour_fraction", "zscore", "n_patients", "n_cores", "n_cells"]].copy()
    table["centre_type"] = table["centre_type"].map(label_of)
    table["neighbour_type"] = table["neighbour_type"].map(label_of)
    write_table(table, out, "figure5G_source_data.csv", log)


# ── Supplementary Figure 14, panels A to D ────────────────────────────────────
def qc_tables(args):
    counts = pd.read_csv(tc.find_one(args.run_dir, "norm", "*_filtered_filtered_counts_none.csv"), index_col=0)
    counts.index = counts.index.astype(str)
    meta = pd.read_csv(tc.find_one(args.run_dir, "norm", "*_filtered_filtered_metadata.csv"),
                       usecols=["cell_id", "fov", "location", "fov_center_x_um", "fov_center_y_um"], low_memory=False)
    meta["cell_id"] = meta["cell_id"].astype(str)
    meta = meta.set_index("cell_id").reindex(counts.index)
    if meta["fov"].isna().any():
        raise ValueError("cells of the count matrix are missing from the metadata")
    values = counts.to_numpy()
    cells = pd.DataFrame({"total_transcripts": values.sum(axis=1), "genes_detected": (values > 0).sum(axis=1),
                          "location": meta["location"].to_numpy(), "fov": meta["fov"].to_numpy()})
    fov = cells.groupby("fov").agg(mean_library_size=("total_transcripts", "mean"), n_cells=("fov", "size"))
    centre = meta.groupby("fov")[["fov_center_x_um", "fov_center_y_um"]].first()
    fov = fov.join(centre).reset_index(drop=True)
    return cells.drop(columns="fov"), fov, counts.shape[1]


def draw_histogram(ax, values, color, xlabel, bins=80):
    counts, edges, _ = ax.hist(values, bins=bins, color=color, alpha=0.8, edgecolor="white", linewidth=0.25)
    ax.axvline(np.median(values), color="#C44E52", lw=0.9, ls="--", label="Median")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cells (n)")
    ax.legend(loc="upper right", handlelength=1.6)
    return pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "n_cells": counts.astype(int)})


def draw_fov_map(fig, ax, fov):
    x = fov["fov_center_x_um"].to_numpy() / 1000
    y = fov["fov_center_y_um"].to_numpy() / 1000
    side = FOV_SIDE_UM / 1000
    norm = matplotlib.colors.Normalize(vmin=0, vmax=float(fov["mean_library_size"].max()))
    cmap = matplotlib.colormaps["magma"]
    ax.add_collection(PatchCollection([Rectangle((xi - side / 2, yi - side / 2), side, side) for xi, yi in zip(x, y)],
                                      facecolors=cmap(norm(fov["mean_library_size"].to_numpy())), edgecolors="none"))
    ax.set_xlim(x.min() - side, x.max() + side)
    ax.set_ylim(y.min() - side, y.max() + side)
    # image orientation of the slide: y grows downwards, as in the scan of the slide
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("Slide x (mm)")
    ax.set_ylabel("Slide y (mm)")
    # the colour bar is an inset of the map, so that it stays beside it when the map keeps its aspect
    cax = ax.inset_axes([1.05, 0.0, 0.05, 1.0])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Mean library size (transcripts per cell)", fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)


def draw_site_violins(ax, cells, seed):
    order = ["Metastasis", "Normal", "Primary tumor"]
    data = [cells.loc[cells["location"] == k, "total_transcripts"].to_numpy(dtype=float) for k in order]
    parts = ax.violinplot(data, positions=range(len(order)), showmeans=False, showmedians=False, showextrema=False, widths=0.8)
    for body, k in zip(parts["bodies"], order):
        body.set_facecolor(SITE_COLORS[k])
        body.set_edgecolor("none")
        body.set_alpha(0.25)
    rng = np.random.default_rng(seed)
    for i, (d, k) in enumerate(zip(data, order)):
        sub = d if len(d) <= 500 else rng.choice(d, size=500, replace=False)
        ax.scatter(i + rng.uniform(-0.12, 0.12, size=len(sub)), sub, s=1.2, alpha=0.3, color=SITE_COLORS[k], edgecolors="none",
                   zorder=2, rasterized=True)
    box = ax.boxplot(data, positions=range(len(order)), widths=0.22, patch_artist=True, showfliers=False,
                     medianprops=dict(color="white", linewidth=1.0), boxprops=dict(linewidth=0.5),
                     whiskerprops=dict(linewidth=0.5), capprops=dict(linewidth=0.5), zorder=3)
    for patch, k in zip(box["boxes"], order):
        patch.set_facecolor(SITE_COLORS[k])
        patch.set_alpha(0.9)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([SITE_LABELS[k] for k in order])
    ax.set_ylabel("Library size (transcripts per cell)")
    ax.set_ylim(0, float(np.percentile(np.concatenate(data), 99.9)))
    rows = []
    for d, k in zip(data, order):
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        lo = d[d >= q1 - 1.5 * (q3 - q1)].min()
        hi = d[d <= q3 + 1.5 * (q3 - q1)].max()
        rows.append({"tissue_site": SITE_LABELS[k], "n_cells": len(d), "median": med, "q1": q1, "q3": q3,
                     "whisker_low": lo, "whisker_high": hi, "mean": d.mean(), "minimum": d.min(), "maximum": d.max()})
    return pd.DataFrame(rows)


def supp_figure14(args, out, log):
    """Transcripts and genes per cell, mean library size per FOV and library size by tissue site."""
    cells, fov, n_genes = qc_tables(args)
    annotated = cells[cells["location"].notna()]
    log(f"cells after quality control: {len(cells)}; genes: {n_genes}; median transcripts per cell: "
        f"{np.median(cells['total_transcripts']):.0f}; median genes per cell: {np.median(cells['genes_detected']):.0f}; "
        f"FOVs: {len(fov)}; cells of cores with a tissue site: {len(annotated)}")

    # The panels carry no title (the data and the condition of each panel are in the legend); the composite has the
    # lower-case letters a to d.
    def panel(stem, size, draw):
        fig, ax = plt.subplots(figsize=(size[0] * MM, size[1] * MM))
        table = draw(fig, ax)
        save(fig, out, stem, log)
        return table

    tables = {
        "A": panel("supp_fig14A", (58, 44), lambda f, a:
                   draw_histogram(a, cells["total_transcripts"], "#4C72B0", "Total transcripts per cell")),
        "B": panel("supp_fig14B", (58, 44), lambda f, a:
                   draw_histogram(a, cells["genes_detected"], "#55A868", "Detected genes per cell")),
        "C": panel("supp_fig14C", (66, 52), lambda f, a: (
                   draw_fov_map(f, a, fov), fov.rename(columns={"fov_center_x_um": "x_um", "fov_center_y_um": "y_um"}))[1]),
        "D": panel("supp_fig14D", (58, 50), lambda f, a: draw_site_violins(a, annotated, args.seed)),
    }
    for letter, table in tables.items():
        write_table(table, out, f"supp_fig14{letter}_source_data.csv", log)

    # a to d on the width of panels e to g (180 mm), so that the page supp_fig14 stacks both without scaling; in the
    # lower row the map of c, which keeps its aspect, takes the width it needs and d the rest
    fig = plt.figure(figsize=(180 * MM, 112 * MM))
    outer = fig.add_gridspec(2, 1, left=0.08, right=0.985, top=0.95, bottom=0.10, hspace=0.42)
    upper = outer[0].subgridspec(1, 2, wspace=0.42)
    lower = outer[1].subgridspec(1, 2, wspace=0.25, width_ratios=[1, 2.3])
    axes = np.array([[fig.add_subplot(upper[0]), fig.add_subplot(upper[1])],
                     [fig.add_subplot(lower[0]), fig.add_subplot(lower[1])]])
    draw_histogram(axes[0, 0], cells["total_transcripts"], "#4C72B0", "Total transcripts per cell")
    draw_histogram(axes[0, 1], cells["genes_detected"], "#55A868", "Detected genes per cell")
    draw_fov_map(fig, axes[1, 0], fov)
    axes[1, 0].set_anchor("W")
    draw_site_violins(axes[1, 1], annotated, args.seed)
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    left_x = min(ax.get_tightbbox().transformed(to_fig).x0 for ax in axes[:, 0])
    for (r, c), letter in zip(((0, 0), (0, 1), (1, 0), (1, 1)), "abcd"):
        # the letter at the left edge of its panel (the axis labels included; a and c share one edge), above the
        # top of the axes
        x = left_x if c == 0 else axes[r, c].get_tightbbox().transformed(to_fig).x0
        fig.text(x, axes[r, c].get_position().y1 + 0.012, letter, fontsize=8, fontweight="bold",
                 va="bottom", ha="left")
    save(fig, out, "supp_fig14_AD", log)
    write_table(pd.DataFrame([{"cells_after_qc": len(cells), "genes_after_qc": n_genes,
                               "median_transcripts_per_cell": float(np.median(cells["total_transcripts"])),
                               "median_genes_per_cell": float(np.median(cells["genes_detected"])),
                               "fovs_after_qc": len(fov), "cells_with_tissue_site": len(annotated)}]),
                out, "supp_fig14_summary.csv", log)


# ── Supplementary Figure 16 ───────────────────────────────────────────────────
def draw_composition_block(fig, grid, table, groups, sizes, seed, letter, cell_types=None, title_size=6.5, key=True):
    """One small panel per cell type: one point per patient, a box where a group has five patients or more. The key of
    the groups serves every small panel of the block: one row above the block, beside its letter.

    cell_types: the cell types drawn, in that order (default: all); the points of a cell type have the same
    horizontal places whether it is drawn with all the others or in a subset. key=False draws neither the letter nor
    the key. Returns the axes in the order drawn and the handles of the key (without the group sizes if sizes is None)."""
    rng = np.random.default_rng(seed)
    n_cols = grid.ncols
    order = list(cell_types) if cell_types else CELLTYPES
    axes = {}
    for cell_type in CELLTYPES:
        d = table[table["cell_type"] == cell_type]
        values = [np.sort(d.loc[d["panel_group"] == g, "percent"].to_numpy(dtype=float)) for g in groups]
        jitters = [np.linspace(-0.17, 0.17, len(v))[rng.permutation(len(v))] if len(v) > 1 else np.zeros(1) for v in values]
        if cell_type not in order:
            continue
        i = order.index(cell_type)
        ax = axes[i] = fig.add_subplot(grid[i // n_cols, i % n_cols])
        top = 0.0
        for k, g in enumerate(groups):
            v = values[k]
            top = max(top, v.max())
            color = GROUP_COLORS[g]
            med = np.median(v)
            if len(v) >= 5:
                q1, q3 = np.percentile(v, [25, 75])
                ax.add_patch(Rectangle((k - 0.3, q1), 0.6, q3 - q1, fc=to_rgba(color, 0.22), ec=color, lw=0.5, zorder=1))
                ax.plot([k - 0.3, k + 0.3], [med, med], color=INK, lw=1.0, zorder=3, solid_capstyle="butt")
            else:
                ax.plot([k - 0.3, k + 0.3], [med, med], color=INK, lw=1.0, zorder=3, solid_capstyle="butt")
            ax.scatter(k + jitters[k], v, s=11, marker=GROUP_MARKERS[g], color=color, edgecolor="white", lw=0.3, zorder=4)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        # the axis starts a little below zero, so that a point at 0 percent is drawn whole above the x axis
        upper = top * 1.12 if top > 0 else 1
        ax.set_ylim(-0.06 * upper, upper)
        ax.set_xticks([])
        ax.set_title(label_of(cell_type), pad=2.5, fontsize=title_size)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, min_n_ticks=3))
        if i % n_cols == 0:
            ax.set_ylabel("Cells (%)")
    handles = [Line2D([], [], marker=GROUP_MARKERS[g], ls="", ms=4, mfc=GROUP_COLORS[g], mec="white", mew=0.3,
                      label=f"{g} ({sizes[g]})" if sizes else g) for g in groups]
    if key:
        box = axes[0].get_position()
        line = box.y1 + 0.034
        fig.text(box.x0 - 0.055, line, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(box.x0 - 0.025, line - 0.006), ncol=len(groups),
                   fontsize=6.5, handletextpad=0.2, columnspacing=1.6, borderaxespad=0.0, borderpad=0.0, frameon=False)
    return [axes[i] for i in sorted(axes)], handles


def supp_figure16(args, out, log):
    """Cell-type proportions per patient: primary tumours by side and liver metastases (A), liver metastases by side (B)."""
    folder = os.path.join(args.composition, f"hvg_{args.fraction}")
    a = pd.read_csv(os.path.join(folder, "supp_fig16A_source_data.csv"))
    b = pd.read_csv(os.path.join(folder, "supp_fig16B_source_data.csv"))
    a, b = a[a["point"] == "patient"], b[b["point"] == "patient"]
    sizes = pd.read_csv(os.path.join(args.composition, "group_sizes.csv")).set_index("group")
    n_patients = {g: int(sizes.loc[g, "patients"]) for g in tc.GROUP_ORDER}
    n_liver = int(a.loc[a["panel_group"] == "Liver metastasis"].groupby("cell_type").size().iloc[0])
    groups_a = ["Right colon", "Left / Rectum", "Liver metastasis"]
    groups_b = ["Metastasis-R", "Metastasis-L"]
    sizes_a = {"Right colon": f"{n_patients['Right colon']} patients", "Left / Rectum": f"{n_patients['Left / Rectum']} patients",
               "Liver metastasis": f"{n_liver} patients"}
    sizes_b = {g: f"{n_patients[g]} patients" for g in groups_b}

    fig = plt.figure(figsize=(180 * MM, 150 * MM))
    outer = fig.add_gridspec(2, 1, hspace=0.30, left=0.07, right=0.985, top=0.925, bottom=0.03)
    draw_composition_block(fig, outer[0].subgridspec(2, 6, wspace=0.52, hspace=0.42), a, groups_a, sizes_a, args.seed, "a")
    draw_composition_block(fig, outer[1].subgridspec(2, 6, wspace=0.52, hspace=0.42), b, groups_b, sizes_b, args.seed, "b")
    fig.align_ylabels()
    save(fig, out, "supp_fig16", log)
    for letter, table in (("A", a), ("B", b)):
        t = table[["panel_group", "cell_type", "n_cores", "n_cells", "percent"]].copy()
        t["cell_type"] = t["cell_type"].map(label_of)
        t = t.rename(columns={"panel_group": "group", "n_cores": "cores_of_the_patient", "n_cells": "cells_of_the_patient"})
        t = t.sort_values(["cell_type", "group", "percent"])[["group", "cell_type", "percent"]]
        write_table(t, out, f"supp_fig16{letter}_source_data.csv", log)
    # the tests of the three comparisons, one row per comparison and cell type (patient-level proportions)
    lat = pd.read_csv(os.path.join(folder, "laterality_tests.csv"))
    site = pd.read_csv(os.path.join(folder, "site_tests.csv"))
    lat = lat[lat["summary"] == "proportion_pooled"]
    site = site[site["summary"] == "proportion_pooled"]
    tests = pd.concat([
        pd.DataFrame({"comparison": lat["comparison"], "cell_type": lat["cell_type"].map(label_of),
                      "first_group": lat["group_a"], "second_group": lat["group_b"],
                      "patients_first": lat["n_a"], "patients_second": lat["n_b"],
                      "median_percent_first": 100 * lat["median_a"], "median_percent_second": 100 * lat["median_b"],
                      "tested": lat["tested"], "test": lat["test"], "p_exact": lat["p_exact"],
                      "smallest_attainable_p": lat["min_attainable_p"], "in_correction_family": lat["in_family"],
                      "p_adjusted_bh": lat["p_adjusted_bh"]}),
        pd.DataFrame({"comparison": site["comparison"], "cell_type": site["cell_type"].map(label_of),
                      "first_group": "Liver metastasis", "second_group": "Primary tumour",
                      "patients_first": site["n_pairs"], "patients_second": site["n_pairs"],
                      "median_percent_first": 100 * site["median_metastasis"],
                      "median_percent_second": 100 * site["median_primary"],
                      "tested": True, "test": site["test"], "p_exact": site["p_exact"],
                      "smallest_attainable_p": site["min_attainable_p"], "in_correction_family": site["in_family"],
                      "p_adjusted_bh": site["p_adjusted_bh"]}),
    ], ignore_index=True)
    write_table(tests, out, "supp_fig16_tests_source_data.csv", log)


# ── Key 5h-proportions: proportions of six cell types (Figure 5h) ─────────────
SITE_GROUPS = ["Right colon", "Left / Rectum", "Liver metastasis"]
PROPORTION_CELLTYPES = ["Epithelial/Tumor cells", "Stromal cells", "Myeloid cells", "T/NK cells", "Plasma cells", "B cells"]


def proportions_page(table, seed, cell_types=PROPORTION_CELLTYPES, width_mm=112.0, height_mm=48.0):
    """The block of Supplementary Figure 16a for a subset of its cell types, in one row at its printed size: the same
    boxes and points, the key of the groups on top without the group sizes."""
    label_column, tick_zone, right, top, bottom = 4.0, 4.9, width_mm - 0.4, 10.4, height_mm - 1.3
    slot = (right - label_column) / len(cell_types)
    axes_width, left = slot - tick_zone, label_column + tick_zone
    fig = page_figure(width_mm, height_mm)
    grid = fig.add_gridspec(1, len(cell_types), left=left / width_mm, right=right / width_mm, top=1 - top / height_mm,
                            bottom=1 - bottom / height_mm, wspace=tick_zone / axes_width)
    axes, handles = draw_composition_block(fig, grid, table, SITE_GROUPS, None, seed, None, cell_types=cell_types,
                                           title_size=7, key=False)
    for ax in axes:
        title = ax.get_title()
        if text_width_mm(fig, title, 7) > slot - 1.5:
            head, slash, tail = title.partition("/")
            ax.title.set_text(f"{head}/\n{tail}" if slash else title.replace(" ", "\n", 1))
    axes[0].yaxis.set_label_coords(-(left - 3.3) / axes_width, 0.5)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=((left - 0.4) / width_mm, 1 - 0.9 / height_mm),
               ncol=len(handles), fontsize=6, handlelength=1.0, handletextpad=0.3, columnspacing=1.6, borderaxespad=0.0,
               borderpad=0.0, frameon=False)
    return fig


def figure5h(args, out, log):
    """figure5h: proportions of six cell types by group at 112 x 48 mm (a subset of Supplementary Figure 16a)."""
    table = pd.read_csv(os.path.join(args.composition, f"hvg_{args.fraction}", "supp_fig16A_source_data.csv"))
    table = table[(table["point"] == "patient") & table["panel_group"].isin(SITE_GROUPS)]
    save_page(proportions_page(table, args.seed), out, "figure5h", log)
    t = table[table["cell_type"].isin(PROPORTION_CELLTYPES)]
    t = pd.DataFrame({"group": t["panel_group"], "cell_type": t["cell_type"].map(label_of), "percent": t["percent"]})
    write_table(t.sort_values(["cell_type", "group", "percent"]), out, "figure5h_source_data.csv", log)
    sizes = table[table["cell_type"] == PROPORTION_CELLTYPES[0]].groupby("panel_group").size()
    log("Figure 5h, points per group as drawn: " + ", ".join(f"{g} {int(sizes[g])}" for g in SITE_GROUPS))


# ── Supplementary Figure 17 ───────────────────────────────────────────────────
def supp_figure17(args, out, log):
    """AGR2 and AREG in epithelial cells: UMAP (A) and mean per patient in primary tumours by side (B)."""
    folder = os.path.join(args.umap, f"hvg_{args.fraction}")
    um = pd.read_csv(os.path.join(folder, "supp_fig17A_source_data.csv"))
    column = f"score_mean_{args.marker_layer.replace('.', '-')}"
    pp = pd.read_csv(os.path.join(args.composition, f"hvg_{args.fraction}", "agr2_areg_per_patient.csv"))
    if column not in pp.columns:
        raise KeyError(f"{column} is not a column of agr2_areg_per_patient.csv")
    scale = METHOD_LABELS.get(args.marker_layer, args.marker_layer)
    score = um["mean_AGR2_AREG"].to_numpy(dtype=float)
    order = np.argsort(score, kind="stable")
    vmax = float(np.percentile(score, 99))

    fig = plt.figure(figsize=(150 * MM, 62 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.62, left=0.06, right=0.97, top=0.93, bottom=0.14)
    ax = fig.add_subplot(gs[0])
    # the colour scale starts at light grey, so that the cells with the value 0 stay visible on the white page
    reds = matplotlib.colormaps["Reds"]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "grey_reds", [ZERO_GREY] + [reds(v) for v in np.linspace(0.25, 1.0, 7)])
    sca = ax.scatter(um["umap1"].to_numpy()[order], um["umap2"].to_numpy()[order], c=score[order], cmap=cmap, s=0.8,
                     linewidths=0, vmin=0, vmax=vmax, rasterized=True)
    log(f"Supplementary Figure 17a: {int((score == 0).sum())} of {len(score)} cells with the value 0 "
        f"({(score == 0).mean():.1%}), drawn in the grey of the start of the colour scale")
    cb = fig.colorbar(sca, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label(f"Mean AGR2 and AREG ({scale})", fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(-0.06, 1.03, "a", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")

    ax = fig.add_subplot(gs[1])
    rng = np.random.default_rng(args.seed)
    groups = ["Right colon", "Left / Rectum"]
    rows = []
    for k, g in enumerate(groups):
        v = np.sort(pp.loc[pp["group"] == g, column].to_numpy(dtype=float))
        color = GROUP_COLORS[g]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(Rectangle((k - 0.28, q1), 0.56, q3 - q1, fc=to_rgba(color, 0.22), ec=color, lw=0.5, zorder=1))
        ax.plot([k - 0.28, k + 0.28], [med, med], color=INK, lw=1.0, zorder=3, solid_capstyle="butt")
        jitter = np.linspace(-0.15, 0.15, len(v))[rng.permutation(len(v))]
        ax.scatter(k + jitter, v, s=14, marker=GROUP_MARKERS[g], color=color, edgecolor="white", lw=0.3, zorder=4)
        rows += [{"group": g, "mean_AGR2_AREG": x} for x in v]
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(groups)
    ax.set_ylabel(f"Mean AGR2 and AREG expression\nper patient ({scale})")
    ax.text(-0.33, 1.03, "b", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
    save(fig, out, "supp_fig17", log)
    write_table(um[["umap1", "umap2", "mean_AGR2_AREG"]], out, "supp_fig17A_source_data.csv", log)
    write_table(pd.DataFrame(rows), out, "supp_fig17B_source_data.csv", log)


PANELS = {
    "5B": ("figure5", figure5b), "5C": ("figure5", figure5c), "5C-slides": ("figure5", figure5c_slides_table),
    "5D": ("figure5", figure5d), "5E": ("figure5", figure5e),
    "5F": ("figure5", figure5f), "5G": ("figure5", figure5g),
    "S14": ("supp-figure14", supp_figure14), "S16": ("supp-figure16", supp_figure16), "S17": ("supp-figure17", supp_figure17),
}

# Panels of Figure 5 at their printed size, written into <out> itself: the two annotation maps (47 x 76 mm), the key
# of the cell types they share with the composition of the cores (117 x 8 mm), that composition (117 x 70 mm) and
# the proportions of six cell types by group (112 x 48 mm).
PANELS.update({"5f-annotation": ("", figure5f_annotation), "5-celltype-key": ("", figure5_celltype_key),
               "5g-composition": ("", figure5g_composition), "5h-proportions": ("", figure5h)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=tc.DEFAULT_ROOT, required=not tc.DEFAULT_ROOT, help="cohort output root, one folder per run")
    parser.add_argument("--run", default=os.environ.get("BISTRO_TMA_RUN", ""),
                        help="name of the TMA run folder under --root (default: BISTRO_TMA_RUN; never recorded here)")
    parser.add_argument("--composition", required=True)
    parser.add_argument("--morphology", required=True)
    parser.add_argument("--umap", required=True)
    parser.add_argument("--batch-effect", default=None, help="default: <run folder>/evaluation/batch_effect")
    parser.add_argument("--tables", required=True)
    parser.add_argument("--out", required=True, help="figures output folder")
    parser.add_argument("--fraction", default="0.75")
    parser.add_argument("--marker-layer", default="spanorm.logpac", help="layer of the AGR2 and AREG values")
    parser.add_argument("--seed", type=int, default=20261110, help="seed of the plotting jitter")
    parser.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    args = parser.parse_args()

    args.run_dir, args.run_name = tc.resolve_run_dir(args.root, args.run)
    if args.batch_effect is None:
        args.batch_effect = os.path.join(args.run_dir, "evaluation", "batch_effect")
    log = tc.Log(args.run_name)
    with plt.rc_context(RC):
        for name in args.panels:
            folder, draw = PANELS[name]
            draw(args, os.path.join(args.out, folder), log)


# Plots of Figure 5 at their printed size, written into <out> itself under their letter in the assembled figure:
# binned CV against spatial coherence and against CCC (figure5d, 97 x 48 mm) and CCC per normalization and class
# (figure5e, 101 x 48 mm).
PANELS.update({"5d-tradeoff": ("", at_page_size(figure5c)), "5e-ccc": ("", at_page_size(figure5d))})

# The annotation maps as single squares of 36.8 mm, written into <out> itself, one file of 37.7 x 41.6 mm per
# pipeline: figure5f_map_spanorm-pearson, figure5f_map_sctransform and figure5f_map_none (raw counts).
PANELS.update({"5f-maps": ("", figure5f_maps)})


if __name__ == "__main__":
    main()
