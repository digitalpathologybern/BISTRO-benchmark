"""HVG (highly variable gene) selection and normalization-dependent readouts: panels of Figure 4 and of
Supplementary Figures 11 and 22.

The keys of --panels and the file names carry the letters of the script, which are not the panel letters of the
manuscript; the panel of the manuscript is given in brackets where there is one. ARI: adjusted Rand index.

Panels, written to <FIGURES_DIR>/figure4/:
  A   figure4a_upset_hvg_selection     overlap of the HVG sets across methods (25, 50, 75 percent) [Figure 4a]
  B   figure4b_hallmark_radar          Hallmark gene sets retained by the HVG sets (radar per threshold)
  C   figure4c_hvg_vs_random           clustering stability of HVG sets and random gene sets [Figure 4b]
  D   figure4d_annotation_agreement    pairwise ARI of the cell type annotations at 75 percent [the values of
                                       Supplementary Figure 22b, which figures/point_summaries.py draws]
Alternative displays, written to <FIGURES_DIR>/figure4/proposal/:
  PB  figure4b_pathway_ratio_dotplot   Hallmark representation relative to random gene sets, one point per slide
                                       [Supplementary Figure 11a]
  PD  figure4d_agreement_pointplot     mean pairwise ARI of each method with the other ten, one point per slide

Panels at their printed size (canvas of exactly --size-mm, axes placed by fixed margins, axis and facet
labels 7 pt, tick labels and keys 6 pt, no background rectangle in the SVG and the PDF):
  A    --panels A --size-mm 200 60      the overlap of the HVG sets, with the key above the three plots [Figure 4a]
  COH  --panels COH [--size-mm 70 60]   spatial coherence against the HVG threshold, one line per method [Figure 4c]
--out names the folder and --name the file stem of a single panel.

Usage: python figures/figure4.py [--pathway-ratio DIR] [--panels A B C D PB PD COH]
                                 [--size-mm WIDTH HEIGHT] [--out DIR] [--name STEM]
The ratio panel reads pathway_ratio_slides.csv and pathway_ratio_summary.csv
(experiments/pathway_random) from --pathway-ratio.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Patch
from matplotlib.path import Path
from matplotlib.ticker import MultipleLocator

from hvg_common import (MM, METHODS, METHOD_LABELS, METHOD_COLORS, PLATFORMS, PLATFORM_COLORS,
                        PLATFORM_MARKERS, FRACTIONS, DOMAIN_CLUSTERED_RUNS, apply_style, norm_key,
                        out_dir, save_all, bootstrap_median, load_table, threshold_label)
from bistro_benchmark_paths import REPO_ROOT
from display_names import slide_name
from svg_text import save_figure

HALLMARK_AXES = [
    ("HALLMARK_HYPOXIA", "Hypoxia"), ("HALLMARK_APOPTOSIS", "Apoptosis"),
    ("HALLMARK_INFLAMMATORY_RESPONSE", "Inflammatory\nresponse"), ("HALLMARK_ANGIOGENESIS", "Angiogenesis"),
    ("HALLMARK_P53_PATHWAY", "P53 pathway"), ("HALLMARK_DNA_REPAIR", "DNA repair"),
    ("HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "EMT"),
]


def with_names(table, method_cols=("method",)):
    """Copy of a Source Data table with the printed slide name beside run and the printed method name beside each
    method column (<column>_name, or method_name for the column method)."""
    table = table.copy()
    if "run" in table.columns and "slide_name" not in table.columns:
        table.insert(table.columns.get_loc("run") + 1, "slide_name", table["run"].map(slide_name))
    for col in method_cols:
        if col in table.columns:
            name = "method_name" if col == "method" else f"{col}_name"
            table.insert(table.columns.get_loc(col) + 1, name, table[col].map(METHOD_LABELS))
    return table


# ---------------------------------------------------------------------------
# Panels at their printed size
# ---------------------------------------------------------------------------
PAGE_RC = {"axes.titlesize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
           "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
           "mathtext.bf": "Arial:bold"}
# Figure 4A at its printed size, in millimetres: margins, space between the plots, height of a row of the
# matrix, space between bars and matrix, and the bands of the threshold labels and of the key above the bars.
A_PAGE = dict(left=20.5, right=1.6, bottom=0.7, gap=3.0, row=2.3, between=1.0, facet=3.3, key=4.2)
# Spatial coherence against the threshold at its printed size: margins in millimetres and the sideways step
# between two methods at one threshold, in units of the distance between two thresholds.
COH_PAGE = dict(left=11.0, right=1.5, bottom=8.3, top=1.5, step=0.07)


def page_figure(width_mm, height_mm):
    """Empty canvas of exactly this size with the text sizes and line widths of a panel placed at 100 percent:
    axis and facet labels 7 pt, tick labels and keys 6 pt, axes and ticks 0.5 pt."""
    apply_style()
    plt.rcParams.update(PAGE_RC)
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def mm_axes(fig, left, bottom, width, height):
    """Axes placed in millimetres from the lower left corner of the canvas."""
    w, h = fig.get_size_inches() / MM
    return fig.add_axes((left / w, bottom / h, width / w, height / h))


def save_page(fig, folder, name, source=None):
    """Write the canvas at its own size: name.svg and name.pdf without background rectangles, name.png (300 dpi)
    on white, and the plotted values as name_source_data.csv."""
    base = os.path.join(folder, name)
    for patch in [fig.patch] + [ax.patch for ax in fig.axes]:
        patch.set_visible(False)
    save_figure(fig, base + ".svg", metadata={"Date": None})
    fig.savefig(base + ".pdf")
    fig.patch.set_visible(True)
    fig.savefig(base + ".png", dpi=300)
    if source is not None:
        source.to_csv(base + "_source_data.csv", index=False)
    plt.close(fig)
    print("saved", base)
    return base


def addon_panel():
    """The module that draws the add-on panel (experiments/custom_genes/plot_custom_genes.py); its METHODS list
    holds the colour, the marker and the fill of each method, in the order of its key."""
    path = os.path.join(REPO_ROOT, "experiments", "custom_genes")
    if path not in sys.path:
        sys.path.insert(0, path)
    import plot_custom_genes
    return plot_custom_genes


# ---------------------------------------------------------------------------
# A: overlap of the HVG sets
# ---------------------------------------------------------------------------
def upset_page_axes(size_mm, n_plots, n_methods):
    """Canvas of Figure 4A at its printed size: per plot, the bars over the matrix, placed by A_PAGE."""
    width, height = size_mm
    g = A_PAGE
    fig = page_figure(width, height)
    plot_w = (width - g["left"] - g["right"] - (n_plots - 1) * g["gap"]) / n_plots
    mat_h = n_methods * g["row"]
    bar_y = g["bottom"] + mat_h + g["between"]
    bar_h = height - bar_y - g["facet"] - g["key"]
    axes = np.empty((2, n_plots), dtype=object)
    for i in range(n_plots):
        x = g["left"] + i * (plot_w + g["gap"])
        axes[0, i] = mm_axes(fig, x, bar_y, plot_w, bar_h)
        axes[1, i] = mm_axes(fig, x, g["bottom"], plot_w, mat_h)
    return fig, axes


def panel_a(folder, top_percents=(0.25, 0.5, 0.75), min_share=1.0, max_combinations=40, size_mm=None,
            name="figure4a_upset_hvg_selection"):
    """Overlap of the HVG sets. With size_mm (width, height) the panel is drawn at its printed size: the same
    bars, matrix and colours on a canvas of exactly that size, the key in one row above the threshold labels."""
    page = size_mm is not None
    apply_style()
    pat = load_table("hvg_selection_patterns.csv")
    pat = pat.rename(columns={c: norm_key(c) for c in pat.columns})
    methods = [m for m in METHODS if m in pat.columns]
    n_m = len(methods)
    all_true, all_false = tuple([True] * n_m), tuple([False] * n_m)
    counters = {}
    for p in top_percents:
        sub = pat[np.isclose(pat["hvg_fraction"], p)]
        key = sub[methods].astype(bool).apply(tuple, axis=1)
        c = Counter(sub.groupby(key)["n_genes"].sum().to_dict())
        c.setdefault(all_true, 0)
        c.setdefault(all_false, 0)
        counters[p] = c
    shown, ymax = {}, 0
    for p, c in counters.items():
        total = sum(c.values())
        rows = [(k, v, 100 * v / total) for k, v in c.most_common()
                if 100 * v / total >= min_share or k in (all_true, all_false)]
        rows = sorted(rows, key=lambda r: -r[1])
        keep = rows[:max_combinations] + [r for r in rows[max_combinations:] if r[0] in (all_true, all_false)]
        shown[p] = sorted(keep, key=lambda r: -r[1])
        ymax = max(ymax, max(r[2] for r in shown[p]))
    ymax *= 1.18
    if page:
        fig, axes = upset_page_axes(size_mm, len(top_percents), n_m)
    else:
        fig, axes = plt.subplots(2, len(top_percents), figsize=(203 * MM, 80 * MM),
                                 gridspec_kw={"height_ratios": [3, n_m * 0.25], "hspace": 0.06, "wspace": 0.08})
    src = []
    for i, p in enumerate(top_percents):
        ax_bar, ax_mat = axes[0, i], axes[1, i]
        rows = shown[p]
        x = np.arange(len(rows))
        colors = ["#C54E52" if k == all_true else "#969696" if k == all_false else "#6A9DC7" for k, _, _ in rows]
        ax_bar.bar(x, [r[2] for r in rows], color=colors, edgecolor="#BBBBBB", linewidth=0.3, width=0.7, zorder=3)
        marked = [xi for xi, (k, _, _) in enumerate(rows) if k in (all_true, all_false)]
        for xi in marked:
            k, _, pct = rows[xi]
            # each label sits on its own bar; beside another highlighted bar, it starts at the edge facing that
            # bar and runs away from it, so that the two labels do not meet
            x, ha = xi, "center"
            for nb, side in ((xi - 1, -1), (xi + 1, 1)):
                if nb in marked:
                    x, ha = xi + 0.35 * side, ("right" if side > 0 else "left")
            if page and xi == 0 and ha == "center":
                # at the printed size the label of the first bar starts at the left edge of its bar, clear of the y axis
                x, ha = xi - 0.35, "left"
            ax_bar.text(x, pct + ymax * 0.02, f"{pct:.1f}%", ha=ha, va="bottom", fontsize=6 if page else 5,
                        color="#C54E52" if k == all_true else "#777777")
        ax_bar.set_ylim(0, ymax)
        ax_bar.set_xlim(-1.1, len(rows) - 0.3)
        ax_bar.set_xticks([])
        ax_bar.set_title(f"Top {int(p * 100)}% HVGs", **({"pad": 2.5} if page else {}))
        ax_bar.yaxis.grid(True, linewidth=0.25, alpha=0.3, color="#cccccc")
        ax_bar.set_axisbelow(True)
        if i == 0:
            ax_bar.set_ylabel("Genes in the\nintersection (%)" if page else "Genes in the intersection (%)")
        else:
            ax_bar.set_yticklabels([])
            ax_bar.tick_params(left=False)
        for r_i in range(n_m):
            y = n_m - 1 - r_i
            on = [c_i for c_i, (k, _, _) in enumerate(rows) if k[r_i]]
            off = [c_i for c_i, (k, _, _) in enumerate(rows) if not k[r_i]]
            ax_mat.scatter(off, [y] * len(off), s=4, color="#E0E0E0", edgecolor="none", zorder=1)
            ax_mat.scatter(on, [y] * len(on), s=13, color="#6A9DC7", edgecolor="none", zorder=3)
        ax_mat.set_yticks(range(n_m))
        ax_mat.set_yticklabels([METHOD_LABELS[m] for m in reversed(methods)] if i == 0 else [])
        ax_mat.set_xticks([])
        ax_mat.set_xlim(-1.1, len(rows) - 0.3)
        ax_mat.set_ylim(-0.6, n_m - 0.4)
        for s in ax_mat.spines.values():
            s.set_visible(False)
        ax_mat.tick_params(left=False)
        total = sum(counters[p].values())
        for k, v in counters[p].items():
            src.append({"hvg_fraction": p, **{METHOD_LABELS[m]: bool(b) for m, b in zip(methods, k)}, "n_genes": int(v),
                        "percent_of_genes": 100 * v / total,
                        "shown": any(k == r[0] for r in rows)})
    handles = [Patch(color="#C54E52", label="selected by all methods"), Patch(color="#969696", label="selected by none"),
               Patch(color="#6A9DC7", label="other intersections")]
    if page:
        # one key for the three plots, in the band above their threshold labels
        centre = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(centre, 1 - 1.0 / size_mm[1]),
                   ncol=len(handles), handlelength=1, columnspacing=1.8, borderaxespad=0.0, borderpad=0.0)
        return save_page(fig, folder, name, pd.DataFrame(src))
    # one key for the three panels, above their threshold labels
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = max(ax.title.get_window_extent(renderer).y1 for ax in axes[0]) / fig.bbox.height
    centre = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(centre, top + 0.01), ncol=len(handles),
               handlelength=1, columnspacing=1.8, borderaxespad=0.0)
    return save_all(fig, folder, name, pd.DataFrame(src))


# ---------------------------------------------------------------------------
# Spatial coherence against the HVG threshold (lines)
# ---------------------------------------------------------------------------
def draw_coherence_lines(size_mm=(70, 60)):
    """Spatial coherence against the HVG threshold at its printed size, one line with markers per method.

    Each point is the median across slides with its 95 percent bootstrap interval as a vertical bar: the table
    (load_benchmark) and the summary (bootstrap_median) of Supplementary Fig. 13a. Colour, marker and fill of
    each method are those of the add-on panel, whose key names the lines; the methods of one threshold are
    spread sideways in the order of that key. A median over fewer slides than the panel holds has an open
    marker. Returns the figure and the plotted values."""
    from supp_hvg import load_benchmark
    addon = addon_panel()
    hb = load_benchmark()
    col = "spatial_coherence"
    fracs = FRACTIONS + [1.0]
    n_full = hb.dropna(subset=[col])["run"].nunique()
    styles = [m for m in addon.METHODS if m[0] in set(hb["method"])]
    n_boot, seed = bootstrap_median.__defaults__
    g = COH_PAGE
    fig = page_figure(*size_mm)
    ax = mm_axes(fig, g["left"], g["bottom"], size_mm[0] - g["left"] - g["right"],
                 size_mm[1] - g["bottom"] - g["top"])
    xs = np.arange(len(fracs), dtype=float)
    offsets = (np.arange(len(styles)) - (len(styles) - 1) / 2) * g["step"]
    src = []
    for (m, colour, marker, filled), off in zip(styles, offsets):
        stats = []
        for f in fracs:
            v = hb[(hb["method"] == m) & np.isclose(hb["hvg_fraction"], f)][col].dropna().values
            stats.append((*bootstrap_median(v), len(v)))
        med, lo, hi, n = (np.array(c) for c in zip(*stats))
        fewer = n < n_full
        if fewer.any() and not filled:
            raise ValueError(f"{m}: its own marker is open, so an open marker cannot show a median over fewer slides")
        solid = [filled and not few for few in fewer]
        ax.vlines(xs + off, lo, hi, color=colour, linewidth=0.5, zorder=2)
        ax.plot(xs + off, med, color=colour, linewidth=0.75, alpha=0.8, zorder=3)
        ax.scatter(xs + off, med, s=addon.MARKER_AREA.get(marker, addon.MARKER_C), marker=marker,
                   facecolor=[colour if s else "white" for s in solid],
                   edgecolor=["white" if s else colour for s in solid],
                   linewidth=[0.25 if s else 0.8 for s in solid], zorder=4)
        for k, f in enumerate(fracs):
            src.append({"metric": col, "method": m, "method_name": METHOD_LABELS[m], "hvg_fraction": f,
                        "n_slides": int(n[k]), "median": med[k], "ci_lo": lo[k], "ci_hi": hi[k], "n_boot": n_boot,
                        "seed": seed, "open_symbol": bool(fewer[k]), "x_position": xs[k] + off})
    src = pd.DataFrame(src)
    ax.set_xlim(-0.55, len(fracs) - 0.45)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(round(f * 100))}" for f in fracs])
    ax.set_ylim(np.floor((src["ci_lo"].min() - 0.02) * 20) / 20, np.ceil((src["ci_hi"].max() + 0.01) * 20) / 20)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_xlabel("HVG threshold (% of genes)", labelpad=2)
    ax.set_ylabel("Spatial coherence", labelpad=2)
    return fig, src


def panel_coherence(folder, size_mm=(70, 60), name="figure4_spatial_coherence_lines"):
    fig, src = draw_coherence_lines(size_mm)
    return save_page(fig, folder, name, src)


# ---------------------------------------------------------------------------
# B: Hallmark gene sets retained by the HVG sets (radar)
# ---------------------------------------------------------------------------
def retained_percent(collection):
    """Percent of the genes of each set retained per run, method and
    fraction; a set with genes in the panel and none selected counts as zero."""
    ov = load_table("pathway_overlap.csv")
    ov = ov[ov["collection"] == collection].copy()
    ov["method"] = ov["method"].map(norm_key)
    present = ov[np.isclose(ov["hvg_fraction"], 1.0)][["run", "gs_name"]].drop_duplicates()
    frames = []
    for f in FRACTIONS:
        sub = ov[np.isclose(ov["hvg_fraction"], f)]
        grid = present.merge(pd.DataFrame({"method": METHODS}), how="cross")
        grid = grid.merge(sub[["run", "gs_name", "method", "percentage_overlap"]],
                          on=["run", "gs_name", "method"], how="left")
        grid["percentage_overlap"] = grid["percentage_overlap"].fillna(0.0)
        grid["hvg_fraction"] = f
        frames.append(grid)
    return pd.concat(frames, ignore_index=True)


def draw_radars(folder, name, collection, axes_sets, width_mm=183, height_mm=62, legend_cols=6, caption=None,
                label_pad=-1, rlabels_inside=False, wspace=0.62, align_upper_labels=False, rlabel_axis=None,
                rlabels_clear=False, margins=(0.21, 0.84), title_pad=14, align_side_labels=False):
    """Radar per HVG threshold. label_pad: distance of the axis labels from the outer circle (points);
    rlabels_inside: the outer circle lies beyond the last radial tick, so that every radial tick label
    sits inside it; align_upper_labels: the labels of the two upper diagonal axes end (left) or start
    (right) at their anchor, so that they stay clear of the circle; rlabel_axis: position of the radial tick
    labels in units of the axis index (default between the last two axes); rlabels_clear: a radial tick label
    whose box would touch a polygon line or lie inside a polygon is left out; margins: bottom and top of the radars;
    title_pad: distance of the threshold label above the radar (points); align_side_labels: each axis label is
    written label_pad points outside the outer circle, starting there on the right side, ending there on the left
    side and centred at the top and the bottom."""
    apply_style()
    ret = retained_percent(collection)
    ret = ret[ret["gs_name"].isin([a for a, _ in axes_sets])]
    mean = ret.groupby(["hvg_fraction", "gs_name", "method"])["percentage_overlap"].agg(
        mean="mean", sd="std", n_slides="count").reset_index()
    n = len(axes_sets)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ang_c = np.concatenate([ang, ang[:1]])
    fig, axs = plt.subplots(1, len(FRACTIONS), figsize=(width_mm * MM, height_mm * MM),
                            subplot_kw={"polar": True})
    fig.subplots_adjust(left=0.085, right=0.93, bottom=margins[0], top=margins[1], wspace=wspace)
    spoke = (n - 1.5) if rlabel_axis is None else rlabel_axis
    for ax, f in zip(axs, FRACTIONS):
        sub = mean[np.isclose(mean["hvg_fraction"], f)]
        top = 0
        for m in METHODS:
            v = sub[sub["method"] == m].set_index("gs_name")["mean"].reindex([a for a, _ in axes_sets]).values
            top = max(top, np.nanmax(v))
            vc = np.concatenate([v, v[:1]])
            ax.plot(ang_c, vc, color=METHOD_COLORS[m], linewidth=0.8, label=METHOD_LABELS[m])
            ax.fill(ang_c, vc, color=METHOD_COLORS[m], alpha=0.05)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(ang)
        ax.set_xticklabels([lab for _, lab in axes_sets], fontsize=5)
        ax.tick_params(axis="x", pad=label_pad)
        if align_upper_labels:
            for lab, a in zip(ax.get_xticklabels(), ang):
                if np.cos(a) > 0.2 and 0.5 < abs(np.sin(a)) < 0.95:
                    lab.set_horizontalalignment("right" if np.sin(a) < 0 else "left")
        step = 5 if top <= 20 else 10
        rmax = float(np.ceil(top / step) * step)
        ax.set_ylim(0, rmax + (0.45 * step if rlabels_inside else 0.0))
        if align_side_labels:
            ax.set_xticklabels([])
            for (_, lab), a in zip(axes_sets, ang):
                sx, cy = np.sin(a), np.cos(a)
                ax.annotate(lab, (a, ax.get_ylim()[1]), xytext=(label_pad * sx, label_pad * cy),
                            textcoords="offset points", fontsize=5, annotation_clip=False,
                            ha="left" if sx > 0.2 else ("right" if sx < -0.2 else "center"),
                            va="bottom" if cy > 0.2 else ("top" if cy < -0.2 else "center"))
        ticks = np.arange(step, rmax + 0.1, step)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:.0f}" for t in ticks], fontsize=5, color="#555555")
        for lab in ax.get_yticklabels():
            lab.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))
        ax.yaxis.set_zorder(5)
        ax.set_rlabel_position(360 * spoke / n)
        ax.grid(linewidth=0.3, color="#CCCCCC")
        ax.spines["polar"].set_linewidth(0.4)
        ax.set_title(f"Top {int(f * 100)}% HVGs", pad=title_pad)
    if rlabels_clear:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in axs:
            # the polygon edges are drawn as straight segments between the vertices on the canvas
            vertices = [ax.transData.transform(line.get_xydata()) for line in ax.lines]
            points = np.vstack([a + (b - a) * t for xy in vertices for a, b in zip(xy[:-1], xy[1:])
                                for t in np.linspace(0, 1, 60)[:, None]])
            for lab in ax.get_yticklabels():
                box = lab.get_window_extent(renderer).padded(1.0)
                touches = ((points[:, 0] >= box.x0) & (points[:, 0] <= box.x1) & (points[:, 1] >= box.y0)
                           & (points[:, 1] <= box.y1)).any()
                corners = box.corners()
                covered = any(Path(xy).contains_points(corners).any() for xy in vertices)
                if touches or covered:
                    lab.set_visible(False)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=legend_cols, handlelength=1.4, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.0))
    fig.text(0.006, 0.53, "Genes of the set retained (%)", rotation=90, va="center", ha="left", fontsize=6)
    mean["set_label"] = mean["gs_name"].map({a: lab.replace("\n", " ") for a, lab in axes_sets})
    mean["method_name"] = mean["method"].map(METHOD_LABELS)
    save_all(fig, folder, name, mean, caption=caption)


def panel_b(folder):
    # radial tick labels between P53 pathway and DNA repair, where the polygons stay small
    axes_sets = [(a, "DNA\nrepair" if lab == "DNA repair" else lab) for a, lab in HALLMARK_AXES]
    draw_radars(folder, "figure4b_hallmark_radar", "Hallmarks", axes_sets, width_mm=178, height_mm=48, label_pad=2.5,
                wspace=0.8, align_side_labels=True, rlabel_axis=4.5, rlabels_clear=True, margins=(0.22, 0.84),
                title_pad=12)


# ---------------------------------------------------------------------------
# C: clustering stability, HVG sets against random gene sets
# ---------------------------------------------------------------------------
def panel_c(folder):
    apply_style()
    hb = load_table("hvg_benchmark.csv")
    hb = hb[hb["hvg_stability"].notna()].copy()
    hb["method"] = hb["layer"].map(norm_key)
    hb["random"] = hb["random_stability_values"].apply(json.loads)
    n_m = len(METHODS)
    fig, axes = plt.subplots(1, len(FRACTIONS), figsize=(183 * MM, (0.30 * (n_m + 0.5) + 0.95) * 25.4 * MM),
                             sharey=True)
    src = []
    for ax, f in zip(axes, FRACTIONS):
        sub = hb[np.isclose(hb["hvg_fraction"], f)]
        for i, m in enumerate(METHODS):
            ms = sub[sub["method"] == m]
            rnd = np.array([v for vals in ms["random"] for v in vals if np.isfinite(v)], dtype=float)
            parts = ax.violinplot([rnd], positions=[i], vert=False, showmeans=False, showmedians=False,
                                  showextrema=False, widths=0.6)
            for body in parts["bodies"]:
                body.set_facecolor("#D9D9D9")
                body.set_edgecolor("#BDBDBD")
                body.set_linewidth(0.3)
                body.set_alpha(0.7)
            ax.plot([np.median(rnd)], [i], marker="|", color="#888888", markersize=5, markeredgewidth=0.7, zorder=3)
            hv = ms["hvg_stability"].values
            med, q25, q75 = np.median(hv), *np.percentile(hv, [25, 75])
            ax.errorbar(med, i, xerr=[[med - q25], [q75 - med]], fmt="D", color=METHOD_COLORS[m], markersize=3.5,
                        markeredgecolor="white", markeredgewidth=0.4, elinewidth=0.7, capsize=1.5, capthick=0.5,
                        zorder=6)
            src.append({"hvg_fraction": f, "method": m, "n_slides": len(hv), "hvg_median_ari": med,
                        "hvg_q25": q25, "hvg_q75": q75, "n_random_values": len(rnd),
                        "random_median_ari": float(np.median(rnd)), "random_q25": float(np.percentile(rnd, 25)),
                        "random_q75": float(np.percentile(rnd, 75)), "random_min": float(rnd.min()),
                        "random_max": float(rnd.max())})
            ax.axhline(i, color="#F0F0F0", linewidth=0.3, zorder=0)
        ax.set_title(f"Top {int(f * 100)}% HVGs")
        ax.set_xlabel("Clustering stability (ARI)")
        ax.set_xlim(-0.05, 1.05)
        ax.set_yticks(range(n_m))
        ax.set_ylim(n_m - 0.3, -0.7)
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in METHODS])
    for lab, m in zip(axes[0].get_yticklabels(), METHODS):
        lab.set_color(METHOD_COLORS[m])
    # one key for the four panels, below their x labels
    fig.tight_layout(w_pad=0.6, rect=(0, 0.045, 1, 1))
    handles = [Patch(facecolor="#D9D9D9", edgecolor="#BDBDBD", label="random gene sets"),
               mlines.Line2D([], [], linestyle="none", marker="|", color="#888888", markersize=5,
                             markeredgewidth=0.7, label="random median"),
               mlines.Line2D([], [], marker="D", color="#555555", markersize=3.5, linewidth=0.7,
                             markeredgecolor="white", label="HVG set (median, IQR)")]
    left, right = axes[0].get_position(), axes[-1].get_position()
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=((left.x0 + right.x1) / 2, 0.0),
               ncol=len(handles), handlelength=1.4, columnspacing=2.0, borderaxespad=0.1)
    per_slide = hb[np.isin(hb["hvg_fraction"].round(2), FRACTIONS)][
        ["run", "technology", "method", "hvg_fraction", "hvg_stability", "random_stability_mean",
         "random_stability_values", "clustering_stability_mc_se", "random_stability_mc_se", "phase3_n_cells"]]
    base = save_all(fig, folder, "figure4c_hvg_vs_random", with_names(pd.DataFrame(src)))
    with_names(per_slide).to_csv(base + "_source_data_per_slide.csv", index=False)


# ---------------------------------------------------------------------------
# D: annotation agreement between normalization methods
# ---------------------------------------------------------------------------
def agreement_tables(curated_only=True):
    ari = load_table("annotation_agreement.csv")
    ari["method_a"] = ari["method_a"].map(norm_key)
    ari["method_b"] = ari["method_b"].map(norm_key)
    if curated_only:
        ari = ari[~ari["run"].isin(DOMAIN_CLUSTERED_RUNS)]
    mean = ari.groupby(["method_a", "method_b"])["ari"].mean().unstack().loc[METHODS, METHODS]
    return ari, mean


def panel_d(folder):
    import seaborn as sns
    apply_style()
    ari, mean = agreement_tables(curated_only=True)
    lab = mean.rename(index=METHOD_LABELS, columns=METHOD_LABELS)
    g = sns.clustermap(lab, cmap="RdBu_r", vmin=0, vmax=1, center=0.5, annot=True, fmt=".2f",
                       annot_kws={"size": 5}, figsize=(100 * MM, 100 * MM), linewidths=0.4, linecolor="white",
                       dendrogram_ratio=0.13, cbar_pos=(0.02, 0.86, 0.025, 0.12), tree_kws={"linewidths": 0.6})
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    plt.setp(g.ax_heatmap.get_xticklabels(), rotation=45, ha="right", fontsize=6)
    plt.setp(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=6)
    g.ax_cbar.tick_params(labelsize=5, width=0.3, length=1.5)
    g.ax_cbar.set_title("ARI", fontsize=6, pad=3)
    src = mean.stack().rename("mean_ari").reset_index()
    src["n_slides"] = ari["run"].nunique()
    base = save_all(g.fig, folder, "figure4d_annotation_agreement", with_names(src, ("method_a", "method_b")))
    with_names(ari, ("method_a", "method_b")).to_csv(base + "_source_data_per_slide.csv", index=False)


# ---------------------------------------------------------------------------
# PB, alternative display of B: representation relative to random gene sets
# ---------------------------------------------------------------------------
COLLECTION_AXIS = {"Hallmarks": "Hallmark genes selected / expected at random",
                   "CellAtlas": "3CA metaprogram genes selected / expected at random"}


def _zero_break(ax, zero_x, break_x):
    """Tick '0' at zero_x on the log axis and a break mark on the spine at break_x."""
    ticks = list(ax.get_xticks())
    labels = [t.get_text() for t in ax.get_xticklabels()]
    ax.set_xticks([zero_x] + ticks)
    ax.set_xticklabels(["0"] + labels)
    trans = ax.get_xaxis_transform()
    ax.plot([break_x / 1.06, break_x * 1.06], [0, 0], color="white", linewidth=1.6, transform=trans, clip_on=False,
            zorder=6)
    for dx in (1 / 1.06, 1.06):
        ax.plot([break_x * dx / 1.035, break_x * dx * 1.035], [-0.012, 0.012], color="black", linewidth=0.4,
                transform=trans, clip_on=False, zorder=7)


RANDOM_BAND = "#DDDDDD"


def ratio_key_handles(slide_marker_size=3.5, with_iqr=False):
    """Key entries of the ratio panels: platforms, the open marker of a median ratio of 0, the summary
    across slides, the random band and the ratio of 1."""
    handles = [mlines.Line2D([], [], linestyle="none", marker=PLATFORM_MARKERS[p], markersize=slide_marker_size,
                             markerfacecolor=PLATFORM_COLORS[p], markeredgecolor="white", markeredgewidth=0.2,
                             label=p) for p in PLATFORMS]
    handles.append(mlines.Line2D([], [], linestyle="none", marker="o", markersize=slide_marker_size,
                                 markerfacecolor="white", markeredgecolor="#555555", markeredgewidth=0.5,
                                 label="median ratio 0"))
    if with_iqr:
        handles.append(mlines.Line2D([], [], color="#777777", linewidth=0.5, marker="o", markersize=2.6,
                                     markerfacecolor="#777777", markeredgecolor="white", markeredgewidth=0.2,
                                     label="slide: median, IQR over gene sets"))
    handles += [mlines.Line2D([], [], color="black", linewidth=1.1, marker="|", markersize=5.5,
                              markeredgewidth=1.1, label="median across slides, 95% CI"),
                Patch(facecolor=RANDOM_BAND, edgecolor="none", label="random gene sets, 95% range"),
                mlines.Line2D([], [], color="#555555", linestyle="--", linewidth=0.5, label="ratio 1")]
    return handles


def ratio_dotplot(folder, name, ratio_dir, collection, xlim=(0.11, 2.6), xticks=(0.25, 0.5, 1, 2),
                  zero_x=0.125, break_x=0.165, caption=None):
    """One panel per HVG threshold; per method one point per slide (median ratio over the gene sets with at
    least min_k genes in the panel), the median across slides with its bootstrap interval, and the central
    95 percent of the same median for random gene sets of the same size (grey band). A ratio of 0 is drawn
    at the '0' tick, left of the axis break, as an open symbol. The key sits below the four panels."""
    apply_style()
    sl = pd.read_csv(os.path.join(ratio_dir, "pathway_ratio_slides.csv"))
    su = pd.read_csv(os.path.join(ratio_dir, "pathway_ratio_summary.csv"))
    sl = sl[(sl["collection"] == collection)].copy()
    su = su[(su["collection"] == collection) & (su["slide_set"] == "all")].copy()
    sl["method"] = sl["method"].map(norm_key)
    su["method"] = su["method"].map(norm_key)
    shown = sl[np.isin(sl["fraction"].round(2), FRACTIONS)]
    positive = shown.loc[shown["ratio_median"] > 0, "ratio_median"]
    if positive.min() <= break_x * 1.1 or positive.max() >= xlim[1]:
        raise ValueError(f"{collection}: slide ratios outside the axis ({positive.min():.3f} to {positive.max():.3f})")
    for f, g in su[np.isin(su["fraction"].round(2), FRACTIONS)].groupby("fraction"):
        if g["random_lo"].nunique() != 1 or g["random_hi"].nunique() != 1:
            raise ValueError(f"{collection}: random reference differs between methods at fraction {f}")
    n_m = len(METHODS)
    fig, axes = plt.subplots(1, len(FRACTIONS), figsize=(183 * MM, 72 * MM), sharey=True)
    rng = np.random.default_rng(7)
    for ax, f in zip(axes, FRACTIONS):
        s_f, u_f = sl[np.isclose(sl["fraction"], f)], su[np.isclose(su["fraction"], f)]
        ref = u_f.iloc[0]
        ax.fill_betweenx([-0.6, n_m - 0.4], ref["random_lo"], ref["random_hi"], color=RANDOM_BAND, zorder=0,
                         linewidth=0)
        ax.plot([1, 1], [-0.6, n_m - 0.4], color="#555555", linestyle="--", linewidth=0.5, zorder=1)
        for i, m in enumerate(METHODS):
            ms = s_f[s_f["method"] == m]
            # slides at 0 share one x position: evenly spaced within the row so that each stays visible
            n_zero = int((ms["ratio_median"] == 0).sum())
            zero_y = list(i + (np.linspace(-0.38, 0.38, n_zero) if n_zero > 1 else np.zeros(n_zero)))
            for plat in PLATFORMS:
                v = ms[ms["platform"] == plat]["ratio_median"].values
                y = i + rng.uniform(-0.24, 0.24, len(v))
                pos = v > 0
                y_zero = [zero_y.pop(0) for _ in range((~pos).sum())]
                ax.scatter(v[pos], y[pos], s=7, marker=PLATFORM_MARKERS[plat], facecolor=PLATFORM_COLORS[plat],
                           edgecolor="white", linewidth=0.2, alpha=0.85, zorder=3)
                ax.scatter(np.full((~pos).sum(), zero_x), y_zero, s=7, marker=PLATFORM_MARKERS[plat],
                           facecolor="white", edgecolor=PLATFORM_COLORS[plat], linewidth=0.5, zorder=3)
            row = u_f[u_f["method"] == m].iloc[0]
            ax.plot([row["boot_lo"], row["boot_hi"]], [i, i], color="black", linewidth=1.1, zorder=4,
                    solid_capstyle="butt")
            ax.plot([row["median_of_slide_medians"]] * 2, [i - 0.36, i + 0.36], color="black", linewidth=1.1, zorder=5)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_xticks(list(xticks))
        ax.set_xticklabels([f"{t:g}" for t in xticks])
        ax.minorticks_off()
        if (shown["ratio_median"] == 0).any():
            _zero_break(ax, zero_x, break_x)
        ax.set_title(threshold_label(f), pad=3)
        ax.set_yticks(range(n_m))
        ax.set_ylim(n_m - 0.4, -0.7)
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in METHODS])
    fig.tight_layout(w_pad=0.6, rect=(0, 0.115, 1, 1))
    left, right = axes[0].get_position(), axes[-1].get_position()
    fig.text((left.x0 + right.x1) / 2, left.y0 - 0.075, COLLECTION_AXIS[collection], ha="center", va="top", fontsize=7)
    fig.legend(handles=ratio_key_handles(), loc="upper center",
               bbox_to_anchor=((left.x0 + right.x1) / 2, left.y0 - 0.125),
               ncol=7, handlelength=1.3, handletextpad=0.35, columnspacing=1.0, borderaxespad=0.2)
    keep = ["run", "slide_name", "platform", "collection", "method", "method_name", "fraction", "G", "n_sets",
            "n_sets_zero_overlap", "ratio_median", "ratio_q1", "ratio_q3"]
    shown = shown.assign(slide_name=shown["run"].map(slide_name), method_name=shown["method"].map(METHOD_LABELS))
    if caption:
        caption = caption.format(entry=entry_sentence(sl, ratio_dir, collection))
    base = save_all(fig, folder, name, shown[keep], caption=caption)
    su[np.isin(su["fraction"].round(2), FRACTIONS)].assign(method_name=lambda d: d["method"].map(METHOD_LABELS))[
        ["collection", "method", "method_name", "fraction", "n_slides", "median_of_slide_medians", "boot_lo",
         "boot_hi", "n_boot", "seed", "random_median_of_slide_medians", "random_lo", "random_hi"]].to_csv(
        base + "_source_data_summary.csv", index=False)


SET_WORDS = {"Hallmarks": ("Hallmark gene set", "sets"), "CellAtlas": ("metaprogram", "metaprograms")}
_SMALL = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def _count(n):
    return _SMALL.get(int(n), f"{int(n):,}")


def collection_size(ratio_dir, collection):
    """Number of gene sets of a collection in the membership table beside the ratio tables."""
    gs = pd.read_csv(os.path.join(ratio_dir, "gene_sets_msigdb_2026.1.csv"), usecols=["collection", "gs_name"])
    names = gs.loc[gs["collection"] == collection, "gs_name"].drop_duplicates()
    return len(names), int(names.str.contains("MALIGNANT").sum())


def entry_sentence(sl, ratio_dir, collection, small_panel=500):
    """Which gene sets enter the per-slide median, with their number per slide as a range over slides,
    for the slides with fewer than small_panel genes after quality control and for the others."""
    per = sl[["run", "G", "n_sets"]].drop_duplicates()
    if per["run"].duplicated().any():
        raise ValueError(f"{collection}: the number of gene sets differs between rows of one slide")
    total, _ = collection_size(ratio_dir, collection)
    word, plural = SET_WORDS[collection]
    small, large = per[per["G"] < small_panel], per[per["G"] >= small_panel]
    return (f"On each slide, every {word} with at least 10 genes in the panel after quality control enters: "
            f"{small['n_sets'].min()} to {small['n_sets'].max()} of the {total} {plural} on the {_count(len(small))} "
            f"slides with {small['G'].min()} to {small['G'].max()} genes after quality control, and "
            f"{large['n_sets'].min()} to {large['n_sets'].max()} on the other {_count(len(large))} slides "
            "(Source Data).")


def ratio_elements(sets):
    """Legend sentences for the graphical elements of the ratio panels."""
    return (
        f"Each point is one slide (n = 21 slides; colour and symbol give the platform), placed at the median of the "
        f"ratio over the {sets} that enter on that slide; within a row, points are spread vertically only to limit "
        "overlap. "
        f"Open symbols are slides with a median ratio of 0 (at least half of these {sets} had no gene selected), "
        f"drawn at 0 to the left of the axis break because the axis is logarithmic. "
        "The black vertical tick is the median across slides and the black horizontal bar its 95% bootstrap "
        "confidence interval over slides (1,000 resamples). "
        "The dashed line is the random rate, a ratio of 1. " + RANDOM_BAND_SENTENCE)


RANDOM_BAND_SENTENCE = (
    "The grey band shows where the black tick would fall if the genes were chosen at random: for 100,000 random gene "
    "sets of the same size as the HVG set on each slide, the central 95% of the median across slides. At the 10% "
    "threshold it lies mostly below 1: when few genes of a set are expected, a random gene set often holds fewer of "
    "them than expected, or none.")


CAPTION_4B = (
    "b. Representation of the 50 Hallmark gene sets in the HVG set of each normalization method relative to a random "
    "gene set of the same size, at four thresholds (top 10%, 25%, 50% and 75%; one panel each). {entry} For one "
    "gene set, the ratio is the number of its genes in the HVG set divided by the number expected in a random gene "
    "set of the same size (Methods). " + ratio_elements("sets") +
    " Raw counts, TMM, DESeq2, Area and scTransform selected Hallmark genes above the random rate at 25% to 75% "
    "(median ratio 1.07 to 1.23), library-size methods, scran and SpaNorm-logpac at the random rate, and "
    "SpaNorm-pearson below it at every threshold (0.70 at 10% to 0.96 at 75%); at 10% the intervals of most methods "
    "include the random rate.")


def proposal_b(folder, ratio_dir):
    ratio_dotplot(folder, "figure4b_pathway_ratio_dotplot", ratio_dir, "Hallmarks", caption=CAPTION_4B)


# ---------------------------------------------------------------------------
# PD, alternative display of D: agreement of each method with the other ten
# ---------------------------------------------------------------------------
CAPTION_4D = (
    "d. Cell type annotation agreement between normalization methods at the 75% HVG threshold: for each method, the "
    "mean pairwise adjusted Rand index (ARI) of its labels with those of the other ten methods on the same slide, one "
    "point per slide (n = 16 slides with a curated tissue annotation, 9 CosMx and 7 Xenium; no MERSCOPE slide has "
    "one) and the median across slides with its 95% bootstrap interval over slides (1,000 resamples); methods are "
    "ordered by their median. Cell type labels were assigned using InSituType in supervised mode. The 11 by 11 matrix "
    "of the mean pairwise ARI across slides is given in Supplementary Fig. 22.")


def proposal_d(folder):
    apply_style()
    ari, _ = agreement_tables(curated_only=True)
    off = ari[ari["method_a"] != ari["method_b"]]
    per = off.groupby(["run", "technology", "method_a"])["ari"].mean().rename("mean_ari_with_others").reset_index()
    summ = []
    for m in METHODS:
        med, lo, hi = bootstrap_median(per[per["method_a"] == m]["mean_ari_with_others"].values)
        summ.append({"method": m, "n_slides": int((per["method_a"] == m).sum()), "median": med, "ci_lo": lo,
                     "ci_hi": hi})
    summ = pd.DataFrame(summ).sort_values("median", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(89 * MM, 70 * MM))
    rng = np.random.default_rng(7)
    for i, row in summ.iterrows():
        ms = per[per["method_a"] == row["method"]]
        for plat in PLATFORMS:
            pts = ms[ms["technology"] == plat]["mean_ari_with_others"].values
            ax.scatter(pts, i + rng.uniform(-0.22, 0.22, len(pts)), s=9, marker=PLATFORM_MARKERS[plat],
                       facecolor=PLATFORM_COLORS[plat], edgecolor="white", linewidth=0.25, alpha=0.85, zorder=3)
        ax.plot([row["ci_lo"], row["ci_hi"]], [i, i], color="black", linewidth=1.1, zorder=4, solid_capstyle="butt")
        ax.plot([row["median"]] * 2, [i - 0.34, i + 0.34], color="black", linewidth=1.1, zorder=5)
    ax.set_yticks(range(len(summ)))
    ax.set_yticklabels([METHOD_LABELS[m] for m in summ["method"]])
    ax.set_ylim(len(summ) - 0.4, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean pairwise ARI with the other ten methods")
    present = [p for p in PLATFORMS if p in set(per["technology"])]
    handles = [mlines.Line2D([], [], linestyle="none", marker=PLATFORM_MARKERS[p], markersize=3.8,
                             markerfacecolor=PLATFORM_COLORS[p], markeredgecolor="white", markeredgewidth=0.25,
                             label=p) for p in present]
    handles.append(mlines.Line2D([], [], color="black", linewidth=1.1, label="median, 95% CI"))
    ax.legend(handles=handles, loc="upper left", borderaxespad=0.2, handlelength=1.2)
    fig.tight_layout()
    summ["n_boot"], summ["seed"] = 1000, 20261105
    base = save_all(fig, folder, "figure4d_agreement_pointplot", with_names(per.rename(columns={"method_a": "method"})),
                    caption=CAPTION_4D)
    with_names(summ).to_csv(base + "_source_data_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway-ratio", default=os.environ.get("BISTRO_PATHWAY_RATIO_DIR", ""))
    ap.add_argument("--panels", nargs="*", default=["A", "B", "C", "D", "PB", "PD"])
    ap.add_argument("--size-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"), default=None,
                    help="canvas of panel A or COH drawn at its printed size")
    ap.add_argument("--out", default=None, help="folder of the panels (default <FIGURES_DIR>/figure4)")
    ap.add_argument("--name", default=None, help="file stem of a single panel A or COH")
    args = ap.parse_args()
    if args.size_mm and not set(args.panels) <= {"A", "COH"}:
        ap.error("--size-mm sets the canvas of panel A or COH")
    if args.name and (len(args.panels) != 1 or args.panels[0] not in ("A", "COH")):
        ap.error("--name names the files of a single panel A or COH")
    named = {"name": args.name} if args.name else {}
    sized = {"size_mm": tuple(args.size_mm)} if args.size_mm else {}
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    folder = args.out or out_dir("figure4")
    if "A" in args.panels:
        panel_a(folder, **sized, **named)
    if "COH" in args.panels:
        panel_coherence(folder, **sized, **named)
    if "B" in args.panels:
        panel_b(folder)
    if "C" in args.panels:
        panel_c(folder)
    if "D" in args.panels:
        panel_d(folder)
    if "PB" in args.panels and args.pathway_ratio:
        proposal_b(out_dir("figure4", "proposal"), args.pathway_ratio)
    if "PD" in args.panels:
        proposal_d(out_dir("figure4", "proposal"))


if __name__ == "__main__":
    main()
