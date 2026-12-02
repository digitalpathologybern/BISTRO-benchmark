#!/usr/bin/env python3
"""Figure 2, panels M and N, drawn from their Source Data.

M: estimated total degradation from the mixed model on the raw counts, simulations without and with the
   15 percent linear degradation; one dot per simulation over a box of each group
   (figure2M_source_data.csv: condition, estimated_total_degradation).
N: fraction of simulations in which the FOV random effect is detected, per normalization; a layer without a
   result is a light grey column labelled "no data" (figure2N_source_data.csv: layer, condition,
   detection_rate, shown_as).

The label of the ground-truth line and the key of N sit inside the axes over no data; the key of N also names
the significance level of the dashed line.

Usage: figure2MN.py --source <folder with the two Source Data files> --out <folder>
                    [--name figure2MN_redrawn] [--helpers <folder with svg_text.py>]
                    [--m-size-mm <width> <height>]
Writes <name>.svg (Arial text through svg_text.save_figure), .pdf (fonttype 42) and .png (300 dpi), the two
panels together with the letters M and N, and each panel alone as figure2M.* and figure2N.*.

With --m-size-mm only panel M is drawn, on a page of exactly that size (figure2m.svg, .pdf, .png and the
rows it draws as figure2m_source_data.csv): axes placed by margins in millimetres, no background, no
letter, Arial text of 7 pt (axis label) and 6 pt (ticks and the label of the ground-truth line), axes
lines of 0.5 pt. The top-left corner of the page, 4.5 mm wide and 4 mm high, holds no text.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.05
GROUND_TRUTH = -0.15
COL_DEGRADED, COL_RAW, COL_DASHED, COL_NODATA = "#D95F02", "#7570B3", "#888888", "#E6E6E6"
COL_DEGRADED_DOT, COL_RAW_DOT = "#9C4401", "#4B4690"      # one simulation each, darker than the box of its group
LAYERS = ["areaNorm", "cp100", "cp10k", "cpm", "deseq2", "none", "scTransform", "scran", "spanorm-logpac",
          "spanorm-pearson", "tmm"]
N_TOP = 1.2                # upper limit of the detection-rate axis; the key sits above 100 percent
RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
      "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
      "legend.fontsize": 5, "axes.linewidth": 0.4, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.unicode_minus": True, "mathtext.default": "regular",
      "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white",
      "savefig.facecolor": "white"}
# Panel M alone at a fixed page size (--m-size-mm): text, lines and background of the page, the margins
# between the page and the axes (mm) and the corner of the page that stays empty (width, height in mm).
PAGE_RC = {"font.sans-serif": ["Arial"], "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
           "xtick.major.pad": 2, "ytick.major.pad": 2, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
           "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "figure.facecolor": "none",
           "axes.facecolor": "none", "savefig.facecolor": "none", "savefig.transparent": True}
PAGE_MARGINS = {"left": 11.6, "right": 1.5, "top": 2.0, "bottom": 5.0}
PAGE_NOTE_SIZE = 6
PAGE_CORNER = (4.5, 4.0)
MM = 1 / 25.4


def load_save_figure(helpers):
    """save_figure of svg_text.py (explicit Arial attributes in the SVG text)."""
    for folder in [helpers, HERE]:
        if folder and os.path.isfile(os.path.join(folder, "svg_text.py")):
            sys.path.insert(0, folder)
            from svg_text import save_figure
            return save_figure
    sys.exit("svg_text.py not found: pass --helpers <folder that holds it>")


def panel_m(ax, sims, note_size=5):
    data = [sims.loc[sims["condition"] == "raw", "estimated_total_degradation"].dropna().to_numpy(),
            sims.loc[sims["condition"] == "degraded", "estimated_total_degradation"].dropna().to_numpy()]
    bp = ax.boxplot(data, positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False, zorder=3,
                    medianprops=dict(color="white", lw=0.9, zorder=5), whiskerprops=dict(color="#555", lw=0.5),
                    capprops=dict(color="#555", lw=0.5))
    for patch, col in zip(bp["boxes"], (COL_RAW, COL_DEGRADED)):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
        patch.set_edgecolor("#333")
        patch.set_linewidth(0.4)
    rng = np.random.default_rng(42)
    for i, (v, col) in enumerate(zip(data, (COL_RAW_DOT, COL_DEGRADED_DOT))):
        ax.scatter(np.full(len(v), i) + rng.uniform(-0.17, 0.17, size=len(v)), v, s=2.2, color=col, alpha=0.6,
                   linewidths=0, zorder=4)
    ax.axhline(0, color=COL_DASHED, ls="--", lw=0.5, zorder=1)
    ax.axhline(GROUND_TRUTH, color=COL_DASHED, ls="--", lw=0.5, zorder=1)
    ax.set_xlim(-0.5, 1.5)
    # label above the ground-truth line, left of the boxes, where no simulation lies
    ax.text(-0.45, GROUND_TRUTH, f"ground truth ({GROUND_TRUTH:.0%})".replace("-", "\u2212"), fontsize=note_size, color="#666", va="bottom",
            ha="left")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No degradation", "Degradation"], fontsize=6)
    ax.set_ylabel("Estimated total degradation", fontsize=7, labelpad=3, color="#333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    lo = min(GROUND_TRUTH, min(v.min() for v in data))
    hi = max(0.0, max(v.max() for v in data))
    pad = 0.06 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)


def panel_n(ax, rates_table):
    x = np.arange(len(LAYERS))
    w = 0.35
    for i, layer in enumerate(LAYERS):
        rows = rates_table[rates_table["layer"] == layer]
        if rows.empty or (rows["shown_as"] == "no data").all():
            ax.bar(i, 1.0, width=0.92, bottom=0, color=COL_NODATA, lw=0, zorder=1)
            ax.text(i, 0.5, "no data", rotation=90, fontsize=5, color="#777", ha="center", va="center", zorder=3)
            continue
        r = dict(zip(rows["condition"], rows["detection_rate"].astype(float)))
        ax.bar(i - w / 2, r["degraded"], width=w, color=COL_DEGRADED, edgecolor="none", zorder=2)
        ax.bar(i + w / 2, r["raw"], width=w, color=COL_RAW, edgecolor="none", zorder=2)
    ax.axhline(ALPHA, color=COL_DASHED, ls="--", lw=0.5, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(LAYERS, fontsize=5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(LAYERS) - 0.4)
    ax.set_ylabel("Detection rate", fontsize=7, labelpad=3, color="#333")
    ax.set_ylim(0, N_TOP)
    ax.yaxis.set_major_locator(mticker.FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [Patch(facecolor=COL_DEGRADED, edgecolor="none"), Patch(facecolor=COL_RAW, edgecolor="none"),
               Patch(facecolor=COL_NODATA, edgecolor="none"), Line2D([], [], color=COL_DASHED, ls="--", lw=0.5)]
    labels = ["Degraded", "Non-degraded", "No data", f"α = {ALPHA:.2f}"]
    leg = ax.legend(handles, labels, fontsize=5, loc="upper center", ncol=4, frameon=False, handlelength=1.2,
                    handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    return leg


def check_key(fig, ax, leg):
    """Stop if the key of N reaches below 100 percent, where the bars are."""
    fig.canvas.draw()
    box = leg.get_window_extent().transformed(ax.transData.inverted())
    if box.y0 <= 1.0:
        raise SystemExit(f"key of N reaches {box.y0:.3f} on the detection-rate axis")
    return box


def save(fig, save_figure, out, name):
    base = os.path.join(out, name)
    save_figure(fig, base + ".svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", base)


def text_boxes(fig):
    """Drawn text of the figure with its box in mm from the top-left corner of the page:
    (text, x0, y0, x1, y1)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    height = fig.get_figheight() / MM
    to_mm = 25.4 / fig.dpi
    outside = set()                 # labels of ticks beyond the axis limits exist but are not drawn
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = hi - lo
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 * span <= tick.get_loc() <= hi + 1e-9 * span:
                    outside.update((tick.label1, tick.label2))
    boxes = []
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text().strip() and text not in outside:
            box = text.get_window_extent(renderer)
            boxes.append((text.get_text(), box.x0 * to_mm, height - box.y1 * to_mm, box.x1 * to_mm,
                          height - box.y0 * to_mm))
    return boxes


def page_panel_m(sims, width_mm, height_mm):
    """Panel M alone on a page of width x height mm, the axes at PAGE_MARGINS from its edges."""
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    fig.patch.set_visible(False)
    m = PAGE_MARGINS
    ax = fig.add_axes((m["left"] / width_mm, m["bottom"] / height_mm,
                       (width_mm - m["left"] - m["right"]) / width_mm,
                       (height_mm - m["top"] - m["bottom"]) / height_mm))
    ax.patch.set_visible(False)
    panel_m(ax, sims, note_size=PAGE_NOTE_SIZE)
    for patch in ax.patches:
        patch.set_linewidth(0.5)
    for text, x0, y0, x1, y1 in text_boxes(fig):
        if x0 < 0 or y0 < 0 or x1 > width_mm or y1 > height_mm:
            raise SystemExit(f"'{text}' leaves the page of {width_mm:g} x {height_mm:g} mm")
        if x0 < PAGE_CORNER[0] and y0 < PAGE_CORNER[1]:
            raise SystemExit(f"'{text}' enters the top-left corner of the page")
    return fig, ax


def save_page(fig, save_figure, out, name):
    """The page as it is, without a bounding box fitted to the drawing."""
    base = os.path.join(out, name)
    save_figure(fig, base + ".svg")
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=300)
    plt.close(fig)
    print("saved", base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="folder with figure2M_source_data.csv and figure2N_source_data.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="figure2MN_redrawn")
    ap.add_argument("--helpers", default=None, help="folder that holds svg_text.py")
    ap.add_argument("--m-size-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"), default=None,
                    help="draw only panel M, alone, on a page of exactly this size (figure2m.*)")
    a = ap.parse_args()
    save_figure = load_save_figure(a.helpers)
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(RC)
    os.makedirs(a.out, exist_ok=True)
    sims = pd.read_csv(os.path.join(a.source, "figure2M_source_data.csv"))
    if a.m_size_mm:
        mpl.rcParams.update(PAGE_RC)
        fig, _ = page_panel_m(sims, *a.m_size_mm)
        save_page(fig, save_figure, a.out, "figure2m")
        drawn = sims[sims["condition"].isin(["raw", "degraded"])].dropna(subset=["estimated_total_degradation"])
        drawn.to_csv(os.path.join(a.out, "figure2m_source_data.csv"), index=False)
        print(drawn.groupby("condition")["estimated_total_degradation"].agg(["size", "median"]).to_string())
        return
    rates = pd.read_csv(os.path.join(a.source, "figure2N_source_data.csv"))
    missing = set(LAYERS) - set(rates["layer"])
    if missing:
        raise SystemExit(f"layers missing from figure2N_source_data.csv: {sorted(missing)}")

    # both panels side by side, with the letters M and N
    fig = plt.figure(figsize=(196 / 25.4 * 2.4 / 3.4, 71 / 25.4))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.4], wspace=0.45, left=0.09, right=0.97, bottom=0.24, top=0.88)
    ax_m, ax_n = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    panel_m(ax_m, sims)
    leg = panel_n(ax_n, rates)
    for ax, label in ((ax_m, "M"), (ax_n, "N")):
        ax.text(-0.08, 1.12, label, transform=ax.transAxes, fontsize=8, fontweight="bold", color="#222", va="top",
                ha="left")
    box = check_key(fig, ax_n, leg)
    print(f"key of N from {box.y0:.3f} to {box.y1:.3f} on the detection-rate axis (bars end at 1.000)")
    size = {k: (p.width * fig.get_figwidth(), p.height * fig.get_figheight())
            for k, p in (("M", ax_m.get_position()), ("N", ax_n.get_position()))}
    save(fig, save_figure, a.out, a.name)

    # each panel alone, with the axes of the same size
    for key, draw in (("M", panel_m), ("N", panel_n)):
        w, h = size[key]
        fig = plt.figure(figsize=(w + 1.0, h + 1.0))
        ax = fig.add_axes((0.7 / (w + 1.0), 0.75 / (h + 1.0), w / (w + 1.0), h / (h + 1.0)))
        result = draw(ax, sims if key == "M" else rates)
        if key == "N":
            check_key(fig, ax, result)
        save(fig, save_figure, a.out, f"figure2{key}")


if __name__ == "__main__":
    main()
