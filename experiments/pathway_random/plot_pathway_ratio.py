#!/usr/bin/env python
"""Summary figure of the pathway ratio.

One panel per HVG threshold (10, 25, 50 and 75 percent), one row per normalization method. Each
point is one slide: the median, over the gene sets with enough panel genes, of the ratio between
the selected genes of the set and the number expected from a random gene set of the same size.
A filled point lies outside the central 95 percent range that random gene sets of the same size
give on that slide, an open point within it. Below the points of a row, the median across slides
with its 95 percent bootstrap interval. The grey band is the central 95 percent range of that
median for random gene sets; the dashed line marks ratio 1.

Reads pathway_ratio_slides.csv and pathway_ratio_summary.csv written by compute_pathway_ratio.py
and writes <stem>.pdf, <stem>.png and the Source Data of the figure. Nothing is random: every
slide keeps the same vertical offset in every row and panel. When the tables are a preview, the
figure says so.
"""

import argparse
import os

import numpy as np
import pandas as pd

METHODS = ["none", "cpm", "cp10k", "cp100", "tmm", "scran", "deseq2", "areaNorm", "scTransform",
           "spanorm-logpac", "spanorm-pearson"]
METHOD_LABEL = {"none": "None (raw counts)", "cpm": "CPM", "cp10k": "CP10K", "cp100": "CP100", "tmm": "TMM",
                "scran": "scran", "deseq2": "DESeq2", "areaNorm": "areaNorm", "scTransform": "scTransform",
                "spanorm-logpac": "SpaNorm-logpac", "spanorm-pearson": "SpaNorm-pearson"}
FRACTIONS = [0.1, 0.25, 0.5, 0.75]
# Platform colours and markers of experiments/compute_cost/fit_and_plot.py: three categorical slots that
# pass the colour-vision checks for every pair, one marker each so that identity never rests on colour.
PLATFORM_STYLE = {"CosMx": ("#2a78d6", "o"), "Xenium": ("#eb6834", "s"), "MERSCOPE": ("#1baf7a", "^")}
COLLECTION_LABEL = {"Hallmarks": "Hallmark", "CellAtlas": "3CA metaprogram"}
INK, INK2, GRID, SURFACE, BAND = "#0b0b0b", "#52514e", "#e1e0d9", "#ffffff", "#c9c8c1"
FS = 7.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True, help="folder with pathway_ratio_slides.csv and pathway_ratio_summary.csv")
    ap.add_argument("--out", default=None, help="output folder (default: --tables)")
    ap.add_argument("--collection", default="Hallmarks", choices=list(COLLECTION_LABEL))
    ap.add_argument("--slide-set", default="all", help="slide_set of the summary table to draw")
    ap.add_argument("--stem", default=None, help="file stem (default: fig_pathway_ratio_<collection>)")
    ap.add_argument("--width", type=float, default=7.2, help="figure width in inches")
    ap.add_argument("--height", type=float, default=4.7, help="figure height in inches")
    ap.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    args = ap.parse_args(argv)
    out = args.out or args.tables
    stem = args.stem or f"fig_pathway_ratio_{args.collection.lower()}"
    os.makedirs(out, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    slides = pd.read_csv(os.path.join(args.tables, "pathway_ratio_slides.csv"))
    summ = pd.read_csv(os.path.join(args.tables, "pathway_ratio_summary.csv"))
    pts = slides[(slides["collection"] == args.collection) & slides["fraction"].isin(FRACTIONS)].copy()
    sm = summ[(summ["collection"] == args.collection) & (summ["slide_set"] == args.slide_set)
              & summ["fraction"].isin(FRACTIONS)].copy()
    if args.slide_set != "all":
        raise SystemExit("only --slide-set all is drawn: the points are all slides of the table")
    status = set(pts["status"]) | set(sm["status"])
    if len(status) != 1:
        raise SystemExit(f"the tables carry more than one status: {sorted(status)}")
    status = status.pop()
    runs = list(dict.fromkeys(pts["run"]))
    n = len(runs)
    # the same vertical offset for a slide in every row and panel; points above, summary below
    offset = dict(zip(runs, np.linspace(-0.34, 0.14, n)))
    y_summary = 0.33

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK, "figure.facecolor": SURFACE,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, len(FRACTIONS), figsize=(args.width, args.height), sharex=True, sharey=True)
    xmax = max(pts["ratio_median"].max(), sm["boot_hi"].max()) * 1.04
    for ax, f in zip(axes, FRACTIONS):
        for i, m in enumerate(METHODS):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f6f5f1", lw=0, zorder=0)
            s = sm[(sm["fraction"] == f) & (sm["method"] == m)].iloc[0]
            # central 95 percent range of the across-slide median for random gene sets of the same size
            ax.fill_betweenx([i - 0.5, i + 0.5], s["random_lo"], s["random_hi"], color=BAND, lw=0, zorder=1)
            d = pts[(pts["fraction"] == f) & (pts["method"] == m)]
            for platform, (colour, marker) in PLATFORM_STYLE.items():
                g = d[d["platform"] == platform]
                inside = (g["vs_random"] == "within").values
                y = np.array([i + offset[r] for r in g["run"]])
                ax.scatter(g["ratio_median"].values[~inside], y[~inside], s=13, marker=marker, color=colour,
                           edgecolors=SURFACE, linewidths=0.35, zorder=4)
                ax.scatter(g["ratio_median"].values[inside], y[inside], s=10, marker=marker, facecolors=SURFACE,
                           edgecolors=colour, linewidths=0.7, zorder=3)
            ax.plot([s["boot_lo"], s["boot_hi"]], [i + y_summary] * 2, color=INK, lw=1.1, solid_capstyle="butt", zorder=5)
            ax.plot([s["median_of_slide_medians"]], [i + y_summary], marker="D", ms=3.4, color=INK, mec=SURFACE, mew=0.4, zorder=6)
        ax.axvline(1.0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax.set_title(f"Top {f * 100:g}% HVG", fontsize=FS + 0.5, color=INK, pad=4)
        ax.set_xlim(-0.04 * xmax, xmax)
        ax.set_ylim(len(METHODS) - 0.5, -0.5)
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels([METHOD_LABEL[m] for m in METHODS], fontsize=FS)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2.5, width=0.6, color=INK2, labelsize=FS)
        ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.spines["bottom"].set_linewidth(0.6)
    counts = pts.drop_duplicates("run")["platform"].value_counts()
    plat = [Line2D([], [], ls="", marker=mk, color=col, mec=SURFACE, mew=0.35, ms=4.6,
                   label=f"{p} (n = {int(counts.get(p, 0))} slides)") for p, (col, mk) in PLATFORM_STYLE.items()]
    filled = Line2D([], [], ls="", marker="o", color=INK2, mec=SURFACE, mew=0.35, ms=4.6,
                    label="Filled: outside the 95% range of random gene sets on the slide")
    hollow = Line2D([], [], ls="", marker="o", mfc=SURFACE, mec=INK2, mew=0.7, ms=4.0, label="Open: within that range")
    median = Line2D([], [], color=INK, lw=1.1, marker="D", ms=3.4, mec=SURFACE, mew=0.4,
                    label="Median across slides, 95% bootstrap interval")
    band = Patch(facecolor=BAND, edgecolor="none", label="95% range of that median for random gene sets")
    unit = Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="Ratio 1")
    fig.legend(handles=plat, loc="lower center", ncol=3, frameon=False, fontsize=FS, handletextpad=0.5,
               columnspacing=1.6, bbox_to_anchor=(0.5, 0.090))
    fig.legend(handles=[filled, hollow], loc="lower center", ncol=2, frameon=False, fontsize=FS, handletextpad=0.5,
               columnspacing=1.6, bbox_to_anchor=(0.5, 0.056))
    fig.legend(handles=[median, band, unit], loc="lower center", ncol=3, frameon=False, fontsize=FS, handletextpad=0.5,
               columnspacing=1.6, bbox_to_anchor=(0.5, 0.022))
    fig.supxlabel(f"Selected {COLLECTION_LABEL[args.collection]} genes relative to a random gene set of the same size "
                  f"(median ratio per slide, n = {n} slides)", fontsize=FS, y=0.142)
    if status != "final":
        fig.text(0.995, 0.004, "PREVIEW: not the final cohort", ha="right", va="bottom", fontsize=FS - 1, color=INK2)
    fig.tight_layout(rect=(0, 0.165, 1, 1), w_pad=0.9)
    fig.savefig(os.path.join(out, f"{stem}.pdf"))
    fig.savefig(os.path.join(out, f"{stem}.png"), dpi=args.dpi)
    plt.close(fig)

    cols = ["run", "slide", "platform", "panel", "collection", "method", "fraction", "n_sets", "ratio_median",
            "ratio_q1", "ratio_q3", "random_median", "random_lo", "random_hi", "vs_random", "status"]
    pts[cols].to_csv(os.path.join(out, f"{stem}_source_data_points.csv"), index=False)
    sm.to_csv(os.path.join(out, f"{stem}_source_data_summary.csv"), index=False)
    print(f"status: {status.upper()}")
    print(f"wrote {os.path.join(out, stem)}.pdf, .png and the Source Data ({len(pts)} points, {len(sm)} summaries)")


if __name__ == "__main__":
    main()
