"""Hallmark gene sets in the HVG (highly variable gene) sets relative to random gene sets of the same size,
per slide, with the spread over gene sets on each slide.

One panel per HVG threshold (10, 25, 50 and 75 percent), one row per normalization method. Within a row,
each slide has a fixed position (the slide order of Figure 1C): a marker at its median ratio over the gene sets
with at least 10 genes in the panel and a thin line over the interquartile range of those ratios. Below the
slides of a row, the median across slides with its 95 percent bootstrap interval. Grey band: the central
95 percent of the same median for random gene sets of the same size. Logarithmic axis with ticks symmetric
around a ratio of 1; a median ratio of 0 is drawn as an open marker at the '0' tick left of the axis break.

Usage: python figures/pathway_ratio_per_slide.py --pathway-ratio DIR [--out DIR] [--name pathway_ratio_per_slide]
Reads pathway_ratio_slides.csv and pathway_ratio_summary.csv (experiments/pathway_random) from DIR and writes
<name>.svg, .pdf, .png, <name>_source_data.csv (per slide), <name>_source_data_summary.csv and
<name>_caption.txt into --out (default <FIGURES_DIR>/pathway-ratio).
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from hvg_common import (MM, METHODS, METHOD_LABELS, PLATFORMS, PLATFORM_COLORS, PLATFORM_MARKERS, FRACTIONS,
                        apply_style, norm_key, out_dir, save_all, threshold_label)
from display_names import SLIDE_ORDER, slide_name
from figure4 import COLLECTION_AXIS, RANDOM_BAND_SENTENCE, _zero_break, entry_sentence, ratio_key_handles

COLLECTION = "Hallmarks"
XLIM = (0.105, 4.6)
XTICKS = (0.25, 0.5, 1, 2, 4)
ZERO_X, BREAK_X = 0.125, 0.155
CLIP_X = 0.18                 # interquartile lines start here when the lower quartile is smaller
SLIDE_SPAN = (-0.40, 0.24)    # offsets of the slides within a row
SUMMARY_Y = 0.37              # offset of the across-slide summary within a row
RANDOM_BAND = "#DDDDDD"
SEPARATOR = "#E6E6E6"

CAPTION = (
    "Representation of the 50 Hallmark gene sets in the HVG set of each normalization method relative to "
    "a random gene set of the same size, at four HVG thresholds (top 10%, 25%, 50% and 75%; one panel each). "
    "{entry} For one gene set, the ratio is the number of its genes in the HVG set divided by the number expected "
    "in a random gene set of the same size. Each slide (n = 21 slides; colour and symbol give the platform) has the "
    "same position in every row, in the slide order of Figure 1C; its marker is the median of the ratio over the "
    "gene sets that enter on that slide, and its thin line the interquartile range of these ratios (a line that "
    "starts at the axis break has a lower quartile below 0.18). Open markers are slides with a median ratio of 0 "
    "(at least half of these sets had no gene selected), drawn at 0 to the left of the axis break because the axis "
    "is logarithmic. Below the slides of each row, the black vertical tick is the median across slides and the black "
    "horizontal bar its 95% bootstrap confidence interval over slides (1,000 resamples). The dashed line is the "
    "random rate, a ratio of 1. " + RANDOM_BAND_SENTENCE)


def load(ratio_dir):
    sl = pd.read_csv(os.path.join(ratio_dir, "pathway_ratio_slides.csv"))
    su = pd.read_csv(os.path.join(ratio_dir, "pathway_ratio_summary.csv"))
    sl = sl[(sl["collection"] == COLLECTION) & np.isin(sl["fraction"].round(2), FRACTIONS)].copy()
    su = su[(su["collection"] == COLLECTION) & (su["slide_set"] == "all")
            & np.isin(su["fraction"].round(2), FRACTIONS)].copy()
    sl["method"] = sl["method"].map(norm_key)
    su["method"] = su["method"].map(norm_key)
    unknown = set(sl["platform"]) - set(PLATFORMS)
    if unknown:
        raise ValueError(f"platforms without a colour: {sorted(unknown)}")
    if set(sl["method"]) != set(METHODS) or set(su["method"]) != set(METHODS):
        raise ValueError("the tables do not hold the eleven methods")
    positive = sl.loc[sl["ratio_median"] > 0, "ratio_median"]
    if positive.min() <= CLIP_X or sl["ratio_q3"].max() >= XLIM[1]:
        raise ValueError(f"values outside the axis ({positive.min():.3f}, {sl['ratio_q3'].max():.3f})")
    for f, g in su.groupby("fraction"):
        if g["random_lo"].nunique() != 1 or g["random_hi"].nunique() != 1:
            raise ValueError(f"random reference differs between methods at fraction {f}")
    return sl, su


def slide_offsets(sl):
    """Fixed position of every slide within a row, in the slide order of Figure 1C (CosMx, Xenium,
    MERSCOPE)."""
    runs = sorted(sl["run"].unique(), key=lambda r: SLIDE_ORDER[r])
    return dict(zip(runs, np.linspace(*SLIDE_SPAN, len(runs))))


def draw(sl, su, folder, name, ratio_dir):
    apply_style()
    offsets = slide_offsets(sl)
    n_m = len(METHODS)
    fig, axes = plt.subplots(1, len(FRACTIONS), figsize=(183 * MM, 158 * MM), sharey=True)
    for ax, f in zip(axes, FRACTIONS):
        s_f, u_f = sl[np.isclose(sl["fraction"], f)], su[np.isclose(su["fraction"], f)]
        ref = u_f.iloc[0]
        ax.fill_betweenx([-0.6, n_m - 0.4], ref["random_lo"], ref["random_hi"], color=RANDOM_BAND, linewidth=0,
                         zorder=0)
        ax.plot([1, 1], [-0.6, n_m - 0.4], color="#555555", linestyle="--", linewidth=0.5, zorder=1)
        for i in range(n_m - 1):
            ax.axhline(i + 0.52, color=SEPARATOR, linewidth=0.4, zorder=0.5)
        for i, m in enumerate(METHODS):
            ms = s_f[s_f["method"] == m]
            for plat in PLATFORMS:
                mp = ms[ms["platform"] == plat]
                y = i + mp["run"].map(offsets).to_numpy()
                lo = np.maximum(mp["ratio_q1"].to_numpy(), CLIP_X)
                hi = mp["ratio_q3"].to_numpy()
                for yy, a, b in zip(y, lo, hi):
                    if b > a:
                        ax.plot([a, b], [yy, yy], color=PLATFORM_COLORS[plat], linewidth=0.4, alpha=0.55,
                                solid_capstyle="butt", zorder=2)
                v = mp["ratio_median"].to_numpy()
                pos = v > 0
                ax.scatter(v[pos], y[pos], s=4.5, marker=PLATFORM_MARKERS[plat], facecolor=PLATFORM_COLORS[plat],
                           edgecolor="white", linewidth=0.15, zorder=3)
                ax.scatter(np.full((~pos).sum(), ZERO_X), y[~pos], s=4.5, marker=PLATFORM_MARKERS[plat],
                           facecolor="white", edgecolor=PLATFORM_COLORS[plat], linewidth=0.45, zorder=3)
            row = u_f[u_f["method"] == m].iloc[0]
            ys = i + SUMMARY_Y
            ax.plot([row["boot_lo"], row["boot_hi"]], [ys, ys], color="black", linewidth=1.1, zorder=4,
                    solid_capstyle="butt")
            ax.plot([row["median_of_slide_medians"]] * 2, [ys - 0.09, ys + 0.09], color="black", linewidth=1.1,
                    zorder=5)
        ax.set_xscale("log")
        ax.set_xlim(*XLIM)
        ax.set_xticks(list(XTICKS))
        ax.set_xticklabels([f"{t:g}" for t in XTICKS])
        ax.minorticks_off()
        if (s_f["ratio_median"] == 0).any() or (sl["ratio_median"] == 0).any():
            _zero_break(ax, ZERO_X, BREAK_X)
        ax.set_title(threshold_label(f), pad=3)
        ax.set_yticks(range(n_m))
        ax.set_ylim(n_m - 0.45, -0.6)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in METHODS])
    fig.tight_layout(w_pad=0.6, rect=(0, 0.075, 1, 1))
    left, right = axes[0].get_position(), axes[-1].get_position()
    fig.text((left.x0 + right.x1) / 2, left.y0 - 0.034, COLLECTION_AXIS[COLLECTION], ha="center", va="top",
             fontsize=7)
    # key in two rows, filled row by row: the platforms and the open marker, then the summaries
    handles = ratio_key_handles(slide_marker_size=3.2, with_iqr=True)
    ncol = 4
    rows = [handles[:ncol], handles[ncol:]]
    by_column = [row[c] for c in range(ncol) for row in rows]
    fig.legend(handles=by_column, loc="upper center", bbox_to_anchor=((left.x0 + right.x1) / 2, left.y0 - 0.056),
               ncol=ncol, handlelength=1.4, handletextpad=0.35, columnspacing=1.2, labelspacing=0.35,
               borderaxespad=0.2)
    keep = ["run", "slide", "platform", "collection", "method", "fraction", "fraction_actual", "n_selected",
            "n_sets", "n_sets_zero_overlap", "ratio_median", "ratio_q1", "ratio_q3", "random_median", "random_lo",
            "random_hi"]
    src = sl[keep].assign(slide_name=sl["run"].map(slide_name), method_name=sl["method"].map(METHOD_LABELS),
                          position_in_row=sl["run"].map(offsets).round(4)).sort_values(
        ["fraction", "method", "position_in_row"])
    base = save_all(fig, folder, name, src, caption=CAPTION.format(entry=entry_sentence(sl, ratio_dir, COLLECTION)))
    su.assign(method_name=su["method"].map(METHOD_LABELS))[
        ["collection", "method", "method_name", "fraction", "n_slides", "median_of_slide_medians", "boot_lo",
         "boot_hi", "n_boot", "seed", "random_median_of_slide_medians", "random_lo", "random_hi"]].to_csv(
        base + "_source_data_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway-ratio", required=True, help="folder of pathway_ratio_slides.csv and _summary.csv")
    ap.add_argument("--out", default=None, help="output folder (default <FIGURES_DIR>/pathway-ratio)")
    ap.add_argument("--name", default="pathway_ratio_per_slide", help="file stem of the figure and its Source Data")
    args = ap.parse_args()
    folder = args.out or out_dir("pathway-ratio")
    os.makedirs(folder, exist_ok=True)
    sl, su = load(args.pathway_ratio)
    draw(sl, su, folder, args.name, args.pathway_ratio)


if __name__ == "__main__":
    main()
