"""Figure 4, panel b: clustering stability of HVG (highly variable gene) sets and of random gene sets.

The plots are those of figure4.panel_c (one per HVG threshold: for every normalization the distribution of
the stability of random gene sets, its median, and the median and interquartile range over slides of the
stability of the HVG set), set in one row on a canvas of 126 x 60 mm (panel_canvas.py) with one x label
under the row and the key under it.

Input: hvg_benchmark.csv in BISTRO_TABLES_DIR (aggregate/aggregate_runs.py).
Outputs in --out (default <BISTRO_FIGURES_DIR>/panels): figure4b.pdf, .svg, .png, the drawn summaries as
figure4b_source_data.csv and the values per slide as figure4b_source_data_per_slide.csv.

Usage: python figures/figure4_clustering_stability.py [--out DIR] [--size-mm WIDTH HEIGHT]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")

from panel_canvas import LABEL, SMALL, check_arial, grid_boxes, kept, place, rebuild_key, save, set_canvas

SIZE = (126.0, 60.0)                                # canvas, mm
MARGINS, GAP = (20.5, 2.0, 12.5, 4.5), 3.0          # of the axes: left, right, bottom, top; between plots, mm


def panel_b(out, figure4, size=SIZE):
    """Draw figure4.panel_c, move its plots onto the canvas of the panel and write the files."""
    base = os.path.join(out, "figure4b")
    with kept(figure4, "save_all") as (calls, keep):
        keep.result = base
        figure4.panel_c(out)
    fig, (_, _, source), _ = calls[0]
    axes = fig.axes
    set_canvas(fig, size)
    for ax, box in zip(axes, grid_boxes(size, MARGINS, 1, len(axes), (GAP, 0.0))[0]):
        place(fig, ax, *box)
        ax.set_title(ax.get_title(), fontsize=LABEL, pad=2.5)
        ax.tick_params(labelsize=SMALL)
    label = {ax.get_xlabel() for ax in axes}
    if len(label) != 1:
        sys.exit("figure4b: the plots have different x labels")
    for ax in axes:
        ax.set_xlabel("")
    centre = (MARGINS[0] + size[0] - MARGINS[1]) / 2 / size[0]
    fig.text(centre, 4.8 / size[1], label.pop(), ha="center", va="bottom", fontsize=LABEL)
    rebuild_key(fig, fig.legends[0], loc="lower center", bbox_to_anchor=(centre, 0.9 / size[1]), ncol=3,
                fontsize=SMALL, handlelength=1.4, columnspacing=2.0, borderpad=0.0, borderaxespad=0.0)
    source.to_csv(base + "_source_data.csv", index=False)
    save(fig, base)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="folder of the panel (default <BISTRO_FIGURES_DIR>/panels)")
    ap.add_argument("--size-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"), default=SIZE, help="canvas")
    args = ap.parse_args()
    check_arial()
    import figure4
    from bistro_benchmark_paths import figure_path

    out = args.out or figure_path("panels")
    os.makedirs(out, exist_ok=True)
    panel_b(out, figure4, tuple(args.size_mm))


if __name__ == "__main__":
    main()
