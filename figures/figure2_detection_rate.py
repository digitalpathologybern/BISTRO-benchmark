"""Figure 2, panel n: detection rate of the FOV (field of view) random effect in the simulations.

For every normalization, the fraction of simulations in which the FOV random effect is detected, with and
without the simulated degradation; a normalization without a result is a light grey column labelled
"no data". The bars and the key are those of figure2MN.panel_n, drawn on a canvas of 80 x 50 mm
(panel_canvas.py) with the method names of display_names.py on the x axis.

Input: figure2N_source_data.csv (columns layer, condition, detection_rate, shown_as), written by
figure2_simulation_tables.py, in --source (default <BISTRO_FIGURES_DIR>/figure2).
Outputs in --out (default <BISTRO_FIGURES_DIR>/panels): figure2n.pdf, .svg, .png and the rows drawn, with
the printed method name, as figure2n_source_data.csv.

Usage: python figures/figure2_detection_rate.py [--source DIR] [--out DIR] [--size-mm WIDTH HEIGHT]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

import display_names as names
import figure2MN as mn
from panel_canvas import MM, SMALL, STYLE, check_arial, place, rebuild_key, save

SIZE = (80.0, 50.0)                 # canvas, mm
MARGINS = (12.0, 1.5, 16.5, 1.5)    # of the axes: left, right, bottom, top, mm


def panel_n(out, rates, size=SIZE):
    """Draw the detection rates (one row per layer and condition) and write the files."""
    missing = set(mn.LAYERS) - set(rates["layer"])
    if missing:
        raise SystemExit(f"layers missing from the source table: {sorted(missing)}")
    left, right, bottom, top = MARGINS
    with mpl.rc_context({**mn.RC, **STYLE}):
        fig = plt.figure(figsize=(size[0] * MM, size[1] * MM))
        ax = fig.add_axes((0, 0, 1, 1))
        place(fig, ax, left, bottom, size[0] - left - right, size[1] - bottom - top)
        key = mn.panel_n(ax, rates)
        ax.set_xticklabels([names.method_name(layer) for layer in mn.LAYERS], fontsize=SMALL, rotation=45, ha="right",
                           rotation_mode="anchor")
        for text in ax.texts:
            text.set_fontsize(SMALL)
        key = rebuild_key(ax, key, loc="upper center", ncol=4, fontsize=SMALL, handlelength=1.2, handletextpad=0.4,
                          columnspacing=1.0, borderaxespad=0.2)
        mn.check_key(fig, ax, key)
        base = os.path.join(out, "figure2n")
        rates.assign(method_name=rates["layer"].map(names.method_name)).to_csv(base + "_source_data.csv", index=False)
        save(fig, base)


def main():
    from bistro_benchmark_paths import figure_path

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None,
                    help="folder with figure2N_source_data.csv (default <BISTRO_FIGURES_DIR>/figure2)")
    ap.add_argument("--out", default=None, help="folder of the panel (default <BISTRO_FIGURES_DIR>/panels)")
    ap.add_argument("--size-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"), default=SIZE, help="canvas")
    args = ap.parse_args()
    check_arial()
    out = args.out or figure_path("panels")
    os.makedirs(out, exist_ok=True)
    rates = pd.read_csv(os.path.join(args.source or figure_path("figure2"), "figure2N_source_data.csv"))
    panel_n(out, rates, tuple(args.size_mm))


if __name__ == "__main__":
    main()
