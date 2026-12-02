#!/usr/bin/env python3
"""Panels of the FOV (field of view) batch-effect analysis.

Figure 2: B, E, H (delta BIC per normalization, three example slides), C, F, I (per-FOV random intercept
along the FOV index, raw counts, with the slope of the trend in percent per FOV and its Benjamini-Hochberg
adjusted P value across the slides), J (delta BIC on raw counts, every slide), K (end-to-end FOV bias shift
per platform); M and N are copied from the folder that holds them.
Supplementary Fig. 8: delta BIC per normalization, one panel per slide.
Supplementary Fig. 9: per-FOV random intercept along the FOV index, one panel per slide, with the slope and
adjusted P value as in Figure 2C.
Supplementary Fig. 14, e to g: detection rate of the drift test against the number of FOVs in the simulated
slides, drift slope against the number of FOVs for the benchmark slides and the TMA (tissue microarray), and
the power curve of the TMA drift test.
Figure 5, power panel (--only figure5power, not drawn by default): the power curve of Supplementary Fig. 14 g
alone, on a canvas of the size of a panel of Figure 5, with the same values and the same key entries.
Supplementary Fig. 15: FOV variance, drift slope and FOV variance share per slide and for the TMA.
Panels at their printed size (--only panels, not drawn by default): 2b, 2c, 2e, 2f, 2h, 2i, 2j and 2k, 5b (core
intercepts of the TMA against the FOV index, with the slope in percent per FOV and the P value of the fit) and
5c (the power curve with the slope axis in percent per core). Each is written as figure<number><letter> on a
page of its final size (PANEL_MM), with the axes placed by margins in mm, text in Arial from 5.6 to 7.5 pt
without bold, every mark as vector, no background, and the top-left corner of the page left free.

Slide names, slide order, platforms and method names come from display_names.py. A panel of one slide carries
the name of the slide above its axes. Every delta BIC panel lists the eleven normalization layers; a layer that
gives every cell the same library size has no fit and its row is a grey band. The drift panels label the random
intercept u as relative bias, 100 (exp(u) - 1) percent, and print the slope of the line in the same unit,
100 (exp(slope) - 1) percent per FOV.

Inputs are the tables of aggregate/aggregate_runs.py (batch_effect_summary.csv, random_intercepts.csv,
fov_drift.csv), the output folder of experiments/tma_power/power_analysis_nested.py and the per-simulation
table of the raw-count fits of the simulated slides. The TMA rows are read from a second table folder
(--tma-tables), in which the TMA is the run that datasets.csv does not list; it is written to every output
as "in-house CRC TMA".

Every panel is written as SVG (editable text), PDF and PNG (300 dpi) with its plotted values as CSV.

Usage:
    python figures/batch_effect_figures.py --tables <dir> --out <figures dir> [--tma-tables <dir>]
        [--power <dir>] [--simulations <csv>] [--figure2mn <dir>] [--helpers <dir with svg_text.py>]
        [--only figure2 supp8 supp9 supp14 supp15]
    python figures/batch_effect_figures.py --tables <dir> --tma-tables <dir> --power <dir> --out <figures dir>
        --only figure5power [--power-panel-mm <width> <height> <largest height>] [--power-panel-key auto|inside|below]
    python figures/batch_effect_figures.py --tables <dir> --tma-tables <dir> --power <dir> --out <panel dir>
        --only panels [--panels 2b 2c 2e 2f 2h 2i 2j 2k 5b 5c]
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Patch
from scipy import stats as sp_stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from display_names import (METHOD_KEYS, PLATFORM_COLORS, PLATFORMS, SLIDE_ORDER, TMA_NAME, method_name,  # noqa: E402
                           platform_of, slide_name)

MM = 1 / 25.4

PLATFORM_MARKERS = {"CosMx": "o", "Xenium": "s", "MERSCOPE": "^"}
PLATFORM_LINES = {"CosMx": "-", "Xenium": (0, (5, 1.5, 1, 1.5)), "MERSCOPE": (0, (4, 1.5))}
TMA_COLOR = "#E7298A"
TMA_LABEL = TMA_NAME
INK, MUTED, RULE = "#222222", "#6B6B6B", "#B8B8B8"
BAR_STRONG, BAR_WEAK = "#1F4E79", "#C7C7C7"
NO_VARIABILITY = "#E3E3E3"
NO_VARIABILITY_LABEL = "no variability between FOVs"
SLOPE_UNIT = "% per FOV"
POWER_PERCENT_LABEL = "Simulated |drift slope| (% per core)"
POINT, FIT = "#AFAFAF", "#1F4E79"
SIM_DEGRADED, SIM_RAW = "#D95F02", "#7570B3"
GROUP_RULE = "#C8C8C8"
# Axis labels with a mathtext exponent: the exponent is set at 0.7 of the label size, 5 pt or more from 7.2 pt.
SUPERSCRIPT_LABEL = 7.2
# Method colours of figure_supplementary.ipynb (NORM_COLORS; "spanorm" for the SpaNorm layers).
LAYER_COLORS = {"none": "#2C2C2C", "scTransform": "#C44E8B", "spanorm-pearson": "#E8945A"}
LAYER_MARKERS = {"none": "o", "scTransform": "s", "spanorm-pearson": "^"}

EXAMPLES = [("B", "C", "CosMx-LiverCancer-1k"), ("E", "F", "Xenium-BreastCancer-300-S1R1"),
            ("H", "I", "MERFISH-Brain-1K")]

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.unicode_minus": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.transparent": False, "mathtext.default": "regular",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
}


# ---------------------------------------------------------------------------------------------
# Input and output
# ---------------------------------------------------------------------------------------------
def load_save_figure(helpers):
    """save_figure of svg_text.py (explicit Arial attributes in the SVG text)."""
    for folder in [helpers, HERE]:
        if folder and os.path.isfile(os.path.join(folder, "svg_text.py")):
            sys.path.insert(0, folder)
            from svg_text import save_figure
            return save_figure
    sys.exit("svg_text.py not found: pass --helpers <folder that holds it>")


class Writer:
    def __init__(self, out, save_figure):
        self.out, self.save_figure, self.written = out, save_figure, []

    def folder(self, *parts):
        path = os.path.join(self.out, *parts)
        os.makedirs(path, exist_ok=True)
        return path

    def figure(self, fig, folder, stem):
        for ext in ("svg", "pdf", "png"):
            path = os.path.join(folder, f"{stem}.{ext}")
            self.save_figure(fig, path, dpi=300)
            self.written.append(path)
        plt.close(fig)

    def table(self, frame, folder, name):
        path = os.path.join(folder, name)
        frame.to_csv(path, index=False)
        self.written.append(path)

    def text(self, text, folder, name):
        path = os.path.join(folder, name)
        with open(path, "w") as fh:
            fh.write(text.rstrip() + "\n")
        self.written.append(path)


def read_tables(folder, runs):
    """Summary, intercepts and drift table restricted to the listed runs, with platform, slide name and the
    position of the slide in the order of Figure 1C."""
    listed = {r["run"] for r in runs}
    out = {}
    for name in ("batch_effect_summary", "random_intercepts", "fov_drift"):
        df = pd.read_csv(os.path.join(folder, f"{name}.csv"), low_memory=False)
        df = df[df["run"].isin(listed)].copy()
        df["platform"] = df["run"].map(platform_of)
        df["slide"] = df["run"].map(slide_name)
        df["run_order"] = df["run"].map(SLIDE_ORDER)
        if "layer" in df.columns:
            df["method"] = df["layer"].map(method_name)
        out[name] = df
    missing = sorted(listed - set(out["batch_effect_summary"]["run"]))
    if missing:
        sys.exit(f"runs without rows in batch_effect_summary.csv: {missing}")
    return out


def read_tma(folder, runs):
    """Rows of the run that datasets.csv does not list, relabelled."""
    listed = {r["run"] for r in runs}
    out = {}
    for name in ("batch_effect_summary", "fov_drift"):
        df = pd.read_csv(os.path.join(folder, f"{name}.csv"), low_memory=False)
        df = df[~df["run"].isin(listed)].copy()
        if df["run"].nunique() != 1:
            sys.exit(f"--tma-tables: expected one run outside datasets.csv in {name}.csv, found {df['run'].nunique()}")
        for col in ("run", "dataset"):
            if col in df.columns:
                df[col] = TMA_LABEL
        df["platform"], df["slide"], df["run_order"] = "CosMx", TMA_LABEL, len(SLIDE_ORDER)
        if "layer" in df.columns:
            df["method"] = df["layer"].map(method_name)
        out[name] = df
    return out


def fov_index_of(sub):
    """FOV index of the intercepts of one run and layer: the column where the stage wrote it, the rank of the
    FOV identifier otherwise."""
    sub = sub.sort_values("fov").copy()
    if "fov_index" in sub.columns and sub["fov_index"].notna().all():
        sub["fov_index"] = sub["fov_index"].astype(float)
    else:
        sub["fov_index"] = np.arange(len(sub), dtype=float)
    return sub.sort_values("fov_index")


def bars(lower, value, upper, scale=1.0):
    """Lower and upper lengths of an error bar, never negative."""
    value = np.asarray(value, dtype=float)
    return [np.clip(value - np.asarray(lower, dtype=float), 0, None) * scale,
            np.clip(np.asarray(upper, dtype=float) - value, 0, None) * scale]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


# ---------------------------------------------------------------------------------------------
# Axis and label helpers
# ---------------------------------------------------------------------------------------------
def fmt_thousands(x, _=None):
    if x == 0:
        return "0"
    a, sign = abs(x), "−" if x < 0 else ""
    if a >= 1e6:
        return f"{sign}{a / 1e6:.1f}M"
    if a >= 1e3:
        v = a / 1e3
        return f"{sign}{v:.0f}k" if abs(v - round(v)) < 1e-9 else f"{sign}{v:.1f}k"
    if a >= 10:
        return f"{sign}{a:.0f}"
    return f"{sign}{a:.1f}"


def percent_ticks(lo, hi, nbins=5):
    """Tick positions on the scale of the random intercept u at round values of the relative bias
    100 (exp(u) - 1) percent: zero, the roundest value in the outer part of each side, then further round
    values kept apart by a minimum distance on the u scale."""
    ladder = [0, 50, -50, 100, -75, 25, -25, 200, -90, 10, -10, 400, 20, -20, 5, -5, 150, 300, 2, -2, 1, -1]
    u = {p: np.log1p(p / 100) for p in ladder}
    inside = [p for p in ladder if lo <= u[p] <= hi]
    for share in (0.12, 0.09, 0.06):
        gap = share * (hi - lo)
        kept = [0] if 0 in inside else []
        for side in (lambda p: u[p] >= 0.55 * hi, lambda p: u[p] <= 0.55 * lo):
            outer = [p for p in inside if p != 0 and side(p)]
            if outer and all(abs(u[outer[0]] - u[q]) >= gap for q in kept):
                kept.append(outer[0])
        for p in inside:
            if len(kept) < nbins and p not in kept and all(abs(u[p] - u[q]) >= gap for q in kept):
                kept.append(p)
        if len(kept) >= 3:
            break
    kept = sorted(kept)
    labels = [("0" if p == 0 else f"{p:+d}").replace("-", "−") for p in kept]
    return [u[p] for p in kept], labels


def facet_label(ax, run, fontsize=6.5, offset=3.0, x=0.0):
    """Name of the slide above the axes, left-aligned at x (axes fraction)."""
    ax.annotate(slide_name(run), xy=(x, 1), xycoords="axes fraction", xytext=(0, offset + 0.1), textcoords="offset points",
                ha="left", va="bottom", fontsize=fontsize, color=INK)


def panel_letter(ax, letter, x, y=1.0, offset=7.0):
    """Lower-case bold panel letter (8 pt) at the top left of a panel, in axes fraction plus points."""
    ax.annotate(letter, xy=(x, y), xycoords="axes fraction", xytext=(0, offset), textcoords="offset points",
                fontsize=8, fontweight="bold", va="bottom", ha="left", color="black")


def group_labels(ax, positions, platforms, y=0.985, fontsize=7, fontweight="bold"):
    """Platform names above the bars of each platform, in the colour of the platform, and a thin rule between
    the groups."""
    positions, platforms = np.asarray(positions, dtype=float), np.asarray(platforms)
    for platform in PLATFORMS:
        idx = np.flatnonzero(platforms == platform)
        if len(idx) == 0:
            continue
        ax.text(positions[idx].mean(), y, platform, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=fontsize, fontweight=fontweight, color=PLATFORM_COLORS[platform])
    for i in range(1, len(platforms)):
        if platforms[i] != platforms[i - 1]:
            ax.axvline((positions[i] + positions[i - 1]) / 2, color=GROUP_RULE, lw=0.6, zorder=1)


def slope_percent(slope):
    """Slope of the random intercept per FOV (natural-log scale) in the unit of the relative-bias axis: the
    relative change of the library size from one FOV to the next, 100 (exp(slope) - 1) percent per FOV."""
    return 100 * np.expm1(slope)


def slope_parts(slope):
    """Slope in percent per FOV with two significant digits, as the text before an exponent, the exponent and
    the unit: a plain decimal ('slope = -0.14', '', '% per FOV') from 0.001 percent, and 'slope = m x 10' with
    its exponent below that."""
    value = slope_percent(slope)
    if not np.isfinite(value) or value == 0:
        return "slope = 0", "", SLOPE_UNIT
    mantissa, e = f"{abs(value):.1e}".split("e")
    e = int(e)
    sign = "−" if value < 0 else ""
    if e >= -3:
        return f"slope = {sign}{round(abs(value), 1 - e):.{max(0, 1 - e)}f}", "", SLOPE_UNIT
    return f"slope = {sign}{mantissa} × 10", f"{e}".replace("-", "−"), SLOPE_UNIT


def p_text(p, label="P"):
    return f"{label} < 0.001" if p < 0.001 else f"{label} = {p:.3f}"


def statistics_box(slope, p, fontsize, align, corner, adjusted=False, small_size=5.0):
    """Two lines, the slope in percent per FOV ('slope = v% per FOV', or 'slope = m x 10^e% per FOV' below
    0.001 percent) and the P value, as an anchored box in a top corner of the axes. The P value is labelled
    with an italic P, followed by a roman subscript 'adj' when it is adjusted for multiple testing. The
    exponent and the subscript are set at small_size (5 pt) and raised or lowered by hand, so that no text is
    smaller than that; the exponent is moved left by the side bearings of the two glyphs, so that it sits
    against the base."""
    props = dict(fontsize=fontsize, color="#333333")
    base, exponent, unit = slope_parts(slope)
    if exponent:
        lift = DrawingArea(0, 0.36 * fontsize)
        raised_exponent = VPacker(children=[TextArea(exponent, textprops=dict(props, fontsize=small_size)), lift], align="left", pad=0, sep=0)
        power = HPacker(children=[TextArea(base, textprops=props), raised_exponent], align="bottom", pad=0, sep=-0.35)
        line1 = HPacker(children=[power, TextArea(unit, textprops=props)], align="bottom", pad=0, sep=0)
    else:
        line1 = TextArea(base + unit, textprops=props)
    label = "P_adj" if adjusted else "P"
    italic_p = TextArea("P", textprops=dict(props, style="italic"))
    relation = TextArea(p_text(p)[2:], textprops=props)
    if adjusted:
        # the subscript stays on the bottom line and the P and the relation are raised above it
        drop = 0.24 * fontsize

        def raised(child):
            return VPacker(children=[child, DrawingArea(0, drop)], align="left", pad=0, sep=0)

        symbol = HPacker(children=[raised(italic_p), TextArea("adj", textprops=dict(props, fontsize=small_size))], align="bottom", pad=0, sep=0.1)
        line2 = HPacker(children=[symbol, raised(relation)], align="bottom", pad=0, sep=0.278 * fontsize)
    else:
        line2 = HPacker(children=[italic_p, relation], align="baseline", pad=0, sep=0.278 * fontsize)
    box = VPacker(children=[line1, line2], align=align, pad=0, sep=1.2)
    anchored = AnchoredOffsetbox(loc=corner, child=box, pad=0.15, borderpad=0.35, frameon=True)
    anchored.patch.set(facecolor="white", edgecolor="none", alpha=0.9)
    anchored.set_zorder(5)
    stat = p_text(p, label)
    return anchored, f"{base}^{exponent}{unit}; {stat}" if exponent else f"{base}{unit}; {stat}"


# ---------------------------------------------------------------------------------------------
# Delta BIC per normalization (Figure 2B, 2E, 2H and Supplementary Fig. 8)
# ---------------------------------------------------------------------------------------------
def bic_rows(rows):
    """Rows of one run split by class: fitted library-size layers and fitted Pearson-residual layers, each
    sorted by delta BIC (descending), and the layers that give every cell the same library size, in the
    order of display_names."""
    layers = set(rows["layer"])
    if layers != set(METHOD_KEYS):
        sys.exit(f"{rows['run'].iloc[0]}: layers {sorted(layers)} differ from the eleven of display_names")
    status = rows["fit_status"].astype(str)
    fitted = rows[status == "fitted"]
    lib = fitted[fitted["response_class"] == "library_size"].sort_values("delta_bic", ascending=False)
    res = fitted[fitted["response_class"] == "pearson_residual"].sort_values("delta_bic", ascending=False)
    const = rows[status == "not_applicable_constant_library_size"].copy()
    const = const.iloc[np.argsort([METHOD_KEYS.index(k) for k in const["layer"]])]
    other = rows[~rows["layer"].isin(set(lib["layer"]) | set(res["layer"]) | set(const["layer"]))]
    if len(other):
        sys.exit(f"{rows['run'].iloc[0]}: layers without a fit or a constant library size: {list(other['layer'])}")
    return lib, const, res


def draw_bic(ax, rows, small=False, group_fontsize=None):
    """Horizontal bars of delta BIC, one row per normalization layer: the library-size group (fitted layers,
    then the grey rows of the layers with a constant library size) and the per-cell mean residual group. The
    names of the two groups are set at group_fontsize (5.8 pt, 5 pt in a small panel)."""
    lib, const, res = bic_rows(rows)
    fs_group = group_fontsize or (5.0 if small else 5.8)
    hs, bar_h = 1.1, 0.74                      # height of a group label row and of a bar, in rows
    ticks, labels, values, headers, bands = [], [], [], [], []
    top = 0.0
    headers.append((top, "Library size"))
    y = top + hs + 0.5
    for _, r in lib.iterrows():
        ticks.append(y); labels.append(method_name(r["layer"])); values.append(r["delta_bic"]); y += 1
    for _, r in const.iterrows():
        ticks.append(y); labels.append(method_name(r["layer"])); bands.append(y); y += 1
    rule_y = y - 0.5
    headers.append((rule_y, "Per-cell mean residual"))
    y = rule_y + hs + 0.5
    for _, r in res.iterrows():
        ticks.append(y); labels.append(method_name(r["layer"])); values.append(r["delta_bic"]); y += 1
    bar_y = [t for t in ticks if t not in bands]
    values = np.asarray(values, dtype=float)
    colors = np.where(values >= 10, BAR_STRONG, BAR_WEAK)
    ax.barh(bar_y, values, height=bar_h, color=colors, edgecolor="none", zorder=3)
    for yy in bands:
        ax.axhspan(yy - 0.43, yy + 0.43, color=NO_VARIABILITY, lw=0, zorder=1)
    ax.set_xlim(min(values.min(), 0), max(values.max(), 12) * 1.05)
    ax.axhline(rule_y, color=RULE, lw=0.4, zorder=2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.45, top - 0.05)
    # group label: from capital height to descender, centred between the rule above it and the top of the first
    # bar below it
    pts_per_row = ax.get_position().height * ax.figure.get_figheight() * 72 / (y - 0.45 - (top - 0.05))
    cap_rows, descent_rows = 0.716 * fs_group / pts_per_row, 0.21 * fs_group / pts_per_row
    first_bar_top = hs + 0.5 - bar_h / 2
    for yy, text in headers:
        ax.text(0.015, yy + (first_bar_top + cap_rows - descent_rows) / 2, text, transform=ax.get_yaxis_transform(), ha="left", va="baseline",
                fontsize=fs_group, color=MUTED, style="italic", zorder=4)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_thousands))
    ax.xaxis.set_major_locator(mticker.MaxNLocator(4 if small else 5))
    ax.grid(axis="x", lw=0.25, color="#D5D5D5", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    out = pd.concat([lib.assign(group="library size", shown_as="bar"),
                     const.assign(group="library size", shown_as="grey band (no variability between FOVs)"),
                     res.assign(group="per-cell mean residual", shown_as="bar")])
    out["row"] = np.arange(1, len(out) + 1)
    out["fit_status"] = out["fit_status"].replace({"not_applicable_constant_library_size": "constant_library_size"})
    return out[["run", "slide", "platform", "row", "layer", "method", "group", "shown_as", "response_class", "fit_status",
                "delta_bic", "lrt_statistic", "lrt_pvalue", "n_cells", "n_fov"]]


def band_key(fig, x, y, loc, fontsize=6):
    """Key of the grey band, placed in figure coordinates."""
    handle = Patch(facecolor=NO_VARIABILITY, edgecolor="none", label=NO_VARIABILITY_LABEL)
    fig.legend(handles=[handle], loc=loc, bbox_to_anchor=(x, y), frameon=False, fontsize=fontsize, handlelength=1.6,
               handleheight=0.9, handletextpad=0.5, borderaxespad=0, borderpad=0)


# ---------------------------------------------------------------------------------------------
# Random intercept along the FOV index (Figure 2C, 2F, 2I and Supplementary Fig. 9)
# ---------------------------------------------------------------------------------------------
def drift_fit(sub):
    """Least-squares line of the random intercept on the FOV index of one run, with its 95% band. The row of
    the fit holds the slope per FOV on the natural-log scale of the intercept (slope_per_fov) and in percent
    per FOV (slope_pct_per_fov), the value that the panel prints with two significant digits."""
    sub = fov_index_of(sub)
    x, y = sub["fov_index"].to_numpy(float), sub["random_intercept"].to_numpy(float)
    fit = sp_stats.linregress(x, y)
    n = len(x)
    grid = np.linspace(x.min(), x.max(), 200)
    line = fit.slope * grid + fit.intercept
    resid_sd = np.sqrt(np.sum((y - (fit.slope * x + fit.intercept)) ** 2) / (n - 2))
    se = resid_sd * np.sqrt(1 / n + (grid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    t = sp_stats.t.ppf(0.975, n - 2)
    row = dict(run=sub["run"].iloc[0], slide=sub["slide"].iloc[0], platform=sub["platform"].iloc[0], n_fov=n,
               slope_per_fov=fit.slope, slope_pct_per_fov=slope_percent(fit.slope), slope_se=fit.stderr, pearson_r=fit.rvalue,
               p_unadjusted=fit.pvalue)
    return sub, x, y, grid, line, line - t * se, line + t * se, row


def drift_q_by_run(tables):
    """Benjamini-Hochberg adjusted P value of the drift test of each slide, across the slides of the tables
    (drift_q_bh of fov_drift.csv, raw counts), by run. The values must agree to 1e-6 relative with the
    Benjamini-Hochberg adjustment of the P values of the lines fitted here."""
    intercepts, drift = tables["random_intercepts"], tables["fov_drift"]
    runs = slide_runs(tables["batch_effect_summary"])
    raw = intercepts[intercepts["layer"] == "none"]
    q = drift[drift["layer"] == "none"].drop_duplicates("run").set_index("run")["drift_q_bh"].reindex(runs).to_numpy(float)
    if not np.isfinite(q).all():
        sys.exit(f"fov_drift.csv: drift_q_bh missing for {[r for r, v in zip(runs, q) if not np.isfinite(v)]}")
    p = np.array([drift_fit(raw[raw["run"] == run])[-1]["p_unadjusted"] for run in runs])
    own = sp_stats.false_discovery_control(p, method="bh")
    if not np.allclose(own, q, rtol=1e-6, atol=0):
        worst = int(np.argmax(np.abs(own - q) / q))
        sys.exit(f"drift_q_bh differs from the Benjamini-Hochberg adjustment of the {len(runs)} fitted P values "
                 f"({runs[worst]}: {q[worst]} against {own[worst]})")
    return dict(zip(runs, q))


def place_statistics(ax, slope, p, fontsize, x, y, grid, band_lo, band_hi, marker_radius=0.0, adjusted=False, small_size=5.0):
    """Slope (given per FOV on the scale of the intercept, printed in percent per FOV) and P value in the first
    top corner of the axes (left, then right) whose box, widened by the marker radius plus 1 pt, covers no
    point, no part of the fitted line or its band and not the zero line; if neither is free, the top of the y
    axis is raised until one is. The box is measured with the label that is printed (P, or P with the
    subscript 'adj' when adjusted, the subscript and an exponent at small_size). Returns the printed text."""
    renderer = ax.figure.canvas.get_renderer()
    corners = [("left", "upper left"), ("right", "upper right")]
    pad = (marker_radius + 1.0) * ax.figure.dpi / 72

    def free(artist):
        box = artist.get_window_extent(renderer).padded(pad)
        (x0, y0), (x1, y1) = ax.transData.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
        if np.any((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)):
            return False
        sel = (grid >= x0) & (grid <= x1)
        if np.any(sel) and np.any((band_hi[sel] >= y0) & (band_lo[sel] <= y1)):
            return False
        return not (y0 <= 0 <= y1)

    for _ in range(25):
        for align, corner in corners:
            artist, printed = statistics_box(slope, p, fontsize, align, corner, adjusted=adjusted, small_size=small_size)
            ax.add_artist(artist)
            if free(artist):
                return printed
            artist.remove()
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.05 * (hi - lo))
    artist, printed = statistics_box(slope, p, fontsize, "left", "upper left", adjusted=adjusted, small_size=small_size)
    ax.add_artist(artist)
    return printed


def draw_drift(ax, sub, small=False, q=None, vector=False, small_size=5.0):
    """FOV random intercepts on the FOV index, labelled as relative bias in percent, with the least-squares
    line, its 95% band and, in a free corner, the slope of the line in percent per FOV and the P value of its
    two-sided t test: the Benjamini-Hochberg adjusted P value q across the slides when q is given (labelled P
    with the subscript 'adj'), the P value of the single test otherwise (labelled P). The points of a slide
    with more than 600 FOVs are drawn as one raster layer, unless vector is set."""
    sub, x, y, grid, line, band_lo, band_hi, row = drift_fit(sub)
    n = len(x)
    ax.axhline(0, color=RULE, lw=0.6, ls=(0, (2, 2)), zorder=0)
    dense = n > 600
    size = (1.6 if dense else 5) if small else (3 if dense else 9)
    ax.scatter(x, y, s=size, color=POINT, alpha=0.5 if dense else 0.75, edgecolors="none", rasterized=dense and not vector, zorder=2)
    ax.fill_between(grid, band_lo, band_hi, color=FIT, alpha=0.14, edgecolor="none", zorder=3)
    ax.plot(grid, line, color=FIT, lw=1.0, zorder=4)
    pad_x, span = 0.04 * (x.max() - x.min()), max(y.max() - y.min(), 1e-6)
    ax.set_xlim(x.min() - pad_x, x.max() + pad_x)
    ax.set_ylim(y.min() - 0.10 * span, y.max() + 0.10 * span)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(4, integer=True))
    adjusted = q is not None
    printed = place_statistics(ax, row["slope_per_fov"], q if adjusted else row["p_unadjusted"], 5.5 if small else 6, x, y, grid,
                               band_lo, band_hi, marker_radius=np.sqrt(size) / 2, adjusted=adjusted, small_size=small_size)
    lo, hi = ax.get_ylim()
    ticks, labels = percent_ticks(lo, hi, nbins=5)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.grid(axis="y", lw=0.25, color="#D9D9D9", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    points = sub[["run", "slide", "platform", "fov", "fov_index", "random_intercept", "n_cells"]].copy()
    points["relative_bias_pct"] = 100 * np.expm1(points["random_intercept"])
    points["p_unadjusted"] = row["p_unadjusted"]
    points["q_benjamini_hochberg"] = q if adjusted else np.nan
    row["printed_in_panel"] = printed
    return points, row


# ---------------------------------------------------------------------------------------------
# Delta BIC of every slide and distribution of the end-to-end bias shift (Figure 2J and 2K)
# ---------------------------------------------------------------------------------------------
def draw_slide_bic(ax, summary, group_weight="bold"):
    """Bars of delta BIC on raw counts, one per slide in the order of Figure 1C, in the colour of the platform,
    with the platform names above the groups. Returns the plotted values."""
    raw = summary[summary["layer"] == "none"].sort_values("run_order").reset_index(drop=True)
    x = np.arange(len(raw))
    ax.bar(x, raw["delta_bic"], width=0.6, color=[PLATFORM_COLORS[p] for p in raw["platform"]], edgecolor="none", zorder=3)
    vals = raw["delta_bic"].to_numpy(float)
    if vals.max() / max(vals.min(), 1) > 100:
        ax.set_yscale("symlog", linthresh=1000, linscale=0.6)
        ax.yaxis.set_major_locator(mticker.FixedLocator([0, 1e3, 1e4, 1e5, 1e6]))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(0, vals.max() * 3.2)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_thousands))
    ax.set_ylabel("ΔBIC", labelpad=3)
    ax.set_xticks(x)
    ax.set_xticklabels(raw["slide"], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(raw) - 0.4)
    ax.grid(axis="y", lw=0.25, color="#D0D0D0", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    group_labels(ax, x, raw["platform"].to_numpy(), fontweight=group_weight)
    return raw[["run", "slide", "platform", "layer", "method", "delta_bic", "bic_no_fov", "bic_melm", "lrt_statistic",
                "lrt_pvalue", "n_cells", "n_fov"]]


def draw_shift_distribution(ax, drift, lw=1.3):
    """Cumulative distribution of the end-to-end FOV bias shift on raw counts, one step line per platform with
    a marker at every slide, the median of each platform as a filled marker just below the x axis line, and
    the key of the platforms. Returns the plotted values."""
    fig = ax.figure
    shift = drift[drift["layer"] == "none"][["run", "slide", "platform", "n_fovs", "slope_intercept_vs_index",
                                             "bias_shift_pct", "p_intercept_vs_index", "drift_q_bh"]].copy()
    rows = []
    for platform in PLATFORMS:
        v = np.sort(shift.loc[shift["platform"] == platform, "bias_shift_pct"].to_numpy(float))
        frac = np.arange(1, len(v) + 1) / len(v)
        ax.step(np.r_[v[0], v], np.r_[0, frac], where="post", lw=lw, color=PLATFORM_COLORS[platform], ls=PLATFORM_LINES[platform],
                zorder=3)
        ax.plot(v, frac, ls="none", marker=PLATFORM_MARKERS[platform], ms=3.2, mfc="white", mec=PLATFORM_COLORS[platform],
                mew=0.8, zorder=4)
        # median: a filled marker of the platform just below the x axis line, outside the data
        below = ax.get_xaxis_transform() + mtransforms.ScaledTranslation(0, -2.7 / 72, fig.dpi_scale_trans)
        ax.plot([np.median(v)], [0], transform=below, ls="none", marker=PLATFORM_MARKERS[platform], ms=3.4,
                color=PLATFORM_COLORS[platform], mec="none", clip_on=False, zorder=6)
        sub_rows = shift[shift["platform"] == platform].sort_values("bias_shift_pct").copy()
        sub_rows["cumulative_fraction"] = frac
        rows.append(sub_rows)
    ax.set_xlabel("End-to-end FOV bias shift (%)", labelpad=3)
    ax.set_ylabel("Cumulative fraction of slides", labelpad=3)
    ax.set_xlim(0, shift["bias_shift_pct"].max() * 1.06)
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.25))
    ax.tick_params(axis="x", pad=5.0)
    ax.grid(lw=0.25, color="#D8D8D8", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], color=PLATFORM_COLORS[p], ls=PLATFORM_LINES[p], lw=lw, marker=PLATFORM_MARKERS[p], ms=3.2,
                      mfc="white", mec=PLATFORM_COLORS[p], mew=0.8, label=p) for p in PLATFORMS]
    ax.legend(handles=handles, loc="lower right", frameon=False, handlelength=2.6, labelspacing=0.3, borderaxespad=0.6)
    return pd.concat(rows).rename(columns={"n_fovs": "n_fov", "slope_intercept_vs_index": "slope_per_fov",
                                           "bias_shift_pct": "end_to_end_bias_shift_pct",
                                           "p_intercept_vs_index": "p_unadjusted", "drift_q_bh": "q_benjamini_hochberg"})


# ---------------------------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------------------------
def figure2(w, tables, examples=EXAMPLES, mn_folder=None, sub="figure2", tag=""):
    folder = w.folder(sub)
    summary, intercepts, drift = tables["batch_effect_summary"], tables["random_intercepts"], tables["fov_drift"]
    raw_drift = drift[drift["layer"] == "none"].set_index("run")
    q = drift_q_by_run(tables)
    fits = []
    # B, E, H share one axes geometry (mm); the key of the grey band sits once, under the last of them
    bic_w, bic_h, bic_ax = 72, 58, (19.5, 9.9, 49.6, 42.8)       # left, bottom, width, height of the axes
    for i, (bic_letter, drift_letter, run) in enumerate(examples):
        last = i == len(examples) - 1 and not tag
        with mpl.rc_context(RC):
            extra = 5.0 if last else 0.0
            fig = plt.figure(figsize=(bic_w * MM, (bic_h + extra) * MM))
            left, bottom, width, height = bic_ax
            ax = fig.add_axes([left / bic_w, (bottom + extra) / (bic_h + extra), width / bic_w, height / (bic_h + extra)])
            data = draw_bic(ax, summary[summary["run"] == run])
            facet_label(ax, run, fontsize=7)
            ax.set_xlabel("ΔBIC", labelpad=3)
            if last:
                band_key(fig, (left + width / 2) / bic_w, 0.6 / (bic_h + extra), "lower center")
            w.figure(fig, folder, f"figure2{bic_letter}{tag}")
            w.table(data, folder, f"figure2{bic_letter}{tag}_source_data.csv")
            fig = plt.figure(figsize=(49 * MM, 45 * MM))
            ax = fig.add_axes([0.25, 0.21, 0.71, 0.66])
            points, row = draw_drift(ax, intercepts[(intercepts["run"] == run) & (intercepts["layer"] == "none")], q=q[run])
            facet_label(ax, run, fontsize=7)
            ax.set_xlabel("FOV index", labelpad=3)
            ax.set_ylabel("Relative FOV bias (%)", labelpad=3)
            w.figure(fig, folder, f"figure2{drift_letter}{tag}")
            row.update(panel=drift_letter, q_benjamini_hochberg=q[run], end_to_end_bias_shift_pct=raw_drift.loc[run, "bias_shift_pct"])
            fits.append(row)
            w.table(points, folder, f"figure2{drift_letter}{tag}_source_data.csv")
    w.table(pd.DataFrame(fits), folder, f"figure2CFI{tag}_fit.csv")
    if tag:
        return
    # J: delta BIC on raw counts, every slide, grouped by platform in the order of Figure 1C
    with mpl.rc_context(RC):
        fig = plt.figure(figsize=(117 * MM, 62 * MM))
        ax = fig.add_axes([0.105, 0.36, 0.88, 0.62])
        data = draw_slide_bic(ax, summary)
        w.figure(fig, folder, "figure2J")
    w.table(data, folder, "figure2J_source_data.csv")
    # K: cumulative distribution of the end-to-end FOV bias shift per platform
    with mpl.rc_context(RC):
        fig = plt.figure(figsize=(89 * MM, 55 * MM))
        ax = fig.add_axes([0.15, 0.18, 0.82, 0.79])
        data = draw_shift_distribution(ax, drift)
        w.figure(fig, folder, "figure2K")
    w.table(data, folder, "figure2K_source_data.csv")
    # M and N: copied
    if mn_folder:
        for name in sorted(os.listdir(mn_folder)):
            if name.startswith("figure2") and name.rsplit(".", 1)[-1] in ("svg", "pdf", "png", "csv"):
                target = os.path.join(folder, name)
                if not os.path.exists(target):
                    shutil.copy2(os.path.join(mn_folder, name), target)
                w.written.append(target)


# ---------------------------------------------------------------------------------------------
# Supplementary Fig. 8 and 9: one panel per slide, in the order of Figure 1C
# ---------------------------------------------------------------------------------------------
def slide_grid(n, ncols=3, width=180, row_height=34.5, top=0.985, bottom=0.03, left=0.085, right=0.985, hspace=0.62, wspace=0.42,
               height=None):
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(width * MM, (height or nrows * row_height) * MM))
    gs = GridSpec(nrows, ncols, figure=fig, hspace=hspace, wspace=wspace, top=top, bottom=bottom, left=left, right=right)
    return fig, [fig.add_subplot(gs[i // ncols, i % ncols]) for i in range(n)], nrows


def label_column_start(ax):
    """Left end of the y tick labels of the axes, in axes fraction."""
    renderer = ax.figure.canvas.get_renderer()
    box = ax.get_window_extent(renderer)
    left = min(t.get_window_extent(renderer).x0 for t in ax.get_yticklabels() if t.get_text())
    return (left - box.x0) / box.width


def slide_runs(summary):
    return list(summary.sort_values("run_order")["run"].unique())


def supp_figure8(w, tables):
    folder = w.folder("supp-figure8")
    summary = tables["batch_effect_summary"]
    runs = slide_runs(summary)
    data = []
    with mpl.rc_context({**RC, "xtick.labelsize": 5.5, "ytick.labelsize": 5.2}):
        fig, axes, nrows = slide_grid(len(runs), ncols=4, height=215, left=0.098, wspace=0.6, hspace=0.36, top=0.957, bottom=0.04)
        for i, (ax, run) in enumerate(zip(axes, runs)):
            data.append(draw_bic(ax, summary[summary["run"] == run], small=True))
            # the slide name starts at the method labels
            facet_label(ax, run, fontsize=6.5, offset=2.0, x=label_column_start(ax))
            if i >= len(runs) - 4:
                ax.set_xlabel("ΔBIC", fontsize=6, labelpad=1.5)
        band_key(fig, 0.5, 0.993, "upper center", fontsize=6)
        w.figure(fig, folder, "supp_figure8")
    w.table(pd.concat(data), folder, "supp_figure8_source_data.csv")


def supp_figure9(w, tables):
    summary, intercepts, drift = tables["batch_effect_summary"], tables["random_intercepts"], tables["fov_drift"]
    raw = intercepts[intercepts["layer"] == "none"]
    raw_drift = drift[drift["layer"] == "none"].set_index("run")
    q = drift_q_by_run(tables)
    runs = slide_runs(summary)
    folder = w.folder("supp-figure9")
    points, fits = [], []
    with mpl.rc_context({**RC, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5}):
        fig, axes, nrows = slide_grid(len(runs), ncols=4, height=210, left=0.07, hspace=0.5, wspace=0.3, top=0.975, bottom=0.04)
        for i, (ax, run) in enumerate(zip(axes, runs)):
            p, row = draw_drift(ax, raw[raw["run"] == run], small=True, q=q[run])
            facet_label(ax, run, fontsize=6.5, offset=2.0)
            row.update(q_benjamini_hochberg=q[run], end_to_end_bias_shift_pct=raw_drift.loc[run, "bias_shift_pct"])
            points.append(p); fits.append(row)
            if i % 4 == 0:
                ax.set_ylabel("Relative FOV bias (%)", fontsize=6, labelpad=2)
            if i >= len(runs) - 4:
                ax.set_xlabel("FOV index", fontsize=6, labelpad=1.5)
        fig.align_ylabels([ax for i, ax in enumerate(axes) if i % 4 == 0])
        w.figure(fig, folder, "supp_figure9")
    w.table(pd.concat(points), folder, "supp_figure9_source_data.csv")
    w.table(pd.DataFrame(fits), folder, "supp_figure9_fit.csv")


# ---------------------------------------------------------------------------------------------
# Supplementary Fig. 14, panels e to g
# ---------------------------------------------------------------------------------------------
def panel_14e(ax, sims):
    """Detection rate of the drift test (p < 0.05, raw counts) against the number of FOVs of the simulated
    slides, in bins of the FOV count with similar numbers of simulations."""
    sims = sims[(sims["status"] == "refitted") & sims["has_summary_simstudy"].astype(str).str.lower().isin(["true", "1"])].copy()
    sims["detected"] = sims["drift_pearson_p"] < 0.05
    edges = np.unique(np.round(np.percentile(sims.loc[sims["condition"] == "degraded", "n_fov"], np.linspace(0, 100, 8))))
    sims["bin"] = pd.cut(sims["n_fov"], bins=edges, include_lowest=True)
    rows = []
    for condition, color, marker, ls, label in (("degraded", SIM_DEGRADED, "o", "-", "15% degradation"),
                                                ("raw", SIM_RAW, "s", (0, (4, 1.5)), "No degradation")):
        g = sims[sims["condition"] == condition].groupby("bin", observed=True).agg(
            n=("detected", "size"), n_detected=("detected", "sum"), mean_n_fov=("n_fov", "mean"),
            min_n_fov=("n_fov", "min"), max_n_fov=("n_fov", "max")).reset_index()
        g["detection_rate"] = g["n_detected"] / g["n"]
        ci = np.array([wilson(k, n) for k, n in zip(g["n_detected"], g["n"])])
        g["wilson95_lower"], g["wilson95_upper"] = ci[:, 0], ci[:, 1]
        ax.errorbar(g["mean_n_fov"], g["detection_rate"], yerr=bars(ci[:, 0], g["detection_rate"], ci[:, 1]),
                    color=color, marker=marker, ms=3.2, lw=1.0, ls=ls, elinewidth=0.6, capsize=1.3, capthick=0.6, label=label, zorder=3)
        rows.append(g.assign(condition=condition).drop(columns="bin"))
    ax.axhline(0.80, color="#888888", ls=":", lw=0.6, zorder=1)
    ax.axhline(0.05, color="#888888", ls=":", lw=0.6, zorder=1)
    ax.set_xlabel("Number of FOVs", labelpad=3)
    ax.set_ylabel("Detection rate of the drift test", labelpad=3)
    ax.set_ylim(-0.03, 1.06)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_yticks([0, 0.25, 0.5, 0.8, 1.0])
    ax.legend(loc="center right", frameon=False, handlelength=2.4, labelspacing=0.3, borderaxespad=0.4)
    return pd.concat(rows)[["condition", "min_n_fov", "max_n_fov", "mean_n_fov", "n", "n_detected", "detection_rate",
                            "wilson95_lower", "wilson95_upper"]]


def panel_14f(ax, drift, tma):
    raw = drift[drift["layer"] == "none"].copy()
    raw["abs_slope"] = raw["slope_intercept_vs_index"].abs()
    raw["significant"] = raw["drift_q_bh"] < 0.05
    scale = 1e3
    for platform in PLATFORMS:
        g = raw[raw["platform"] == platform]
        ax.scatter(g["n_fovs"], g["abs_slope"] * scale, s=16, marker=PLATFORM_MARKERS[platform], color=PLATFORM_COLORS[platform],
                   edgecolors="none", zorder=3, label=platform)
    sig = raw[raw["significant"]]
    ax.scatter(sig["n_fovs"], sig["abs_slope"] * scale, s=42, marker="o", facecolors="none", edgecolors="black", linewidths=0.6, zorder=4,
               label="q < 0.05")
    t = tma[tma["layer"] == "none"].iloc[0]
    n_cores = int(t["n_fov"])
    half = sp_stats.t.ppf(0.975, n_cores - 2) * t["drift_slope_se"]
    lo, hi = max(0.0, abs(t["drift_slope"]) - half), abs(t["drift_slope"]) + half
    ax.errorbar([n_cores], [abs(t["drift_slope"]) * scale], yerr=bars([lo], [abs(t["drift_slope"])], [hi], scale),
                color=TMA_COLOR, marker="D", ms=5, mec="black", mew=0.5, elinewidth=0.9, capsize=2, capthick=0.9, ls="none", zorder=5,
                label=TMA_LABEL)
    ax.set_xlabel("Number of FOVs", labelpad=3)
    ax.set_ylabel(r"|Drift slope| per FOV ($\times10^{-3}$)", labelpad=3, fontsize=SUPERSCRIPT_LABEL)
    # markers at zero stay whole: the axis starts below zero and its line from zero
    top = ax.get_ylim()[1]
    ax.set_ylim(-0.06 * top, top)
    ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= top])
    ax.spines["left"].set_bounds(0, top)
    ax.legend(loc="upper right", frameon=False, handletextpad=0.3, labelspacing=0.35, borderaxespad=0.3)
    out = raw.sort_values("run_order")[["run", "slide", "platform", "n_fovs", "slope_intercept_vs_index", "se_intercept_vs_index",
                                        "abs_slope", "p_intercept_vs_index", "drift_q_bh", "significant"]].rename(
        columns={"n_fovs": "n_fov", "slope_intercept_vs_index": "slope_per_fov", "se_intercept_vs_index": "slope_se",
                 "p_intercept_vs_index": "p_unadjusted", "drift_q_bh": "q_benjamini_hochberg"})
    out["ci95_lower_abs_slope"], out["ci95_upper_abs_slope"] = np.nan, np.nan
    tma_row = dict(run=TMA_LABEL, slide=TMA_LABEL, platform="CosMx", n_fov=n_cores, slope_per_fov=t["drift_slope"],
                   slope_se=t["drift_slope_se"], abs_slope=abs(t["drift_slope"]), p_unadjusted=t["drift_pearson_p"],
                   q_benjamini_hochberg=np.nan, significant=False, ci95_lower_abs_slope=lo, ci95_upper_abs_slope=hi)
    return pd.concat([out, pd.DataFrame([tma_row])], ignore_index=True)


def panel_14g(ax, curve, marks, size_corrected=False, percent=False, key_fontsize=5.5, curve_lw=1.2):
    """Power curve of the TMA drift test: detection rate with Wilson 95% intervals against the simulated slope
    per core, with a vertical line at each slope of marks. The slope axis is on the natural-log scale of the
    core intercept in units of 0.01, or, with percent, the relative change from one core to the next,
    100 (exp(slope) - 1) percent per core, for the simulated slopes and for the marked slopes alike."""
    c = curve[(curve["axis"] == "rank") & (curve["response"] == "u_j")].sort_values("slope")

    def on_axis(slope):
        return slope_percent(slope) if percent else slope * 1e2

    x = on_axis(c["slope"])
    x_end = on_axis(c["slope"].max()) * 1.03
    ax.errorbar(x, c["detection_rate"], yerr=bars(c["wilson_lower"], c["detection_rate"], c["wilson_upper"]),
                color=TMA_COLOR, marker="o", ms=3.2, lw=curve_lw, elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=4)
    handles = []
    if size_corrected:
        ax.errorbar(x, c["detection_rate_size_corrected"],
                    yerr=bars(c["wilson_lower_size_corrected"], c["detection_rate_size_corrected"], c["wilson_upper_size_corrected"]),
                    color="#444444", marker="s", ms=2.8, mfc="white", lw=0.9, ls=(0, (4, 1.5)), elinewidth=0.6, capsize=1.3, capthick=0.6,
                    zorder=3)
        handles += [Line2D([], [], color=TMA_COLOR, marker="o", ms=3.2, lw=curve_lw, label="Test as applied"),
                    Line2D([], [], color="#444444", marker="s", ms=2.8, mfc="white", lw=0.9, ls=(0, (4, 1.5)), label="Size-corrected")]
    ax.hlines(0.80, -0.06, x_end, color="#888888", ls=":", lw=0.6, zorder=1)
    styles = [("tma", TMA_COLOR, (0, (1, 1)), "TMA slope"), ("median", "#555555", (0, (4, 1.5)), "Benchmark median"),
              ("largest", "#555555", (0, (4, 1.2, 1, 1.2)), "Benchmark largest"), ("mde", "#111111", "-", "80% power")]
    for key, color, ls, label in styles:
        ax.vlines(on_axis(marks[key]), -0.03, 1.0, color=color, ls=ls, lw=0.8, zorder=2)
        handles.append(Line2D([], [], color=color, ls=ls, lw=0.8, label=label))
    if percent:
        ax.set_xlabel(POWER_PERCENT_LABEL, labelpad=3)
    else:
        ax.set_xlabel(r"Simulated |drift slope| per core ($\times10^{-2}$)", labelpad=3, fontsize=SUPERSCRIPT_LABEL)
    ax.set_ylabel("Detection rate of the drift test", labelpad=3)
    ax.set_xlim(-0.06, x_end)
    ax.set_ylim(-0.03, 1.27)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_yticks([0, 0.25, 0.5, 0.8, 1.0])
    ax.spines["left"].set_bounds(-0.03, 1.0)
    ax.legend(handles=handles, loc="upper left", ncol=2, frameon=False, handlelength=1.8, handletextpad=0.4, columnspacing=0.8,
              labelspacing=0.25, borderaxespad=0.1, fontsize=key_fontsize)
    cols = ["slope", "slope_label", "slope_over_median", "slope_over_largest", "n_total", "n_failed", "n_detected", "detection_rate",
            "wilson_lower", "wilson_upper"]
    if size_corrected:
        cols += ["null_critical_abs_t", "n_detected_size_corrected", "detection_rate_size_corrected", "wilson_lower_size_corrected",
                 "wilson_upper_size_corrected"]
    return c[cols]


def supp_figure14(w, tables, tma, power, simulations):
    folder = w.folder("supp-figure14")
    curve = pd.read_csv(os.path.join(power, "power_curve.csv"))
    summary = json.load(open(os.path.join(power, "power_summary.json")))
    t = tma["batch_effect_summary"]
    t = t[t["layer"] == "none"].iloc[0]
    marks = dict(tma=abs(t["drift_slope"]), median=summary["benchmark_median_abs_slope"], largest=summary["benchmark_largest_abs_slope"],
                 mde=summary["minimum_detectable_slope_80"]["slope"])
    sims = pd.read_csv(simulations, low_memory=False)
    with mpl.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 54 * MM))
        data_e = panel_14e(axes[0], sims)
        data_f = panel_14f(axes[1], tables["fov_drift"], tma["batch_effect_summary"])
        data_g = panel_14g(axes[2], curve, marks)
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.93, wspace=0.42)
        for ax, letter in zip(axes, "efg"):
            panel_letter(ax, letter, -0.30, y=1.0, offset=1.0)
        w.figure(fig, folder, "supp_figure14EFG")
        for letter, draw in (("E", lambda a: panel_14e(a, sims)), ("F", lambda a: panel_14f(a, tables["fov_drift"], tma["batch_effect_summary"])),
                             ("G", lambda a: panel_14g(a, curve, marks))):
            fig, ax = plt.subplots(figsize=(62 * MM, 54 * MM))
            draw(ax)
            fig.subplots_adjust(left=0.2, right=0.96, bottom=0.18, top=0.95)
            w.figure(fig, folder, f"supp_figure14{letter}")
        extra = w.folder("supp-figure14", "extra")
        fig, ax = plt.subplots(figsize=(62 * MM, 54 * MM))
        data_g2 = panel_14g(ax, curve, dict(marks, mde=summary["minimum_detectable_slope_80"]["slope"]), size_corrected=True)
        fig.subplots_adjust(left=0.2, right=0.96, bottom=0.18, top=0.95)
        w.figure(fig, extra, "supp_figure14G_with_size_corrected_curve")
    w.table(data_e, folder, "supp_figure14E_source_data.csv")
    w.table(data_f, folder, "supp_figure14F_source_data.csv")
    w.table(data_g, folder, "supp_figure14G_source_data.csv")
    w.table(pd.DataFrame([dict(mark=k, slope_per_core=v) for k, v in marks.items()]), folder, "supp_figure14G_source_data_marks.csv")
    w.table(data_g2, extra, "supp_figure14G_with_size_corrected_curve_source_data.csv")


# ---------------------------------------------------------------------------------------------
# Figure 5: the power curve of Supplementary Fig. 14 g alone
# ---------------------------------------------------------------------------------------------
POWER_PANEL_MM = (50.0, 44.0, 52.0)     # canvas: width, height, largest height with the key under the axis label
POWER_AXES_MM = (11.5, 8.7, 1.5, 0.7)   # margins of the axes on the canvas: left, bottom, right, top
POWER_KEY_PLACES = ("auto", "inside", "below")


def power_inputs(tma, power):
    """Power curve of the TMA drift test and the slopes marked on it: the slope of the TMA, the median and
    the largest slope of the benchmark slides and the smallest slope detected with 80% power."""
    curve = pd.read_csv(os.path.join(power, "power_curve.csv"))
    with open(os.path.join(power, "power_summary.json")) as fh:
        summary = json.load(fh)
    t = tma["batch_effect_summary"]
    t = t[t["layer"] == "none"].iloc[0]
    marks = dict(tma=abs(t["drift_slope"]), median=summary["benchmark_median_abs_slope"], largest=summary["benchmark_largest_abs_slope"],
                 mde=summary["minimum_detectable_slope_80"]["slope"])
    return curve, marks


def split_power_of_ten(label):
    """Parts of an axis label with a mathtext factor, 'text ($\\times10^{e}$)': the text up to and with the
    base, the exponent with a minus sign (U+2212) and the text after the factor. A label without the factor
    is returned whole, with two empty parts."""
    head, mark, tail = label.partition(r"$\times10^{")
    exponent, close, rest = tail.partition("}$")
    if not (mark and close):
        return label, "", ""
    return head + "×10", exponent.replace("-", "−"), rest


def exponent_label(fig, parts, x, y, loc, fontsize=7.0, exponent_size=5.0, color=INK):
    """Label 'text x 10^e text' as one row of text boxes, anchored at (x, y) inches of the figure by the
    edge or corner named in loc. The exponent is set at exponent_size and raised by hand, so that no text is
    smaller than 5 pt; the boxes are moved together by the side bearings of the glyphs."""
    before, exponent, after = parts
    props = dict(fontsize=fontsize, color=color)
    row = [TextArea(before, textprops=props)]
    if exponent:
        lift = DrawingArea(0, 0.40 * fontsize)
        row.append(VPacker(children=[TextArea(exponent, textprops=dict(props, fontsize=exponent_size)), lift], align="left", pad=0, sep=0))
    if after:
        row.append(TextArea(after, textprops=props))
    box = AnchoredOffsetbox(loc=loc, child=HPacker(children=row, align="bottom", pad=0, sep=-0.35), pad=0, borderpad=0, frameon=False,
                            bbox_to_anchor=(x, y), bbox_transform=fig.dpi_scale_trans)
    fig.add_artist(box)
    return box


def inside_canvas(fig, box, edge=0.3):
    """True if a box in display units lies edge mm or more inside the canvas."""
    canvas = fig.bbox.padded(-edge * MM * fig.dpi)
    return canvas.x0 <= box.x0 and box.x1 <= canvas.x1 and canvas.y0 <= box.y0 and box.y1 <= canvas.y1


def key_is_clear(ax, key, pad=1.0):
    """True if the box of the key lies inside the canvas and, widened by pad points, touches no line, error
    bar, marker or axis line of the axes."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    box = key.get_window_extent(renderer)
    if not inside_canvas(fig, box):
        return False
    box = box.padded(pad * fig.dpi / 72)
    for line in ax.lines:
        path = line.get_transform().transform_path(line.get_path())
        if line.get_linestyle() != "None" and path.intersects_bbox(box, filled=False):
            return False
        reach = box.padded(line.get_markersize() / 2 * fig.dpi / 72)
        if line.get_marker() not in ("None", "", " ", None) and reach.count_contains(path.vertices):
            return False
    for collection in ax.collections:
        transform = collection.get_transform()
        if any(transform.transform_path(path).intersects_bbox(box, filled=False) for path in collection.get_paths()):
            return False
    return not any(spine.get_visible() and spine.get_window_extent(renderer).overlaps(box) for spine in ax.spines.values())


def power_panel(curve, marks, size=POWER_PANEL_MM, key="auto"):
    """The power curve of panel_14g alone on a canvas of size[0] by size[1] mm, with a tick at every unit of
    the x axis and the x-axis label at the size of the y-axis label, its exponent at 5 pt.

    The key takes the names, the line styles and the spacing of the key that panel_14g draws. It stays above
    the curve, in two columns, if its box lies inside the canvas and touches no line, error bar or marker:
    first with the entries in their order, then with the entries sorted by length, so that the two short
    names share a column. Otherwise the key is set in two columns under the x-axis label: the canvas grows
    downwards by the height of the key, to size[2] mm at most, the axes keep their size and their place from
    the top, and the y axis ends as far above 100% as it starts below 0%. key names one of the two places
    ("inside", "below") or leaves the choice to this rule ("auto").

    The x-axis label is centred under the axes; if it would leave the canvas there, it ends at the right end
    of the axes. The function stops if the key fits nowhere, if a text leaves the canvas or if two texts
    overlap. Returns the figure, the values that panel_14g returns and the place of the key."""
    width, height, max_height = size
    left, bottom, right, top = POWER_AXES_MM

    def place(extra=0.0):
        total = height + extra
        fig.set_size_inches(width * MM, total * MM)
        ax.set_position([left / width, (bottom + extra) / total, (width - left - right) / width, (height - bottom - top) / total])

    fig = plt.figure(figsize=(width * MM, height * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    def draw():
        fig.canvas.draw()
        return fig.canvas.get_renderer()

    place()
    data = panel_14g(ax, curve, marks)
    ax.set_xticks(np.arange(0, np.floor(ax.get_xlim()[1]) + 1))
    drawn = ax.get_legend()
    entries = list(zip(drawn.legend_handles, [text.get_text() for text in drawn.get_texts()]))
    style = dict(ncol=2, frameon=False, fontsize=drawn.get_texts()[0].get_fontsize(), handlelength=drawn.handlelength,
                 handletextpad=drawn.handletextpad, columnspacing=drawn.columnspacing, labelspacing=drawn.labelspacing)
    axes_pad = drawn.borderaxespad
    drawn.remove()
    orders = (entries, sorted(entries, key=lambda entry: len(entry[1])))
    placed = None
    if key in ("auto", "inside"):
        for order in orders:
            legend = ax.legend(*zip(*order), loc="upper left", borderaxespad=axes_pad, borderpad=0, **style)
            draw()
            if key_is_clear(ax, legend):
                placed = "inside"
                break
            legend.remove()
    if placed is None and key in ("auto", "below"):
        low = ax.get_ylim()[0]
        ax.set_ylim(low, 1.0 - low)
        under, over = 0.5, 0.5      # mm below the key and, at least, above it; the canvas grows in steps of 0.5 mm
        for order in orders:
            legend = fig.legend(*zip(*order), loc="lower center", bbox_to_anchor=(0.5, 0.0), borderaxespad=0, borderpad=0, **style)
            box = legend.get_window_extent(draw())
            extra = np.ceil(2 * (box.height / fig.dpi / MM + under + over)) / 2
            if box.width / fig.dpi / MM <= width - 0.6 and height + extra <= max_height:
                place(extra)
                legend.set_bbox_to_anchor((0.5, under / (height + extra)), transform=fig.transFigure)
                placed = "below"
                break
            legend.remove()
    if placed is None:
        sys.exit(f"power panel: no place for the key ({key}) on a canvas of {width:g} by {height:g} mm (at most {max_height:g} mm high)")
    # x-axis label: its upper edge at the label pad of the axis below the tick labels
    parts = split_power_of_ten(ax.get_xlabel())
    like = dict(fontsize=ax.yaxis.label.get_fontsize(), color=ax.yaxis.label.get_color())
    ax.set_xlabel("")
    renderer = draw()
    line_height = renderer.get_text_width_height_descent("lp", ax.yaxis.label.get_fontproperties(), ismath=False)[1]
    frame = ax.get_window_extent(renderer)
    ticks = min(t.get_window_extent(renderer).y0 for t in ax.get_xticklabels() if t.get_text())
    y = (ticks - line_height) / fig.dpi - ax.xaxis.labelpad / 72
    label = exponent_label(fig, parts, (frame.x0 + frame.x1) / 2 / fig.dpi, y, "lower center", **like)
    if not inside_canvas(fig, label.get_window_extent(draw())):
        label.remove()
        exponent_label(fig, parts, frame.x1 / fig.dpi, y, "lower right", **like)
    # every text inside the canvas, no two texts over each other
    renderer = draw()
    texts = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    outside = [text for text, box in texts if not inside_canvas(fig, box, edge=0.2)]
    if outside:
        sys.exit(f"power panel: text outside the canvas of {width:g} by {fig.get_size_inches()[1] / MM:.1f} mm: {outside}")
    shrunk = [(text, box.padded(-0.5 * fig.dpi / 72)) for text, box in texts]
    overlapping = [(a, b) for i, (a, box_a) in enumerate(shrunk) for b, box_b in shrunk[i + 1:] if box_a.overlaps(box_b)]
    if overlapping:
        sys.exit(f"power panel: texts over each other: {overlapping}")
    return fig, data, placed


def figure5_power(w, tma, power, size=POWER_PANEL_MM, key="auto"):
    """Panel g of Supplementary Fig. 14 as a panel of Figure 5: files figure5/figure5_power with the Source
    Data of the supplementary panel (the points of the curve and the slopes of the vertical lines)."""
    folder = w.folder("figure5")
    curve, marks = power_inputs(tma, power)
    with mpl.rc_context(RC):
        fig, data, placed = power_panel(curve, marks, size=size, key=key)
        height = fig.get_size_inches()[1] / MM
        w.figure(fig, folder, "figure5_power")
    w.table(data, folder, "figure5_power_source_data.csv")
    w.table(pd.DataFrame([dict(mark=k, slope_per_core=v) for k, v in marks.items()]), folder, "figure5_power_source_data_marks.csv")
    print(f"figure5_power: canvas {size[0]:g} by {height:.1f} mm, key {placed}", file=sys.stderr)


# ---------------------------------------------------------------------------------------------
# Panels of Figures 2 and 5 at their printed size (--only panels)
# ---------------------------------------------------------------------------------------------
PANEL_MM = {"2b": (54, 43), "2e": (54, 43), "2h": (54, 47), "2c": (52, 43), "2f": (52, 43), "2i": (52, 43),
            "2j": (118, 50), "2k": (78, 50), "5b": (52, 46), "5c": (52, 46)}       # page of each panel: width, height
PANEL_KINDS = {"2" + letter.lower(): (kind, run) for bic, drift, run in EXAMPLES for kind, letter in (("bic", bic), ("drift", drift))}
# Margins of the axes on the page, in mm: left, bottom, right, top. The panels of one kind share them, so that
# their axes have one size and one place measured from the top-left corner of the page.
PANEL_MARGINS_MM = {"bic": (19.5, 8.0, 2.0, 4.2), "drift": (11.6, 8.0, 2.0, 4.2), "2j": (11.6, 20.6, 1.5, 1.5),
                    "2k": (11.6, 9.0, 2.5, 1.6), "5b": (11.6, 8.0, 2.0, 1.6), "5c": (15.0, 8.0, 1.9, 1.6)}
PANEL_CORNER_MM = (4.5, 4.0)        # top-left corner of the page without ink (place of the panel letter): width, height
PANEL_TEXT_PT = (5.6, 7.5)          # smallest and largest text of a panel
PANEL_KEY_MM = 0.8                  # distance of a key under the x-axis label from the lower edge of the page
PANEL_DPI = 600                     # resolution at which the texts of a panel are measured to place them
PANEL_RC = {**RC, "font.sans-serif": ["Arial"], "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
            "savefig.transparent": True, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold"}
CORE_POINT, CORE_FIT = "#4C78A8", "#D55E00"
CORE_BIAS_TICKS = (-75, -50, 0, 100, 300)


def panel_axes(name, margins):
    """Figure of the printed size of a panel (PANEL_MM) with one axes placed by its margins in mm (left,
    bottom, right, top), without a page or an axes background. The figure has the resolution PANEL_DPI, at
    which the measured size of a text is close to its size in the vector files (at 100 dpi the box of a 6 pt
    line is about a point lower), so that a text placed by its measured box keeps its distances in them."""
    width, height = PANEL_MM[name]
    left, bottom, right, top = margins
    fig = plt.figure(figsize=(width * MM, height * MM), dpi=PANEL_DPI)
    ax = fig.add_axes([left / width, bottom / height, (width - left - right) / width, (height - bottom - top) / height])
    fig.patch.set_visible(False)
    ax.patch.set_visible(False)
    return fig, ax


def label_at(ax, x_mm=None, y_mm=None):
    """Centre line of the y-axis label x_mm from the left edge of the page, and of the x-axis label y_mm from
    its lower edge, whatever the width of the tick labels."""
    fig = ax.figure
    width, height = fig.get_size_inches() / MM
    box = ax.get_position()
    if x_mm is not None:
        ax.yaxis.label.set_verticalalignment("center")
        ax.yaxis.set_label_coords((x_mm / width - box.x0) / box.width, 0.5)
    if y_mm is not None:
        ax.xaxis.label.set_verticalalignment("center")
        ax.xaxis.set_label_coords(0.5, (y_mm / height - box.y0) / box.height)


def drawn_texts(fig):
    """Texts that the figure draws: every visible text with characters, without the labels of the ticks that
    lie outside the limits of their axis."""
    skipped = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            edge = 1e-9 * max(abs(lo), abs(hi), 1.0)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - edge <= tick.get_loc() <= hi + edge:
                    skipped.update((id(tick.label1), id(tick.label2)))
    return [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip() and id(t) not in skipped]


def panel_problems(fig, name):
    """Departures of a panel from its printed form, as a list of sentences: another page size, a page or axes
    background, a raster layer, ink in the top-left corner of the page, and a text outside the page, outside
    the range of text sizes, in bold or in a font other than Arial. The panel is examined as it is saved,
    under PANEL_RC."""
    width, height = PANEL_MM[name]
    problems = []
    size = fig.get_size_inches() / MM
    if not np.allclose(size, (width, height), atol=0.05):
        problems.append(f"page of {size[0]:.2f} by {size[1]:.2f} mm, not {width:g} by {height:g} mm")
    if any(patch.get_visible() and patch.get_facecolor()[3] > 0 for patch in [fig.patch, *[ax.patch for ax in fig.axes]]):
        problems.append("page or axes background")
    if any(artist.get_rasterized() for artist in fig.findobj()) or fig.findobj(mpl.image.AxesImage):
        problems.append("raster layer")
    with mpl.rc_context(PANEL_RC):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ink = np.asarray(fig.canvas.buffer_rgba())[..., 3]
        across, down = (int(np.ceil(v * MM * fig.dpi)) for v in PANEL_CORNER_MM)
        if ink[:down, :across].any():
            problems.append(f"ink in the top-left {PANEL_CORNER_MM[0]:g} by {PANEL_CORNER_MM[1]:g} mm of the page")
        for text in drawn_texts(fig):
            shown = repr(text.get_text())
            if not PANEL_TEXT_PT[0] - 1e-6 <= text.get_fontsize() <= PANEL_TEXT_PT[1] + 1e-6:
                problems.append(f"{shown} at {text.get_fontsize():g} pt")
            if text.get_fontweight() in ("bold", "heavy", "black", "semibold", "demibold") or (
                    isinstance(text.get_fontweight(), (int, float)) and text.get_fontweight() >= 600):
                problems.append(f"{shown} in bold")
            font = mpl.font_manager.get_font(mpl.font_manager.findfont(text.get_fontproperties()))
            if font.family_name != "Arial":
                problems.append(f"{shown} in {font.family_name}")
            if not inside_canvas(fig, text.get_window_extent(renderer), edge=0.2):
                problems.append(f"{shown} outside the page")
    return problems


def check_panel(fig, name):
    """Stops if the panel departs from its printed form (panel_problems)."""
    problems = panel_problems(fig, name)
    if problems:
        sys.exit(f"panel {name}: " + "; ".join(problems))


def bic_panel(name, run, summary):
    """Delta BIC per normalization of one slide (2b, 2e, 2h). The axes of the three panels have one size and
    one place measured from the top-left corner of the page; a page higher than that of 2b holds, in the strip
    added at the bottom, the key of the grey band under the x-axis label."""
    width, height = PANEL_MM[name]
    strip = height - PANEL_MM["2b"][1]
    left, bottom, right, top = PANEL_MARGINS_MM["bic"]
    fig, ax = panel_axes(name, (left, bottom + strip, right, top))
    data = draw_bic(ax, summary[summary["run"] == run], group_fontsize=6)
    facet_label(ax, run, fontsize=7)
    ax.set_xlabel("ΔBIC")
    label_at(ax, y_mm=strip + 1.9)
    if strip > 0:
        band_key(fig, (left + (width - left - right) / 2) / width, PANEL_KEY_MM / height, "lower center")
    return fig, data


def drift_panel(name, run, intercepts, q):
    """FOV bias against the FOV index of one slide (2c, 2f, 2i), with the slope in percent per FOV and the
    adjusted P value q; every point is drawn as a vector marker."""
    fig, ax = panel_axes(name, PANEL_MARGINS_MM["drift"])
    points, row = draw_drift(ax, intercepts[(intercepts["run"] == run) & (intercepts["layer"] == "none")], q=q, vector=True,
                             small_size=PANEL_TEXT_PT[0])
    facet_label(ax, run, fontsize=7)
    ax.set_xlabel("FOV index")
    ax.set_ylabel("Relative FOV bias (%)")
    label_at(ax, x_mm=2.0, y_mm=1.9)
    return fig, points, row


def slide_bic_panel(summary):
    """Delta BIC on raw counts of every slide (2j), with the platform names in regular weight."""
    fig, ax = panel_axes("2j", PANEL_MARGINS_MM["2j"])
    data = draw_slide_bic(ax, summary, group_weight="normal")
    label_at(ax, x_mm=2.0)
    return fig, data


def shift_panel(drift):
    """Cumulative distribution of the end-to-end FOV bias shift per platform (2k)."""
    fig, ax = panel_axes("2k", PANEL_MARGINS_MM["2k"])
    data = draw_shift_distribution(ax, drift, lw=1.0)
    label_at(ax, x_mm=2.0, y_mm=1.9)
    return fig, data


def draw_core_drift(ax, sub):
    """Core intercepts of the TMA on raw counts against the FOV index (the rank of the core along the FOV
    number, from 1), labelled as relative bias in percent, with the least-squares line, its 95% band and, in
    a free top corner, the slope of the line in percent per FOV, 100 (exp(slope) - 1), and the P value of its
    two-sided t test, which is one test and is labelled P. Returns the plotted values and the row of the
    fit."""
    sub = sub.sort_values("fov").copy()
    sub["fov_index"] = np.arange(1, len(sub) + 1, dtype=float)
    sub, x, y, grid, line, band_lo, band_hi, fit = drift_fit(sub)
    n, size = len(x), 9
    ax.axhline(0, color="#888888", ls=":", lw=0.7, zorder=1)
    ax.scatter(x, y, s=size, color=CORE_POINT, alpha=0.55, edgecolors="none", zorder=2)
    ax.fill_between(grid, band_lo, band_hi, color=CORE_FIT, alpha=0.18, lw=0, zorder=3)
    ax.plot(grid, line, color=CORE_FIT, lw=1.0, zorder=4)
    pad_x = 0.05 * (x.max() - x.min())
    low, high = min(y.min(), band_lo.min()), max(y.max(), band_hi.max())
    ax.set_xlim(x.min() - pad_x, x.max() + pad_x)
    ax.set_ylim(low - 0.05 * max(high - low, 1e-6), high + 0.05 * max(high - low, 1e-6))
    ax.set_xticks([1, *range(30, n - 9, 30), n])
    printed = place_statistics(ax, fit["slope_per_fov"], fit["p_unadjusted"], 6, x, y, grid, band_lo, band_hi,
                               marker_radius=np.sqrt(size) / 2, small_size=PANEL_TEXT_PT[0])
    lo, hi = ax.get_ylim()
    percents = [p for p in CORE_BIAS_TICKS if lo <= np.log1p(p / 100) <= hi]
    if len(percents) >= 3:
        ax.set_yticks([np.log1p(p / 100) for p in percents])
        ax.set_yticklabels([("0" if p == 0 else f"{p:+d}").replace("-", "−") for p in percents])
    else:
        ticks, labels = percent_ticks(lo, hi, nbins=5)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
    points = pd.DataFrame({"fov_index": x.astype(int), "core_intercept_u": y, "relative_bias_percent": 100 * np.expm1(y)})
    row = dict(n_cores=n, pearson_r=fit["pearson_r"], p_value=fit["p_unadjusted"], slope_per_core=fit["slope_per_fov"],
               slope_pct_per_core=fit["slope_pct_per_fov"], slope_se=fit["slope_se"], printed_in_panel=printed,
               response="core intercept u of the hierarchical model, raw counts", axis="rank of the core along the FOV number")
    return points, row


def core_drift_panel(intercepts):
    """Core bias of the TMA against the FOV index, with the slope and the P value (5b)."""
    fig, ax = panel_axes("5b", PANEL_MARGINS_MM["5b"])
    points, row = draw_core_drift(ax, intercepts)
    ax.set_xlabel("FOV index")
    ax.set_ylabel("Core relative bias (%)")
    label_at(ax, x_mm=2.0, y_mm=1.9)
    return fig, points, row


def power_percent_panel(curve, marks):
    """Power of the TMA drift test with the slope axis in percent per core (5c): the curve and the vertical
    lines of panel_14g at 100 (exp(slope) - 1), a tick at every percent, the y-axis label on two lines, and
    the key of panel_14g, with its entries in the same order and the same two columns, under the x-axis
    label. The axes end above the key and the y axis ends as far above 100% as it starts below 0%. The
    x-axis label is centred under the axes; if it would come within 1 mm of an edge of the page there, it
    ends at the right end of the axes. Returns the figure, the values of the curve with the slope in percent
    per core, and the marked slopes."""
    width, height = PANEL_MM["5c"]
    left, bottom, right, top = PANEL_MARGINS_MM["5c"]
    fig, ax = panel_axes("5c", (left, bottom, right, top))
    data = panel_14g(ax, curve, marks, percent=True, key_fontsize=6, curve_lw=1.0)
    drawn = ax.get_legend()
    handles, names = drawn.legend_handles, [text.get_text() for text in drawn.get_texts()]
    style = dict(ncol=2, frameon=False, fontsize=6, handlelength=drawn.handlelength, handletextpad=drawn.handletextpad,
                 columnspacing=drawn.columnspacing, labelspacing=drawn.labelspacing, borderaxespad=0, borderpad=0)
    drawn.remove()
    key = fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, PANEL_KEY_MM / height), **style)
    fig.canvas.draw()
    # strip of the key: the key, the distance to the lower edge of the page and 0.5 mm above the key
    strip = np.ceil(10 * (key.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi / MM + PANEL_KEY_MM + 0.5)) / 10
    ax.set_position([left / width, (bottom + strip) / height, (width - left - right) / width, (height - bottom - strip - top) / height])
    low = ax.get_ylim()[0]
    ax.set_ylim(low, 1.0 - low)
    ax.set_xticks(np.arange(0, np.floor(ax.get_xlim()[1]) + 1))
    ax.set_ylabel("Detection rate of\nthe drift test", multialignment="center")
    label_at(ax, x_mm=3.6, y_mm=strip + 1.9)
    fig.canvas.draw()
    if not inside_canvas(fig, ax.xaxis.label.get_window_extent(fig.canvas.get_renderer()), edge=1.0):
        ax.xaxis.label.set_horizontalalignment("right")
        ax.xaxis.set_label_coords(1.0, ax.xaxis.label.get_position()[1])
    data = data.copy()
    data.insert(1, "slope_pct_per_core", slope_percent(data["slope"]))
    lines = pd.DataFrame([dict(mark=k, slope_per_core=v, slope_pct_per_core=slope_percent(v)) for k, v in marks.items()])
    return fig, data, lines


def read_tma_intercepts(folder, runs):
    """Raw-count intercepts of the run that datasets.csv does not list, relabelled, with the columns that the
    drift panel reads."""
    listed = {r["run"] for r in runs}
    df = pd.read_csv(os.path.join(folder, "random_intercepts.csv"), low_memory=False)
    df = df[~df["run"].isin(listed) & (df["layer"] == "none")]
    if df["run"].nunique() != 1:
        sys.exit(f"--tma-tables: expected one run outside datasets.csv in random_intercepts.csv, found {df['run'].nunique()}")
    df = df[[c for c in ("run", "layer", "fov", "fov_index", "random_intercept", "n_cells") if c in df.columns]].copy()
    df["run"], df["platform"], df["slide"] = TMA_LABEL, "CosMx", TMA_LABEL
    return df


def main_panels(w, names, tables, tma=None, tma_intercepts=None, power=None):
    """Panels of Figures 2 and 5 at their printed size: files figure<number><letter> (SVG, PDF, PNG) in the
    output folder, each with its plotted values (<stem>_source_data.csv); the fits of the drift panels of
    Figure 2 in figure2cfi_fit.csv, the fit of 5b in figure5b_fit.csv and the marked slopes of 5c in
    figure5c_source_data_marks.csv. A panel that departs from its printed form stops the run."""
    folder = w.folder()
    fits, q = [], None
    with mpl.rc_context(PANEL_RC):
        for name in names:
            stem, (kind, run) = f"figure{name}", PANEL_KINDS.get(name, (name, None))
            extra = []
            if kind == "bic":
                fig, data = bic_panel(name, run, tables["batch_effect_summary"])
            elif kind == "drift":
                q = q or drift_q_by_run(tables)
                fig, data, row = drift_panel(name, run, tables["random_intercepts"], q[run])
                drift = tables["fov_drift"]
                shift = drift[(drift["layer"] == "none") & (drift["run"] == run)]["bias_shift_pct"].iloc[0]
                row.update(panel=name[1:], q_benjamini_hochberg=q[run], end_to_end_bias_shift_pct=shift)
                fits.append(row)
            elif name == "2j":
                fig, data = slide_bic_panel(tables["batch_effect_summary"])
            elif name == "2k":
                fig, data = shift_panel(tables["fov_drift"])
            elif name == "5b":
                if tma_intercepts is None:
                    sys.exit("panel 5b needs --tma-tables")
                fig, data, row = core_drift_panel(tma_intercepts)
                extra.append((pd.DataFrame([row]), f"{stem}_fit.csv"))
            elif name == "5c":
                if not (tma and power):
                    sys.exit("panel 5c needs --tma-tables and --power")
                fig, data, lines = power_percent_panel(*power_inputs(tma, power))
                extra.append((lines, f"{stem}_source_data_marks.csv"))
            check_panel(fig, name)
            w.figure(fig, folder, stem)
            w.table(data, folder, f"{stem}_source_data.csv")
            for frame, file_name in extra:
                w.table(frame, folder, file_name)
    if fits:
        w.table(pd.DataFrame(fits), folder, "figure2cfi_fit.csv")


# ---------------------------------------------------------------------------------------------
# Supplementary Fig. 15
# ---------------------------------------------------------------------------------------------
def supp_figure15(w, tables, tma):
    folder = w.folder("supp-figure15")
    cols = ["run", "slide", "platform", "run_order", "layer", "method", "n_cells", "n_fov", "var_random_intercept_reml", "var_ci_lower",
            "var_ci_upper", "drift_slope", "drift_slope_se", "drift_pearson_p", "icc_reml", "icc_ci_lower", "icc_ci_upper", "n_boot_ok"]
    both = pd.concat([tables["batch_effect_summary"][cols], tma["batch_effect_summary"][cols + ["icc_patient_reml", "var_vc_reml"]]],
                     ignore_index=True)
    both["is_tma"] = both["run"] == TMA_LABEL
    both = both.sort_values(["run_order", "layer"]).reset_index(drop=True)
    raw = both[both["layer"] == "none"].reset_index(drop=True)
    half = sp_stats.t.ppf(0.975, raw["n_fov"] - 2) * raw["drift_slope_se"]
    raw["slope_ci95_lower"], raw["slope_ci95_upper"] = raw["drift_slope"] - half, raw["drift_slope"] + half
    x = np.arange(len(raw))
    position = dict(zip(raw["run"], x))
    groups = np.where(raw["is_tma"], "TMA", raw["platform"])
    colors = [TMA_COLOR if t else PLATFORM_COLORS[p] for t, p in zip(raw["is_tma"], raw["platform"])]

    def label_axis(ax):
        ax.set_xticks(x)
        ax.set_xticklabels(raw["slide"], rotation=40, ha="right", rotation_mode="anchor", fontsize=5.5)
        for tick, is_tma in zip(ax.get_xticklabels(), raw["is_tma"]):
            if is_tma:
                tick.set_fontweight("bold")
        ax.set_xlim(-0.7, len(raw) - 0.3)
        ax.grid(axis="y", lw=0.25, color="#D5D5D5", alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        group_labels(ax, x, groups)

    with mpl.rc_context(RC):
        fig = plt.figure(figsize=(180 * MM, 190 * MM))
        gs = GridSpec(3, 1, figure=fig, hspace=0.62, left=0.085, right=0.985, top=0.965, bottom=0.095)
        # a: FOV variance on raw counts
        ax = fig.add_subplot(gs[0])
        ax.bar(x, raw["var_random_intercept_reml"], width=0.66, color=colors, edgecolor="none", zorder=3)
        ax.errorbar(x, raw["var_random_intercept_reml"],
                    yerr=bars(raw["var_ci_lower"], raw["var_random_intercept_reml"], raw["var_ci_upper"]),
                    fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=4)
        ax.set_ylabel("FOV variance", labelpad=3)
        ax.set_ylim(0, raw["var_ci_upper"].max() * 1.08)
        label_axis(ax)
        panel_letter(ax, "a", -0.075, offset=2.0)
        # b: drift slope
        ax = fig.add_subplot(gs[1])
        ax.bar(x, raw["drift_slope"] * 1e3, width=0.66, color=colors, edgecolor="none", zorder=3)
        ax.errorbar(x, raw["drift_slope"] * 1e3, yerr=bars(raw["slope_ci95_lower"], raw["drift_slope"], raw["slope_ci95_upper"], 1e3),
                    fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=4)
        ax.axhline(0, color="#333333", lw=0.5, zorder=2)
        ax.set_ylabel(r"Drift slope per FOV ($\times10^{-3}$)", labelpad=3, fontsize=SUPERSCRIPT_LABEL)
        lo, hi = raw["slope_ci95_lower"].min() * 1e3, raw["slope_ci95_upper"].max() * 1e3
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.16 * (hi - lo))
        label_axis(ax)
        panel_letter(ax, "b", -0.075, offset=2.0)
        # c: FOV variance share of three layers
        c = both[both["layer"].isin(LAYER_COLORS)].copy()
        c["position"] = c["run"].map(position)
        ax = fig.add_subplot(gs[2])
        for layer, offset in (("none", -0.24), ("scTransform", 0.0), ("spanorm-pearson", 0.24)):
            g = c[c["layer"] == layer].sort_values("position")
            ax.errorbar(g["position"] + offset, 100 * g["icc_reml"], yerr=bars(g["icc_ci_lower"], g["icc_reml"], g["icc_ci_upper"], 100),
                        fmt=LAYER_MARKERS[layer], ms=3.2, color=LAYER_COLORS[layer], mec="none", ecolor=LAYER_COLORS[layer], elinewidth=0.7,
                        capsize=0, zorder=3, label=method_name(layer))
        ax.set_ylabel("FOV variance share (%)", labelpad=3)
        ax.set_ylim(0, 72)
        for i in range(len(raw) - 1):
            if groups[i] == groups[i + 1]:
                ax.axvline(i + 0.5, color="#EDEDED", lw=0.5, zorder=1)
        label_axis(ax)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.2,
                  borderaxespad=0.2)
        panel_letter(ax, "c", -0.075, offset=2.0)
        w.figure(fig, folder, "supp_figure15")
    keep = ["run", "slide", "platform", "n_cells", "n_fov", "n_boot_ok"]
    w.table(raw[keep + ["var_random_intercept_reml", "var_ci_lower", "var_ci_upper"]], folder, "supp_figure15A_source_data.csv")
    w.table(raw[keep + ["drift_slope", "drift_slope_se", "slope_ci95_lower", "slope_ci95_upper", "drift_pearson_p"]], folder,
            "supp_figure15B_source_data.csv")
    w.table(c.sort_values(["position", "layer"])[["run", "slide", "platform", "layer", "method", "n_cells", "n_fov", "n_boot_ok", "icc_reml",
                                                  "icc_ci_lower", "icc_ci_upper", "icc_patient_reml"]], folder, "supp_figure15C_source_data.csv")


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", required=True, help="folder of the aggregated tables of the benchmark slides")
    ap.add_argument("--tma-tables", default=None, help="folder of aggregated tables that also hold the TMA run")
    ap.add_argument("--power", default=None, help="output folder of the TMA power analysis")
    ap.add_argument("--simulations", default=None, help="per-simulation table of the raw-count fits of the simulated slides")
    ap.add_argument("--figure2mn", default=None, help="folder that holds the files of Figure 2M and 2N, copied beside the other panels")
    ap.add_argument("--datasets", default=os.path.join(HERE, os.pardir, "datasets.csv"))
    ap.add_argument("--out", required=True, help="figures folder; subfolders figure2/, supp-figure8/, ... are created in it")
    ap.add_argument("--helpers", default=None, help="folder that holds svg_text.py (default: the folder of this script)")
    ap.add_argument("--only", nargs="*", default=["figure2", "supp8", "supp9", "supp14", "supp15"])
    ap.add_argument("--alternative-example", nargs=3, action="append", default=[], metavar=("BIC_LETTER", "DRIFT_LETTER", "RUN"),
                    help="draw the two example panels for another run, into figure2/alternatives/")
    ap.add_argument("--power-panel-mm", nargs=3, type=float, default=list(POWER_PANEL_MM), metavar=("WIDTH", "HEIGHT", "MAX_HEIGHT"),
                    help="canvas of the power curve drawn alone (--only figure5power): width, height, and the largest height "
                         "when the key is set under the x-axis label")
    ap.add_argument("--panels", nargs="+", choices=list(PANEL_MM), default=list(PANEL_MM),
                    help="panels of Figures 2 and 5 drawn at their printed size by --only panels (default: all)")
    ap.add_argument("--power-panel-key", choices=POWER_KEY_PLACES, default="auto",
                    help="place of the key of the power curve drawn alone: above the curve, under the x-axis label, or the "
                         "first of the two that is free (auto)")
    a = ap.parse_args()
    with open(a.datasets, newline="") as fh:
        runs = list(csv.DictReader(fh))
    unknown = [r["run"] for r in runs if r["run"] not in SLIDE_ORDER or platform_of(r["run"]) != r["platform"]]
    if unknown:
        sys.exit(f"runs of datasets.csv without a name in display_names or with another platform there: {unknown}")
    w = Writer(a.out, load_save_figure(a.helpers))
    tables = read_tables(a.tables, runs)
    tma = read_tma(a.tma_tables, runs) if a.tma_tables else None
    if "figure2" in a.only:
        figure2(w, tables, mn_folder=a.figure2mn)
        for bic_letter, drift_letter, run in a.alternative_example:
            figure2(w, tables, examples=[(bic_letter, drift_letter, run)], sub=os.path.join("figure2", "alternatives"), tag=f"_{run}")
    if "supp8" in a.only:
        supp_figure8(w, tables)
    if "supp9" in a.only:
        supp_figure9(w, tables)
    if "supp14" in a.only:
        if not (tma and a.power and a.simulations):
            sys.exit("supp14 needs --tma-tables, --power and --simulations")
        supp_figure14(w, tables, tma, a.power, a.simulations)
    if "supp15" in a.only:
        if not tma:
            sys.exit("supp15 needs --tma-tables")
        supp_figure15(w, tables, tma)
    if "figure5power" in a.only:
        if not (tma and a.power):
            sys.exit("figure5power needs --tma-tables and --power")
        figure5_power(w, tma, a.power, size=tuple(a.power_panel_mm), key=a.power_panel_key)
    if "panels" in a.only:
        intercepts = read_tma_intercepts(a.tma_tables, runs) if a.tma_tables and "5b" in a.panels else None
        main_panels(w, a.panels, tables, tma=tma, tma_intercepts=intercepts, power=a.power)
    for path in w.written:
        print(path)


if __name__ == "__main__":
    main()
