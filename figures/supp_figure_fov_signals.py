#!/usr/bin/env python
"""Supplementary figure: per-FOV quality-control signals against the FOV index on the benchmark slides.

    python figures/supp_figure_fov_signals.py --fits <folder of experiments/fov_signals/fit_signal_drift.py>
           --out <folder> [--stem supp_figure_fov_signals] [--variant signed|abs|heatmap]
           [--fov-drift <fov_drift.csv>] [--panel-d-run CosMx-Colon-18k-22] [--svg-text-dir <folder>]

Variants signed (default) and abs:
a to c  one panel per platform, one column per slide: the correlation of each signal with the FOV index
        (Pearson r of the REML random intercepts for the per-cell signals; partial Pearson r given the tissue
        composition for the cell density and the assignment efficiency), one marker per signal, the same
        correlation for library size as a horizontal bar. abs draws the absolute value of each correlation.
        Filled markers: Benjamini-Hochberg adjusted P < 0.05, one family over all slides and the six
        signals (column drift_p_rank_bh_across_slides of fit_signal_drift.py --collect).
        A signal the export does not allow is not drawn. Six markers per slide on a pitch wider than a
        marker, so that no two markers touch; the layout report counts the overlapping pairs. Every marker
        has a thin halo in the colour of its background, drawn under all markers, so that the library-size
        bar and the zero line stop short of a marker that lies on them; the layout report counts those
        markers. abs starts the y axis just below zero so that a marker at zero lies inside the panel. One
        key above the three panels.
d       one slide: the per-FOV effect of each signal (points) and of library size (line) against the FOV
        index, z-scored per signal, one small panel per signal; the key above the six small panels.
e       the correlation across FOVs between the per-FOV effect of each signal and that of library size,
        slides in rows, signals in columns; a dot marks adjusted P < 0.05 (one family over all slides and
        the six signals, column cross_p_bh_across_slides; white on dark cells); hatched
        where the signal does not exist. Cells are vector rectangles; platform blocks (and, in the heatmap
        variant, the library-size column) are set apart by a gap, so that every cell has the same size.

Variant heatmap (one page):
a       panels a to c as one heat map: slides in rows, library size and the six signals in columns, colour
        the correlation with the FOV index, a dot where it is significant (for the six signals the
        Benjamini-Hochberg adjusted P of the family over all slides and the six signals; for library size
        the adjusted P of its drift test across the slides, column drift_q_bh of --fov-drift, layer none);
        hatched where the signal does not exist.
b       panel e, on the rows of a.
c       panel d, its rows stretched so that its x-axis label ends level with the key under a and b, its
        key level with the colour-bar labels of a and b.

Slide names, slide order and platforms come from figures/display_names.py. Colour is the platform in a to
c and in the example slide; the platform is also named beside the panels and the rows. The panels carry no
fitted value: every plotted number is in the Source Data written beside the figure, one CSV per panel, with
the number of FOVs and the degrees of freedom of each test (n - 2 for the per-cell signals and library
size; n minus the number of tissue regions minus 1 for the cell density and the assignment efficiency,
whose tests are adjusted for the tissue composition). The P values are recomputed from r and the degrees
of freedom and checked against the fits table.

Reads signal_drift_summary.csv and signal_intercepts.csv of --fits (and --fov-drift for the heatmap
variant). Writes <stem>.svg (editable text), <stem>.pdf, <stem>.png (300 dpi) and
<stem>_source_data_<panel>.csv (panel letter in lower case).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from display_names import PLATFORMS, PLATFORM_COLORS, RUNS, platform_of, slide_name  # noqa: E402

INK, INK2, MUTED, GRID, AXIS, BAND, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f5f5f2", "#ffffff"
FS, FS_TICK, FS_PLATFORM, FS_LETTER = 6.5, 6.0, 7.0, 8.0     # points on the 180 mm canvas
ALPHA = 0.05
# adjusted P values: one Benjamini-Hochberg family per question over all slides and the six signals
P_DRIFT, P_CROSS = "drift_p_rank_bh_across_slides", "cross_p_bh_across_slides"
SIGNALS = [  # key, name, marker
    ("negative", "Negative controls", "o"),
    ("system", "System controls", "s"),
    ("dapi", "DAPI intensity", "D"),
    ("area", "Cell area", "^"),
    ("density", "Cell density", "v"),
    ("assignment", "Assignment efficiency", "P"),
]
LIBRARY_NAME = "Library size"
MM = 1 / 25.4
PT_PER_MM = 72 / 25.4
WIDTH_MM = 180.0
# a to c: six markers per slide on a pitch of 0.164 slot (3.4 pt); every marker, edge included, is narrower
# than the pitch, so that two neighbouring markers never touch
OFFSETS = np.linspace(-0.41, 0.41, len(SIGNALS))
SLOT_MARGIN = 0.08                   # empty space at both ends of a panel, in slots
MARKER_PT, MARKER_LW = 2.5, 0.55     # marker size (points) and edge width
MARKER_SCALE = {"D": 0.72}           # the diamond path is sqrt(2) wider than the other markers
HALO_PT = 0.4                        # halo around each marker, in the colour of its background
BAR_LW = 1.0                         # library-size bar
ZERO_LW = 0.6                        # zero line
# heat maps: white lines between cells, extra white between platform blocks and after a split column
HM_SEP_PT, HM_GAP_ROW_MM, HM_GAP_COL_MM = 0.9, 0.46, 0.81
STRIP_GAP_MM, STRIP_W_MM, HM_LABEL_PAD = 0.7, 1.2, 8.0
# fov_drift.csv of aggregate/aggregate_runs.py: in BISTRO_TABLES_DIR, else in aggregate/output of this repository
FOV_DRIFT = os.path.join(os.environ.get("BISTRO_TABLES_DIR") or os.path.join(HERE, os.pardir, "aggregate", "output"),
                         "fov_drift.csv")
KEY_KW = dict(frameon=False, fontsize=FS, handletextpad=0.4, columnspacing=1.4, labelspacing=0.35,
              borderaxespad=0.0, borderpad=0.0, handlelength=1.3)


def runs_of(platform):
    return [r for r in RUNS if platform_of(r) == platform]


def zscore(v):
    v = np.asarray(v, float)
    return (v - np.nanmean(v)) / np.nanstd(v)


def drift_df(row):
    """Degrees of freedom of the drift test: n - 2 for a per-cell signal and for library size; the residual
    degrees of freedom of the FOV-level model with the tissue composition for a per-FOV signal."""
    return int(row["df_resid"]) if row["signal_kind"] == "per_fov" else int(row["n_fov"]) - 2


def cross_df(row):
    """Degrees of freedom of the correlation with library size: n - 2, or n minus the number of tissue
    regions minus 1 for the partial correlation of a per-FOV signal."""
    n = int(row["cross_n_fov"])
    return n - int(row["n_tissue_levels"]) - 1 if row["signal_kind"] == "per_fov" else n - 2


def checked_df(r, df, p, what):
    """df, after checking that the two-sided t test of r on df degrees of freedom gives p."""
    from scipy import stats
    t = r * np.sqrt(df / max(1e-300, 1 - r * r))
    q = float(2 * stats.t.sf(abs(t), df))
    if not np.isclose(q, p, rtol=1e-6, atol=0):
        raise SystemExit(f"{what}: P {p:.6g} is not that of r = {r:.4f} on {df} degrees of freedom ({q:.6g})")
    return df


class Canvas:
    """A figure laid out in millimetres from its top left corner."""

    def __init__(self, plt, width, height):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width * MM, height * MM))
        self.keys = []
        self.markers = []                           # (axes, x, y, marker, size in points, edge width)
        self.marker_labels = []                     # "slide signal", one per marker
        self.bars = []                              # (axes, x0, x1, y): library-size bars of a to c

    def frac(self, x, y):
        return x / self.w, 1 - y / self.h

    def axes(self, x, y_top, w, h, **kw):
        return self.fig.add_axes((x / self.w, 1 - (y_top + h) / self.h, w / self.w, h / self.h), **kw)

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def letter(self, x, y, s):
        return self.text(x, y, s, fontsize=FS_LETTER, fontweight="bold", ha="left", va="baseline")

    def key(self, handles, labels, x, y, loc="upper left", **kw):
        k = self.fig.legend(handles, labels, loc=loc, bbox_to_anchor=self.frac(x, y),
                            bbox_transform=self.fig.transFigure, **{**KEY_KW, **kw})
        self.keys.append(k)
        return k


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=FS_TICK, width=0.6, length=2.5)


def marker_size(marker):
    return MARKER_PT * MARKER_SCALE.get(marker, 1.0)


def marker_handle(marker, size, filled=True, colour=INK2):
    from matplotlib.lines import Line2D
    return Line2D([0], [0], marker=marker, linestyle="none", markersize=size, markeredgewidth=MARKER_LW,
                  markerfacecolor=colour if filled else SURFACE, markeredgecolor=colour)


def dot_handle():
    from matplotlib.lines import Line2D
    return Line2D([0], [0], marker="o", linestyle="none", markersize=1.9, markerfacecolor=INK, markeredgewidth=0)


def hatch_handle():
    from matplotlib.patches import Patch
    return Patch(facecolor=SURFACE, edgecolor=AXIS, hatch="//////", linewidth=0)


# ---------------------------------------------------------------- a to c: one marker per signal and slide
def draw_signal_columns(cv, fitted, y_top, h, absolute, adjustment):
    """Panels a to c; returns the Source Data rows per panel letter."""
    left, right, gap = 13.0, 2.0, 3.5
    unit = (cv.w - left - right - gap * (len(PLATFORMS) - 1)) / (len(RUNS) + 2 * SLOT_MARGIN * len(PLATFORMS))
    shown = (lambda r: abs(r)) if absolute else (lambda r: r)
    source, first, x0 = {}, None, left
    for k, plat in enumerate(PLATFORMS):
        letter, runs, colour = "abc"[k], runs_of(plat), PLATFORM_COLORS[plat]
        n = len(runs)
        ax = cv.axes(x0, y_top, unit * (n + 2 * SLOT_MARGIN), h, sharey=first)
        first = first or ax
        style(ax)
        rows = []
        ax.axhline(0, color=AXIS, linewidth=ZERO_LW, zorder=1)
        for i, run in enumerate(runs):
            if i % 2 == 0:                          # a band behind every other slide, to the panel edge at the ends
                ax.axvspan(i - 0.5 - (SLOT_MARGIN if i == 0 else 0), i + 0.5 + (SLOT_MARGIN if i == n - 1 else 0),
                           color=BAND, zorder=0, linewidth=0)
            behind = BAND if i % 2 == 0 else SURFACE
            d = fitted[fitted["run"] == run]
            base = dict(panel=letter, platform=plat, slide=slide_name(run), run=run)
            ls = d[d["signal"] == "library_size"]
            if len(ls):
                lrow = ls.iloc[0]
                r, p = float(lrow["drift_r_rank"]), float(lrow["drift_p_rank"])
                ax.hlines(shown(r), i - 0.45, i + 0.45, color=INK, linewidth=BAR_LW, zorder=2)
                cv.bars.append((ax, i - 0.45, i + 0.45, shown(r)))
                rows.append(dict(base, signal="library_size", correlation_with_fov_index=r,
                                 plotted=shown(r), n_fov=int(lrow["n_fov"]),
                                 degrees_of_freedom=checked_df(r, drift_df(lrow), p, f"{run} library size"),
                                 p=p, p_adjusted=np.nan, adjustment="", marker="bar"))
            for (key, _, mk), dx in zip(SIGNALS, OFFSETS):
                for _, srow in d[d["signal"] == key].iterrows():
                    r, pb = float(srow["drift_r_rank"]), float(srow[P_DRIFT])
                    if not np.isfinite(r):
                        continue
                    sig = bool(np.isfinite(pb) and pb < ALPHA)
                    size = marker_size(mk)
                    # the halo: the marker outline widened by HALO_PT on each side, in the background colour,
                    # under every marker of the panel
                    ax.scatter([i + dx], [shown(r)], s=size ** 2, marker=mk, facecolor=behind, edgecolor=behind,
                               linewidth=MARKER_LW + 2 * HALO_PT, zorder=3, clip_on=False)
                    ax.scatter([i + dx], [shown(r)], s=size ** 2, marker=mk, facecolor=colour if sig else SURFACE,
                               edgecolor=colour, linewidth=MARKER_LW, zorder=4, clip_on=False)
                    cv.markers.append((ax, i + dx, shown(r), mk, size, MARKER_LW))
                    cv.marker_labels.append(f"{slide_name(run)} {key}")
                    p = float(srow["drift_p_rank"])
                    rows.append(dict(base, signal=key, correlation_with_fov_index=r, plotted=shown(r),
                                     n_fov=int(srow["n_fov"]),
                                     degrees_of_freedom=checked_df(r, drift_df(srow), p, f"{run} {key}"),
                                     p=p, p_adjusted=pb, adjustment=adjustment,
                                     marker="filled" if sig else "open"))
        ax.set_xlim(-0.5 - SLOT_MARGIN, n - 0.5 + SLOT_MARGIN)
        if absolute:
            ax.set_ylim(-0.04, 1.0)                 # markers at zero lie inside the panel
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
        else:
            ax.set_ylim(-1.0, 1.0)
            ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([slide_name(r) for r in runs], rotation=45, ha="right", rotation_mode="anchor",
                           fontsize=FS_TICK, color=INK)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        if k == 0:
            ax.set_ylabel("Absolute correlation with the FOV index (|r|)" if absolute
                          else "Correlation with the FOV index (r)", fontsize=FS)
        else:
            plt_setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", length=0)
        y_letter = y_top - 2.2
        cv.letter(1.5 if k == 0 else x0 - 1.2, y_letter, letter)
        cv.text(x0 + (0.0 if k == 0 else 2.2), y_letter, plat, fontsize=FS_PLATFORM, color=colour,
                ha="left", va="baseline")
        source[letter] = rows
        x0 += unit * (n + 2 * SLOT_MARGIN) + gap
    # one key for the three panels, above them
    order = [0, 3, 1, 4, 2, 5]                      # two rows, read along the rows
    big = 1.3                                       # key markers drawn a little larger than in the panels
    cv.key([marker_handle(SIGNALS[j][2], big * marker_size(SIGNALS[j][2])) for j in order],
           [SIGNALS[j][1] for j in order], left, 1.2, ncol=3)
    from matplotlib.lines import Line2D
    cv.key([marker_handle("o", big * MARKER_PT), marker_handle("o", big * MARKER_PT, filled=False),
            Line2D([0], [0], color=INK, linewidth=BAR_LW)],
           ["Adjusted P < 0.05", "Not significant", LIBRARY_NAME], cv.w - right, 1.2, loc="upper right",
           ncol=2)
    return source


def plt_setp(objs, **kw):
    for o in objs:
        o.set(**kw)


# ---------------------------------------------------------------- d: one slide, one small panel per signal
def draw_example(cv, inter, run, x, y_top, ncol, w, h, gx, gy, key_xy, key_loc="center left"):
    """Small panels of one slide; returns the Source Data rows, the small axes and the key."""
    colour = PLATFORM_COLORS[platform_of(run)]
    d_int = inter[(inter["run"] == run) & (inter["sensitivity"] == "none")]
    lsd = d_int[d_int["signal"] == "library_size"].sort_values("fov_rank")
    zl = zscore(lsd["value"])
    rows = [dict(slide=slide_name(run), run=run, signal="library_size", fov=f, fov_index=k, fov_effect=v,
                 z_score=z) for f, k, v, z in zip(lsd["fov"], lsd["fov_rank"], lsd["value"], zl)]
    nrow = int(np.ceil(len(SIGNALS) / ncol))
    axes, zmax = [], float(np.nanmax(np.abs(zl)))
    for k, (key, label, _) in enumerate(SIGNALS):
        row, col = divmod(k, ncol)
        ax = cv.axes(x + col * (w + gx), y_top + row * (h + gy), w, h,
                     sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        style(ax)
        ax.axhline(0, color=AXIS, linewidth=0.5, zorder=1)
        s = d_int[d_int["signal"] == key].sort_values("fov_rank")
        if len(s):
            ax.plot(lsd["fov_rank"], zl, color=MUTED, linewidth=0.55, zorder=2)
            zz = zscore(s["value"])
            ax.scatter(s["fov_rank"], zz, s=2.6, marker="o", color=colour, linewidth=0, zorder=3)
            zmax = max(zmax, float(np.nanmax(np.abs(zz))))
            rows += [dict(slide=slide_name(run), run=run, signal=key, fov=f, fov_index=r, fov_effect=v, z_score=z)
                     for f, r, v, z in zip(s["fov"], s["fov_rank"], s["value"], zz)]
        else:
            ax.text(0.5, 0.5, "not available", transform=ax.transAxes, ha="center", va="center",
                    fontsize=FS, color=MUTED)
        ax.set_title(label, fontsize=FS, color=INK, pad=1.5, loc="left")
        if row == nrow - 1:
            ax.set_xlabel("FOV index", fontsize=FS, labelpad=1.5)
        else:
            plt_setp(ax.get_xticklabels(), visible=False)
        if col == 0:
            ax.set_ylabel("FOV effect (z-score)", fontsize=FS, labelpad=1.5)
        else:
            plt_setp(ax.get_yticklabels(), visible=False)
        axes.append(ax)
    lim = float(np.ceil(zmax + 0.6))
    axes[0].set_ylim(-lim, lim)
    axes[0].set_yticks([t for t in (-6, -3, 0, 3, 6) if abs(t) <= lim])
    axes[0].set_xlim(-0.03 * len(lsd), 1.03 * (len(lsd) - 1))
    from matplotlib.lines import Line2D
    key = cv.key([Line2D([0], [0], marker="o", linestyle="none", markersize=2.2, markerfacecolor=colour,
                         markeredgewidth=0), Line2D([0], [0], color=MUTED, linewidth=0.9)],
                 ["Signal", LIBRARY_NAME], key_xy[0], key_xy[1], loc=key_loc, ncol=2)
    return rows, axes, key


def fit_example(cv, axes, key, ncol, x, w, gx, y_top, gy, bottom_to, key_to):
    """Stretch the rows of small panels so that the x-axis label of the last row ends at bottom_to (an
    artist whose lower edge is the target), the first row still starting at y_top; then move the key so
    that its lower edge is level with that of key_to. Returns the remaining mismatch in mm."""
    fig = cv.fig
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    mm = cv.h / fig.bbox.height                      # mm per pixel

    def bottom(artist):                              # lower edge, in mm from the top of the page
        return cv.h - artist.get_window_extent(rend).y0 * mm

    nrow = int(np.ceil(len(axes) / ncol))
    last = axes[(nrow - 1) * ncol]
    below_axes = bottom(last.xaxis.label) - bottom(last)
    h = (bottom(bottom_to) - below_axes - y_top - (nrow - 1) * gy) / nrow
    for k, ax in enumerate(axes):
        row, col = divmod(k, ncol)
        left, low = cv.frac(x + col * (w + gx), y_top + row * (h + gy) + h)
        ax.set_position((left, low, w / cv.w, h / cv.h))
    key.set_bbox_to_anchor(cv.frac(key.get_bbox_to_anchor().x0 * mm, bottom(key_to)),
                           transform=fig.transFigure)
    fig.canvas.draw()
    return bottom(last.xaxis.label) - bottom(bottom_to), bottom(key) - bottom(key_to), h


# ---------------------------------------------------------------- heat maps: slides in rows
def heatmap_layout(runs, ncol, cw, ch, split_after=None):
    """Column and row centres in cell units (an extra gap after split_after and between platform blocks)
    and the width and height of the heat map in mm, for cells of cw x ch mm."""
    xs = np.arange(ncol, dtype=float)
    if split_after is not None:
        xs[split_after + 1:] += HM_GAP_COL_MM / cw
    plat = np.array([PLATFORMS.index(platform_of(r)) for r in runs])
    block = np.r_[0, np.cumsum(np.diff(plat) != 0)]
    ys = np.arange(len(runs), dtype=float) + block * HM_GAP_ROW_MM / ch
    return xs, ys, cw * (xs[-1] + 1), ch * (ys[-1] + 1)


def draw_heatmap(cv, M, P, col_names, runs, x, y_top, cw, ch, row_labels=True, platform_names=True,
                 split_after=None):
    """One heat map, -1 to 1, cells drawn as vector rectangles; a dot where P < ALPHA (white on dark
    cells); hatched where M is missing. Returns the axes and the colour mapping."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    import matplotlib.pyplot as plt
    xs, ys, wmm, hmm = heatmap_layout(runs, M.shape[1], cw, ch, split_after)
    ax = cv.axes(x, y_top, wmm, hmm)
    cmap, norm = plt.get_cmap("RdBu_r"), Normalize(-1, 1)
    x0, x1, y0, y1 = xs[0] - 0.5, xs[-1] + 0.5, ys[0] - 0.5, ys[-1] + 0.5
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    for i, yc in enumerate(ys):
        for j, xc in enumerate(xs):
            cell = dict(xy=(xc - 0.5, yc - 0.5), width=1, height=1, linewidth=0)
            if not np.isfinite(M[i, j]):
                ax.add_patch(Rectangle(**cell, facecolor=SURFACE, edgecolor=AXIS, hatch="//////", zorder=2))
                continue
            ax.add_patch(Rectangle(**cell, facecolor=cmap(norm(M[i, j])), edgecolor="none", zorder=1))
            if np.isfinite(P[i, j]) and P[i, j] < ALPHA:
                ax.scatter([xc], [yc], s=2.6, marker="o", color=SURFACE if abs(M[i, j]) > 0.6 else INK,
                           linewidth=0, zorder=3)
    # a white line along every cell edge
    segs = [[(v, y0), (v, y1)] for xc in xs for v in (xc - 0.5, xc + 0.5)]
    segs += [[(x0, v), (x1, v)] for yc in ys for v in (yc - 0.5, yc + 0.5)]
    ax.add_collection(LineCollection(segs, colors=SURFACE, linewidths=HM_SEP_PT, capstyle="butt", zorder=4,
                                     clip_on=False))
    ax.set_xticks(xs)
    ax.set_xticklabels(col_names, rotation=45, ha="right", rotation_mode="anchor", fontsize=FS_TICK, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([slide_name(r) for r in runs] if row_labels else [], fontsize=FS_TICK, color=INK)
    ax.tick_params(which="both", length=0)
    ax.tick_params(axis="y", pad=HM_LABEL_PAD)
    ax.tick_params(axis="x", pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    inset = HM_SEP_PT / 2 / PT_PER_MM / ch           # the strip spans the visible cells of its block
    start = 0
    for plat in PLATFORMS:        # the platform of each block of rows: a coloured strip and its name
        n = sum(platform_of(r) == plat for r in runs)
        if not n:
            continue
        top, bottom = ys[start] - 0.5 + inset, ys[start + n - 1] + 0.5 - inset
        if row_labels:
            ax.add_patch(Rectangle((x0 - (STRIP_GAP_MM + STRIP_W_MM) / cw, top), STRIP_W_MM / cw, bottom - top,
                                   facecolor=PLATFORM_COLORS[plat], linewidth=0, clip_on=False, zorder=5))
        if platform_names:
            ax.text(x1 + 1.1 / cw, (top + bottom) / 2, plat, rotation=270, ha="left", va="center",
                    fontsize=FS, color=INK)
        start += n
    return ax, ScalarMappable(norm=norm, cmap=cmap)


def draw_colorbar(cv, im, x, y_top, w, label):
    cax = cv.axes(x, y_top, w, 1.5)
    cb = cv.fig.colorbar(im, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb.set_ticklabels(["−1", "−0.5", "0", "0.5", "1"])
    cb.ax.tick_params(labelsize=FS_TICK, length=2, width=0.6, colors=INK2, pad=1)
    cb.set_label(label, fontsize=FS, color=INK, labelpad=2.0, linespacing=1.1)
    cb.outline.set_visible(False)
    return cb


def cross_matrix(fitted, runs, adjustment):
    """Panel e: the six signals."""
    keys = [s[0] for s in SIGNALS]
    M = np.full((len(runs), len(keys)), np.nan)
    P = np.full_like(M, np.nan)
    rows = []
    for i, run in enumerate(runs):
        base = dict(platform=platform_of(run), slide=slide_name(run), run=run)
        for j, key in enumerate(keys):
            s = fitted[(fitted["run"] == run) & (fitted["signal"] == key)]
            if len(s) and np.isfinite(s["cross_r"].iloc[0]):
                srow = s.iloc[0]
                M[i, j], P[i, j] = srow["cross_r"], srow[P_CROSS]
                p = float(srow["cross_p"])
                rows.append(dict(base, signal=key, correlation_with_library_size=M[i, j],
                                 n_fov=int(srow["cross_n_fov"]),
                                 degrees_of_freedom=checked_df(M[i, j], cross_df(srow), p, f"{run} {key} cross"),
                                 p=p, p_adjusted=P[i, j], adjustment=adjustment,
                                 cell="dot" if P[i, j] < ALPHA else "no dot"))
            else:
                rows.append(dict(base, signal=key, correlation_with_library_size=np.nan, n_fov=np.nan,
                                 degrees_of_freedom=np.nan, p=np.nan, p_adjusted=np.nan, adjustment="",
                                 cell="hatched"))
    return M, P, pd.DataFrame(rows)


def drift_matrix(fitted, fov_drift, runs, adjustment):
    """Library size and the six signals against the FOV index, for the heat-map variant."""
    keys = ["library_size"] + [s[0] for s in SIGNALS]
    M = np.full((len(runs), len(keys)), np.nan)
    P = np.full_like(M, np.nan)
    fd = fov_drift[fov_drift["layer"] == "none"].set_index("run")
    rows = []
    for i, run in enumerate(runs):
        base = dict(platform=platform_of(run), slide=slide_name(run), run=run)
        for j, key in enumerate(keys):
            s = fitted[(fitted["run"] == run) & (fitted["signal"] == key)]
            row = dict(base, signal=key)
            if len(s) and np.isfinite(s["drift_r_rank"].iloc[0]):
                srow = s.iloc[0]
                M[i, j] = srow["drift_r_rank"]
                if key == "library_size":
                    P[i, j] = fd.loc[run, "drift_q_bh"]
                    adj = f"Benjamini-Hochberg across the {len(runs)} slides (drift_q_bh of fov_drift.csv, layer none)"
                else:
                    P[i, j] = srow[P_DRIFT]
                    adj = adjustment
                p = float(srow["drift_p_rank"])
                row.update(correlation_with_fov_index=M[i, j], n_fov=int(srow["n_fov"]),
                           degrees_of_freedom=checked_df(M[i, j], drift_df(srow), p, f"{run} {key}"),
                           p=p, p_adjusted=P[i, j], adjustment=adj, cell="dot" if P[i, j] < ALPHA else "no dot")
            else:
                row.update(correlation_with_fov_index=np.nan, n_fov=np.nan, degrees_of_freedom=np.nan, p=np.nan,
                           p_adjusted=np.nan, adjustment="", cell="hatched")
            rows.append(row)
    return M, P, pd.DataFrame(rows)


# ---------------------------------------------------------------- checks of the drawn page
def layout_report(cv):
    """Text boxes that overlap each other, leave the page, or keys that overlap an axes."""
    from matplotlib.text import Text
    fig = cv.fig
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    page = fig.bbox
    hidden = set()                                  # tick labels outside the view limits are not drawn
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if not lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    hidden.update((id(tick.label1), id(tick.label2)))
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in hidden
             and t.get_window_extent(rend).width > 0]
    boxes = [t.get_window_extent(rend) for t in texts]
    over, outside = [], []
    for i in range(len(boxes)):
        b = boxes[i]
        if b.x0 < page.x0 - 0.5 or b.y0 < page.y0 - 0.5 or b.x1 > page.x1 + 0.5 or b.y1 > page.y1 + 0.5:
            outside.append(texts[i].get_text())
        for j in range(i + 1, len(boxes)):
            if texts[i].get_rotation() or texts[j].get_rotation():
                continue                            # the box of a rotated label is not its outline
            c = boxes[j]
            w = min(b.x1, c.x1) - max(b.x0, c.x0)
            h = min(b.y1, c.y1) - max(b.y0, c.y0)
            if w > 0.5 and h > 0.5:
                over.append((texts[i].get_text(), texts[j].get_text()))
    key_hits = []
    for k in cv.keys:
        kb = k.get_window_extent(rend)
        for ax in fig.axes:
            if not ax.axison:
                continue
            ab = ax.get_window_extent(rend)
            if min(kb.x1, ab.x1) - max(kb.x0, ab.x0) > 0.5 and min(kb.y1, ab.y1) - max(kb.y0, ab.y0) > 0.5:
                key_hits.append(" / ".join(t.get_text() for t in k.get_texts()))
    print(f"layout: {len(over)} overlapping text pairs {over[:6]}; {len(outside)} texts off the page "
          f"{outside[:6]}; {len(key_hits)} keys over an axes {key_hits[:4]}")
    if cv.markers:
        pairs, closest, axis_gap = marker_overlaps(cv)
        print(f"markers a to c: {len(cv.markers)} drawn; {len(pairs)} overlapping pairs {pairs[:6]}; "
              f"smallest gap between two markers {closest:.2f} pt; smallest gap to the y axis {axis_gap:.2f} pt")
        on_bar, on_zero = markers_on_lines(cv)
        print(f"markers a to c on the library-size bar: {len(on_bar)} {on_bar}; on the zero line: "
              f"{len(on_zero)} {on_zero}; each set off by a {HALO_PT} pt halo in the colour of its background")


def marker_overlaps(cv):
    """Pairs of markers of panels a to c whose outlines (edge included) overlap, in points on the page."""
    from matplotlib.markers import MarkerStyle
    to_pt = 72.0 / cv.fig.dpi
    boxes = []
    for ax, x, y, mk, size, lw in cv.markers:
        style_ = MarkerStyle(mk)
        v = style_.get_path().transformed(style_.get_transform()).vertices * size
        px, py = ax.transData.transform((x, y)) * to_pt
        pad = lw / 2 * (np.sqrt(2) if mk == "D" else 1.0)  # the mitred edge reaches further at a sharp corner
        boxes.append((ax, px + v[:, 0].min() - pad, px + v[:, 0].max() + pad,
                      py + v[:, 1].min() - pad, py + v[:, 1].max() + pad))
    pairs, closest = [], np.inf
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] is not b[0]:
                continue
            gx = max(a[1], b[1]) - min(a[2], b[2])        # gap along x (negative: the boxes overlap along x)
            gy = max(a[3], b[3]) - min(a[4], b[4])
            gap = max(gx, gy)
            closest = min(closest, gap)
            if gap < 0:
                pairs.append((round(cv.markers[i][1], 2), round(cv.markers[j][1], 2)))
    axis_gap = min(b[1] - b[0].get_window_extent().x0 * to_pt for b in boxes)
    return pairs, closest, axis_gap


def markers_on_lines(cv):
    """Markers of panels a to c whose outline (edge included) touches the library-size bar or the zero line,
    in points on the page; returned as "slide signal" labels."""
    from matplotlib.markers import MarkerStyle
    from matplotlib.path import Path
    from matplotlib.transforms import Bbox
    to_pt = 72.0 / cv.fig.dpi

    def outline(ax, x, y, mk, size):
        style_ = MarkerStyle(mk)
        v = style_.get_path().transformed(style_.get_transform()).vertices * size
        px, py = ax.transData.transform((x, y)) * to_pt
        return Path(v + (px, py))

    def band(ax, x0, x1, y, lw, pad):
        (a0, b0), (a1, _) = ax.transData.transform([(x0, y), (x1, y)]) * to_pt
        return Bbox([[a0 - pad, b0 - lw / 2 - pad], [a1 + pad, b0 + lw / 2 + pad]])

    on_bar, on_zero = [], []
    for (ax, x, y, mk, size, lw), tag in zip(cv.markers, cv.marker_labels):
        path, pad = outline(ax, x, y, mk, size), lw / 2
        if any(bax is ax and path.intersects_bbox(band(ax, x0, x1, by, BAR_LW, pad), filled=True)
               for bax, x0, x1, by in cv.bars):
            on_bar.append(tag)
        lo, hi = ax.get_xlim()
        if path.intersects_bbox(band(ax, lo, hi, 0.0, ZERO_LW, pad), filled=True):
            on_zero.append(tag)
    return on_bar, on_zero


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fits", required=True, help="folder with signal_drift_summary.csv and signal_intercepts.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stem", default="supp_figure_fov_signals")
    ap.add_argument("--variant", choices=["signed", "abs", "heatmap"], default="signed")
    ap.add_argument("--fov-drift", default=FOV_DRIFT,
                    help="fov_drift.csv of the aggregate (heatmap variant; default: in BISTRO_TABLES_DIR, "
                         "else in aggregate/output of this repository)")
    ap.add_argument("--panel-d-run", default="CosMx-Colon-18k-22")
    ap.add_argument("--svg-text-dir", default=HERE, help="folder that holds svg_text.py")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, args.svg_text_dir)
    from svg_text import save_figure

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
        "font.size": FS, "text.color": INK, "axes.labelcolor": INK, "figure.facecolor": SURFACE,
        "svg.fonttype": "none", "svg.hashsalt": "bistro-fov-signals", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": True, "hatch.linewidth": 0.4, "hatch.color": AXIS})

    summ = pd.read_csv(os.path.join(args.fits, "signal_drift_summary.csv"))
    inter = pd.read_csv(os.path.join(args.fits, "signal_intercepts.csv"))
    if not {P_DRIFT, P_CROSS} <= set(summ.columns):
        raise SystemExit(f"{P_DRIFT} and {P_CROSS} are not in signal_drift_summary.csv: collect the tables with "
                         "experiments/fov_signals/fit_signal_drift.py --collect first")
    fitted = summ[(summ["sensitivity"] == "none") & summ["status"].isin(["fitted", "published"])]
    runs = [r for r in RUNS if r in set(summ["run"])]
    missing = sorted(set(summ["run"]) - set(runs))
    if missing:
        raise SystemExit(f"runs without a name in display_names.py: {missing}")
    n_drift, n_cross = (int(summ[c].notna().sum()) for c in (P_DRIFT, P_CROSS))
    adj_drift = (f"Benjamini-Hochberg across the {n_drift} drift tests of the {len(runs)} slides "
                 f"and {len(SIGNALS)} signals")
    adj_cross = (f"Benjamini-Hochberg across the {n_cross} correlation tests of the {len(runs)} slides "
                 f"and {len(SIGNALS)} signals")
    print(f"adjustment across slides: {n_drift} drift tests, {n_cross} correlation tests")
    source = {}
    cross_label = "Correlation with the FOV\neffect of library size (r)"

    if args.variant in ("signed", "abs"):
        top1, h1, below1 = 15.0, 50.0, 20.0         # a to c: key and letters, axes, slide names
        top2, h2, below2 = 14.0, 79.0, 19.0         # d and e: letters and keys, axes, labels
        cv = Canvas(plt, WIDTH_MM, top1 + h1 + below1 + top2 + h2 + below2)
        source.update(draw_signal_columns(cv, fitted, top1, h1, args.variant == "abs", adj_drift))
        y2 = top1 + h1 + below1 + top2
        # d
        left, wd, gd, hd = 13.0, 44.0, 4.0, 22.0
        cv.letter(1.5, y2 - 8.6, "d")
        source["d"] = draw_example(cv, inter, args.panel_d_run, left, y2, 2, wd, hd, gd, (h2 - 3 * hd) / 2,
                                   key_xy=(left, y2 - 9.4))[0]
        # e
        M, P, e_rows = cross_matrix(fitted, runs, adj_cross)
        n_gaps = len({platform_of(r) for r in runs}) - 1
        ch = (h2 - n_gaps * HM_GAP_ROW_MM) / len(runs)
        cw = ch * 1.32
        we = heatmap_layout(runs, M.shape[1], cw, ch)[2]
        xe = cv.w - 5.5 - we
        axe, im = draw_heatmap(cv, M, P, [s[1] for s in SIGNALS], runs, xe, y2, cw, ch)
        draw_colorbar(cv, im, xe, y2 - 3.4, we, cross_label)
        xl = xe - 28.5
        cv.letter(xl, y2 - 8.6, "e")
        cv.key([dot_handle(), hatch_handle()], ["Adjusted P < 0.05", "Not available"], xe - 5.0, y2 - 3.0,
               loc="lower right", ncol=1, handlelength=1.0, handleheight=0.9)
        source["e"] = e_rows
    else:
        top, ch, cw, below, keyh = 17.0, 3.9, 5.0, 19.0, 6.0
        cols_a = [LIBRARY_NAME] + [s[1] for s in SIGNALS]
        _, _, wa, hh = heatmap_layout(runs, len(cols_a), cw, ch, split_after=0)
        wb = heatmap_layout(runs, len(SIGNALS), cw, ch)[2]
        cv = Canvas(plt, WIDTH_MM, top + hh + below + keyh)
        xa = 29.0
        Ma, Pa, a_rows = drift_matrix(fitted, pd.read_csv(args.fov_drift), runs, adj_drift)
        axa, ima = draw_heatmap(cv, Ma, Pa, cols_a, runs, xa, top, cw, ch, platform_names=False, split_after=0)
        cba = draw_colorbar(cv, ima, xa, top - 3.4, wa, "Correlation with\nthe FOV index (r)")
        Mb, Pb, b_rows = cross_matrix(fitted, runs, adj_cross)
        xb = xa + wa + 4.0
        axb, imb = draw_heatmap(cv, Mb, Pb, [s[1] for s in SIGNALS], runs, xb, top, cw, ch, row_labels=False)
        draw_colorbar(cv, imb, xb, top - 3.4, wb, cross_label)
        cv.letter(1.5, top - 12.6, "a")
        cv.letter(xb - 2.6, top - 12.6, "b")
        y_key = top + hh + below + 1.0
        key_ab = cv.key([dot_handle(), hatch_handle()], ["Adjusted P < 0.05", "Not available"],
                        (xa + xb + wb) / 2, y_key, loc="upper center", ncol=2, handlelength=1.0, handleheight=0.9)
        # c: the example slide in three rows of two, from the top of the heat maps down to the level of the
        # key under a and b; its key level with the colour-bar labels of a and b
        xc, wc, gc, gyc = 118.0, 26.5, 3.0, 6.0
        cv.letter(xc - 12.0, top - 12.6, "c")
        c_rows, c_axes, c_key = draw_example(cv, inter, args.panel_d_run, xc, top, 2, wc, (hh - 2 * gyc) / 3, gc,
                                             gyc, key_xy=(xc, top - 6.0), key_loc="lower left")
        off_label, off_key, hc = fit_example(cv, c_axes, c_key, 2, xc, wc, gc, top, gyc, key_ab, cba.ax.xaxis.label)
        print(f"c: rows {hc:.1f} mm high; x-axis label {off_label:+.2f} mm from the lower edge of the key under a "
              f"and b; key {off_key:+.2f} mm from the lower edge of the colour-bar labels")
        source.update(a=a_rows, b=b_rows, c=c_rows)

    layout_report(cv)
    for ext in ("svg", "pdf", "png"):           # dpi also sets the resolution of the colour-bar gradient in svg and pdf
        save_figure(cv.fig, os.path.join(args.out, f"{args.stem}.{ext}"), dpi=args.dpi)
    plt.close(cv.fig)
    for letter, rows in source.items():
        table = pd.DataFrame(rows)
        for col in ("n_fov", "degrees_of_freedom"):        # whole numbers, empty where not available
            if col in table:
                table[col] = table[col].astype("Int64")
        table.to_csv(os.path.join(args.out, f"{args.stem}_source_data_{letter}.csv"), index=False)
    print(f"wrote {args.stem} (svg, pdf, png) and the Source Data of panels {', '.join(source)} to {args.out}; "
          f"{cv.w:.0f} x {cv.h:.0f} mm")


if __name__ == "__main__":
    main()
