#!/usr/bin/env python
"""
Figure of the custom add-on targets of the three Xenium Prime 5K slides under quality control
(QC) and highly variable gene (HVG) selection, drawn from the tables of custom_genes.py.

Three rows of panels (a, b, c), one column per slide, the slides named as in every figure of the
paper (figures/display_names.py). Each row has one key, placed above its three sub-panels.

a. Total count of each of the 100 add-on targets over all cells of the vendor matrix, before QC
   (one point per target, ranked by total count; logarithmic axis with a linear segment between
   zero and one count), against the QC threshold of the slide (dashed line). The range below
   the threshold is shaded; the targets that QC removed are drawn larger, filled with one colour
   (REMOVED) and with the marker of their type, and named. Drawing order: the leaders of the
   names, the removed targets, the threshold line, the retained targets (the types of a and b
   from the most to the least numerous). Each leader ends on the visible edge of its own marker
   (name_layout).
b. Mean and variance across cells of the raw counts of every gene retained by QC (one point per
   gene, logarithmic axes, the same limits on the three slides): the retained add-on targets
   drawn over the predesigned genes, and the trend of the predesigned genes (the running median
   of mean_variance_raw.csv) as a line.
c. The number of retained add-on targets selected at the 10, 25, 50 and 75 percent thresholds
   by each normalization (one point per normalization and threshold, joined per normalization)
   against the random expectation f x n_ret, the number of add-on targets that a random gene set
   of the same size contains on average (one dashed segment per threshold). With --targets
   human_genes the panel counts the 85 human genes only (n_ret = 85 on every slide) and leaves
   out the HPV and SNV probes.

Selection of panel c. By default (--ranking auto) the panel draws the selection the manifest of
the tables names ("selection_reported"): the masks of the run when they follow the normalized
dispersion, the ranking the Methods state; otherwise the selection recomputed on the normalized
dispersion, and the caption then says so (--note prints a line under the panels as well).

Drawing rules. Text is Arial (a metric-compatible font where Arial is not installed), 5.5 to
8 points on a canvas 180 mm wide. The panels carry no titles: the slide name labels each
sub-panel and the legend says what each panel shows. The three target types keep one colour and
one marker each in a and b. In c every normalization keeps the colour it has in the HVG figures
of the paper (METHODS) and has its own marker, so that identity never rests on colour alone;
methods that select the same number would hide each other, so the points of a threshold are
spread sideways in the order of the key. After drawing, the script checks that no key touches
an axes or its labels, counts the pairs of overlapping texts and the texts that leave the
canvas, and prints the result.

Outputs in --out: <stem>.svg (text kept as text, explicit Arial attributes through
figures/svg_text.py; the cloud of predesigned genes of b rasterized), <stem>.pdf (fonts
embedded as text), <stem>.png, the plotted values of each row as <stem>_source_data_A.csv,
_B.csv and _C.csv, <stem>_caption.txt and <stem>_metadata.json.

Panel c alone. ``--panel c`` draws row c by itself, for a figure that is assembled from single
panels: the three sub-panels at the widths they have in the figure, the slide names over them
and the key of c centred above, without a panel letter, on a canvas 180 mm wide and
``--height-mm`` tall (default 52). The sub-panels, the key and the plotted values are those of
row c (panel_c, key_c); only the height of the axes differs. It reads recovery.csv (with
--targets human_genes, recovery_by_type.csv) and the manifest. Outputs: <stem>.svg, .pdf and
.png, <stem>_source_data.csv (the table of <stem>_source_data_C.csv of the figure) and
<stem>_metadata.json, which also records the visible fraction of every marker
(marker_visibility) and the entries of the key. ``--width-mm`` sets the width of that canvas
(the sub-panels share the width left by the margins). ``--print-size`` draws the panel for
placement at 100 percent: axis labels and slide names 7 points, tick labels and key 6 points,
axes and ticks 0.5 points, the lines of the methods 0.75 points, and no background rectangle in
the SVG and the PDF (the PNG keeps a white background).

Nothing here draws a random number; ``--seed`` is recorded in the metadata file for
completeness and seeds numpy before drawing.

Usage:

    python plot_custom_genes.py --tables <folder of custom_genes.py> --out <folder>
        [--ranking auto|masks|normalized_dispersion|raw_dispersion] [--targets all|human_genes]
        [--panel all|c] [--height-mm 52] [--width-mm 180] [--print-size]
        [--stem fig_custom_genes] [--caption-label "Supplementary Fig. N."]
        [--caption-percent sign|word] [--caption-style si|short]
        [--figures-dir <folder of svg_text.py and display_names.py>] [--dpi 300] [--seed 0]
"""

import argparse
import datetime
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

SLIDES = ["breast", "ovarian", "cervical"]
# Run folder of each slide, the key under which figures/display_names.py names it.
SLIDE_RUN = {"breast": "Xenium-BreastCancer-5K", "ovarian": "Xenium-OvarianCancer-5K",
             "cervical": "Xenium-CervicalCancer-5K"}
FRACTIONS = [0.1, 0.25, 0.5, 0.75]

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CLOUD = "#b9b8b0"
SURFACE = "#ffffff"
REMOVED = "#a50f15"     # targets removed by QC
SHADE = "#f6e6e7"       # counts below the QC threshold

# Target type: (colour, marker, entry of the key). The three colours, the cloud of predesigned
# genes and REMOVED are apart for every pair with normal vision and under simulated colour-vision
# deficiency (check_palette.py), and none of them is a platform colour of the figure series.
TYPE_STYLE = {
    "human gene": ("#6250d6", "o", "Human gene"),
    "HPV16 or HPV18 probe": ("#d55181", "s", "HPV probe"),
    "SNV allele probe": ("#c98500", "^", "SNV probe"),
}
# Panel c: (layer, colour, marker, filled), in the order of the key and of the sideways spread
# (left to right). The colours are the method colours of the HVG figures of the paper
# (METHOD_COLORS of figures/figure4.ipynb); the pair (marker, filled) is unique per method. The
# printed names come from figures/display_names.py.
METHODS = [
    ("none", "#999999", "o", True),
    ("cpm", "#3670A0", "^", True),
    ("cp10k", "#5A8FBF", "s", True),
    ("cp100", "#7AAFDF", "D", True),
    ("tmm", "#66A61E", "v", True),
    ("scran", "#E59517", "P", True),
    ("deseq2", "#E7298A", "X", True),
    ("areaNorm", "#A6761D", "<", True),
    ("scTransform", "#D55E00", "*", True),
    ("spanorm-logpac", "#1F9E6E", "o", False),
    ("spanorm-pearson", "#7E6FB0", "s", False),
]
MARKER_AREA = {"*": 26, "P": 17, "X": 17}   # points squared; the other markers take MARKER_C

FS = 6.5            # base text size in points
FS_SMALL = 6.0      # tick labels and keys
FS_NAME = 5.5       # names of the removed targets
FS_LETTER = 8.0     # panel letters
MARKER_AB = 9       # marker area of the add-on targets in a and b, points squared
MARKER_REMOVED = 16  # marker area of the targets removed by QC in a
MARKER_C = 13
EDGE_AB = 0.25      # white edge of the markers of a and b, points
EDGE_REMOVED = 0.4  # white edge of the removed targets, points
# Names of the removed targets in a: free space, in points, that a leader keeps from every marker
# but its own, and the resolution of the map of visible markers on which the leaders are placed.
LEADER_MARGIN = 0.4
MAP_RES = 0.05
MIN_VISIBLE = 0.4   # fraction of a removed marker that the drawing order keeps visible where it can
OVER_DEPTH = 0.6    # a leader drawn over markers ends this far inside its own marker, points
NAME_X = 0.30       # left end of the column of names, in axes fraction
LEADER_GAP = 1.2    # space between a name and its leader, points

# Layout in millimetres: one row of three axes per panel letter. Above the axes of a row: the
# band of its key (KEY_H, the panel letter at its left) and the slide names (FACET_H).
W_MM = 180.0
LEFT, RIGHT, GAP = 13.0, 2.0, 10.5
TOP, FACET_H, FOOT = 0.5, 3.6, 8.5
KEY_H = {"A": 4.6, "B": 4.6, "C": 7.4}
ROW_H = {"A": 38.0, "B": 40.0, "C": 46.0}
NOTE_H = 3.5                         # line under row c when panel c is recomputed
A_LINSCALE = 1.5                     # height of the segment between zero and one count, in decades
KEY_KW = dict(fontsize=FS_SMALL, frameon=False, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.45,
              borderpad=0.1, handlelength=1.8, columnspacing=1.4)
KEY_GAP_AB = 1.9    # keys of a and b: space between the end of a text and the next symbol, in font sizes
# Panel c drawn alone (--panel c): height of the canvas and space under the axes for the ticks and
# the axis label, in millimetres.
ALONE_H = 52.0
ALONE_FOOT = 7.8
# Panel c: text size of the axis labels and slide names, width of the axes and ticks and width of the lines
# of the methods, in points, and distance of the y label from its axes, in millimetres: in the figure, and
# drawn alone at its printed size (--print-size).
FIGURE_STYLE = {"label": FS, "axes": 0.6, "line": 0.6, "ylabel": 9.84}
PRINT_STYLE = {"label": 7.0, "axes": 0.5, "line": 0.75, "ylabel": 8.8}


def names():
    """figures/display_names.py (its folder is put on sys.path by main)."""
    import display_names
    return display_names


def slide_label(slide):
    return names().slide_name(SLIDE_RUN[slide])


def method_label(layer):
    return names().method_name(layer)


def short_label(target):
    """Name of a target on the figure: SNV probes lose the 'Human_' prefix and the base suffix."""
    if target.startswith("Human_"):
        gene, change, allele = target[len("Human_"):].split("_")
        return f"{gene} {change} {allele.split(':')[0]}"
    return target


def plain(value, _pos=None):
    """Tick label without exponent: 0.001, 1, 1k, 1M."""
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    if value >= 1e3:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


def style_axes(ax, grid="both", lw=0.6):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(lw)
    ax.tick_params(colors=INK2, labelsize=FS_SMALL, width=lw, length=2.5, which="major", pad=2)
    ax.tick_params(which="minor", length=0)
    if grid:
        ax.grid(True, which="major", axis=grid, color=GRID, linewidth=0.45)
    ax.set_axisbelow(True)


def facet(ax, slide, size=FS):
    ax.set_title(slide_label(slide), fontsize=size, color=INK, pad=2.5)


class ThresholdKey:
    """Key entry of the QC threshold: the dashed line over the shaded range below it."""


def threshold_handler():
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    class HandlerThreshold(HandlerBase):
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            mid = (height - ydescent) / 2
            band = Rectangle((-xdescent, mid - 0.95 * height), width, 0.95 * height, facecolor=SHADE,
                             edgecolor="none", transform=trans)
            line = Line2D([-xdescent, width - xdescent], [mid, mid], color=INK, lw=0.8, ls=(0, (4, 2)),
                          transform=trans)
            return [band, line]

    return HandlerThreshold()


def marker_only(handle):
    return str(handle.get_linestyle()).lower() in ("none", "", " ")


def marker_box():
    """Legend handler of Line2D entries: a marker-only entry gets a handle as wide as its marker, so
    that the space between the end of a text and the next symbol is the column spacing for every
    entry of the key; an entry with a line keeps the handle length of the key."""
    from matplotlib.legend_handler import HandlerLine2D

    class HandlerMarkerBox(HandlerLine2D):
        def legend_artist(self, legend, orig_handle, fontsize, handlebox):
            if marker_only(orig_handle):
                handlebox.width = orig_handle.get_markersize()
            return super().legend_artist(legend, orig_handle, fontsize, handlebox)

    return HandlerMarkerBox(numpoints=1)


def marker_row(pad=0.25):
    """Legend handler of a tuple of marker-only entries: the markers side by side, `pad` font sizes
    apart, in a handle exactly as wide as the row."""
    from matplotlib.legend_handler import HandlerTuple

    class HandlerMarkerRow(HandlerTuple):
        def legend_artist(self, legend, orig_handle, fontsize, handlebox):
            handlebox.width = (sum(h.get_markersize() for h in orig_handle)
                               + pad * fontsize * (len(orig_handle) - 1))
            return super().legend_artist(legend, orig_handle, fontsize, handlebox)

    return HandlerMarkerRow(ndivide=None, pad=pad)


def key_gaps(fig, key):
    """Space, in millimetres, between the end of the text of each entry of a one-row key and the
    first visible mark of the next entry."""
    renderer = fig.canvas.get_renderer()
    to_mm = 25.4 / fig.dpi
    left = []
    for artist in key.legend_handles:
        bb = artist.get_window_extent(renderer)
        if hasattr(artist, "get_markevery") and artist.get_markevery() == [1] and marker_only(artist):
            x_mid = artist.get_transform().transform(np.column_stack([artist.get_xdata(), artist.get_ydata()]))[1, 0]
            left.append(x_mid - artist.get_markersize() / 2 * fig.dpi / 72)
        else:
            left.append(bb.x0)
    texts = [t.get_window_extent(renderer).x1 for t in key.get_texts()]
    order = np.argsort(left)
    return [round((left[order[i + 1]] - texts[order[i]]) * to_mm, 2) for i in range(len(order) - 1)]


def type_handle(colour, marker, area, edge=SURFACE):
    from matplotlib.lines import Line2D
    return Line2D([], [], ls="none", marker=marker, markersize=area ** 0.5 * 1.15, markerfacecolor=colour,
                  markeredgecolor=edge, markeredgewidth=0.3)


def method_handle(layer, lw=0.6):
    from matplotlib.lines import Line2D
    _, colour, marker, filled = next(m for m in METHODS if m[0] == layer)
    return Line2D([], [], color=colour, lw=lw, marker=marker,
                  markersize=(MARKER_AREA.get(marker, MARKER_C)) ** 0.5,
                  markerfacecolor=colour if filled else SURFACE,
                  markeredgecolor=SURFACE if filled else colour,
                  markeredgewidth=0.3 if filled else 0.8)


def row_key(fig, handles, labels, x_mm, y_mm, height_mm, ncol, handler_map=None, width_mm=W_MM, **kw):
    """One key for the three sub-panels of a row, centred over them with its top at y_mm."""
    key = fig.legend(handles, labels, loc="upper center", ncol=ncol,
                     bbox_to_anchor=(x_mm / width_mm, y_mm / height_mm), bbox_transform=fig.transFigure,
                     handler_map=handler_map or {}, **{**KEY_KW, **kw})
    for text in key.get_texts():
        text.set_color(INK)
    return key


def by_rows(items, ncol):
    """Reorder the entries of a key so that a key of ncol columns reads row by row."""
    nrow = int(np.ceil(len(items) / ncol))
    grid = [items[i * ncol:(i + 1) * ncol] for i in range(nrow)]
    return [grid[r][c] for c in range(ncol) for r in range(nrow) if c < len(grid[r])]


def draw_order(d):
    """Target types in drawing order, the most numerous first, so that the few HPV and SNV probes are
    drawn over the human genes and the HPV probes over the SNV probes."""
    counts = d["type"].value_counts()
    return sorted((t for t in TYPE_STYLE if counts.get(t, 0) > 0),
                  key=lambda t: (-counts.get(t, 0), list(TYPE_STYLE).index(t)))


def marker_outline(marker, area, edge):
    """Outline, in points and centred at zero, of a scatter marker of `area` points squared, grown by
    the outer half of its edge."""
    from matplotlib.markers import MarkerStyle
    style = MarkerStyle(marker)
    poly = style.get_path().transformed(style.get_transform()).to_polygons()[0]
    return np.asarray(poly, dtype=float) * (area ** 0.5 + edge)


def name_layout(ax, d, slots):
    """Drawing order of the removed targets of panel a and the end of the leader of each name.

    Every marker of the panel near the removed targets is painted, in drawing order, on a map in
    points (MAP_RES per cell), which gives the part of each marker left visible. A leader is drawn
    under the markers and runs straight from the left end of its name to a point of the visible edge
    of its own marker, keeping LEADER_MARGIN points from the visible part of every other marker, so
    that it ends on its own marker. Where no such path exists, the leader is drawn over the removed
    markers and ends at the innermost point of the visible part of its own marker. Among the drawing
    orders of the removed targets that overlap one another, the order kept leaves at least
    MIN_VISIBLE of every removed marker visible where possible, then has the fewest leaders drawn
    over markers, then the largest visible fraction of the least visible removed marker."""
    from matplotlib.path import Path
    from scipy import ndimage

    to_pt = 72.0 / ax.figure.dpi
    kept = d[d["retained_by_run"]]
    gone = d[~d["retained_by_run"]].reset_index(drop=True)
    n = len(gone)
    if n == 0:
        return [], {}, {}
    shapes = []
    for i, typ in enumerate(draw_order(kept)):
        s = kept[kept["type"] == typ]
        outline = marker_outline(TYPE_STYLE[typ][1], MARKER_AB, EDGE_AB)
        centres = ax.transData.transform(np.column_stack([s["rank"], s["total"]])) * to_pt
        for j, c in enumerate(centres):
            shapes.append({"outline": outline + c, "centre": c, "z": 4 + 0.01 * i + 1e-6 * j})
    first = len(shapes)
    centres = ax.transData.transform(np.column_stack([gone["rank"], gone["total"]])) * to_pt
    for typ, c in zip(gone["type"], centres):
        shapes.append({"outline": marker_outline(TYPE_STYLE[typ][1], MARKER_REMOVED, EDGE_REMOVED) + c,
                       "centre": c, "z": None})
    starts = ax.transAxes.transform(np.column_stack([np.full(n, NAME_X), slots])) * to_pt

    # the map: the removed targets, the start of every leader and a border
    pts = np.vstack([s["outline"] for s in shapes[first:]] + [starts])
    x0, y0 = pts.min(0) - 3
    x1, y1 = pts.max(0) + 3
    nx, ny = int(np.ceil((x1 - x0) / MAP_RES)), int(np.ceil((y1 - y0) / MAP_RES))
    gx, gy = x0 + (np.arange(nx) + 0.5) * MAP_RES, y0 + (np.arange(ny) + 0.5) * MAP_RES
    cells = {}
    for idx, s in enumerate(shapes):
        (bx0, by0), (bx1, by1) = s["outline"].min(0), s["outline"].max(0)
        if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
            continue
        ix = np.arange(max(0, int((bx0 - x0) / MAP_RES)), min(nx, int((bx1 - x0) / MAP_RES) + 1))
        iy = np.arange(max(0, int((by0 - y0) / MAP_RES)), min(ny, int((by1 - y0) / MAP_RES) + 1))
        xx, yy = np.meshgrid(gx[ix], gy[iy])
        inside = Path(s["outline"]).contains_points(np.column_stack([xx.ravel(), yy.ravel()]))
        cells[idx] = (iy[:, None] * nx + ix[None, :]).ravel()[inside]

    def crossing(p1, p2, q1, q2):
        """True when the segments p1-p2 and q1-q2 cross."""
        side = lambda a, b, c: np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        return side(p1, p2, q1) * side(p1, p2, q2) < 0 and side(q1, q2, p1) * side(q1, q2, p2) < 0

    def cell(p):
        ix = np.clip(((p[..., 0] - x0) / MAP_RES).astype(int), 0, nx - 1)
        iy = np.clip(((p[..., 1] - y0) / MAP_RES).astype(int), 0, ny - 1)
        return iy, ix

    def clear(paths, blocked):
        """paths: (n_paths, n_samples, 2) points; True where no sample falls on a blocked cell."""
        iy, ix = cell(paths)
        return ~blocked[iy, ix].any(axis=1)

    def leader(k, label):
        """End of the leader of removed target k on a painted map, and whether it is drawn over the
        markers."""
        idx = first + k
        own = label == idx
        other = (label >= 0) & ~own
        dist = ndimage.distance_transform_edt(~other) * MAP_RES
        blocked = (dist < LEADER_MARGIN) | own
        edge = own & ndimage.binary_dilation(label < 0) & (dist >= LEADER_MARGIN)
        iy, ix = np.nonzero(edge)
        if len(iy) == 0:
            return None
        if len(iy) > 900:
            keep = np.linspace(0, len(iy) - 1, 900).astype(int)
            iy, ix = iy[keep], ix[keep]
        ends = np.column_stack([gx[ix], gy[iy]])
        s, c = starts[k], shapes[idx]["centre"]
        stop = 1.5 * MAP_RES                       # the last samples lie on the edge of the own marker
        t = np.linspace(0, 1, 1200)[None, :, None]
        # straight leaders
        u = ends - s
        length = np.hypot(u[:, 0], u[:, 1])[:, None]
        u = u / length
        a, b = s + LEADER_GAP * u, ends - stop * u
        ok = clear(a[:, None, :] + t * (b - a)[:, None, :], blocked) & (length[:, 0] > LEADER_GAP + stop)
        if ok.any():
            dev = np.abs(np.angle(np.exp(1j * (np.arctan2(u[:, 1], u[:, 0])
                                                - np.arctan2(*(c - s)[::-1])))))
            best = np.flatnonzero(ok)[np.argmin(dev[ok])]
            return {"end": ends[best], "over": False}
        # no clear path: the leader will be drawn over the removed markers and end inside the visible
        # part of its own marker, at least OVER_DEPTH points from its edge where the part allows it
        depth = ndimage.distance_transform_edt(own) * MAP_RES
        inner = depth >= min(OVER_DEPTH, depth.max())
        iy, ix = np.nonzero(inner)
        if len(iy) > 600:
            keep = np.linspace(0, len(iy) - 1, 600).astype(int)
            iy, ix = iy[keep], ix[keep]
        ends = np.column_stack([gx[ix], gy[iy]])
        u = ends - s
        u = u / np.hypot(u[:, 0], u[:, 1])[:, None]
        a = s + LEADER_GAP * u
        paths = a[:, None, :] + t * (ends - a)[:, None, :]
        py, px = cell(paths)
        step = np.hypot(*(ends - a).T) / (t.shape[1] - 1)
        on_other = other[py, px].sum(axis=1) * step          # points of the path over other markers
        return {"over": True, "candidates": ends, "on_other": on_other}

    def resolve(found):
        """Ends of the leaders drawn over markers: the candidate that crosses the fewest other leaders,
        then runs the shortest way over other markers."""
        fixed = {k: e["end"] for k, e in found.items() if not e["over"]}
        for k, e in found.items():
            if not e["over"]:
                continue
            cross = np.array([sum(crossing(starts[k], end, starts[j], fixed[j]) for j in fixed)
                              for end in e["candidates"]])
            best = np.lexsort((e["on_other"], cross))[0]
            found[k] = {"end": e["candidates"][best], "over": True, "on_other": float(e["on_other"][best])}
            fixed[k] = found[k]["end"]
        return found

    # removed targets that overlap one another (with the margin) are ordered together
    boxes = [(shapes[first + k]["outline"].min(0) - LEADER_MARGIN, shapes[first + k]["outline"].max(0) + LEADER_MARGIN)
             for k in range(n)]
    group = list(range(n))
    for i, j in itertools.combinations(range(n), 2):
        if (boxes[i][0] < boxes[j][1]).all() and (boxes[j][0] < boxes[i][1]).all():
            gi, gj = group[i], group[j]
            group = [gi if g == gj else g for g in group]
    clusters = [[k for k in range(n) if group[k] == g] for g in sorted(set(group))]
    orders = list(itertools.product(*(itertools.permutations(c) for c in clusters)))
    if len(orders) > 2000:
        orders = [tuple(tuple(c) for c in clusters), tuple(tuple(reversed(c)) for c in clusters)]

    best = None
    for combo in orders:
        drawing = [k for c in combo for k in c]
        z = {first + k: 3 + 0.01 * pos for pos, k in enumerate(drawing)}
        label = np.full(ny * nx, -1, dtype=int)
        for idx in sorted(cells, key=lambda i: shapes[i]["z"] if shapes[i]["z"] is not None else z[i]):
            label[cells[idx]] = idx
        label = label.reshape(ny, nx)
        visible = [float((label == first + k).sum()) / max(len(cells.get(first + k, [])), 1) for k in range(n)]
        ends = resolve({k: leader(k, label) for k in range(n)})
        over = sum(e["over"] for e in ends.values())
        crossed = sum(crossing(starts[i], ends[i]["end"], starts[j], ends[j]["end"])
                      for i, j in itertools.combinations(range(n), 2))
        on_other = sum(e.get("on_other", 0.0) for e in ends.values())
        score = (min(visible) < MIN_VISIBLE, over, crossed, round(on_other, 1), -min(visible))
        if best is None or score < best[0]:
            best = (score, drawing, ends, visible)
    _, drawing, ends, visible = best
    inv = ax.transData.inverted()
    names = list(gone["gene"])
    out = {}
    for k in range(n):
        ex, ey = inv.transform(ends[k]["end"] / to_pt)
        out[names[k]] = {"end": (float(ex), float(ey)), "over": ends[k]["over"]}
    crossed = [[names[i], names[j]] for i, j in itertools.combinations(range(n), 2)
               if crossing(starts[i], ends[i]["end"], starts[j], ends[j]["end"])]
    report = {"drawing_order": [names[k] for k in drawing],
              "visible_fraction": {names[k]: round(visible[k], 2) for k in range(n)},
              "leaders_over_markers": {names[k]: f"{ends[k]['on_other']:.1f} pt over other markers"
                                       for k in range(n) if ends[k]["over"]},
              "leaders_crossing": crossed}
    return [names[k] for k in drawing], out, report


def panel_a(ax, fate, slide, first):
    d = fate[(fate["slide"] == slide) & fate["addon"]].sort_values(["total", "gene"]).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    thr = float(d["threshold"].iloc[0])
    ax.set_yscale("symlog", linthresh=1, linscale=A_LINSCALE)
    ax.set_xlim(-3, 104)
    ax.set_ylim(-0.12, 5e6)
    ax.axhspan(ax.get_ylim()[0], thr, facecolor=SHADE, edgecolor="none", zorder=0.3)
    # drawing order: leaders of the names, removed targets, threshold line, retained targets
    ax.axhline(thr, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=3.5)
    kept = d[d["retained_by_run"]]
    for i, typ in enumerate(draw_order(kept)):
        colour, marker, _ = TYPE_STYLE[typ]
        s = kept[kept["type"] == typ]
        ax.scatter(s["rank"], s["total"], s=MARKER_AB, marker=marker, facecolor=colour, edgecolor=SURFACE,
                   linewidth=EDGE_AB, zorder=4 + 0.01 * i)
    ax.set_yticks([0, 1, 10, 100, 1e3, 1e4, 1e5, 1e6])
    ax.set_yticklabels(["0", "1", "10", "100", "1k", "10k", "100k", "1M"])
    ax.set_xticks([1, 25, 50, 75, 100])
    style_axes(ax, grid="y")
    # Names of the removed targets: a column to the right of the points, between zero and the
    # threshold, the lowest total at the bottom, each joined to its point.
    gone = d[~d["retained_by_run"]]
    to_axes = lambda y: ax.transAxes.inverted().transform(ax.transData.transform((1, y)))[1]
    height_in = ax.get_position().height * ax.figure.get_figheight()
    pitch = (FS_NAME * 1.22 / 72) / height_in               # one line of names, in axes units
    hi = to_axes(thr) - 0.75 * pitch
    lo = max(to_axes(0) + 0.35 * pitch, hi - pitch * (len(gone) - 1))
    slots = np.linspace(lo, hi, len(gone)) if len(gone) > 1 else [hi]
    crowded = len(gone) > 1 and (hi - lo) / (len(gone) - 1) < 0.999 * pitch
    drawing, leaders, layout = name_layout(ax, d, slots)
    rows = gone.set_index("gene")
    for pos, gene in enumerate(drawing):
        row = rows.loc[gene]
        ax.scatter([row["rank"]], [row["total"]], s=MARKER_REMOVED, marker=TYPE_STYLE[row["type"]][1],
                   facecolor=REMOVED, edgecolor=SURFACE, linewidth=EDGE_REMOVED, zorder=3 + 0.01 * pos)
    for gene, slot in zip(gone["gene"], slots):
        end = leaders[gene]
        ax.annotate(short_label(gene), xy=end["end"], xycoords="data", xytext=(NAME_X, slot),
                    textcoords="axes fraction", fontsize=FS_NAME, color=INK, va="center", ha="left",
                    zorder=3.4 if end["over"] else 2.6,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.35, shrinkA=LEADER_GAP, shrinkB=0,
                                    relpos=(0, 0.5)))
    facet(ax, slide)
    ax.set_xlabel("Add-on targets ranked by total count", fontsize=FS, color=INK, labelpad=2)
    if first:
        ax.set_ylabel("Total count", fontsize=FS, color=INK)
        ax.yaxis.set_label_coords(-0.205, 0.5)
    out = d[["slide", "gene", "type", "rank", "total", "threshold", "retained_by_run"]].rename(
        columns={"gene": "target", "total": "total_count", "threshold": "qc_threshold",
                 "retained_by_run": "retained_by_qc"})
    out["removed_by_qc"] = ~out["retained_by_qc"]
    return out, {"names_crowded": bool(crowded), "removed_types": sorted(set(gone["type"])), **layout}


def key_a(fig, removed_types, x_mm, y_mm, height_mm):
    from matplotlib.lines import Line2D
    handles = [type_handle(c, m, MARKER_AB) for c, m, _ in TYPE_STYLE.values()]
    labels = [lab for _, _, lab in TYPE_STYLE.values()]
    removed = tuple(type_handle(REMOVED, m, MARKER_REMOVED) for t, (_, m, _) in TYPE_STYLE.items()
                    if t in removed_types)
    handles += [removed, ThresholdKey()]
    labels += ["Removed by QC", "QC threshold"]
    return row_key(fig, handles, labels, x_mm, y_mm, height_mm, ncol=len(handles),
                   handler_map={tuple: marker_row(), ThresholdKey: threshold_handler(), Line2D: marker_box()},
                   handlelength=2.0, columnspacing=KEY_GAP_AB)


def panel_b(ax, mv, slide, first, xlim, ylim):
    from matplotlib.ticker import FuncFormatter, LogLocator
    d = mv[mv["slide"] == slide]
    base, add = d[~d["addon"]], d[d["addon"]]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.scatter(base["mean"], base["variance"], s=1.6, color=CLOUD, linewidth=0, zorder=2, rasterized=True)
    t = base.sort_values("mean")
    ax.plot(t["mean"], t["trend_variance"], color=INK, lw=0.7, zorder=2.5, solid_capstyle="round")
    for i, typ in enumerate(draw_order(add)):
        colour, marker, _ = TYPE_STYLE[typ]
        s = add[add["type"] == typ]
        ax.scatter(s["mean"], s["variance"], s=MARKER_AB, marker=marker, facecolor=colour, edgecolor=SURFACE,
                   linewidth=EDGE_AB, zorder=3 + 0.01 * i)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=12))
        axis.set_major_formatter(FuncFormatter(plain))
    style_axes(ax)
    facet(ax, slide)
    ax.set_xlabel("Mean count per cell", fontsize=FS, color=INK, labelpad=2)
    if first:
        ax.set_ylabel("Variance of the count", fontsize=FS, color=INK)
        ax.yaxis.set_label_coords(-0.205, 0.5)
    out = d[["slide", "gene", "type", "addon", "mean", "variance", "trend_variance"]].rename(
        columns={"addon": "addon_target", "mean": "mean_count", "variance": "variance_count",
                 "trend_variance": "trend_of_predesigned_genes_at_this_mean"})
    return out, {}


def key_b(fig, x_mm, y_mm, height_mm):
    from matplotlib.lines import Line2D
    handles = [type_handle(c, m, MARKER_AB) for c, m, _ in TYPE_STYLE.values()]
    labels = [lab for _, _, lab in TYPE_STYLE.values()]
    handles += [Line2D([], [], ls="none", marker="o", markersize=3.2, markerfacecolor=CLOUD, markeredgewidth=0),
                Line2D([], [], color=INK, lw=0.7)]
    labels += ["Predesigned gene", "Trend of predesigned genes"]
    return row_key(fig, handles, labels, x_mm, y_mm, height_mm, ncol=len(handles),
                   handler_map={Line2D: marker_box()}, columnspacing=KEY_GAP_AB)


def panel_c(ax, rec, slide, ranking, first, noun, style=FIGURE_STYLE):
    d = rec[(rec["slide"] == slide) & (rec["ranking"] == ranking)]
    n_ret = int(d["n_ret"].iloc[0])
    xs = np.arange(len(FRACTIONS), dtype=float)
    methods = [m for m in METHODS if m[0] in set(d["layer"])]
    step = 0.07
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * step
    half = abs(offsets).max() + 0.06
    ax.set_xlim(-0.55, len(FRACTIONS) - 0.45)
    # below zero only when a point lies close enough to zero for the axis to cut its marker
    ax.set_ylim(-3 if d["n_sel"].min() < 3 else 0, 108)
    # the random expectation: one dashed segment per threshold
    for x, f in zip(xs, FRACTIONS):
        ax.plot([x - half, x + half], [f * n_ret, f * n_ret], color=INK, lw=0.8, ls=(0, (4, 2)), zorder=2)
    rows = []
    for (layer, colour, marker, filled), off in zip(methods, offsets):
        s = d[d["layer"] == layer].set_index("fraction").reindex(FRACTIONS)
        y = s["n_sel"].to_numpy(dtype=float)
        ax.plot(xs + off, y, color=colour, lw=style["line"], alpha=0.8, zorder=3)
        ax.scatter(xs + off, y, s=MARKER_AREA.get(marker, MARKER_C), marker=marker,
                   facecolor=colour if filled else SURFACE, edgecolor=SURFACE if filled else colour,
                   linewidth=0.25 if filled else 0.8, zorder=4)
        for f, v in zip(FRACTIONS, y):
            rows.append({"slide": slide, "normalization": method_label(layer), "layer": layer,
                         "hvg_threshold_percent": int(round(f * 100)), "n_retained": n_ret,
                         "n_selected": int(v), "random_expectation": f * n_ret, "selection": ranking})
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(round(f * 100))}" for f in FRACTIONS])
    ax.set_yticks([0, 25, 50, 75, 100])
    style_axes(ax, grid="y", lw=style["axes"])
    facet(ax, slide, style["label"])
    ax.set_xlabel("HVG threshold (% of genes)", fontsize=style["label"], color=INK, labelpad=2)
    if first:
        ax.set_ylabel(f"{noun[0].upper()}{noun[1:]} selected", fontsize=style["label"], color=INK)
        axes_mm = ax.get_position().width * ax.figure.get_size_inches()[0] * 25.4
        ax.yaxis.set_label_coords(-style["ylabel"] / axes_mm, 0.5)
    return pd.DataFrame(rows), {"layers": [m[0] for m in methods]}


def key_c(fig, layers, x_mm, y_mm, height_mm, ncol=6, width_mm=W_MM, lw=0.6):
    from matplotlib.lines import Line2D
    items = [(method_handle(layer, lw), method_label(layer)) for layer, *_ in METHODS if layer in layers]
    items.append((Line2D([], [], ls=(0, (4, 2)), color=INK, lw=0.8), "Random expectation"))
    items = by_rows(items, ncol)
    return row_key(fig, [h for h, _ in items], [lab for _, lab in items], x_mm, y_mm, height_mm, ncol=ncol,
                   width_mm=width_mm)


def marker_visibility(ax, layers):
    """Visible fraction of every marker of a sub-panel of c: {layer: one value per threshold}.

    The markers are painted in drawing order (the normalizations in the order of the key, each over
    the previous ones) on a map of the axes in points (MAP_RES per cell), each with the outline of
    its symbol grown by the outer half of its edge; a symbol with an open face covers what lies
    under it. The part of a marker outside the axes counts as hidden."""
    from matplotlib.path import Path

    to_pt = 72.0 / ax.figure.dpi
    x0, y0, x1, y1 = ax.get_window_extent().extents * to_pt
    nx, ny = int(np.ceil((x1 - x0) / MAP_RES)), int(np.ceil((y1 - y0) / MAP_RES))
    label = np.full(ny * nx, -1, dtype=int)
    area = []
    for coll in ax.collections:
        path = coll.get_paths()[0]
        scale = coll.get_sizes()[0] ** 0.5 + coll.get_linewidths()[0]
        for centre in ax.transData.transform(np.ma.filled(coll.get_offsets(), np.nan)) * to_pt:
            idx = len(area)
            if not np.isfinite(centre).all():
                area.append(0)
                continue
            outline = path.vertices * scale + centre
            (bx0, by0), (bx1, by1) = outline.min(0), outline.max(0)
            ix = np.arange(int(np.floor((bx0 - x0) / MAP_RES)), int(np.ceil((bx1 - x0) / MAP_RES)) + 1)
            iy = np.arange(int(np.floor((by0 - y0) / MAP_RES)), int(np.ceil((by1 - y0) / MAP_RES)) + 1)
            cx, cy = np.meshgrid(ix, iy)
            cells = np.column_stack([x0 + (cx.ravel() + 0.5) * MAP_RES, y0 + (cy.ravel() + 0.5) * MAP_RES])
            # tested at a hundredth of a point, so that a curved outline keeps its shape
            inside = Path(outline * 100, path.codes).contains_points(cells * 100)
            area.append(int(inside.sum()))
            on_map = inside & ((cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)).ravel()
            label[(cy * nx + cx).ravel()[on_map]] = idx
    seen = np.bincount(label[label >= 0], minlength=len(area))
    visible = [round(float(seen[i]) / area[i], 2) if area[i] else None for i in range(len(area))]
    n = len(FRACTIONS)
    return {layer: visible[i * n:(i + 1) * n] for i, layer in enumerate(layers)}


def draw_c_alone(rec, ranking, noun, height_mm=ALONE_H, width_mm=W_MM, style=FIGURE_STYLE):
    """Panel c alone, without a panel letter: the three sub-panels of row c, the slide names over them
    and the key of c centred above, on a canvas width_mm wide and height_mm tall. At the default width
    the sub-panels have the widths they have in the figure; the axes take the height left by the key,
    the slide names and ALONE_FOOT. `style` gives the text size of the labels and the line widths
    (FIGURE_STYLE, or PRINT_STYLE for a panel placed at 100 percent).
    Returns the figure, the key, the plotted values and the report of each sub-panel."""
    import matplotlib.pyplot as plt

    axes_h = height_mm - TOP - KEY_H["C"] - FACET_H - ALONE_FOOT
    axes_w = (width_mm - LEFT - RIGHT - 2 * GAP) / 3
    if axes_h <= 0 or axes_w <= 0:
        sys.exit(f"a canvas {width_mm:g} mm wide and {height_mm:g} mm tall leaves no room for the axes of panel c")
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    source, reports, layers = [], {}, set()
    for j, slide in enumerate(SLIDES):
        ax = fig.add_axes(((LEFT + j * (axes_w + GAP)) / width_mm, ALONE_FOOT / height_mm, axes_w / width_mm,
                           axes_h / height_mm))
        out, reports[f"c {slide}"] = panel_c(ax, rec, slide, ranking, j == 0, noun, style)
        layers |= set(reports[f"c {slide}"]["layers"])
        source.append(out)
    key = key_c(fig, layers, (LEFT + width_mm - RIGHT) / 2, height_mm - TOP - 0.4, height_mm, width_mm=width_mm,
                lw=style["line"])
    fig.canvas.draw()
    for ax, report in zip(fig.axes, reports.values()):
        report["marker_visible_fraction"] = marker_visibility(ax, report["layers"])
    return fig, key, pd.concat(source, ignore_index=True), reports


def write_c_alone(args, stem, tables, manifest, rec, ranking, noun, recomputed, save_figure):
    """Draws panel c alone and writes <stem>.svg, .pdf and .png, the plotted values as
    <stem>_source_data.csv and the layout checks as <stem>_metadata.json."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    height_mm = ALONE_H if args.height_mm is None else args.height_mm
    width_mm = W_MM if args.width_mm is None else args.width_mm
    fig, key, table, reports = draw_c_alone(rec, ranking, noun, height_mm, width_mm,
                                            PRINT_STYLE if args.print_size else FIGURE_STYLE)
    pairs, outside = overlapping_texts(fig)
    touching = keys_touching_axes(fig, {"c": key})
    drawn = set().union(*(r["layers"] for r in reports.values()))
    lines = [method_label(layer) for layer, *_ in METHODS if layer in drawn] + ["Random expectation"]
    entries = [t.get_text() for t in key.get_texts()]
    touching["c"]["entries"] = [e for e in lines if e in entries]
    touching["c"]["lines_without_entry"] = [e for e in lines if e not in entries]
    print(f"key of c: {touching['c']['width_mm']} mm wide, axes touched: {touching['c']['axes_touched'] or 'none'}, "
          f"inside the canvas: {touching['c']['inside_canvas']}, entries: {len(entries)}, "
          f"lines without an entry: {touching['c']['lines_without_entry'] or 'none'}")
    for k, r in reports.items():
        values = [(v, layer, f) for layer, row in r["marker_visible_fraction"].items()
                  for f, v in zip(FRACTIONS, row) if v is not None]
        low, layer, f = min(values)
        print(f"{k}: {len(values)} markers, least visible {low:.2f} ({method_label(layer)} at "
              f"{int(round(f * 100))}%), below one half: {sum(v < 0.5 for v, _, _ in values)}")
    print(f"overlapping texts: {len(pairs)} {pairs if pairs else ''}; "
          f"texts leaving the canvas: {len(outside)} {outside if outside else ''}")

    background = [fig.patch] + [ax.patch for ax in fig.axes]
    for ext in ("svg", "pdf", "png"):
        kw = {"dpi": args.dpi} if ext == "png" else {"dpi": args.raster_dpi}
        if ext == "svg":
            kw["metadata"] = {"Date": None}
        # at the printed size the SVG and the PDF carry no background rectangle; the PNG stays on white
        for patch in background:
            patch.set_visible(not args.print_size or (ext == "png" and patch is fig.patch))
        save_figure(fig, os.path.join(args.out, f"{stem}.{ext}"), **kw)
    sizes = sorted({round(t.get_fontsize(), 2) for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()})
    axes_mm = [round(v * 25.4, 1) for v in fig.axes[0].get_position().size * fig.get_size_inches()]
    plt.close(fig)

    table["slide"] = table["slide"].map(slide_label)
    table.to_csv(os.path.join(args.out, f"{stem}_source_data.csv"), index=False)

    origin = {"root": manifest.get("root"), "tables_written": manifest.get("written"),
              "tables_commit": manifest.get("repository_commit")} if manifest else {}
    meta = {"figure": stem, "panel": "c, drawn alone", "ranking_of_panel_c": ranking,
            "ranking_argument": args.ranking, "targets_of_panel_c": args.targets,
            "masks_follow": manifest.get("masks_follow"), "panel_c_is_the_selection_of_the_run": not recomputed,
            "slides": {s: slide_label(s) for s in SLIDES},
            "keys": touching, "panels": reports, "overlapping_texts": pairs, "texts_leaving_the_canvas": outside,
            "seed": args.seed,
            "seed_note": "no random number is drawn; the seed is set before drawing and recorded",
            "written": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "tables": os.path.abspath(tables),
            "size_mm": [round(width_mm, 1), round(height_mm, 1)], "axes_mm": axes_mm, "text_sizes_pt": sizes,
            "print_size": bool(args.print_size),
            "dpi_png": args.dpi, "matplotlib": matplotlib.__version__,
            "font_drawn": font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]).get_name(),
            **origin}
    with open(os.path.join(args.out, f"{stem}_metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"written: {os.path.join(os.path.abspath(args.out), stem)}.svg, .pdf, .png, the Source Data and the "
          "metadata")


def overlapping_texts(fig):
    """Pairs of visible, non-empty text artists of the figure whose boxes overlap, and the texts
    that leave the canvas."""
    from matplotlib.text import Text
    renderer = fig.canvas.get_renderer()
    hidden = set()
    for ax in fig.axes:               # tick labels of ticks outside the view are not drawn
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo <= tick.get_loc() <= hi:
                    hidden.update((id(tick.label1), id(tick.label2)))
    items = []
    for t in fig.findobj(Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        bb = Text.get_window_extent(t, renderer)      # the text alone, without the leader line of a name
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((t.get_text(), bb))
    shrink = 0.6    # pixels: boxes that only touch are not an overlap
    pairs = []
    for (ta, a), (tb, b) in itertools.combinations(items, 2):
        if (a.x0 + shrink < b.x1 and b.x0 + shrink < a.x1 and a.y0 + shrink < b.y1 and b.y0 + shrink < a.y1):
            pairs.append((ta, tb))
    width, height = fig.get_size_inches() * fig.dpi
    outside = [t for t, bb in items if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > width or bb.y1 > height]
    return pairs, outside


def keys_touching_axes(fig, keys):
    """For every row key: the axes whose box, with its title, ticks and labels, meets the key."""
    renderer = fig.canvas.get_renderer()
    out = {}
    for row, key in keys.items():
        kb = key.get_window_extent(renderer)
        hits = []
        for i, ax in enumerate(fig.axes):
            ab = ax.get_tightbbox(renderer)
            if kb.x0 < ab.x1 and ab.x0 < kb.x1 and kb.y0 < ab.y1 and ab.y0 < kb.y1:
                hits.append(i)
        width, height = fig.get_size_inches() * fig.dpi
        out[row] = {"axes_touched": hits, "inside_canvas": bool(kb.x0 >= 0 and kb.y0 >= 0 and kb.x1 <= width
                                                                 and kb.y1 <= height),
                    "width_mm": round(kb.width / fig.dpi * 25.4, 1)}
    return out


def join3(values, fmt="{}"):
    v = [fmt.format(x) for x in values]
    return f"{v[0]}, {v[1]} and {v[2]}"


NUMBER_WORD = {8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
TITLE = "The 100 custom add-on targets of the Xenium Prime 5K panel under quality control and HVG selection."


def caption(label, percent, style, fate, mv, rec, ranking, targets, recomputed, window=201):
    """The legend of the figure. style 'si': the legend of the Supplementary Information, with the
    numbers of targets and genes read from the tables; 'short': the same legend without those numbers."""
    thresholds = "10, 25, 50 and 75 percent" if percent == "word" else "10%, 25%, 50% and 75%"
    kept = [int((fate[(fate["slide"] == s) & fate["addon"]]["retained_by_run"]).sum()) for s in SLIDES]
    genes = [int((mv["slide"] == s).sum()) for s in SLIDES]
    n_c = [int(rec[(rec["slide"] == s) & (rec["ranking"] == ranking)]["n_ret"].iloc[0]) for s in SLIDES]
    layers = set(rec.loc[rec["ranking"] == ranking, "layer"])
    n_norm = len(layers - {"none"})
    by = (f"on the raw counts and after each of the {NUMBER_WORD.get(n_norm, n_norm)} normalization methods"
          if "none" in layers else f"after each of the {NUMBER_WORD.get(n_norm, n_norm)} normalization methods")
    what_c = ("retained add-on targets" if targets == "all" else
              "add-on human genes (all retained by QC; the HPV and SNV probes are left out)")
    unit_c = "add-on targets" if targets == "all" else "add-on human genes"
    lead = f"{label} " if label else ""
    columns = (f"Columns show the breast, ovarian and cervical cancer slides "
               f"({join3([slide_label(s) for s in SLIDES])}). ")
    if style == "short":
        text = (
            f"{lead}{TITLE} {columns}"
            f"a, Total count of each add-on target over all cells before quality control (QC), one point per "
            f"target ranked by total count, against the QC threshold of the slide (dashed line). The axis is "
            f"logarithmic, and linear below one count. The shaded band marks the counts below the threshold. "
            f"Targets removed by QC are drawn as larger red markers with the symbol of their type, and named. "
            f"b, Mean and variance of the raw counts across cells of every gene retained by QC, one point per "
            f"gene, on logarithmic axes. The retained add-on targets are drawn over the predesigned genes (grey). "
            f"The line is the trend of the predesigned genes, the running median of their variance-to-mean ratio "
            f"over {window} genes ranked by mean. "
            f"c, Number of {what_c} selected at the {thresholds} HVG thresholds, {by}, one point per "
            f"normalization and threshold. Each method has one symbol and colour, given by the key above the "
            f"three panels; points are spread sideways within a threshold. Dashed segments mark the random "
            f"expectation, the number of {unit_c} that a random gene set of the same size contains on average. "
            f"HPV, human papillomavirus; SNV, single-nucleotide variant; CPM, CP10K and CP100, counts per million, "
            f"per 10,000 and per 100.")
    else:
        text = (
            f"{lead}{TITLE} {columns}"
            f"a, Total count of each add-on target over all cells before quality control (QC), against the QC "
            f"threshold of the slide (dashed line; Methods). Each point is one target, ranked by total count, on "
            f"a logarithmic axis that is linear between zero and one count. The shaded band marks the counts "
            f"below the threshold. Targets removed by QC are drawn as larger red markers with the symbol of their "
            f"type, and named; {join3(kept)} of the 100 targets were retained. "
            f"b, Mean and variance of the raw counts across cells of every gene retained by QC "
            f"(n = {join3(genes, '{:,}')} genes), one point per gene, on logarithmic axes. The retained add-on "
            f"targets are drawn over the predesigned genes (grey). The line is the trend of the predesigned "
            f"genes, the running median of their variance-to-mean ratio over {window} genes ranked by mean. "
            f"c, Number of {what_c} (n = {join3(n_c)}) selected at the {thresholds} HVG thresholds, {by}, "
            f"one point per normalization and threshold, joined by a line per normalization. Each method has one "
            f"symbol and colour, given by the key above the three panels. Points are spread sideways within a "
            f"threshold so that methods selecting the same number stay visible. Dashed segments mark the random "
            f"expectation, the number of {unit_c} that a random gene set of the same size contains on average. "
            f"HVG, highly variable gene; HPV, human papillomavirus (types 16 and 18); SNV, single-nucleotide "
            f"variant; CPM, CP10K and CP100, counts per million, per 10,000 and per 100.")
    if recomputed:
        text += f" {recomputed}"
    return text


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default=None, help="folder with the tables of custom_genes.py (default: --out)")
    ap.add_argument("--out", default=os.path.join(here, "output"), help="output folder")
    ap.add_argument("--ranking", default="auto",
                    choices=["auto", "masks", "normalized_dispersion", "raw_dispersion"],
                    help="selection of panel c: auto (default) takes the selection the manifest of the tables "
                         "reports (the masks of the run when they follow the normalized dispersion, otherwise "
                         "the selection recomputed on it); or name one")
    ap.add_argument("--targets", default="all", choices=["all", "human_genes"],
                    help="panel c counts every retained add-on target (default) or the 85 human genes only")
    ap.add_argument("--panel", default="all", choices=["all", "c"],
                    help="the whole figure (default) or panel c alone, without a panel letter, with its Source "
                         "Data and metadata and no caption file")
    ap.add_argument("--height-mm", type=float, default=None,
                    help=f"with --panel c: height of the canvas in millimetres (default {ALONE_H:g})")
    ap.add_argument("--width-mm", type=float, default=None,
                    help=f"with --panel c: width of the canvas in millimetres (default {W_MM:g})")
    ap.add_argument("--print-size", action="store_true",
                    help="with --panel c: text sizes and line widths of a panel placed at 100 percent (labels and "
                         "slide names 7 pt, axes 0.5 pt, method lines 0.75 pt), no background rectangle in the "
                         "SVG and the PDF")
    ap.add_argument("--note", default="",
                    help="line printed under panel c (default: none; the caption says when the selection drawn "
                         "is recomputed and is not the one the masks of the run follow)")
    ap.add_argument("--stem", default=None,
                    help="file stem (default: fig_custom_genes, plus _<ranking> when --ranking names one and "
                         "_human_genes with --targets human_genes)")
    ap.add_argument("--caption-label", default="",
                    help="label that opens the caption file, for example 'Supplementary Fig. 20.'")
    ap.add_argument("--caption-percent", default="sign", choices=["sign", "word"],
                    help="percentages of the caption as '10%%' (default) or '10 percent'")
    ap.add_argument("--caption-style", default="si", choices=["si", "short"],
                    help="si: the legend of the Supplementary Information, with the numbers of targets and "
                         "genes (default); short: the same legend without those numbers")
    ap.add_argument("--figures-dir", default=os.path.join(here, os.pardir, os.pardir, "figures"),
                    help="folder that holds svg_text.py and display_names.py (default: the figures folder of "
                         "this repository)")
    ap.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    ap.add_argument("--raster-dpi", type=int, default=600,
                    help="resolution of the rasterized cloud of b in the SVG and the PDF")
    ap.add_argument("--seed", type=int, default=0, help="recorded in the metadata; no random number is drawn")
    args = ap.parse_args()
    if args.height_mm is not None and args.panel != "c":
        ap.error("--height-mm sets the canvas of --panel c")
    if (args.width_mm is not None or args.print_size) and args.panel != "c":
        ap.error("--width-mm and --print-size apply to --panel c")
    tables = args.tables or args.out
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)

    sys.path.insert(0, os.path.abspath(args.figures_dir))
    try:
        from svg_text import save_figure
        names()
    except ImportError:
        sys.exit(f"svg_text.py or display_names.py not found in {os.path.abspath(args.figures_dir)}: "
                 "name its folder with --figures-dir")

    # The manifest of the tables: which ranking the masks of the runs follow, which selection to report.
    manifest = {}
    mpath = os.path.join(tables, "manifest_custom_genes.json")
    if os.path.exists(mpath):
        with open(mpath) as fh:
            manifest = json.load(fh)
    for entry in manifest.get("slides", []):
        if entry.get("slide") in SLIDE_RUN and entry.get("run") != SLIDE_RUN[entry["slide"]]:
            sys.exit(f"the manifest names run {entry.get('run')!r} for slide {entry['slide']!r}, "
                     f"not {SLIDE_RUN[entry['slide']]!r}")
    follow = set(manifest.get("masks_follow", {}).values())
    masks_as_run = bool(follow) and follow <= {"normalized_dispersion", "both"}
    if args.ranking == "auto":
        ranking = manifest.get("selection_reported") or ("masks" if masks_as_run else "normalized_dispersion")
    else:
        ranking = args.ranking
    stem = args.stem or ("fig_custom_genes" + ("" if args.ranking == "auto" else f"_{ranking}")
                         + ("_human_genes" if args.targets == "human_genes" else "")
                         + ("_c" if args.panel == "c" else ""))
    words = {"normalized_dispersion": "the bin-normalized dispersion", "raw_dispersion": "the raw dispersion"}
    recomputed = ranking != "masks" and follow != {ranking}
    follows = " and ".join(sorted(words.get(v, v) for v in follow)) or "an unknown ranking"
    note = args.note or ""
    recomputed_text = (f"Panel c shows the selection recomputed on {words.get(ranking, ranking)}, not the selection "
                       f"of the run, which follows {follows}." if recomputed else "")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
        "font.size": FS, "text.color": INK, "axes.labelcolor": INK, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "custom-genes",
        "axes.linewidth": 0.6, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "mathtext.default": "regular", "image.composite_image": True})

    rec = pd.read_csv(os.path.join(tables, "recovery.csv"))
    noun = "add-on targets"
    if args.targets == "human_genes":   # the 85 human genes only, from the table split by target type
        rec = pd.read_csv(os.path.join(tables, "recovery_by_type.csv"))
        rec = rec[rec["type"] == "human gene"].rename(columns={"n_ret_type": "n_ret", "n_sel_type": "n_sel"})
        noun = "add-on human genes"

    if args.panel == "c":
        write_c_alone(args, stem, tables, manifest, rec, ranking, noun, bool(recomputed), save_figure)
        return
    fate = pd.read_csv(os.path.join(tables, "qc_fate_all_genes.csv"))
    mv = pd.read_csv(os.path.join(tables, "mean_variance_raw.csv"))

    # The canvas, placed in millimetres: three rows of three axes of equal width.
    height_mm = TOP + sum(KEY_H[r] + FACET_H + ROW_H[r] + FOOT for r in "ABC") + (NOTE_H if note else 0)
    fig = plt.figure(figsize=(W_MM / 25.4, height_mm / 25.4))
    axes_w = (W_MM - LEFT - RIGHT - 2 * GAP) / 3
    x_mid = (LEFT + W_MM - RIGHT) / 2
    axes = {}
    y = height_mm - TOP
    row_top = {}
    for r in "ABC":
        row_top[r] = y
        bottom = y - KEY_H[r] - FACET_H - ROW_H[r]
        for j, slide in enumerate(SLIDES):
            x0 = LEFT + j * (axes_w + GAP)
            axes[(r, slide)] = fig.add_axes((x0 / W_MM, bottom / height_mm, axes_w / W_MM, ROW_H[r] / height_mm))
        fig.text(1.2 / W_MM, (y - 2.9) / height_mm, r.lower(), fontsize=FS_LETTER, fontweight="bold", color=INK,
                 ha="left", va="baseline")
        y = bottom - FOOT

    # b shares its limits over the three slides.
    b_xlim = (mv["mean"].min() * 0.55, mv["mean"].max() * 1.8)
    b_ylim = (mv["variance"].min() * 0.55, mv["variance"].max() * 2.2)

    source = {"A": [], "B": [], "C": []}
    reports = {}
    removed_types, layers = set(), set()
    for j, slide in enumerate(SLIDES):
        out, reports[f"a {slide}"] = panel_a(axes[("A", slide)], fate, slide, j == 0)
        removed_types |= set(reports[f"a {slide}"]["removed_types"])
        source["A"].append(out)
        out, reports[f"b {slide}"] = panel_b(axes[("B", slide)], mv, slide, j == 0, b_xlim, b_ylim)
        source["B"].append(out)
        out, reports[f"c {slide}"] = panel_c(axes[("C", slide)], rec, slide, ranking, j == 0, noun)
        layers |= set(reports[f"c {slide}"]["layers"])
        source["C"].append(out)
    keys = {"a": key_a(fig, removed_types, x_mid, row_top["A"] - 0.4, height_mm),
            "b": key_b(fig, x_mid, row_top["B"] - 0.4, height_mm),
            "c": key_c(fig, layers, x_mid, row_top["C"] - 0.4, height_mm)}
    if note:
        fig.text((W_MM - RIGHT) / W_MM, 1.2 / height_mm, note, fontsize=FS_NAME, color=INK2, va="baseline",
                 ha="right")

    fig.canvas.draw()
    pairs, outside = overlapping_texts(fig)
    touching = keys_touching_axes(fig, keys)
    for row in ("a", "b"):
        touching[row]["gaps_text_to_next_symbol_mm"] = key_gaps(fig, keys[row])
    crowded = [k for k, r in reports.items() if r.get("names_crowded")]
    for row, t in touching.items():
        print(f"key of {row}: {t['width_mm']} mm wide, axes touched: {t['axes_touched'] or 'none'}, "
              f"inside the canvas: {t['inside_canvas']}, gaps (mm): {t.get('gaps_text_to_next_symbol_mm', '-')}")
    for k, r in reports.items():
        if r.get("drawing_order"):
            print(f"{k}: removed drawn {r['drawing_order']}, visible {r['visible_fraction']}, "
                  f"leaders over markers {r['leaders_over_markers']}, crossing leaders {r['leaders_crossing']}")
    print(f"overlapping texts: {len(pairs)} {pairs if pairs else ''}; "
          f"texts leaving the canvas: {len(outside)} {outside if outside else ''}; "
          f"panels whose target names are closer than one line: {crowded if crowded else 'none'}")

    for ext in ("svg", "pdf", "png"):
        kw = {"dpi": args.dpi} if ext == "png" else {"dpi": args.raster_dpi}
        if ext == "svg":
            kw["metadata"] = {"Date": None}
        save_figure(fig, os.path.join(args.out, f"{stem}.{ext}"), **kw)
    plt.close(fig)

    for letter, parts in source.items():
        table = pd.concat(parts, ignore_index=True)
        table["slide"] = table["slide"].map(slide_label)
        table.to_csv(os.path.join(args.out, f"{stem}_source_data_{letter}.csv"), index=False)
    text = caption(args.caption_label, args.caption_percent, args.caption_style, fate, mv, rec, ranking,
                   args.targets, recomputed_text, window=manifest.get("trend_window_genes", 201))
    with open(os.path.join(args.out, f"{stem}_caption.txt"), "w") as fh:
        fh.write(text + "\n")

    origin = {"root": manifest.get("root"), "tables_written": manifest.get("written"),
              "tables_commit": manifest.get("repository_commit")} if manifest else {}
    meta = {"figure": stem, "ranking_of_panel_c": ranking, "ranking_argument": args.ranking,
            "targets_of_panel_c": args.targets, "masks_follow": manifest.get("masks_follow"),
            "panel_c_is_the_selection_of_the_run": not recomputed,
            "panels_a_and_b": "do not depend on HVG selection", "note_on_the_figure": note,
            "slides": {s: slide_label(s) for s in SLIDES},
            "keys": touching, "panels": reports, "overlapping_texts": pairs, "texts_leaving_the_canvas": outside,
            "seed": args.seed,
            "seed_note": "no random number is drawn; the seed is set before drawing and recorded",
            "written": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "tables": os.path.abspath(tables),
            "size_mm": [W_MM, round(height_mm, 1)], "dpi_png": args.dpi, "dpi_raster_in_vector": args.raster_dpi,
            "matplotlib": matplotlib.__version__,
            "font_drawn": font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]).get_name(),
            **origin}
    with open(os.path.join(args.out, f"{stem}_metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"written: {os.path.join(os.path.abspath(args.out), stem)}.svg, .pdf, .png, the Source Data of a, b and c, "
          "the caption and the metadata")


if __name__ == "__main__":
    main()
