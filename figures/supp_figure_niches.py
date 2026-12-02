#!/usr/bin/env python
"""
Spatial niche identification across normalizations (BANKSY on every layer).

Panels (every marker is one slide, layer and setting; nothing is averaged):
  a  example slide: pathologist regions and the niche maps of two layers at
     lambda 0.8, resolution 0.8; the regions take their colours from
     display_names (as in Supplementary Figure 3), a niche takes the hue of the
     region in which it is most enriched, niches of the same region differ in
     shade
  b  log2 enrichment of each niche (rows) in each pathologist region (columns)
     for the same two layers; the strip left of each map gives the colour of
     the niche in a, the strip below it the colour of each region in a; the
     cell of highest enrichment of each row is outlined
  c  enrichment of the niches in the pathologist regions on every slide with
     regions: the mean over the regions of the largest log2 enrichment of any
     niche in that region, per layer at lambda 0.8, resolution 0.8; one marker
     shape and shade per slide, the markers of a slide joined by a line and set
     side by side around each layer; an open marker of the slide right of the
     last layer marks its upper bound, the mean over its regions of log2(N / n_r)
     (N cells in the regions, n_r cells in region r), which is reached when
     every region holds a niche that lies entirely within it
  d  CHAOS per layer and setting, one facet per slide
  e  pairwise ARI between layers at lambda 0.8, resolution 0.8, one matrix per slide
  f  per slide, the ARI between the niche assignments of two layers and the
     ARI between two Leiden seeds of one layer, as boxes (median, interquartile
     range) over the points
  g  NMI between niche and FOV within regions, lambda 0 and lambda 0.8, both at
     resolution 0.8
  h  number of niches per layer and setting, one facet per slide

Slide names, slide order, platforms and layer names come from display_names.py.
The page is laid out in millimetres; the facet rows of d and h, the matrices of
e and the width of f follow the number of slides. --page_width sets the width
of the page (default 180 mm). When the right margin would make the matrices of
e smaller than 22 mm and the last row of e has a free place, the colour bar of e
sits in that place; when the keys of g do not fit beside f, g is drawn below f
over the page width with its keys on its right and the slides side by side
around each normalization. The facets of d and h carry two or three round ticks
whose labels keep at least MIN_TICK_GAP apart.

With --layout onepage every panel sits on one page of --page_width (180 mm) by ONEPAGE_H (255 mm), in the
same order and with the same letters; the maps of a take the height the other blocks leave, b and c are
smaller, f is lower (slide names at F1_ROTATION degrees), g and h share a row (the keys of g inside its axes
over their empty upper left, smaller markers), and three panels change form:
  d  one matrix: a row per slide (grouped by platform), per normalization three cells for lambda 0, 0.2 and
     0.8 at resolution 0.8, coloured by the z-score of CHAOS within the slide (mean and population standard
     deviation over its 33 values, 11 normalizations at three lambdas); a white dot with a dark edge marks
     the normalization with the lowest CHAOS of the slide at lambda 0.8, a white ring the lambda of lowest
     CHAOS of a normalization when it is not 0.8
  e  the matrices without labels in rows of at most 11, and one key matrix in the first free place whose
     rows are named on its right (columns in the same order); slide names wider than E1_ONE_LINE break
     after the dataset label, and neighbouring matrices move apart where their names would come closer
     than E1_NAME_GAP
  h  one matrix: a row per normalization, a column per slide, coloured by the number of niches at lambda
     0.8, resolution 0.8 (log scale); a white dot with a dark edge marks the normalization with the most
     niches of each slide (one per normalization where several tie)
Only the Source Data of d and h are written in this layout (the other panels hold the same values as in the
paged layout); they keep every resolution and lambda, with a column that flags the drawn cells.

With --panel one panel of the example slide is drawn alone, without a letter, on a page of exactly
--panel_size (width and height in mm) with PANEL_MARGIN around its content, from the same data as in the
figure. Its labels are set at PANEL_FS points, its tick labels and keys at PANEL_FS_SMALL points, its frames
and ticks are PANEL_LINE points wide, and the page and the axes have no background:
  maps        the three maps of a with their labels, as large as the page allows; the scale bar below the
              first map with its length beside it; the key of the regions in one row beside the scale bar
              (below it, in as few rows as the width allows, when that row does not fit); the content is
              centred over the height of the page; the points of each map are its only image
  enrichment  the two matrices of b with their strips, the colour bar and, below it, the key; the region
              names at PANEL_B_ROTATION degrees; the matrices take the width and the height the page leaves;
              the cells of the matrices, of the strips and of the colour bar are rectangles, so that the page
              holds no image
Their Source Data are <stem>_source_data.csv (maps: the table of a) and <stem>_source_data_<layer>.csv
(enrichment: the tables of b).

Inputs: the tables of experiments/spatial_niches/aggregate_niches.py (--tables),
the label files and region file of the example slide (--out) and the metadata
of its run folder (--root). Outputs: <dest>/<stem>.svg (editable text, through
the save_figure of --svg_text when given), .pdf, .png (300 dpi) and one Source
Data CSV per panel (<stem>_source_data_<panel>.csv; not with --no_source_data).
The points of the maps are rasterised inside the SVG and the PDF at --raster_dpi.
With --split_before the page is cut before each named block into
<stem>_page1, <stem>_page2 ... With --values the numbers that describe c, d
and h are printed and written to a CSV (one row per quantity).

    python supp_figure_niches.py --tables <tables> --out <out> --root <cohort> \\
        --dest <folder> --stem <name> [--svg_text <svg_text.py>] [--exclude_region_runs RUN ...] \\
        [--split_before BLOCK ... | --layout onepage] [--page_width MM] [--no_source_data] [--values <csv>] \\
        [--panel maps|enrichment [--panel_size WIDTH HEIGHT]] [--raster_dpi DPI]
"""

import argparse
import glob
import importlib.util
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_rgb, to_rgba  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator, NullFormatter, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import display_names as dn  # noqa: E402

SLIDES_CSV = os.path.join(HERE, '..', 'experiments', 'spatial_niches', 'slides.csv')

# layer order of the figure (rows of d, e and h; x axis of c and g): the display order of display_names
LAYERS = list(dn.METHOD_KEYS)
INK, INK2, MUTED, GRID, AXIS = '#29343C', '#4f5a62', '#8a949b', '#e3e6e8', '#b9c0c5'
# pathologist regions keep the colour they have in every figure (display_names.region_colour)
UNLABELLED = dn.OUTSIDE_REGIONS_COLOUR
NO_CELLS = '#e4e4e1'
# shapes that stay legible when drawn open (the open markers of c and g)
SLIDE_MARKERS = ['o', 's', '^', 'D', 'v', '<', '>', 'h']
# marker sizes relative to the circle so that every shape covers about the same area
MARKER_SCALE = {'o': 1.0, 's': 0.88, '^': 1.12, 'D': 0.86, 'v': 1.12, '<': 1.12, '>': 1.12, 'h': 0.95}
# drawing order of the slide markers: the shapes that cover more are drawn first
MARKER_DEPTH = {'D': 0, 's': 1, 'h': 2, 'o': 3, '<': 4, '>': 5, 'v': 6, '^': 7}
LAMBDA_STYLE = {0.0: dict(face='none', edge='#7d868c', dy=-0.27),
                0.2: dict(face='#86b6ef', edge='#86b6ef', dy=0.0),
                0.8: dict(face='#0d366b', edge='#0d366b', dy=0.27)}
RES_MARKER = {0.5: 'o', 0.8: 's', 1.0: '^'}
# enrichment: the depletion side ends at a mid blue so that the enriched cells carry the strongest colour
DIVERGING = LinearSegmentedColormap.from_list('enrichment', ['#4a82c3', '#a9c7ea', '#f7f7f5', '#e34948', '#8f1f1f'])
SEQUENTIAL = LinearSegmentedColormap.from_list('ari', ['#f4f8fe', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
FS = 6.5          # axis labels and facet labels of a, points
FS_SMALL = 5.2    # tick labels, slide names and keys (never below 5 points)
FS_LETTER = 8.0   # panel letters
PT = 25.4 / 72    # millimetres per point
FIG_W = 180.0     # page width, mm
LEFT_LABELS = 17.0  # room for the layer names left of d, e and h, mm
GAP = 2.2         # vertical gap between blocks, mm
MAX_FACETS = 11   # facets per row in d and h
ENRICH_LIMIT = 4.0
B_STRIP = 1.0     # width of the niche strip and height of the region strip of b, mm
B_GAP = 1.2       # white space between each strip and the matrix of b, mm
KEY_ROW = 2.75    # height of one key row at the FS_SMALL of the figure, mm
KEY_ROW_FS = FS_SMALL  # the size KEY_ROW is given for, points
# c: the slides spread over this many categories around each normalization; the open markers of the
# bounds sit this many categories right of the last normalization; their edge width in points
C_SPREAD, C_BOUND_GAP, C_BOUND_LW = 0.66, 1.0, 0.6
C_YLABEL = 'Largest enrichment\nof a niche in a region,\nmean over regions (log2)'
# tick labels of the per-slide panels of d and h: white space between neighbours and the distance a label may
# reach beyond the end of its axis, mm; the round numbers a log axis may carry
MIN_TICK_GAP, TICK_OVERHANG = 1.0, 0.8
ROUND_LOG_TICKS = (10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000)
# one-page layout (--layout onepage): d and h as matrices, e as a grid of small matrices with one key matrix
ONE_GAP = 1.9          # vertical gap between blocks, mm
ROW_MM = 1.85          # height of one slide row of d and of one normalization row of h, mm
GROUP_GAP_MM = 1.0     # white space between the platforms in the matrices of d and h, mm
TRIPLET_GAP_MM = 0.7   # white space between the normalizations of d, mm
D_CMAP = plt.get_cmap('viridis')
D_Z_LIMIT = 2.0        # colour range of the within-slide z-score of CHAOS in d
H_CMAP = LinearSegmentedColormap.from_list('niches', ['#f4f1f8', '#d9cfe8', '#ad98cc', '#7a58ab', '#4d2a86',
                                                      '#2b0e5c'])
MARK = '#ffffff'       # dots and rings that mark cells in d and h
MARK_EDGE = '#222222'  # edge of the dots of d and h, so that a dot reads on pale and on dark cells
MARK_EDGE_LW = 0.4     # its width, points
DOT_SIZE = 1.9         # diameter of the dots of d and h without the edge, points
ONEPAGE_H = 255.0      # page height of the one-page layout, mm; the maps of a take the height left by the others
A1_X0, A1_GAP = 4.0, 3.0  # left edge of the maps of a and the least white space between maps and key, mm
B1_BODY = 20.5         # height of the enrichment maps of b, mm
F1_BODY = 16.5         # height of the axes of f, mm
ONEPAGE_SOURCE = {'D', 'H'}  # panels whose Source Data differ from the paged layout
H_RANGE = (20, 1000)  # colour range of the number of niches in h (log scale)
H1_ROTATION = 55      # slide names below the matrix of h, degrees
F1_ROTATION = 30      # slide names below the axes of f, degrees
RING_SIZE = 2.3       # rings that mark cells of d, points
E1_X0 = 3.5           # left edge of the first matrix of e (and of its platform rule), mm
E1_NAME_GAP = 1.0     # least white space between the slide names of neighbouring matrices of e, mm
E1_ONE_LINE = 13.0    # slide names of e up to this width stay on one line; longer ones break after the dataset label
G1_MARKER = 1.75      # marker size of g, points (the paged layout: 2.6)
G1_EDGE = 0.35        # edge width of the open markers of g, points (the paged layout: 0.5)
G1_CENTRE, G1_STEP = 0.24, 0.068  # g: offset of the lambda 0 and lambda 0.8 groups from the normalization and
                                 # the distance between the slides within a group, in normalizations
# a panel of the example slide drawn alone (--panel): default width and height of its page, mm
PANEL_SIZES = {'maps': (118.0, 46.0), 'enrichment': (62.0, 46.0)}
PANEL_FS, PANEL_FS_SMALL = 7.0, 6.0  # labels; tick labels, keys and the length of the scale bar, points
PANEL_LINE = 0.5         # frames and ticks of a panel drawn alone, points
CELL_SEAM = 0.2          # edge of a cell drawn as a rectangle, in the colour of the cell, points
PANEL_MARGIN = 0.5       # white space between the content of the panel and the edge of its page, mm
PANEL_MAP_GAP = 2.5      # white space between the maps, mm
PANEL_KEY_GAP = 4.0      # least white space between the length of the scale bar and the key on its row, mm
PANEL_B_ROTATION = 55    # region names below the matrices, degrees
PANEL_B_MIN = (10.0, 12.0)  # smallest width and height of a matrix of the enrichment panel, mm

_T2P = TextToPath()


def text_mm(text, size):
    """Width of a single line of text in millimetres."""
    width, _, _ = _T2P.get_text_width_height_descent(text, FontProperties(size=size), ismath=False)
    return width * PT


def fit_name(name, room, size=FS_SMALL):
    """The name on one line, or broken after a hyphen into two lines when it is wider than room (mm)."""
    if text_mm(name, size) <= room:
        return name
    cuts = [i for i, ch in enumerate(name) if ch == '-']
    if not cuts:
        return name
    best = min(cuts, key=lambda i: max(text_mm(name[:i + 1], size), text_mm(name[i + 1:], size)))
    return name[:best + 1] + '\n' + name[best + 1:]


def line_mm(size):
    return size * 1.18 * PT


def tick_labels(ticks):
    """Labels with the fewest decimals that keep every tick exact, thousands separated by a comma."""
    for digits in range(4):
        labels = [f"{t:,.{digits}f}" for t in ticks]
        if all(abs(float(s.replace(',', '')) - t) <= 1e-9 * max(1.0, abs(t)) for s, t in zip(labels, ticks)):
            return labels
    return [f"{t:,g}" for t in ticks]


def label_room(ticks, labels, lim, width, log=False):
    """Smallest white space (mm) between neighbouring tick labels of an axis width mm wide, and the largest
    distance by which a label reaches beyond either end of the axis."""
    f = np.log10 if log else float
    a, b = f(lim[0]), f(lim[1])
    pos = [(f(t) - a) / (b - a) * width for t in ticks]
    half = [text_mm(s, FS_SMALL) / 2 for s in labels]
    gap = min((pos[i + 1] - pos[i] - half[i] - half[i + 1] for i in range(len(ticks) - 1)), default=np.inf)
    over = max(max(half[i] - pos[i], pos[i] + half[i] - width) for i in range(len(ticks)))
    return gap, over


def fitted_ticks(candidates, lim, width, log=False):
    """The first candidate with at least two ticks whose labels keep MIN_TICK_GAP between them and reach at
    most TICK_OVERHANG beyond the axis; otherwise the candidate with the widest gap."""
    best = None
    for ticks in candidates:
        ticks = [float(t) for t in ticks]
        if len(ticks) < 2:
            continue
        labels = tick_labels(ticks)
        gap, over = label_room(ticks, labels, lim, width, log)
        if gap >= MIN_TICK_GAP and over <= TICK_OVERHANG:
            return ticks, labels
        if best is None or gap > best[0]:
            best = (gap, ticks, labels)
    return best[1], best[2]


def linear_ticks(lim, width):
    """Two or three round ticks inside lim for an axis width mm wide: the ticks of MaxNLocator, then every
    other one of them, then coarser steps."""
    full, thinned = [], []
    for nbins, steps in ((3, [1, 2, 2.5, 5, 10]), (3, [1, 2, 5, 10]), (2, [1, 2, 2.5, 5, 10]), (2, [1, 2, 5, 10]),
                         (1, [1, 2, 5, 10])):
        values = [t for t in MaxNLocator(nbins=nbins, steps=steps).tick_values(*lim)
                  if lim[0] - 1e-9 <= t <= lim[1] + 1e-9]
        if len(values) <= 3:
            full.append(values)
        if len(values) >= 3:
            halves = [values[::2], values[1::2]]
            thinned += sorted(halves, key=lambda h: label_room([float(t) for t in h], tick_labels(h), lim,
                                                               width)[1] if len(h) > 1 else np.inf)
    return fitted_ticks(full[:2] + thinned + full[2:], lim, width)


def log_ticks(lo, hi, lim, width):
    """Ticks of a log axis: the powers of ten within the values, else the outermost round numbers within them;
    when their labels crowd, the pair of round numbers inside lim that lies furthest apart and still fits."""
    decades = [t for t in (10, 100, 1000) if lo <= t <= hi]
    near = [t for t in ROUND_LOG_TICKS if lo <= t <= hi]
    first = decades if len(decades) >= 2 else ([near[0], near[-1]] if len(near) > 1 else near)
    inside = [t for t in ROUND_LOG_TICKS if lim[0] <= t <= lim[1]]
    pairs = sorted(([a, b] for i, a in enumerate(inside) for b in inside[i + 1:]), key=lambda p: -p[1] / p[0])
    return fitted_ticks([first] + pairs, lim, width, log=True)


def is_close(series, value):
    return np.isclose(series.astype(float), value)


def key_row():
    """Height of one key row at FS_SMALL, mm."""
    return KEY_ROW * FS_SMALL / KEY_ROW_FS


def vector_cells(ax, colours, seam=CELL_SEAM):
    """Draw a matrix of colours (rows x columns x RGB or RGBA) as one rectangle per cell and return them.

    The cells take the coordinates of imshow: cell (i, j) is centred at x = j, y = i and the first row is at
    the top; the limits of the axes are set to the matrix. Each rectangle has an edge of its own colour,
    seam points wide, which closes the joint between neighbouring cells."""
    colours = np.asarray(colours, dtype=float)
    n_rows, n_cols = colours.shape[:2]
    corners = [[(j - 0.5, i - 0.5), (j + 0.5, i - 0.5), (j + 0.5, i + 0.5), (j - 0.5, i + 0.5)]
               for i in range(n_rows) for j in range(n_cols)]
    flat = colours.reshape(n_rows * n_cols, -1)
    cells = PolyCollection(corners, facecolors=flat, edgecolors=flat, linewidths=seam, zorder=0)
    ax.add_collection(cells)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    return cells


def vector_colour_bar(bar, seam=CELL_SEAM):
    """Draw the colours of a colour bar as one rectangle per colour level instead of an image."""
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor('face')
    bar.solids.set_linewidth(seam)


def key_columns(widths, ncol, pad=1.4, spacing=1.2):
    """Width (mm) and number of rows of a key at FS_SMALL whose entries (text widths in mm) fill ncol columns
    one after the other, the first columns taking one entry more when the entries do not divide evenly;
    pad: the handle and its distance to the text, spacing: the distance between columns, both in em."""
    em = FS_SMALL * PT
    rows, larger = divmod(len(widths), ncol)
    counts = [rows + 1] * larger + [rows] * (ncol - larger)
    columns, start = [], 0
    for count in counts:
        if count:
            columns.append(max(widths[start:start + count]) + pad * em)
            start += count
    return sum(columns) + spacing * em * (len(columns) - 1), max(counts)


def maps_panel_geometry(width, height, span_x, span_y, key_widths):
    """Geometry of the three maps drawn alone on a page of width by height mm.

    span_x, span_y: extent of the slide, micrometres; key_widths: text widths of the key entries, mm.
    The maps are as large as the page allows and centred on it. The key takes one row beside the scale bar
    when PANEL_KEY_GAP is left between the two, else the fewest rows that fit the width, below the scale
    bar. Returns the left edge of the first map (x0), the white space between maps (gap), the top of the
    maps below the top of the content (top), their size (map_w, map_h), the place of the length of the scale
    bar (bar_label), the place of the key ('row' or 'below') and its columns (key_cols), the height of the
    row of the scale bar (bar_row), the height of the content with its margins (height) and the distance
    from the top of the page to the top of the content that centres it over the page (y0)."""
    m = PANEL_MARGIN
    top = m + line_mm(FS) + 0.6                  # the label above each map
    bar_row = 1.4 + line_mm(FS_SMALL) / 2 + 0.3  # the scale bar and its length below the maps

    def fitted(below):
        map_w = min((width - 2 * m - 2 * PANEL_MAP_GAP) / 3, (height - top - below - m) * span_x / span_y)
        return map_w, (width - 3 * map_w - 2 * PANEL_MAP_GAP) / 2

    n = len(key_widths)
    map_w, x0 = fitted(bar_row)
    bar_end = x0 + 1000.0 * map_w / span_x + 1.0 + text_mm('1 mm', FS_SMALL)
    row_w, _ = key_columns(key_widths, n)
    if width - x0 - row_w - bar_end >= PANEL_KEY_GAP:
        key, cols, below = 'row', n, bar_row
    else:
        key, cols, rows = 'below', 1, n
        for ncol in range(n, 0, -1):
            w, r = key_columns(key_widths, ncol)
            if w <= width - 2 * m:
                cols, rows = ncol, r
                break
        below = bar_row + 0.8 + rows * key_row()
        map_w, x0 = fitted(below)
    map_h = map_w * span_y / span_x
    content = top + map_h + below + m
    return dict(x0=x0, gap=PANEL_MAP_GAP, top=top, map_w=map_w, map_h=map_h, bar_label='beside', key=key,
                key_cols=cols, bar_row=bar_row, height=content, y0=(height - content) / 2)


def enrichment_panel_geometry(width, height, region_w, n_regions):
    """Geometry of the two enrichment matrices drawn alone on a page of width by height mm.

    region_w: width of the longest region name at FS_SMALL, mm; n_regions: columns of a matrix. From left to
    right: the reach of the rotated name of the first region (or, when that is wider, the niche strip of the
    first matrix with its axis name), the first matrix, the strip and axis name of the second, the second
    matrix, the colour bar with its ticks and its name on two lines at FS and, below the bar, the key. The
    matrices share the width that is left; their height is what the label above them and the region strip,
    the region names and the axis name below them leave. Returns the keys that the drawing of b reads: the
    top of the matrices (top), their height (body), width (heat_w) and left edges (heat_x), the angle of the
    region names (rotation), the distance from the matrices down to the axis name (label_dy), the left edge
    of the colour bar (bar_x) and of the key (key_x), the lines of the name of the colour bar (bar_lines) and
    its size (bar_fs)."""
    m = PANEL_MARGIN
    em = FS_SMALL * PT
    angle = math.radians(PANEL_B_ROTATION)
    top = m + line_mm(FS) + 0.6
    strip = B_GAP + B_STRIP + 1.5 * PT + line_mm(FS)   # strip, pad and axis name left of a matrix
    reach = region_w * math.cos(angle) + 0.5           # of the name of the first region left of its column
    mid = strip + 1.0
    bar = 1.8 + 2.5 * PT + text_mm(f"≤ −{ENRICH_LIMIT:g}", FS_SMALL) + 1.5 * PT + 2 * FS * PT + 0.6
    key = 1.4 * em + text_mm('row maximum', FS_SMALL) - 0.4
    right = 2.0 + max(bar, key)
    # the name of the first region ends below the centre of the first column
    first = 1.0 / (2 * n_regions)
    heat_w = (width - 2 * m - reach - mid - right) / (2 - first)
    x0 = m + reach - heat_w * first
    if x0 < m + strip:
        x0 = m + strip
        heat_w = (width - m - x0 - mid - right) / 2
    label_dy = B_GAP + B_STRIP + 1.5 + region_w * math.sin(angle) + 0.8 + 2.4
    body = height - top - label_dy - 0.2 - m
    bar_x = x0 + 2 * heat_w + mid + 2.0
    return dict(top=top, body=body, heat_w=heat_w, heat_x=[x0, x0 + heat_w + mid], rotation=PANEL_B_ROTATION,
                label_dy=label_dy, bar_x=bar_x, key_x=bar_x - 0.4, bar_lines=2, bar_fs=FS)


def platform_runs(runs):
    """Consecutive runs of one platform: [(platform, [index, ...]), ...]."""
    groups = []
    for i, run in enumerate(runs):
        name = dn.platform_of(run)
        if groups and groups[-1][0] == name:
            groups[-1][1].append(i)
        else:
            groups.append((name, [i]))
    return groups


def split_rows(runs, per_row):
    """Rows of at most per_row slides, cut at a platform boundary when one keeps every row within the limit."""
    n = len(runs)
    n_rows = math.ceil(n / per_row)
    if n_rows == 1:
        return [runs]
    bounds = [0]
    for _ in range(n_rows - 1):
        start = bounds[-1]
        target = start + math.ceil((n - start) / (n_rows - len(bounds) + 1))
        edges = [i for i in range(start + 1, min(start + per_row, n - 1) + 1)
                 if dn.platform_of(runs[i]) != dn.platform_of(runs[i - 1])
                 and n - i <= per_row * (n_rows - len(bounds))]
        cut = min(edges, key=lambda i: abs(i - target)) if edges else min(target, start + per_row)
        bounds.append(cut)
    bounds.append(n)
    return [runs[a:b] for a, b in zip(bounds[:-1], bounds[1:])]


def style_axis(ax, grid='y'):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.5)
    ax.tick_params(colors=INK2, labelsize=FS_SMALL, width=0.4, length=2, pad=1.5)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)


def shade(colour, t):
    rgb = np.array(to_rgb(colour))
    return tuple(rgb + (1.0 - rgb) * t)


def tone(colour, t):
    """The colour mixed with black (t < 0) or with white (t > 0) by |t|."""
    rgb = np.array(to_rgb(colour))
    return tuple(rgb * (1.0 + t)) if t < 0 else tuple(rgb + (1.0 - rgb) * t)


def niche_colours(enrich, region_colour):
    """A colour per niche: the hue of its most enriched region, shaded by size rank within it."""
    table = enrich.pivot(index='niche', columns='region', values='log2_enrichment')
    sizes = enrich.groupby('niche')['n_cells'].sum()
    top = table.idxmax(axis=1)
    colours, order = {}, []
    for region in table.columns:
        members = sizes[top[top == region].index].sort_values(ascending=False).index
        for i, niche in enumerate(members):
            t = 0.0 if len(members) == 1 else 0.6 * i / (len(members) - 1)
            colours[niche] = shade(region_colour[region], t)
            order.append(niche)
    return colours, order, table


def region_bounds(enrichment, summary, runs, lam, res):
    """Per slide: number of regions, cells inside the regions and the upper bound of max_enrichment.

    A niche k lying entirely within region r has log2 enrichment log2(N / n_r), the largest value
    any niche can reach in r; the bound of the summary is the mean of it over the regions. The cell
    counts per region are the same for every layer (the enrichment is computed on the same cells)."""
    rows = []
    sub = enrichment[is_close(enrichment['lambda'], lam) & is_close(enrichment['resolution'], res)]
    for run in runs:
        counts = sub[sub['run'] == run].groupby(['layer', 'region'])['n_cells'].sum().unstack()
        assert (counts.nunique(axis=0) == 1).all(), f"cells per region differ between layers on {run}"
        n_r = counts.iloc[0]
        total = float(n_r.sum())
        info = summary[(summary['run'] == run) & is_close(summary['lambda'], lam)
                       & is_close(summary['resolution'], res)]
        assert np.allclose(info['n_labelled_cells'], total), f"cells in regions differ on {run}"
        rows.append({'run': run, 'n_regions': len(n_r), 'n_cells': int(info['n_cells'].iloc[0]),
                     'n_cells_in_regions': int(total), 'bound': float(np.log2(total / n_r).mean())})
    return pd.DataFrame(rows).set_index('run')


def text_values(summary, bounds, runs, annotated, layers, lam, res, tol=1e-6):
    """The numbers that describe c, d and h, as (quantity, value, how) rows."""
    out = []

    def add(key, value, how):
        out.append({'quantity': key, 'value': value, 'how': how})

    default = summary[is_close(summary['lambda'], lam) & is_close(summary['resolution'], res)]
    # c: range of the summary over the layers, its bound, the layers at the bound, the highest layers
    highest = {}
    for run in annotated:
        x = default[default['run'] == run].set_index('layer')['max_enrichment'].reindex(layers)
        bound = bounds.loc[run, 'bound']
        assert (x <= bound + tol).all(), f"max_enrichment above its bound on {run}"
        name = dn.slide_name(run)
        add(f"c_min[{name}]", round(x.min(), 3), 'smallest max_enrichment over the layers, default setting')
        add(f"c_max[{name}]", round(x.max(), 3), 'largest max_enrichment over the layers, default setting')
        add(f"c_bound[{name}]", round(bound, 3), 'mean over the regions of log2(N / n_r)')
        add(f"c_range_2dp[{name}]", f"{x.min():.2f} to {x.max():.2f}; bound {bound:.2f}",
            'range over the layers and bound, each rounded once to two decimals from the full value')
        add(f"c_fold_min_max[{name}]", f"{2 ** x.min():.1f} to {2 ** x.max():.1f}", '2 to the power of the range')
        add(f"c_bound_fold[{name}]", f"{2 ** bound:.1f}", '2 to the power of the bound')
        at_bound = [dn.method_name(l) for l in layers if abs(x[l] - bound) <= tol]
        add(f"c_layers_at_bound[{name}]", '; '.join(at_bound) or 'none', f"layers within {tol:g} of the bound")
        top = [l for l in layers if x[l] >= x.max() - tol]
        add(f"c_highest_layers[{name}]", '; '.join(dn.method_name(l) for l in top),
            f"layers within {tol:g} of the largest value")
        for l in top:
            highest[l] = highest.get(l, 0) + 1
    every = default[default['run'].isin(annotated)]['max_enrichment']
    if len(every):
        add('c_range_all_region_slides_2dp',
            f"{every.min():.2f} to {every.max():.2f} ({2 ** every.min():.1f}- to {2 ** every.max():.1f}-fold)",
            'range over the region slides and layers, rounded once from the full value')
    always = [dn.method_name(l) for l in layers if highest.get(l, 0) == len(annotated)]
    add('c_layer_highest_on_every_region_slide', '; '.join(always) or 'none',
        f"layers highest or tied highest on all {len(annotated)} region slides")
    add('c_highest_counts', '; '.join(f"{dn.method_name(l)} {highest[l]}" for l in layers if l in highest),
        'region slides on which each layer is highest or tied highest')

    # d: is CHAOS lowest at the largest lambda, per slide and layer, at each resolution
    lam_max = float(summary['lambda'].max())
    for r in sorted(summary['resolution'].astype(float).round(2).unique()):
        x = summary[is_close(summary['resolution'], r)]
        table = x.pivot_table(index=['run', 'layer'], columns='lambda', values='chaos')
        lowest = table.idxmin(axis=1).astype(float)
        hit = np.isclose(lowest, lam_max)
        misses = [f"{dn.slide_name(run)} {dn.method_name(layer)} (lowest at lambda {lowest[(run, layer)]:g})"
                  for (run, layer), ok in zip(table.index, hit) if not ok]
        add(f"d_lowest_at_lambda_{lam_max:g}[res {r:g}]", f"{int(hit.sum())} of {len(table)}",
            'slide and layer pairs whose CHAOS is lowest at the largest lambda')
        add(f"d_exceptions[res {r:g}]", '; '.join(misses) or 'none', 'the other pairs')
    allres = summary.pivot_table(index=['run', 'layer', 'resolution'], columns='lambda', values='chaos')
    hit = np.isclose(allres.idxmin(axis=1).astype(float), lam_max)
    add(f"d_lowest_at_lambda_{lam_max:g}[all resolutions]", f"{int(hit.sum())} of {len(allres)}",
        'slide, layer and resolution triples')
    best = {}
    for run in runs:
        x = default[default['run'] == run].set_index('layer')['chaos']
        best[run] = x.idxmin()
    add('d_distinct_lowest_layers_default', len(set(best.values())),
        f"distinct layers with the lowest CHAOS over the {len(runs)} slides, default setting")
    add('d_lowest_layer_counts', '; '.join(f"{dn.method_name(l)} {list(best.values()).count(l)}"
                                           for l in layers if l in best.values()),
        'slides on which each layer has the lowest CHAOS, default setting')

    # h: number of niches at the default setting
    add('h_n_niches_min', int(default['n_niches'].min()), 'smallest number of niches, default setting')
    add('h_n_niches_max', int(default['n_niches'].max()), 'largest number of niches, default setting')
    most, alone, ties = {}, {}, []
    for run in runs:
        x = default[default['run'] == run].set_index('layer')['n_niches']
        top = list(x[x == x.max()].index)
        for l in top:
            most[l] = most.get(l, 0) + 1
        if len(top) == 1:
            alone[top[0]] = alone.get(top[0], 0) + 1
        else:
            ties.append(f"{dn.slide_name(run)}: {', '.join(dn.method_name(l) for l in top)} ({int(x.max())})")
    add('h_most_niches_counts', '; '.join(f"{dn.method_name(l)} {most[l]}" for l in layers if l in most),
        f"slides (of {len(runs)}) on which each layer has the most niches, ties counted for each layer")
    add('h_most_niches_alone_counts', '; '.join(f"{dn.method_name(l)} {alone[l]}" for l in layers if l in alone),
        'slides on which each layer alone has the most niches')
    add('h_most_niches_ties', '; '.join(ties) or 'none', 'slides on which several layers share the most niches')
    return pd.DataFrame(out)


def load_saver(path):
    if not path:
        return None
    spec = importlib.util.spec_from_file_location('svg_text', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.save_figure


class Page:
    """A figure placed in millimetres from its top left corner."""

    def __init__(self, height):
        self.H = height
        self.fig = plt.figure(figsize=(FIG_W / 25.4, height / 25.4))

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / FIG_W, 1 - (y + h) / self.H, w / FIG_W, h / self.H])

    def text(self, x, y, s, **kwargs):
        kwargs.setdefault('color', INK)
        return self.fig.text(x / FIG_W, 1 - y / self.H, s, **kwargs)

    def hline(self, x0, x1, y, **kwargs):
        self.fig.add_artist(Line2D([x0 / FIG_W, x1 / FIG_W], [1 - y / self.H] * 2,
                                   transform=self.fig.transFigure, **kwargs))

    def letter(self, x, y, s):
        self.text(x, y, s, fontsize=FS_LETTER, fontweight='bold', ha='left', va='top')

    def rect(self, x, y, w, h, **kwargs):
        """A rectangle whose upper left corner is at (x, y) mm."""
        self.fig.add_artist(Rectangle((x / FIG_W, 1 - (y + h) / self.H), w / FIG_W, h / self.H,
                                      transform=self.fig.transFigure, **kwargs))

    def dot(self, x, y, **kwargs):
        """A marker centred at (x, y) mm."""
        self.fig.add_artist(Line2D([x / FIG_W], [1 - y / self.H], transform=self.fig.transFigure,
                                   linestyle='', **kwargs))

    def line(self, xs, ys, **kwargs):
        self.fig.add_artist(Line2D([x / FIG_W for x in xs], [1 - y / self.H for y in ys],
                                   transform=self.fig.transFigure, **kwargs))

    def legend(self, x, y, handles, loc='upper left', **kwargs):
        """A key whose upper left corner (or the point named by loc) is at (x, y) mm."""
        kwargs.setdefault('fontsize', FS_SMALL)
        kwargs.setdefault('frameon', False)
        kwargs.setdefault('borderpad', 0)
        return self.fig.legend(handles=handles, loc=loc,
                               bbox_to_anchor=(x / FIG_W, 1 - y / self.H),
                               bbox_transform=self.fig.transFigure, borderaxespad=0, **kwargs)


def facet_header_height(names):
    lines = max(n.count('\n') + 1 for n in names)
    return 0.5 + lines * line_mm(FS_SMALL) + 0.9 + line_mm(FS_SMALL)


def facet_headers(page, boxes, runs, names):
    """Slide names above facets and, above them, a rule in the platform colour with the platform name.

    boxes: (x, y_top, w) in mm for each facet."""
    lines = max(n.count('\n') + 1 for n in names)
    for (x, top, w), name in zip(boxes, names):
        page.text(x + w / 2, top - 0.5, name, ha='center', va='bottom', fontsize=FS_SMALL, color=INK,
                  linespacing=1.0)
    rule = boxes[0][1] - 0.5 - lines * line_mm(FS_SMALL) - 0.6
    for name, idx in platform_runs(runs):
        x0, x1 = boxes[idx[0]][0], boxes[idx[-1]][0] + boxes[idx[-1]][2]
        colour = dn.PLATFORM_COLORS[name]
        page.hline(x0 + 0.3, x1 - 0.3, rule, color=colour, linewidth=0.7, solid_capstyle='butt')
        page.text((x0 + x1) / 2, rule - 0.3, name, ha='center', va='bottom', fontsize=FS_SMALL,
                  color=colour, fontweight='bold')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tables', required=True, help='folder written by aggregate_niches.py')
    parser.add_argument('--out', required=True, help='output root of run_niches.py (example slide)')
    parser.add_argument('--root', required=True, help='cohort output root (metadata of the example slide)')
    parser.add_argument('--dest', required=True)
    parser.add_argument('--stem', required=True, help='file name stem of the figure')
    parser.add_argument('--svg_text', default='', help='svg_text.py whose save_figure writes the SVG')
    parser.add_argument('--example_run', default='Xenium-Colon-300')
    parser.add_argument('--example_layers', default='spanorm-logpac,spanorm-pearson')
    parser.add_argument('--exclude_region_runs', nargs='*', default=[],
                        help='runs whose region diagnostics are not drawn')
    parser.add_argument('--split_before', nargs='*', default=[], choices=['bc', 'd', 'e', 'fg', 'h'],
                        help='start a new page at each of these blocks')
    parser.add_argument('--no_source_data', action='store_true',
                        help='write the figure files only (the Source Data of the same tables exist elsewhere)')
    parser.add_argument('--page_width', type=float, default=180.0, help='width of every page, mm')
    parser.add_argument('--values', default='', help='CSV for the numbers that describe c, d and h')
    parser.add_argument('--layout', default='pages', choices=['pages', 'onepage'],
                        help='pages: the blocks as drawn so far (cut by --split_before); onepage: every panel on '
                             'one page, d and h as matrices and e as a grid of small matrices')
    parser.add_argument('--panel', default='', choices=['maps', 'enrichment'],
                        help='draw one panel of the example slide alone, without a letter: the maps of a or the '
                             'matrices of b')
    parser.add_argument('--panel_size', type=float, nargs=2, default=None, metavar=('WIDTH', 'HEIGHT'),
                        help='page of --panel, mm (default 118 46 for maps, 62 46 for enrichment)')
    parser.add_argument('--raster_dpi', type=float, default=600,
                        help='resolution of the rasterised points inside the SVG and the PDF')
    args = parser.parse_args()
    onepage = args.layout == 'onepage'
    if onepage and args.split_before:
        parser.error('--split_before does not apply to --layout onepage')
    if args.panel and (onepage or args.split_before):
        parser.error('--panel draws one panel alone: not with --layout onepage or --split_before')
    if args.panel_size and not args.panel:
        parser.error('--panel_size applies to --panel')
    global FIG_W, FS, FS_SMALL
    FIG_W = args.page_width
    alone = bool(args.panel)
    if alone:
        FS, FS_SMALL = PANEL_FS, PANEL_FS_SMALL
    os.makedirs(args.dest, exist_ok=True)
    lam0, res0 = 0.8, 0.8
    save_figure = load_saver(args.svg_text)

    def source(frame, panel, **kwargs):
        # the one-page layout writes only the panels whose content differs from the paged layout
        if onepage and panel not in ONEPAGE_SOURCE:
            return
        if not args.no_source_data:
            # a panel drawn alone is named by its stem: its letter is left out of the file name
            suffix = panel[1:] if args.panel else f"_{panel}"
            frame.to_csv(os.path.join(args.dest, f"{args.stem}_source_data{suffix}.csv"), **kwargs)

    def names(frame, run='run', layer='layer', suffix=''):
        """Insert the printed slide and normalization names beside their keys."""
        out = frame.copy()
        if run in out.columns:
            out.insert(out.columns.get_loc(run) + 1, 'slide', out[run].map(dn.slide_name))
        for col in ([layer] if isinstance(layer, str) else layer):
            if col in out.columns:
                target = 'normalization' + col[len('layer'):] if col.startswith('layer') else f"{col}_name"
                out.insert(out.columns.get_loc(col) + 1, target, out[col].map(dn.method_name))
        return out

    plt.rcParams.update({'font.size': FS, 'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                         'svg.hashsalt': 'bistro-niches', 'axes.linewidth': 0.5,
                         'axes.unicode_minus': False, 'mathtext.default': 'regular'})

    # ------------------------------------------------------------ data
    summary = pd.read_csv(os.path.join(args.tables, 'niche_summary.csv'))
    ari = pd.read_csv(os.path.join(args.tables, 'niche_pairwise_ari.csv'))
    seeds = pd.read_csv(os.path.join(args.tables, 'niche_seed_replicates.csv'))
    enrichment = pd.read_csv(os.path.join(args.tables, 'niche_enrichment.csv'))
    slides = pd.read_csv(SLIDES_CSV).fillna('').set_index('run')
    runs = sorted(set(summary['run']), key=lambda r: dn.SLIDE_ORDER[dn.run_of(r)])
    annotated = [r for r in runs if r in slides.index and slides.loc[r, 'regions'] == 'pathologist'
                 and r not in args.exclude_region_runs]
    layers = [l for l in LAYERS if l in set(summary['layer'])]
    xpos = {layer: i for i, layer in enumerate(layers)}
    default = summary[is_close(summary['lambda'], lam0) & is_close(summary['resolution'], res0)]
    region_info = region_bounds(enrichment, summary, annotated, lam0, res0)
    values = text_values(summary, region_info, runs, annotated, layers, lam0, res0)
    if args.values:
        values.to_csv(args.values, index=False)
        with pd.option_context('display.max_colwidth', 400, 'display.width', 250):
            print(values[['quantity', 'value']].to_string(index=False))
    marker_of = {run: SLIDE_MARKERS[i % len(SLIDE_MARKERS)] for i, run in enumerate(annotated)}
    xenium = dn.PLATFORM_COLORS['Xenium']
    # c and g: one shade of the Xenium blue per slide, dark to light in slide order, beside the marker shape
    tones = np.linspace(-0.5, 0.4, len(annotated)) if len(annotated) > 1 else [0.0]
    colour_of = {run: tone(xenium, t) for run, t in zip(annotated, tones)}

    def slide_marker(run, size):
        """Marker, size and drawing depth of a slide in c and g."""
        m = marker_of[run]
        return m, size * MARKER_SCALE.get(m, 1.0), 3.0 + 0.1 * MARKER_DEPTH.get(m, 0)

    rng = np.random.default_rng(7)

    ex = args.example_run
    pair = [l for l in args.example_layers.split(',') if l][:2]
    meta_path = glob.glob(os.path.join(args.root, ex, 'norm', '*_metadata.csv'))[0]
    regions_path = glob.glob(os.path.join(args.out, ex, '*_cell_regions.csv'))[0]
    head = pd.read_csv(meta_path, nrows=0)
    meta = pd.read_csv(meta_path, usecols=[head.columns[0], 'x_global_um', 'y_global_um'],
                       dtype={head.columns[0]: str}).set_index(head.columns[0])
    regions = pd.read_csv(regions_path, dtype=str, keep_default_na=False).set_index('cell_ID')['region']
    meta = meta.loc[regions.index]
    x, y = meta['x_global_um'].to_numpy(), meta['y_global_um'].to_numpy()
    region_names = sorted(set(regions) - {'None'})
    region_colour = {name: dn.region_colour(name) for name in region_names}
    niche_maps, enrichment_counts = [], {}
    for layer in pair:
        labels_path = glob.glob(os.path.join(args.out, ex, f"*_niche_labels_{layer}_lambda{lam0}_res{res0}.csv"))[0]
        sub = enrichment[(enrichment['run'] == ex) & (enrichment['layer'] == layer)
                         & is_close(enrichment['lambda'], lam0) & is_close(enrichment['resolution'], res0)]
        niche = pd.read_csv(labels_path, dtype={'cell_ID': str}).set_index('cell_ID')['niche'].reindex(regions.index)
        colours, order, table = niche_colours(sub, region_colour)
        enrichment_counts[layer] = sub.groupby('niche')['n_cells'].sum()
        niche_maps.append((layer, niche, colours, order, table.loc[order, region_names]))

    # ------------------------------------------------------------ geometry
    span_x, span_y = np.nanmax(x) - np.nanmin(x), np.nanmax(y) - np.nanmin(y)
    # three maps from 12 mm with 3 mm between them, then the key of the regions within the page
    a_key_w = (1.0 + 0.4) * FS_SMALL * PT + max(text_mm(n, FS_SMALL) for n in region_names + [dn.OUTSIDE_REGIONS])
    map_w = min(44.0, (FIG_W - 1.5 - 12.0 - 9.0 - a_key_w) / 3)
    map_h = min(map_w * span_y / span_x, 40.0)
    map_w = map_h * span_x / span_y
    a_top = 3.2 if onepage else 3.6
    # left edge of the first map, white space between the maps and before the key, room below the maps
    a_x0, a_gap, a_bottom = 12.0, 3.0, 4.6
    height_a = a_top + map_h + a_bottom

    facets_x0, facets_x1 = LEFT_LABELS, FIG_W - 1.0
    facet_rows = split_rows(runs, MAX_FACETS)
    facet_body, facet_bottom = 23.0, 7.2

    def facet_layout(row):
        pitch = (facets_x1 - facets_x0) / len(row) if len(facet_rows) > 1 else \
            (facets_x1 - facets_x0) / max(len(row), 1)
        width = pitch - 1.8
        labels = [fit_name(dn.slide_name(r), pitch - 1.6) for r in row]
        return pitch, width, labels

    def per_slide_height():
        total = 0.0
        for k, row in enumerate(facet_rows):
            _, _, labels = facet_layout(row)
            total += facet_header_height(labels) + facet_body + (3.4 if k < len(facet_rows) - 1 else 0.0)
        return total + facet_bottom

    # e: six matrices per row, each as large as the row allows (rows of the layer names at about 5.7 pt);
    # the colour bar sits right of the rows, or in the free place of the last row when the right margin
    # would make the matrices smaller than 22 mm
    n_cols_e = 6
    e_rows = split_rows(runs, n_cols_e)
    e_x1 = FIG_W - 15.0
    e_bar_in_row = (e_x1 - LEFT_LABELS) / n_cols_e - 2.6 < 22.0 and len(e_rows[-1]) < n_cols_e
    if e_bar_in_row:
        e_x1 = FIG_W - 1.0
    e_pitch = (e_x1 - LEFT_LABELS) / n_cols_e
    e_size = min(e_pitch - 2.6, 22.0)

    def e_layout(row):
        return [fit_name(dn.slide_name(r), e_pitch - 1.4) for r in row]

    height_e = sum(facet_header_height(e_layout(row)) + e_size + 1.6 for row in e_rows)
    bc_top, b_body = (3.4, B1_BODY) if onepage else (4.0, 26.0)
    # b: the region names below the maps at b_rotation degrees, the axis name below them
    if onepage:
        b_rotation = 30
        region_w = max(text_mm(n, FS_SMALL) for n in region_names)
        # the first region name ends within the page
        b_x0 = max(11.7, 0.5 + region_w * math.cos(math.radians(b_rotation))
                   + line_mm(FS_SMALL) * math.sin(math.radians(b_rotation)) - 2.1)
        b_heat_x = [b_x0, b_x0 + 32.0]
        b_label_dy = B_GAP + B_STRIP + 1.5 + region_w * math.sin(math.radians(b_rotation)) + 0.8 + 2.4
    else:
        b_rotation, b_heat_x, b_label_dy = 40, [11.7, 43.7], 18.7
    height_bc = bc_top + b_body + b_label_dy + 0.2
    em = FS_SMALL * PT  # one em of the keys, mm
    # c: the axes end where the key of the slides still fits on the page; the axes reach down to where
    # the rotated normalization names end at the bottom of b
    c_key_w = 1.6 * em + 0.4 * em + max([text_mm(dn.slide_name(r), FS_SMALL) for r in annotated] or [0.0])
    c_letter_x, c_x0 = 84.5, 98.0
    c_w = min(47.0, FIG_W - 1.5 - c_x0 - 2.5 - c_key_w)
    c_drop = max(text_mm(dn.method_name(l), FS_SMALL) for l in layers) * math.sin(math.radians(45)) + 1.6
    c_body = height_bc - bc_top - c_drop - 0.6
    # f and g share a row when the keys of g fit above its axes (slides in two columns, then lambda);
    # otherwise f takes the page width and g sits below it, its keys on its right
    f_w = 92.0 if len(runs) <= MAX_FACETS else 98.0
    g_names = [text_mm(dn.slide_name(r), FS_SMALL) for r in annotated] or [0.0]
    half = math.ceil(len(g_names) / 2)
    g_cols = [max(g_names[:half]), max(g_names[half:] or [0.0])]
    g_keys_w = sum(1.0 * em + 0.3 * em + w for w in g_cols) + 1.0 * em + 3.0 + \
        1.0 * em + 0.3 * em + text_mm(f"λ {lam0:g} (right)", FS_SMALL)
    fg_stacked = 14.0 + f_w + 6.0 + 3.5 + g_keys_w > FIG_W - 0.5
    g_key_w = 1.0 * em + 0.3 * em + max(g_names + [text_mm(f"λ {lam0:g} (right)", FS_SMALL)])
    if fg_stacked:
        f_w = FIG_W - 1.0 - 14.0
        header_fg = 7.2
        height_f, height_g = header_fg + 28.0 + 15.0, 2.5 + 28.0 + 12.0
        height_fg = height_f + GAP + height_g
    else:
        header_fg = max(7.2, 1.0 + math.ceil(len(annotated) / 2) * KEY_ROW + 2.0)
        height_fg = header_fg + 28.0 + 15.0
    f_body, g_body = 28.0, 28.0
    blocks = ['a', 'bc', 'd', 'e', 'fg', 'h']
    heights = {'a': height_a, 'bc': height_bc, 'd': per_slide_height(), 'e': height_e,
               'fg': height_fg, 'h': per_slide_height()}
    cuts = sorted({blocks.index(b) for b in args.split_before})
    bounds = [0] + cuts + [len(blocks)]
    pages_blocks = [blocks[a:b] for a, b in zip(bounds[:-1], bounds[1:])]

    # ------------------------------------------------------------ one-page geometry
    # d: one row per slide, platforms apart by GROUP_GAP_MM and named left of the slide names; per
    # normalization three cells (lambda 0, 0.2, 0.8); the colour bar and the keys right of the matrix
    slide_groups = platform_runs(runs)
    rows_mm = len(runs) * ROW_MM + (len(slide_groups) - 1) * GROUP_GAP_MM
    group_label_w = max(text_mm(name, FS_SMALL) for name, _ in slide_groups)
    slide_name_w = max(text_mm(dn.slide_name(r), FS_SMALL) for r in runs)
    d1_x0 = 1.0 + group_label_w + 1.2 + slide_name_w + 1.0
    d1_right = 27.0                       # colour bar and keys right of the matrix, mm
    d1_pitch = (FIG_W - 1.0 - d1_right - 2.0 - d1_x0 + TRIPLET_GAP_MM) / len(layers)
    d1_cell = (d1_pitch - TRIPLET_GAP_MM) / 3
    d1_names = [fit_name(dn.method_name(l), d1_pitch - 0.4) for l in layers]
    d1_header = 0.6 + max(n.count('\n') + 1 for n in d1_names) * line_mm(FS_SMALL)
    height_d1 = d1_header + rows_mm

    def d1_row_y(i):
        """Top of row i of d and of the matrix of h counted from the top of the matrix, mm."""
        group = next(k for k, (_, idx) in enumerate(slide_groups) if i in idx)
        return i * ROW_MM + group * GROUP_GAP_MM

    # e: rows of at most 11 matrices without labels; the key matrix that names rows and columns in the
    # first free place, its names right of it; the colour bar right of the last row
    e1_rows = split_rows(runs, 11)
    e1_key_row = next((k for k, row in enumerate(e1_rows) if len(row) < 11), None)
    e1_x0, e1_gap, e1_leader = E1_X0, 1.4, 2.4
    e1_bar_room = 9.0   # colour bar right of the last row with its ticks and label, mm
    layer_name_w = max(text_mm(dn.method_name(l), FS_SMALL) for l in layers)
    e1_slots = max(len(row) + (1 if k == e1_key_row else 0) for k, row in enumerate(e1_rows))

    def e1_name(run):
        """The slide name on one line when it is at most E1_ONE_LINE wide, else broken after the dataset label."""
        name = dn.slide_name(run)
        if text_mm(name, FS_SMALL) <= E1_ONE_LINE or '-' not in name:
            return name
        cut = name.index('-') + 1
        return name[:cut] + '\n' + name[cut:]

    def e1_labels(row):
        return [e1_name(r) for r in row]

    # least distance between the left edges of neighbouring places (the matrices are centred under their
    # names): the names of both keep E1_NAME_GAP apart in every row
    e1_need = [0.0] * (e1_slots - 1)
    for row in e1_rows:
        widths = [max(text_mm(s, FS_SMALL) for s in label.split('\n')) for label in e1_labels(row)]
        for i in range(len(row) - 1):
            e1_need[i] = max(e1_need[i], (widths[i] + widths[i + 1]) / 2 + E1_NAME_GAP)

    def e1_places(size):
        xs = [e1_x0]
        for need in e1_need:
            xs.append(xs[-1] + max(size + e1_gap, need))
        return xs

    def e1_fits(size):
        # the key row: its matrices, the key matrix and its names; the other rows: their matrices and the bar
        xs = e1_places(size)
        for k, row in enumerate(e1_rows):
            right = xs[len(row)] + size + e1_leader + layer_name_w + 0.6 if k == e1_key_row else \
                xs[len(row) - 1] + size + e1_bar_room + 1.0
            if right > FIG_W:
                return False
        return True

    e1_size = 16.0
    while e1_size > 6.0 and not e1_fits(e1_size):
        e1_size -= 0.05
    e1_x = e1_places(e1_size)

    height_e1 = sum(facet_header_height(e1_labels(row)) + e1_size for row in e1_rows) + \
        1.6 * (len(e1_rows) - 1)
    # f over the page width, lower than in the paged layout; the slide names at F1_ROTATION degrees below it
    # (tick and pad, then the rotated line)
    f1_angle = math.radians(F1_ROTATION)
    f1_names = 1.25 + max(text_mm(dn.slide_name(r), FS_SMALL) for r in runs) * math.sin(f1_angle) + \
        line_mm(FS_SMALL) * math.cos(f1_angle)
    h1_names = max(text_mm(dn.slide_name(r), FS_SMALL) for r in runs) * math.sin(math.radians(H1_ROTATION)) + 1.8
    f1_header = 7.2
    height_f1 = f1_header + F1_BODY + f1_names
    # g and h in one row: h on the right (one row per normalization, one column per slide), g on the left
    h1_col = 2.6
    h1_names_w = layer_name_w + 1.0
    h1_header = 3.6
    h1_bar_w = 1.6 + 1.8 + 1.0 + text_mm('1,000', FS_SMALL) + 1.5 + line_mm(FS_SMALL)
    h1_w = 2.2 + h1_names_w + len(runs) * h1_col + (len(slide_groups) - 1) * 0.6 + h1_bar_w
    h1_x = FIG_W - 0.5 - h1_w
    h1_rows = len(layers) * ROW_MM
    height_gh1 = h1_header + h1_rows + h1_names
    g1_drop = max(text_mm(dn.method_name(l), FS_SMALL) for l in layers) * math.sin(math.radians(45)) + 1.6
    if onepage:
        blocks = ['a', 'bc', 'd1', 'e1', 'f1', 'gh1']
        heights = {'a': height_a, 'bc': height_bc, 'd1': height_d1, 'e1': height_e1, 'f1': height_f1,
                   'gh1': height_gh1}
        pages_blocks = [blocks]
        f_body = F1_BODY
        g_body = height_gh1 - 2.5 - g1_drop
        # a: the maps take the height that the other blocks leave within ONEPAGE_H, at most what the page
        # width allows beside the key; the white space left over is spread between the maps and the key,
        # whose right edge meets the right margin; the scale bar is labelled beside it
        a_x0, a_bottom = A1_X0, 3.0
        a_free = FIG_W - 0.5 - a_x0 - a_key_w
        rest = 2.0 + ONE_GAP * (len(blocks) - 1) + sum(heights[b] for b in blocks if b != 'a')
        map_h = min((ONEPAGE_H - rest - a_top - a_bottom),
                    (a_free - 3 * A1_GAP) / 3 * span_y / span_x)
        map_w = map_h * span_x / span_y
        a_gap = (a_free - 3 * map_w) / 3
        height_a = a_top + map_h + a_bottom
        heights['a'] = height_a
    # a and b in the figure: the geometry that their drawing reads
    geo_a = dict(x0=a_x0, gap=a_gap, top=a_top, map_w=map_w, map_h=map_h,
                 bar_label='beside' if onepage else 'below', key='right')
    geo_b = dict(top=bc_top, body=b_body, heat_w=21.0, heat_x=b_heat_x, rotation=b_rotation,
                 label_dy=b_label_dy, bar_x=70.0, key_x=69.6, bar_lines=2 if onepage else 1, bar_fs=FS_SMALL)
    map_titles = ['Pathologist regions'] + [f"Niches, {dn.method_name(layer)}" for layer, *_ in niche_maps]

    # ------------------------------------------------------------ a: the example slide
    def draw_maps(page, y0, geo, letter=None):
        """The three maps with their labels, the scale bar and the key of the regions. geo: the left edge of
        the first map (x0), the white space between maps (gap), their top below y0 (top) and their size
        (map_w, map_h), the place of the length of the scale bar (bar_label: 'beside' or 'below' the bar) and
        of the key (key: 'right' of the maps with its title, on the 'row' of the scale bar, or 'below' that
        row in key_cols columns, bar_row below the maps)."""
        if letter:
            page.letter(0.6, y0, letter)
        map_w, map_h = geo['map_w'], geo['map_h']
        xs = [geo['x0'] + i * (map_w + geo['gap']) for i in range(3)]
        top = y0 + geo['top']
        point_colours = [[region_colour.get(r, UNLABELLED) for r in regions]]
        point_colours += [[colours.get(k, UNLABELLED) for k in niche.to_numpy()]
                          for _, niche, colours, _, _ in niche_maps]
        for i in range(3):
            ax = page.axes(xs[i], top, map_w, map_h)
            ax.scatter(x, y, c=point_colours[i], s=0.06, marker='.', linewidths=0, rasterized=True)
            ax.set_xlim(np.nanmin(x), np.nanmax(x))
            ax.set_ylim(np.nanmax(y), np.nanmin(y))
            ax.set_aspect('equal', adjustable='box', anchor='N')
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            page.text(xs[i] + map_w / 2, top - 0.6, map_titles[i], fontsize=FS, ha='center', va='bottom')
            if i == 0:
                bar = 1000.0 * map_w / span_x
                page.hline(xs[0], xs[0] + bar, top + map_h + 1.4, color=INK, linewidth=1.0,
                           solid_capstyle='butt')
                if geo['bar_label'] == 'beside':
                    # the length beside the bar
                    page.text(xs[0] + bar + 1.0, top + map_h + 1.4, '1 mm', fontsize=FS_SMALL, color=INK2,
                              ha='left', va='center')
                else:
                    page.text(xs[0], top + map_h + 1.9, '1 mm', fontsize=FS_SMALL, color=INK2, ha='left', va='top')
        handles = [Patch(facecolor=region_colour[n], edgecolor='none', label=n) for n in region_names]
        handles.append(Patch(facecolor=UNLABELLED, edgecolor='none', label=dn.OUTSIDE_REGIONS))
        if geo['key'] == 'right':
            key_x = xs[2] + map_w + geo['gap']
            page.legend(key_x, top + map_h / 2 - (len(handles) + 1) * 1.6, handles, title='Region',
                        title_fontsize=FS_SMALL, handlelength=1.0, handleheight=0.8, handletextpad=0.4,
                        labelspacing=0.35, alignment='left')
        elif geo['key'] == 'row':
            # one row at the height of the scale bar that ends at the right edge of the last map
            page.legend(xs[2] + map_w, top + map_h + 1.4, handles, loc='center right', ncol=len(handles),
                        handlelength=1.0, handleheight=0.8, handletextpad=0.4, labelspacing=0.35,
                        columnspacing=1.2)
        else:
            # below the row of the scale bar, centred under the maps
            page.legend((xs[0] + xs[2] + map_w) / 2, top + map_h + geo['bar_row'] + 0.8, handles,
                        loc='upper center', ncol=geo['key_cols'], handlelength=1.0, handleheight=0.8,
                        handletextpad=0.4, labelspacing=0.35, columnspacing=1.2)
        cells = pd.DataFrame({'cell_ID': regions.index, 'x_global_um': x, 'y_global_um': y,
                              'region': regions.to_numpy()})
        for layer, niche, *_ in niche_maps:
            cells[f"niche_{layer}"] = niche.to_numpy()
        source(cells, 'A', index=False)

    # ------------------------------------------------------------ b: enrichment of the niches in the regions
    def draw_enrichment(page, y0, geo, letter=None):
        """The two enrichment matrices with their strips, the colour bar and the key. geo: the top of the
        matrices below y0 (top), their height (body), width (heat_w) and left edges (heat_x), the angle of
        the region names (rotation), the distance from the matrices down to the axis name (label_dy), the left
        edge of the colour bar (bar_x) and of the key (key_x) and the lines of the name of the colour bar
        (bar_lines)."""
        top, body = y0 + geo['top'], geo['body']
        if letter:
            page.letter(0.6, y0, letter)
        image = None
        heat_w, strip_w = geo['heat_w'], B_STRIP
        heat_x = geo['heat_x']       # left edge of each matrix, mm
        b_gap, b_rotation, b_label_dy = B_GAP, geo['rotation'], geo['label_dy']
        cmap = DIVERGING.copy()
        cmap.set_bad(NO_CELLS)
        norm = Normalize(-ENRICH_LIMIT, ENRICH_LIMIT)

        def cells(ax, colours):
            # a strip of colours: an image in the figure, rectangles in a panel drawn alone
            if alone:
                vector_cells(ax, colours)
            else:
                ax.imshow(colours, aspect='auto', interpolation='nearest')

        hex_of = lambda c: '#%02x%02x%02x' % tuple(int(round(255 * v)) for v in to_rgb(c))  # noqa: E731
        for (layer, niche, colours, order, table), hx in zip(niche_maps, heat_x):
            values = table.to_numpy(dtype=float)
            shown = np.where(np.isneginf(values), np.nan, np.clip(values, -ENRICH_LIMIT, ENRICH_LIMIT))
            # niche strip (left, set apart from the matrix by b_gap): the colour of each niche in a
            strip = page.axes(hx - b_gap - strip_w, top, strip_w, body)
            cells(strip, np.array([[to_rgb(colours[k])] for k in order]))
            strip.set_xticks([])
            strip.set_yticks([])
            for side in strip.spines.values():
                side.set_visible(False)
            strip.set_ylabel('Niches', fontsize=FS, color=INK2, labelpad=1.5)
            ax = page.axes(hx, top, heat_w, body)
            if alone:
                vector_cells(ax, cmap(norm(np.ma.masked_invalid(shown))))
                image = ScalarMappable(norm=norm, cmap=cmap)
            else:
                image = ax.imshow(shown, cmap=cmap, vmin=-ENRICH_LIMIT, vmax=ENRICH_LIMIT, aspect='auto',
                                  interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.hlines(np.arange(0.5, len(order) - 1), -0.5, len(region_names) - 0.5, color='white',
                      linewidth=0.3)
            # outline of the region of highest enrichment of each niche
            finite = np.where(np.isfinite(values), values, -np.inf)
            for i, row in enumerate(finite):
                if np.isfinite(row).any():
                    j = int(np.argmax(row))
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, fill=False, edgecolor=INK,
                                           linewidth=0.55, zorder=4, clip_on=False))
            for side in ax.spines.values():
                side.set_color(AXIS)
                side.set_linewidth(PANEL_LINE if alone else 0.4)
            # region strip (below, set apart from the matrix by b_gap): the colour of each region in a, above its name
            cols = page.axes(hx, top + body + b_gap, heat_w, strip_w)
            cells(cols, np.array([[to_rgb(region_colour[r]) for r in region_names]]))
            cols.set_yticks([])
            cols.set_xticks(range(len(region_names)))
            cols.set_xticklabels(region_names, rotation=b_rotation, ha='right', rotation_mode='anchor',
                                 fontsize=FS_SMALL)
            cols.tick_params(length=0, pad=1.5, colors=INK2)
            for side in cols.spines.values():
                side.set_visible(False)
            page.text(hx + heat_w / 2, top - 0.6, dn.method_name(layer), fontsize=FS, ha='center', va='bottom')
            out = table.copy()
            out.insert(0, 'layer', layer)
            out.insert(1, 'normalization', dn.method_name(layer))
            out.insert(2, 'niche_colour_in_a', [hex_of(colours[k]) for k in order])
            out.insert(3, 'cells_on_slide', niche.value_counts().reindex(order).fillna(0).astype(int).to_numpy())
            out.insert(4, 'cells_in_regions', [int(enrichment_counts[layer].get(k, 0)) for k in order])
            out.insert(5, 'region_of_highest_enrichment', table.idxmax(axis=1).to_numpy())
            source(out, f"B_{layer}")
        page.text((heat_x[0] + heat_x[1] + heat_w) / 2, top + body + b_label_dy,
                  'Pathologist region', fontsize=FS, color=INK2, ha='center', va='bottom')
        cax = page.axes(geo['bar_x'], top, 1.8, body)
        bar = page.fig.colorbar(image, cax=cax)
        if alone:
            vector_colour_bar(bar)
        bar.set_label('log2(observed /\nexpected cells)' if geo['bar_lines'] == 2 else
                      'log2(observed / expected cells)',
                      fontsize=geo['bar_fs'], color=INK2, labelpad=1.5, linespacing=1.0)
        bar.set_ticks([-ENRICH_LIMIT, -2, 0, 2, ENRICH_LIMIT])
        bar.set_ticklabels([f"≤ −{ENRICH_LIMIT:g}", '−2', '0', '2', f"≥ {ENRICH_LIMIT:g}"])
        bar.ax.tick_params(labelsize=FS_SMALL, width=PANEL_LINE if alone else 0.3, length=1.5, colors=INK2, pad=1)
        bar.outline.set_visible(False)
        page.legend(geo['key_x'], top + body + 2.0,
                    [Patch(facecolor=NO_CELLS, edgecolor='none', label='no cells'),
                     Patch(facecolor='none', edgecolor=INK, linewidth=0.55, label='row maximum')],
                    handlelength=1.0, handleheight=0.8, handletextpad=0.4, labelspacing=0.35)

    # ------------------------------------------------------------ b and c
    def draw_bc(page, y0):
        draw_enrichment(page, y0, geo_b, 'b')
        top = y0 + bc_top
        # c: enrichment of the niches in the regions on every region slide, with the bound of each slide
        cx0, cw = c_x0, c_w
        page.letter(c_letter_x, y0, 'c')
        ax = page.axes(cx0, top, cw, c_body)
        style_axis(ax)
        handles = []
        # the slides sit side by side around each normalization so that equal values stay visible
        step = min(0.13, C_SPREAD / max(len(annotated) - 1, 1))
        x_bound = len(layers) - 1 + C_BOUND_GAP
        for i, run in enumerate(annotated):
            sub = default[default['run'] == run].set_index('layer')
            dx = (i - (len(annotated) - 1) / 2) * step
            xs = [xpos[l] + dx for l in layers]
            ys = [sub.loc[l, 'max_enrichment'] for l in layers]
            marker, size, depth = slide_marker(run, 2.6)
            ax.plot(xs, ys, linestyle='-', color=colour_of[run], linewidth=0.5, alpha=0.8, zorder=2)
            ax.plot(xs, ys, linestyle='', marker=marker, markersize=size, color=colour_of[run],
                    markeredgecolor='white', markeredgewidth=0.3, zorder=depth)
            # the bound of the slide: its marker, open, right of the last normalization, in the order of the slides
            ax.plot([x_bound + dx], [region_info.loc[run, 'bound']], linestyle='', marker=marker, markersize=size,
                    markerfacecolor='none', markeredgecolor=colour_of[run], markeredgewidth=C_BOUND_LW,
                    zorder=depth, clip_on=False)
            handles.append(Line2D([], [], marker=marker, linestyle='-', linewidth=0.5, markersize=size,
                                  color=colour_of[run], markeredgecolor='white', markeredgewidth=0.3,
                                  label=dn.slide_name(run)))
        handles.append(Line2D([], [], marker='o', linestyle='', markersize=2.6, markerfacecolor='none',
                              markeredgecolor=INK2, markeredgewidth=C_BOUND_LW, label='upper bound (open)'))
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels([dn.method_name(l) for l in layers], rotation=45, ha='right', rotation_mode='anchor',
                           fontsize=FS_SMALL)
        ax.set_xlim(-0.6, x_bound + (len(annotated) - 1) / 2 * step + 0.35)
        ax.set_ylim(0, math.ceil(region_info['bound'].max()))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_ylabel(C_YLABEL, fontsize=FS, color=INK2, labelpad=2, linespacing=1.05)
        page.legend(cx0 + cw + 2.5, top + 1.0, handles, handlelength=1.6, handletextpad=0.4, labelspacing=0.45)
        keep = default['run'].isin(annotated)
        out = default[keep][['run', 'layer', 'lambda', 'resolution', 'n_niches', 'max_enrichment']].copy()
        out['upper_bound'] = out['run'].map(region_info['bound'])
        out['n_regions'] = out['run'].map(region_info['n_regions'])
        out['n_cells'] = out['run'].map(region_info['n_cells'])
        out['n_cells_in_regions'] = out['run'].map(region_info['n_cells_in_regions'])
        out['pct_cells_in_regions'] = 100.0 * out['n_cells_in_regions'] / out['n_cells']
        out = out.sort_values(['run', 'layer'], key=lambda s: s.map(dn.SLIDE_ORDER) if s.name == 'run'
                              else s.map(xpos))
        source(names(out), 'C', index=False)

    # ------------------------------------------------------------ d and h: one facet per slide
    def setting_handles():
        handles = [Line2D([], [], marker='o', linestyle='', markersize=3.0, markerfacecolor=s['face'],
                          markeredgecolor=s['edge'], markeredgewidth=0.6, label=f"λ {lam:g}")
                   for lam, s in LAMBDA_STYLE.items()]
        handles += [Line2D([], [], marker=m, linestyle='', markersize=3.0, color=INK2, label=f"res. {r:.1f}")
                    for r, m in RES_MARKER.items()]
        return handles

    def draw_per_slide(page, y0, column, xlabel, letter, scale=1.0, log=False):
        page.letter(0.6, y0, letter)
        y = y0
        for k, row in enumerate(facet_rows):
            pitch, width, labels = facet_layout(row)
            y += facet_header_height(labels)
            boxes = [(facets_x0 + i * pitch, y, width) for i in range(len(row))]
            facet_headers(page, boxes, row, labels)
            for i, run in enumerate(row):
                ax = page.axes(boxes[i][0], y, width, facet_body)
                style_axis(ax, grid='x')
                sub = summary[summary['run'] == run]
                for (lam, res), cell in sub.groupby(['lambda', 'resolution']):
                    s = LAMBDA_STYLE[round(float(lam), 2)]
                    ax.plot(cell[column] * scale, [xpos[l] + s['dy'] for l in cell['layer']], linestyle='',
                            marker=RES_MARKER[round(float(res), 2)], markersize=2.0, markerfacecolor=s['face'],
                            markeredgecolor=s['edge'], markeredgewidth=0.45 if s['face'] == 'none' else 0.2,
                            zorder=2 if s['face'] == 'none' else 3)
                ax.set_ylim(len(layers) - 0.45, -0.55)
                ax.set_yticks(range(len(layers)))
                ax.set_yticklabels([dn.method_name(l) for l in layers] if i == 0 else [], fontsize=FS_SMALL)
                ax.tick_params(axis='y', length=0)
                values = sub[column] * scale
                lo, hi = values.min(), values.max()
                if log:
                    ax.set_xscale('log')
                    lim = (lo * 0.78, hi * 1.28)
                    ticks, tick_text = log_ticks(lo, hi, lim, width)
                    ax.xaxis.set_minor_locator(NullLocator())
                    ax.xaxis.set_minor_formatter(NullFormatter())
                else:
                    pad = 0.12 * (hi - lo)
                    lim = (lo - pad, hi + pad)
                    ticks, tick_text = linear_ticks(lim, width)
                ax.xaxis.set_major_locator(FixedLocator(ticks))
                ax.xaxis.set_major_formatter(FixedFormatter(tick_text))
                ax.set_xlim(*lim)
            y += facet_body + (3.4 if k < len(facet_rows) - 1 else 0.0)
        line_y = y + facet_bottom - 0.3
        page.text((facets_x0 + facets_x1) / 2, line_y, xlabel, ha='center', va='bottom', fontsize=FS, color=INK2)
        page.legend(facets_x0, line_y - 2.3, setting_handles(), ncol=6, handletextpad=0.2, columnspacing=0.9,
                    handlelength=1.0)

    # ------------------------------------------------------------ e: ARI matrices
    def draw_e(page, y0):
        page.letter(0.6, y0, 'e')
        ari_default = ari[is_close(ari['lambda'], lam0) & is_close(ari['resolution'], res0)]
        image = None
        y = y0
        last_top = y0
        for row in e_rows:
            labels = e_layout(row)
            y += facet_header_height(labels)
            last_top = y
            boxes = [(LEFT_LABELS + i * e_pitch + (e_pitch - 2.6 - e_size) / 2, y, e_size) for i in range(len(row))]
            facet_headers(page, boxes, row, labels)
            for i, run in enumerate(row):
                ax = page.axes(boxes[i][0], y, e_size, e_size)
                sub = ari_default[ari_default['run'] == run]
                matrix = sub.pivot(index='layer_a', columns='layer_b', values='ari').reindex(index=layers,
                                                                                            columns=layers)
                image = ax.imshow(matrix.to_numpy(dtype=float), cmap=SEQUENTIAL, vmin=0, vmax=1,
                                  interpolation='nearest')
                ax.set_xticks([])
                ax.set_yticks(range(len(layers)))
                ax.set_yticklabels([dn.method_name(l) for l in layers] if i == 0 else [], fontsize=FS_SMALL)
                ax.tick_params(length=0, pad=1.5, colors=INK2)
                for side in ax.spines.values():
                    side.set_visible(False)
            y += e_size + 1.6
        if e_bar_in_row:
            # the free place right of the last matrix of the last row
            cax = page.axes(LEFT_LABELS + len(e_rows[-1]) * e_pitch + 2.0, last_top, 1.8, e_size)
            bar = page.fig.colorbar(image, cax=cax)
            bar.set_label('ARI between two\nnormalizations', fontsize=FS_SMALL, color=INK2, labelpad=2,
                          linespacing=1.0)
        else:
            bar_h = min(32.0, y - y0 - 10.0)
            cax = page.axes(e_x1 + 1.5, y0 + (y - y0 - bar_h) / 2 + 2.0, 1.8, bar_h)
            bar = page.fig.colorbar(image, cax=cax)
            bar.set_label('ARI between two normalizations', fontsize=FS_SMALL, color=INK2, labelpad=2)
        bar.ax.tick_params(labelsize=FS_SMALL, width=0.3, length=1.5, colors=INK2, pad=1)
        bar.outline.set_visible(False)
        out = ari_default[['run', 'lambda', 'resolution', 'layer_a', 'layer_b', 'ari']]
        source(names(out, layer=['layer_a', 'layer_b']), 'E', index=False)

    # ------------------------------------------------------------ f: ARI between normalizations and between seeds
    def draw_f(page, y0, width, header=None, rotation=45):
        page.letter(0.6, y0, 'f')
        top, body = y0 + (header_fg if header is None else header), f_body
        x0 = 14.0
        ax = page.axes(x0, top, width, body)
        style_axis(ax)
        ari_default = ari[is_close(ari['lambda'], lam0) & is_close(ari['resolution'], res0)]
        pairs = ari_default[ari_default['layer_a'] < ari_default['layer_b']]
        seeds_default = seeds[is_close(seeds['lambda'], lam0) & is_close(seeds['resolution'], res0)]
        rows_f = []
        box_w, offset = 0.3, 0.19
        for i, run in enumerate(runs):
            colour = dn.PLATFORM_COLORS[dn.platform_of(run)]
            between = pairs[pairs['run'] == run]
            within = seeds_default[seeds_default['run'] == run]
            for values, centre, filled in ((between['ari'].to_numpy(), i - offset, False),
                                           (within['ari'].to_numpy(), i + offset, True)):
                ax.scatter(centre + rng.uniform(-0.1, 0.1, len(values)), values, s=1.6, color=colour,
                           alpha=0.35, linewidths=0, zorder=2, rasterized=False)
                q1, med, q3 = np.percentile(values, [25, 50, 75])
                ax.add_patch(Rectangle((centre - box_w / 2, q1), box_w, q3 - q1, linewidth=0.7,
                                       edgecolor=colour, facecolor=to_rgba(colour, 0.9) if filled else 'none',
                                       zorder=3))
                ax.plot([centre - box_w / 2, centre + box_w / 2], [med, med], color='white' if filled else colour,
                        linewidth=1.1, solid_capstyle='butt', zorder=4)
            rows_f += [{'run': run, 'platform': dn.platform_of(run), 'comparison': 'two normalizations',
                        'layer_a': r.layer_a, 'layer_b': r.layer_b, 'seed_a': 1234, 'seed_b': 1234, 'ari': r.ari}
                       for r in between.itertuples()]
            rows_f += [{'run': run, 'platform': dn.platform_of(run), 'comparison': 'one normalization, two seeds',
                        'layer_a': r.layer, 'layer_b': r.layer, 'seed_a': r.seed_main, 'seed_b': r.seed_replicate,
                        'ari': r.ari} for r in within.itertuples()]
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([dn.slide_name(r) for r in runs], rotation=rotation, ha='right', rotation_mode='anchor',
                           fontsize=FS_SMALL)
        for label, run in zip(ax.get_xticklabels(), runs):
            label.set_color(dn.PLATFORM_COLORS[dn.platform_of(run)])
        lim = (-0.6, len(runs) - 0.4)
        ax.set_xlim(*lim)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel('ARI between two\nniche assignments', fontsize=FS, color=INK2, labelpad=2)

        def to_mm(v):
            return x0 + (v - lim[0]) / (lim[1] - lim[0]) * width

        rule = top - 1.6
        for name, idx in platform_runs(runs):
            colour = dn.PLATFORM_COLORS[name]
            page.hline(to_mm(idx[0] - 0.42), to_mm(idx[-1] + 0.42), rule, color=colour, linewidth=0.7,
                       solid_capstyle='butt')
            page.text((to_mm(idx[0] - 0.42) + to_mm(idx[-1] + 0.42)) / 2, rule - 0.3, name, ha='center',
                      va='bottom', fontsize=FS_SMALL, color=colour, fontweight='bold')
        handles = [Patch(facecolor='none', edgecolor=INK2, linewidth=0.7, label='two normalizations'),
                   Patch(facecolor=INK2, edgecolor=INK2, linewidth=0.7, label='one normalization, two seeds')]
        page.legend(x0 + width - 62.0, rule - 2.6 - KEY_ROW - 0.4, handles, ncol=2, handlelength=0.9,
                    handleheight=0.9,
                    handletextpad=0.4, columnspacing=1.2)
        source(names(pd.DataFrame(rows_f), layer=['layer_a', 'layer_b']), 'F', index=False)

    # ------------------------------------------------------------ g: NMI between niche and FOV within regions
    def draw_g(page, y0, x_left, x_right=None):
        page.letter(x_left, y0, 'g')
        body = g_body
        if onepage:
            # up to x_right, the keys inside the axes over their empty upper left (checked below)
            top, gx0 = y0 + 2.5, 14.0
            gw = x_right - gx0
            centre, step = G1_CENTRE, G1_STEP
        elif fg_stacked or x_right is not None:
            # up to x_right (default the page width), keys on the right; the slides side by side within each lambda
            top, gx0 = y0 + 2.5, 14.0
            gw = (FIG_W - 1.5 if x_right is None else x_right) - gx0 - 4.0 - g_key_w
            centre, step = 0.19, min(0.05, 0.3 / max(len(annotated) - 1, 1))
        else:
            top, gx0 = y0 + header_fg, x_left + 12.0
            gw = min(FIG_W - 1.0 - gx0, 75.0)
            centre, step = 0.17, 0.0
        # the one-page layout: smaller markers with thinner edges, the slides further apart within a group
        g_size, g_edge = (G1_MARKER, G1_EDGE) if onepage else (2.6, 0.5)
        ax = page.axes(gx0, top, gw, body)
        points = []
        style_axis(ax)
        base = summary[is_close(summary['lambda'], 0.0) & is_close(summary['resolution'], res0)]
        for i, run in enumerate(annotated):
            marker, size, depth = slide_marker(run, g_size)
            spread = (i - (len(annotated) - 1) / 2) * step
            for frame, dx, hollow in ((base, -centre + spread, True), (default, centre + spread, False)):
                sub = frame[frame['run'] == run].set_index('layer')
                points += [(xpos[l] + dx, sub.loc[l, 'nmi_fov_region']) for l in layers]
                ax.plot([xpos[l] + dx for l in layers], [sub.loc[l, 'nmi_fov_region'] for l in layers],
                        linestyle='', marker=marker, markersize=size,
                        markerfacecolor='none' if hollow else colour_of[run], markeredgecolor=colour_of[run],
                        markeredgewidth=g_edge if hollow else 0.0, zorder=depth - (0.9 if hollow else 0.0))
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels([dn.method_name(l) for l in layers], rotation=45, ha='right', rotation_mode='anchor',
                           fontsize=FS_SMALL)
        ax.set_xlim(-0.6, len(layers) - 0.4)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel('NMI between niche and FOV,\nwithin regions', fontsize=FS, color=INK2, labelpad=2)
        # two keys above the axes with the same row height: the slides, then lambda
        key_style = dict(handletextpad=0.3, columnspacing=1.0, labelspacing=0.35, handlelength=1.0,
                         handleheight=0.7)
        # the markers of the keys somewhat larger than those of the plot in the one-page layout
        k_size = 2.2 if onepage else 2.6
        slide_handles = [Line2D([], [], marker=slide_marker(r, k_size)[0], linestyle='',
                                markersize=slide_marker(r, k_size)[1], color=colour_of[r], label=dn.slide_name(r))
                         for r in annotated]
        lam_handles = [Line2D([], [], marker='o', linestyle='', markersize=k_size, markerfacecolor='none',
                              markeredgecolor=INK2, markeredgewidth=g_edge, label='λ 0 (left)'),
                       Line2D([], [], marker='o', linestyle='', markersize=k_size, color=INK2,
                              label=f"λ {lam0:g} (right)")]
        if onepage:
            # the slides in two columns and lambda right of them, on white over the empty upper left of the
            # axes; no marker lies under them
            boxed = dict(key_style, frameon=True, facecolor='white', edgecolor='none', framealpha=1.0,
                         borderpad=0.3)
            key = page.legend(gx0 + 1.5, top + 0.2, slide_handles, ncol=2, **boxed)
            renderer = page.fig.canvas.get_renderer()
            box = key.get_window_extent(renderer).transformed(page.fig.transFigure.inverted())
            lam_key = page.legend(box.x1 * FIG_W + 1.0, top + 0.2, lam_handles, ncol=1, **boxed)
            shown = ax.transData.transform(np.array(points, dtype=float))
            pad = G1_MARKER / 72 * page.fig.dpi   # one marker diameter, display units
            for legend in (key, lam_key):
                ext = legend.get_window_extent(renderer)
                inside = (shown[:, 0] > ext.x0 - pad) & (shown[:, 0] < ext.x1 + pad) & \
                    (shown[:, 1] > ext.y0 - pad) & (shown[:, 1] < ext.y1 + pad)
                assert not inside.any(), 'a key of g covers markers'
            box = lam_key.get_window_extent(renderer).transformed(ax.transAxes.inverted())
            assert box.x1 < 1.0, 'the keys of g reach beyond the axes'
        elif fg_stacked or x_right is not None:
            # the slides in one column right of the axes, lambda below them
            key = page.legend(gx0 + gw + 4.0, top + 0.3, slide_handles, ncol=1, **key_style)
            box = key.get_window_extent(page.fig.canvas.get_renderer()).transformed(page.fig.transFigure.inverted())
            page.legend(gx0 + gw + 4.0, (1 - box.y0) * page.H + 1.6, lam_handles, ncol=1, **key_style)
        else:
            key = page.legend(x_left + 3.5, y0 + 0.3, slide_handles, ncol=2, **key_style)
            box = key.get_window_extent(page.fig.canvas.get_renderer()).transformed(page.fig.transFigure.inverted())
            page.legend(box.x1 * FIG_W + 3.0, y0 + 0.3, lam_handles, ncol=1, **key_style)
        keep = summary['run'].isin(annotated) & is_close(summary['resolution'], res0) & \
            (is_close(summary['lambda'], lam0) | is_close(summary['lambda'], 0.0))
        source(names(summary[keep][['run', 'layer', 'lambda', 'resolution', 'n_niches', 'nmi_fov_region',
                                    'n_regions_eligible']]), 'G', index=False)

    # ------------------------------------------------------------ one-page d: CHAOS as one matrix
    def mm_axes(page, x, y, w, h):
        """Axes whose data coordinates are millimetres from their upper left corner."""
        ax = page.axes(x, y, w, h)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis('off')
        return ax

    # the dot of d and h: white with a thin dark edge, so that it reads on pale and on dark cells
    dot_style = dict(marker='o', markersize=DOT_SIZE, markerfacecolor=MARK, markeredgecolor=MARK_EDGE,
                     markeredgewidth=MARK_EDGE_LW)

    def key_cell(page, x, y, w, colour, mark=None):
        """A sample cell of d or h, with a dot or a ring, for the keys."""
        page.rect(x, y, w, ROW_MM, facecolor=colour, edgecolor='none')
        if mark == 'dot':
            page.dot(x + w / 2, y + ROW_MM / 2, **dot_style)
        elif mark == 'ring':
            page.dot(x + w / 2, y + ROW_MM / 2, marker='o', markersize=RING_SIZE, markerfacecolor='none',
                     markeredgecolor=MARK, markeredgewidth=0.6)

    def platform_rows(page, x_label, x_names, top):
        """Platform names left of the slide names of a matrix with one row per slide."""
        for name, idx in slide_groups:
            y_mid = top + (d1_row_y(idx[0]) + d1_row_y(idx[-1]) + ROW_MM) / 2
            page.text(x_label, y_mid, name, ha='left', va='center', fontsize=FS_SMALL, fontweight='bold',
                      color=dn.PLATFORM_COLORS[name])
            for i in idx:
                page.text(x_names, top + d1_row_y(i) + ROW_MM / 2, dn.slide_name(runs[i]), ha='right',
                          va='center', fontsize=FS_SMALL, color=dn.PLATFORM_COLORS[name])

    def draw_d1(page, y0):
        page.letter(0.6, y0, 'd')
        lams = sorted(LAMBDA_STYLE)
        top = y0 + d1_header
        width = len(layers) * d1_pitch - TRIPLET_GAP_MM
        ax = mm_axes(page, d1_x0, top, width, rows_mm)
        norm = Normalize(-D_Z_LIMIT, D_Z_LIMIT)
        # z-score of CHAOS within each slide and resolution (all lambdas and layers of that resolution)
        out = summary[['run', 'layer', 'lambda', 'resolution', 'chaos']].copy()
        out['lambda'] = out['lambda'].astype(float).round(2)
        out['resolution'] = out['resolution'].astype(float).round(2)
        group = out.groupby(['run', 'resolution'])['chaos']
        out['slide_mean_chaos'] = group.transform('mean')
        out['slide_sd_chaos'] = group.transform(lambda v: v.std(ddof=0))
        out['chaos_z_within_slide'] = (out['chaos'] - out['slide_mean_chaos']) / out['slide_sd_chaos']
        lowest = out.loc[out.groupby(['run', 'layer', 'resolution'])['chaos'].idxmin()]
        lowest_lambda = lowest.set_index(['run', 'layer', 'resolution'])['lambda']
        out['lowest_lambda_of_normalization'] = [lowest_lambda[(r.run, r.layer, r.resolution)]
                                                 for r in out.itertuples()]
        at_default = out[np.isclose(out['lambda'], lam0) & np.isclose(out['resolution'], res0)]
        best = at_default.loc[at_default.groupby('run')['chaos'].idxmin()].set_index('run')['layer']
        out['lowest_of_slide_at_default'] = np.isclose(out['lambda'], lam0) & \
            np.isclose(out['resolution'], res0) & (out['layer'] == out['run'].map(best))
        out['ringed'] = np.isclose(out['resolution'], res0) & \
            np.isclose(out['lambda'], out['lowest_lambda_of_normalization']) & \
            ~np.isclose(out['lowest_lambda_of_normalization'], max(lams))
        out['drawn'] = np.isclose(out['resolution'], res0)
        cells = out[out['drawn']].set_index(['run', 'layer', 'lambda'])
        for i, run in enumerate(runs):
            y = d1_row_y(i)
            for j, layer in enumerate(layers):
                for k, lam in enumerate(lams):
                    cell = cells.loc[(run, layer, round(lam, 2))]
                    x = j * d1_pitch + k * d1_cell
                    colour = D_CMAP(norm(cell['chaos_z_within_slide']))
                    ax.add_patch(Rectangle((x, y), d1_cell, ROW_MM, facecolor=colour, edgecolor='white',
                                           linewidth=0.25))
                    if cell['lowest_of_slide_at_default']:
                        ax.plot([x + d1_cell / 2], [y + ROW_MM / 2], linestyle='', zorder=4, **dot_style)
                    if cell['ringed']:
                        ax.plot([x + d1_cell / 2], [y + ROW_MM / 2], marker='o', markersize=RING_SIZE,
                                markerfacecolor='none', markeredgecolor=MARK, markeredgewidth=0.6, linestyle='',
                                zorder=4)
        for j, name in enumerate(d1_names):
            page.text(d1_x0 + j * d1_pitch + (d1_pitch - TRIPLET_GAP_MM) / 2, top - 0.5, name, ha='center',
                      va='bottom', fontsize=FS_SMALL, color=INK, linespacing=1.0)
        platform_rows(page, 1.0, d1_x0 - 1.0, top)
        # right of the matrix: the colour bar, then the keys of the lambda cells, the dot and the ring
        xr = d1_x0 + width + 2.0
        wr = FIG_W - 1.0 - xr
        page.text(xr, top - 0.2, 'CHAOS, z-score within slide', ha='left', va='top', fontsize=FS_SMALL,
                  color=INK2)
        cax = page.axes(xr, top + 2.4, wr - 1.0, 1.5)
        bar = page.fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=D_CMAP), cax=cax, orientation='horizontal')
        ticks = list(range(-int(D_Z_LIMIT), int(D_Z_LIMIT) + 1))
        bar.set_ticks(ticks)
        lo_clip = (cells['chaos_z_within_slide'] < -D_Z_LIMIT).any()
        hi_clip = (cells['chaos_z_within_slide'] > D_Z_LIMIT).any()
        bar.set_ticklabels([(f"≤ −{-t}" if lo_clip else f"−{-t}") if t == ticks[0] else
                            (f"≥ {t}" if hi_clip else f"{t}") if t == ticks[-1] else
                            (f"−{-t}" if t < 0 else f"{t}") for t in ticks])
        bar.ax.tick_params(labelsize=FS_SMALL, width=0.3, length=1.2, colors=INK2, pad=0.8)
        bar.outline.set_visible(False)
        y = top + 2.4 + 1.5 + 3.4
        page.text(xr, y + ROW_MM / 2, 'λ', ha='left', va='center', fontsize=FS_SMALL, color=INK2)
        lam_x = xr + 2.0
        for k, (lam, z) in enumerate(zip(lams, (1.2, 0.0, -1.2))):
            page.rect(lam_x + k * d1_cell, y, d1_cell, ROW_MM, facecolor=D_CMAP(norm(z)), edgecolor='white',
                      linewidth=0.25)
            page.text(lam_x + (k + 0.5) * d1_cell, y + ROW_MM + 0.3, f"{lam:g}", ha='center', va='top',
                      fontsize=FS_SMALL, color=INK2)
        y += ROW_MM + 3.4
        for mark, label in (('dot', f"lowest of the slide\nat λ {lam0:g}"),
                            ('ring', f"lowest of the three λ,\nif not λ {max(lams):g}")):
            key_cell(page, xr, y + 0.2, d1_cell, D_CMAP(norm(-1.4)), mark)
            page.text(xr + d1_cell + 1.0, y, label, ha='left', va='top', fontsize=FS_SMALL, color=INK2,
                      linespacing=1.0)
            y += 2 * line_mm(FS_SMALL) + 1.2
        out['chaos_x1000'] = out['chaos'] * 1000.0
        out = out.sort_values(['run', 'resolution', 'layer', 'lambda'],
                              key=lambda s: s.map(dn.SLIDE_ORDER) if s.name == 'run' else
                              s.map(xpos) if s.name == 'layer' else s)
        source(names(out[['run', 'layer', 'resolution', 'lambda', 'chaos', 'chaos_x1000', 'slide_mean_chaos',
                          'slide_sd_chaos', 'chaos_z_within_slide', 'lowest_lambda_of_normalization',
                          'lowest_of_slide_at_default', 'ringed', 'drawn']]), 'D', index=False)

    # ------------------------------------------------------------ one-page e: the ARI matrices as a grid
    def draw_e1(page, y0):
        page.letter(0.6, y0, 'e')
        ari_default = ari[is_close(ari['lambda'], lam0) & is_close(ari['resolution'], res0)]
        image = None
        y = y0
        n = len(layers)
        for k, row in enumerate(e1_rows):
            labels = e1_labels(row)
            y += facet_header_height(labels)
            boxes = [(e1_x[i], y, e1_size) for i in range(len(row))]
            facet_headers(page, boxes, row, labels)
            for i, run in enumerate(row):
                ax = page.axes(boxes[i][0], y, e1_size, e1_size)
                sub = ari_default[ari_default['run'] == run]
                matrix = sub.pivot(index='layer_a', columns='layer_b', values='ari').reindex(index=layers,
                                                                                            columns=layers)
                image = ax.imshow(matrix.to_numpy(dtype=float), cmap=SEQUENTIAL, vmin=0, vmax=1,
                                  interpolation='nearest')
                ax.set_xticks([])
                ax.set_yticks([])
                for side in ax.spines.values():
                    side.set_visible(False)
            if k == e1_key_row:
                # the key matrix: the diagonal (a normalization with itself) dark, its rows named on the right
                kx = e1_x[len(row)]
                ax = mm_axes(page, kx, y, e1_size, e1_size)
                cell = e1_size / n
                for a in range(n):
                    for b in range(n):
                        ax.add_patch(Rectangle((b * cell, a * cell), cell, cell, edgecolor='white', linewidth=0.3,
                                               facecolor=SEQUENTIAL(1.0 if a == b else 0.08)))
                ax.add_patch(Rectangle((0, 0), e1_size, e1_size, fill=False, edgecolor=AXIS, linewidth=0.4))
                label_x = kx + e1_size + e1_leader
                spread = max(ROW_MM, cell)
                for j, layer in enumerate(layers):
                    y_row = y + (j + 0.5) * cell
                    y_label = y + e1_size / 2 + (j - (n - 1) / 2) * spread
                    page.line([kx + e1_size + 0.3, label_x - 0.5], [y_row, y_label], color=MUTED,
                              linewidth=0.3)
                    page.text(label_x, y_label, dn.method_name(layer), ha='left', va='center',
                              fontsize=FS_SMALL, color=INK2)
                page.text(kx + e1_size / 2, y + e1_size + 0.4, 'rows = columns', ha='center', va='top',
                          fontsize=FS_SMALL, color=INK2)
            if k == len(e1_rows) - 1:
                cax = page.axes(e1_x[len(row) - 1] + e1_size + 1.6, y, 1.8, e1_size)
                bar = page.fig.colorbar(image, cax=cax)
                bar.set_ticks([0, 0.5, 1.0])
                bar.set_label('ARI', fontsize=FS_SMALL, color=INK2, labelpad=1.5)
                bar.ax.tick_params(labelsize=FS_SMALL, width=0.3, length=1.5, colors=INK2, pad=1)
                bar.outline.set_visible(False)
            y += e1_size + 1.6

    # ------------------------------------------------------------ one-page h: number of niches as one matrix
    def draw_h1(page, y0, x_left):
        page.letter(x_left, y0, 'h')
        top = y0 + h1_header
        x0 = x_left + 2.2 + h1_names_w
        col_x = {}
        for g, (_, idx) in enumerate(slide_groups):
            for i in idx:
                col_x[runs[i]] = i * h1_col + g * 0.6
        width = len(runs) * h1_col + (len(slide_groups) - 1) * 0.6
        ax = mm_axes(page, x0, top, width, h1_rows)
        table = default.pivot(index='layer', columns='run', values='n_niches').reindex(index=layers, columns=runs)
        norm = LogNorm(vmin=H_RANGE[0], vmax=H_RANGE[1])
        assert table.min().min() >= H_RANGE[0] and table.max().max() <= H_RANGE[1], 'niche counts outside the scale'
        most = table.eq(table.max(axis=0), axis=1)
        for run in runs:
            for j, layer in enumerate(layers):
                ax.add_patch(Rectangle((col_x[run], j * ROW_MM), h1_col, ROW_MM, edgecolor='white', linewidth=0.25,
                                       facecolor=H_CMAP(norm(table.loc[layer, run]))))
                if most.loc[layer, run]:
                    ax.plot([col_x[run] + h1_col / 2], [(j + 0.5) * ROW_MM], linestyle='', zorder=4, **dot_style)
        for j, layer in enumerate(layers):
            page.text(x0 - 1.0, top + (j + 0.5) * ROW_MM, dn.method_name(layer), ha='right', va='center',
                      fontsize=FS_SMALL, color=INK2)
        for run in runs:
            colour = dn.PLATFORM_COLORS[dn.platform_of(run)]
            page.text(x0 + col_x[run] + h1_col / 2 + 0.4, top + h1_rows + 1.0, dn.slide_name(run), rotation=H1_ROTATION,
                      ha='right', va='top', rotation_mode='anchor', fontsize=FS_SMALL, color=colour)
        rule = top - 1.0
        for name, idx in slide_groups:
            colour = dn.PLATFORM_COLORS[name]
            a, b = x0 + col_x[runs[idx[0]]] + 0.2, x0 + col_x[runs[idx[-1]]] + h1_col - 0.2
            page.hline(a, b, rule, color=colour, linewidth=0.7, solid_capstyle='butt')
            page.text((a + b) / 2, rule - 0.3, name, ha='center', va='bottom', fontsize=FS_SMALL, color=colour,
                      fontweight='bold')
        cax = page.axes(x0 + width + 1.6, top, 1.8, h1_rows)
        bar = page.fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=H_CMAP), cax=cax)
        ticks = [t for t in (20, 50, 100, 200, 500, 1000) if H_RANGE[0] <= t <= H_RANGE[1]]
        bar.set_ticks(ticks)
        bar.set_ticklabels(tick_labels(ticks))
        bar.ax.minorticks_off()
        bar.set_label('Number of niches', fontsize=FS_SMALL, color=INK2, labelpad=1.5)
        bar.ax.tick_params(labelsize=FS_SMALL, width=0.3, length=1.5, colors=INK2, pad=1)
        bar.outline.set_visible(False)
        # key of the dot below the colour bar, right of the rotated slide names: the dot on a pale and on a
        # dark cell
        kx, ky = x0 + width + 1.0, top + h1_rows + 1.6
        key_cell(page, kx, ky, h1_col, H_CMAP(0.1), 'dot')
        key_cell(page, kx, ky + ROW_MM, h1_col, H_CMAP(0.9), 'dot')
        page.hline(kx, kx + h1_col, ky + ROW_MM, color='white', linewidth=0.25)
        page.text(kx + h1_col + 0.8, ky, 'column\nmaximum', ha='left', va='top', fontsize=FS_SMALL,
                  color=INK2, linespacing=1.0)
        out = summary[['run', 'layer', 'lambda', 'resolution', 'n_niches']].copy()
        out['drawn'] = is_close(out['lambda'], lam0) & is_close(out['resolution'], res0)
        out['most_niches_of_slide'] = out['drawn'] & [bool(most.loc[r.layer, r.run]) if d else False
                                                      for r, d in zip(out.itertuples(), out['drawn'])]
        out = out.sort_values(['run', 'layer', 'resolution', 'lambda'],
                              key=lambda s: s.map(dn.SLIDE_ORDER) if s.name == 'run' else
                              s.map(xpos) if s.name == 'layer' else s)
        source(names(out), 'H', index=False)

    def draw_block(page, block, y0):
        if block == 'a':
            draw_maps(page, y0, geo_a, 'a')
        elif block == 'bc':
            draw_bc(page, y0)
        elif block == 'd':
            draw_per_slide(page, y0, 'chaos', 'CHAOS × 1,000', 'd', scale=1000.0)
            out = summary[['run', 'layer', 'lambda', 'resolution', 'chaos', 'n_niches']].copy()
            out.insert(5, 'chaos_x1000', out['chaos'] * 1000.0)
            source(names(out), 'D', index=False)
        elif block == 'e':
            draw_e(page, y0)
        elif block == 'fg':
            draw_f(page, y0, f_w)
            if fg_stacked:
                draw_g(page, y0 + height_f + GAP, 0.6)
            else:
                draw_g(page, y0, 14.0 + f_w + 6.0)
        elif block == 'h':
            draw_per_slide(page, y0, 'n_niches', 'Number of niches (log scale)', 'h', log=True)
            source(names(summary[['run', 'layer', 'lambda', 'resolution', 'n_niches']]), 'H', index=False)
        elif block == 'd1':
            draw_d1(page, y0)
        elif block == 'e1':
            draw_e1(page, y0)
        elif block == 'f1':
            draw_f(page, y0, FIG_W - 1.0 - 14.0, header=f1_header, rotation=F1_ROTATION)
        elif block == 'gh1':
            draw_g(page, y0, 0.6, x_right=h1_x - 2.0)
            draw_h1(page, y0, h1_x)

    def save(page, stem):
        if alone:
            # no background behind a panel drawn alone
            page.fig.patch.set_visible(False)
            for ax in page.fig.axes:
                ax.patch.set_visible(False)
        for ext in ('svg', 'pdf', 'png'):
            target = os.path.join(args.dest, f"{stem}.{ext}")
            kwargs = {'dpi': 300} if ext == 'png' else {'dpi': args.raster_dpi}
            if ext == 'svg' and save_figure is not None:
                save_figure(page.fig, target, **kwargs)
            else:
                page.fig.savefig(target, **kwargs)
        plt.close(page.fig)

    if args.panel:
        # one panel of the example slide alone on its own page
        FIG_W, panel_h = args.panel_size or PANEL_SIZES[args.panel]
        if args.panel == 'maps':
            key_names = region_names + [dn.OUTSIDE_REGIONS]
            geo = maps_panel_geometry(FIG_W, panel_h, span_x, span_y, [text_mm(n, FS_SMALL) for n in key_names])
            if geo['map_w'] + geo['gap'] < max(text_mm(t, FS) for t in map_titles) + 1.0:
                parser.error(f"--panel_size {FIG_W:g} {panel_h:g} leaves maps of {geo['map_w']:.1f} mm, "
                             'narrower than their labels')
            page = Page(panel_h)
            draw_maps(page, geo['y0'], geo)
            print(f"{args.stem}: {FIG_W:.1f} x {panel_h:.1f} mm, maps {geo['map_w']:.1f} x "
                  f"{geo['map_h']:.1f} mm, key: {geo['key']}, content {geo['height']:.1f} mm high")
        else:
            geo = enrichment_panel_geometry(FIG_W, panel_h, max(text_mm(n, FS_SMALL) for n in region_names),
                                            len(region_names))
            if geo['heat_w'] < PANEL_B_MIN[0] or geo['body'] < PANEL_B_MIN[1]:
                parser.error(f"--panel_size {FIG_W:g} {panel_h:g} leaves matrices of {geo['heat_w']:.1f} x "
                             f"{geo['body']:.1f} mm; they need {PANEL_B_MIN[0]:g} x {PANEL_B_MIN[1]:g} mm")
            page = Page(panel_h)
            draw_enrichment(page, 0.0, geo)
            print(f"{args.stem}: {FIG_W:.1f} x {panel_h:.1f} mm, matrices {geo['heat_w']:.1f} x "
                  f"{geo['body']:.1f} mm")
        save(page, args.stem)
        print(f"example layers: {pair}; panel and Source Data in {args.dest}")
        return

    gap = ONE_GAP if onepage else GAP
    stems = [args.stem] if len(pages_blocks) == 1 else [f"{args.stem}_page{i + 1}" for i in range(len(pages_blocks))]
    for stem, page_blocks in zip(stems, pages_blocks):
        height = 1.0 + sum(heights[b] for b in page_blocks) + gap * (len(page_blocks) - 1) + 1.0
        page = Page(height)
        y0 = 1.0
        for block in page_blocks:
            draw_block(page, block, y0)
            y0 += heights[block] + gap
        save(page, stem)
        print(f"{stem}: {FIG_W:.0f} x {height:.0f} mm, blocks {', '.join(page_blocks)}")
    print(f"example layers: {pair}; slides: {len(runs)} ({len(annotated)} with region diagnostics)")
    print(f"figure and Source Data in {args.dest}")


if __name__ == '__main__':
    main()
