"""Canvas of a single panel drawn at its printed size: placement in millimetres, checks and files.

Shared by the scripts that draw one panel per file (figure2_detection_rate.py, figure3_mean_variance.py,
figure3_cohort_panels.py, figure4_clustering_stability.py). A panel is a matplotlib figure of exactly
its printed size: the axes are placed by margins in millimetres and nothing is cropped when the file
is written. Text is Arial in regular weight, also inside mathematical text: 7 pt for axis and facet
labels, 6 pt for tick labels, keys and annotations. The canvas has no background and its top-left
corner (CORNER, 4.5 x 4 mm) stays empty, so that a panel letter can be set there.

save() writes <base>.pdf, <base>.svg (text as text, with explicit Arial attributes) and <base>.png
(300 dpi). Before it writes, it stops if a text is outside TEXT_SIZES or not Arial, if an element is
rasterized, if anything drawn leaves the canvas or if the corner is not empty. Arial has to be
installed where matplotlib finds it (check_arial).
"""
import contextlib
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from matplotlib.transforms import Bbox

import svg_text

MM = 1 / 25.4
CORNER = (4.5, 4.0)             # width and height of the empty top-left corner, mm
TEXT_SIZES = (5.6, 7.5)         # smallest and largest text, pt
LABEL, SMALL = 7, 6             # axis and facet labels; tick labels, keys and annotations
AXES_LINE = 0.5                 # axes and ticks, pt

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": SMALL,
    "axes.labelsize": LABEL, "axes.titlesize": LABEL, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
    "legend.fontsize": SMALL, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.bfit": "Arial:italic:bold", "mathtext.cal": "Arial:italic",
    "mathtext.sf": "Arial", "mathtext.tt": "Arial", "mathtext.fallback": None,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.linewidth": AXES_LINE, "xtick.major.width": AXES_LINE, "ytick.major.width": AXES_LINE,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "auto", "savefig.transparent": False,
}


def arial_installed():
    """True if matplotlib resolves the family Arial to an Arial font file."""
    try:
        path = font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError:
        return False
    return os.path.basename(path).lower().startswith("arial")


def check_arial():
    if not arial_installed():
        sys.exit("Arial is not found by matplotlib: install the font and rebuild the font cache of matplotlib")


def canvas_mm(fig):
    return fig.get_figwidth() / MM, fig.get_figheight() / MM


def set_canvas(fig, size):
    fig.set_size_inches(size[0] * MM, size[1] * MM)


def place(fig, ax, left, bottom, width, height):
    """Put the axes at a box given in mm from the left and bottom edges of the canvas."""
    w, h = canvas_mm(fig)
    ax.set_position((left / w, bottom / h, width / w, height / h))


def grid_boxes(size, margins, nrows, ncols, gaps):
    """Boxes (left, bottom, width, height in mm) of a grid of equal plots inside the margins (left, right,
    bottom, top), row by row from the top; gaps: between columns, between rows."""
    left, right, bottom, top = margins
    width = (size[0] - left - right - (ncols - 1) * gaps[0]) / ncols
    height = (size[1] - bottom - top - (nrows - 1) * gaps[1]) / nrows
    return [[(left + c * (width + gaps[0]), size[1] - top - (r + 1) * height - r * gaps[1], width, height)
             for c in range(ncols)] for r in range(nrows)]


def rebuild_key(parent, key, **kwargs):
    """Draw the key of parent (an axes or a figure) again with the same entries and other settings."""
    handles, labels = key.legend_handles, [text.get_text() for text in key.get_texts()]
    key.remove()
    return parent.legend(handles, labels, frameon=False, **kwargs)


def key_over_data(fig, ax, key, clearance=0.5):
    """True if an entry of the key (its mark and its text, with a clearance in mm around them) lies over a
    line, a patch or a filled area of the axes."""
    fig.canvas.draw()
    entries = [Bbox.union([handle.get_window_extent(), text.get_window_extent()]).padded(clearance * MM * fig.dpi)
               for handle, text in zip(key.legend_handles, key.get_texts())]
    shapes = [(artist.get_path().vertices, artist.get_transform(), False) for artist in ax.lines]
    shapes += [(artist.get_path().vertices, artist.get_transform(), True) for artist in ax.patches]
    for collection in ax.collections:
        shapes += [(path.vertices, collection.get_transform(), True) for path in collection.get_paths()]
    for vertices, transform, filled in shapes:
        vertices = np.asarray(vertices, dtype=float)
        points = transform.transform(vertices[np.isfinite(vertices).all(axis=1)])
        points = points[np.isfinite(points).all(axis=1)]
        for box in entries:
            if len(points) == 1 and box.contains(*points[0]):
                return True
            if len(points) > 1 and Path(points).intersects_bbox(box, filled=filled):
                return True
    return False


def place_key(fig, ax, handles, locations, **kwargs):
    """Key at the first of the locations where it covers no data. If there is none and the y axis is linear,
    its upper limit is raised in steps of 5 percent, up to 40 percent, until the key fits at the first
    location."""
    for location in locations:
        key = ax.legend(handles=handles, loc=location, frameon=False, **kwargs)
        if not key_over_data(fig, ax, key):
            return key
    if ax.get_yscale() == "linear":
        bottom, top = ax.get_ylim()
        for step in range(1, 9):
            ax.set_ylim(bottom, bottom + (top - bottom) * (1 + 0.05 * step))
            key = ax.legend(handles=handles, loc=locations[0], frameon=False, **kwargs)
            if not key_over_data(fig, ax, key):
                return key
    sys.exit("the key covers data at every location tried")


def y_label_below_corner(fig, ax, clearance=1.0):
    """Shift the y label along its axis until it ends below the corner kept empty."""
    fig.canvas.draw()
    label = ax.yaxis.label
    box = label.get_window_extent()
    to_mm = 25.4 / fig.dpi
    height = canvas_mm(fig)[1]
    limit = height - CORNER[1] - clearance
    if box.x0 * to_mm < CORNER[0] and box.y1 * to_mm > limit:
        shift = box.y1 * to_mm - limit
        label.set_y(label.get_position()[1] - shift / (ax.get_position().height * height))


def prepare(fig):
    """No figure or axes background, axes and ticks of 0.5 pt, regular weight for every text and the fonts
    of STYLE inside mathematical text."""
    fig.patch.set_visible(False)
    for ax in fig.axes:
        ax.patch.set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(AXES_LINE)
        ax.tick_params(which="both", width=AXES_LINE)
    for text in fig.findobj(mpl.text.Text):
        text.set_fontweight("normal")
        text.set_math_fontfamily("custom")


def check(fig, name):
    """Stop if a text is outside TEXT_SIZES or not Arial, if an element is rasterized or if anything is
    drawn beyond the canvas. Returns the free margins (left, bottom, right, top) in mm."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems = []
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        if not TEXT_SIZES[0] <= text.get_fontsize() <= TEXT_SIZES[1]:
            problems.append(f"text {text.get_text()!r} of {text.get_fontsize():g} pt")
        font = os.path.basename(font_manager.findfont(text.get_fontproperties(), fallback_to_default=False))
        if not font.lower().startswith("arial"):
            problems.append(f"text {text.get_text()!r} in {font}")
    for artist in fig.findobj():
        if artist.get_rasterized() or isinstance(artist, mpl.image.AxesImage):
            problems.append(f"rasterized element {artist!r}")
    width, height = canvas_mm(fig)
    box = fig.get_tightbbox(renderer)
    edges = (box.x0 / MM, box.y0 / MM, width - box.x1 / MM, height - box.y1 / MM)
    if min(edges) < -0.05:
        problems.append("drawing beyond the canvas: left %.2f, bottom %.2f, right %.2f, top %.2f mm inside" % edges)
    if problems:
        sys.exit(f"{name}: " + "; ".join(problems))
    return edges


def save(fig, base):
    """Write base.pdf, base.svg (text with explicit Arial attributes) and base.png after the checks."""
    name = os.path.basename(base)
    with mpl.rc_context(STYLE):
        prepare(fig)
        edges = check(fig, name)
        fig.savefig(base + ".pdf")
        fig.savefig(base + ".svg")
        svg_text.set_svg_arial(base + ".svg")
        fig.savefig(base + ".png", dpi=300)
    alpha = plt.imread(base + ".png")[..., 3]
    rows, cols = int(CORNER[1] * 300 / 25.4), int(CORNER[0] * 300 / 25.4)
    if alpha[:rows, :cols].max() > 0:
        sys.exit(f"{name}: the top-left corner of the canvas is not empty")
    width, height = canvas_mm(fig)
    plt.close(fig)
    print(f"saved {base} ({width:.1f} x {height:.1f} mm; free margins left %.1f, bottom %.1f, right %.1f, "
          "top %.1f mm)" % edges)


@contextlib.contextmanager
def kept(module, function):
    """Inside the block, module.function keeps the figure it is given and writes nothing; the block yields
    the list of the calls as (figure, positional arguments, keyword arguments) and the stand-in function,
    whose attribute result is what the calls return."""
    calls = []
    original = getattr(module, function)

    def keep(fig, *args, **kwargs):
        calls.append((fig, args, kwargs))
        return keep.result

    keep.result = None
    setattr(module, function, keep)
    try:
        yield calls, keep
    finally:
        setattr(module, function, original)


def plain_ticks(ax):
    """Plain numbers on both axes; on a logarithmic axis one tick every two decades and no minor ticks."""
    formatter = FuncFormatter(lambda value, position: f"{value:g}")
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "log":
            lo, hi = axis.get_view_interval()
            decades = np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi)) + 1)
            axis.set_major_locator(FixedLocator(list(10.0 ** decades[decades % 2 == 1])))
            axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(formatter)
        axis.set_minor_formatter(NullFormatter())
