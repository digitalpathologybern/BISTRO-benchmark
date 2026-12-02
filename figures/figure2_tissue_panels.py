"""Figure 2, panels a, d and g: the tissue image of a slide beside a magnified region with its cells.

Each panel is a canvas of 88 x 43 mm. At the left the tissue image of the whole slide (the only raster
element), at the right a magnified region inside a red frame in which every cell is a vector disc
coloured by its tissue annotation. A red rectangle marks the region on the overview and two red lines
join it to the frame. Under the views, the scale bar of the overview stands at its left end and the
scale bar of the magnified region at its right end; between them a key of at most two lines names the
annotation classes of the discs. The key starts at the left edge of the frame when it fits beside the
scale bar, otherwise as far left of the frame as it needs; it is left out when it would reach the scale
bar of the overview.

  a  CancerLiver-1k (CosMx)            fluorescence composite on a black box
  d  BreastCancer-300-S1R1 (Xenium)    H&E (hematoxylin and eosin) on the canvas, no box
  g  Brain-1k (MERSCOPE)               fluorescence composite on a black box

Images, cells, cell radii and annotation colours are those of Supplementary Figs. 2 to 4: the slides
are read with supp_figure_pairs.load_slide from the cache of its prepare step (--cache, one folder per
slide), and the colours come from supp_figure_pairs.figure_colours.

Fluorescence. The composite of the cache is drawn on a black rounded box that spans the canvas from
4 mm to its right edge; pixels outside the imaged area are black, so the image has no visible
outline. The image is cut to the bounding box of the imaged area. In the PDF the black of the box is
stated in DeviceRGB (0 0 0 rg), the colour space of the image, so that both stay equal when the file
is converted to another colour space.

H&E. The open glass is set to white (WHITEN). A pixel counts as glass when its darkest channel is at
least 'darkest' and its saturation (brightest minus darkest channel) at most 'saturation'. The open
glass is every such pixel connected to an area of them that keeps at least 'min_area_mm2' after an
erosion of 'erode_um', and every such pixel within 'border_um' of the border of the image. No other
pixel changes, so the tissue is the one of Supplementary Fig. 3; where the glass reaches the border of
the image the image merges with the canvas.

Discs. Radius --disc-scale (default 1) times the radius of a circle of the segmented cell area, in the
units of the map: the discs have the size of the cells. They are drawn in the order of the
supplementary figures (random, seed 0).

Resolution of the tissue image in the PDF and the SVG, per panel (PANELS): with image_dpi the pixels of
the cache are averaged in whole blocks, the largest that keep the image at or above that resolution at
the printed size; with resample_dpi an image that stays more than 5 percent above that resolution is
resampled to it by area averaging. --image-dpi and --resample-dpi set the same for every panel drawn
(0: every pixel of the cache). The PNG is drawn at 300 dpi.

Outputs in --out (default <BISTRO_FIGURES_DIR>/panels), per panel: figure2<letter>.pdf, .svg (text as
text, Arial), .png and figure2<letter>_region.json (region and scale bars in micrometres, sizes,
resolution of the image, cells per annotation class in the region). Arial has to be installed.

Usage:
  python figures/figure2_tissue_panels.py --cache DIR [--out DIR] [--panels a d g] [--disc-scale 1.0]
                                          [--image-dpi N] [--resample-dpi N] [--flip-y d g]
"""
import argparse
import json
import os
import re
import sys
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import EllipseCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.textpath import TextPath

import supp_figure_pairs as sp
import svg_text

MM = 1 / 25.4
PT_PER_MM = 72 / 25.4
CANVAS = (88.0, 43.0)           # width and height of a panel, mm
LEFT_EMPTY = 4.0                # strip at the left without ink, mm
CORNER = (4.5, 4.0)             # top-left corner of the canvas, where a panel letter can be set, mm
BOX_RADIUS = 1.5                # corner radius of the black box, mm
PAD = 1.6                       # from the box (or the canvas edge) to the views, mm
VIEW_H = 34.2                   # height of the magnified region, mm
VIEW_GAP = 3.0                  # smallest gap between overview and magnified region, mm
ROW_PITCH = 2.6                 # distance between the two lines under the views, mm
ROW1 = PAD + VIEW_H + 1.9       # centre of the first line under the views, mm from the top
CAP = 1.52                      # cap height of Arial at 6 pt, mm
RED = "#C01A2D"                 # frame, rectangle and connecting lines
FRAME_LW, BAR_LW = 0.5, 1.0     # pt
FS = 6.0                        # pt, every text
TEXT_SIZES = (5.6, 7.5)
KEY_PATCH, KEY_PATCH_GAP, KEY_GAP, KEY_LEAD_GAP = 1.6, 0.5, 1.5, 1.0
BAR_TO_KEY = 2.0                # between the key and the scale bar of the magnified region, mm
BAR_TO_LABEL = 0.6              # between a scale bar and the top of its label, mm
KEY_CLEAR = 2.5                 # smallest distance between the key and the scale bar of the overview, mm
WHITEN = dict(darkest=220, saturation=14, erode_um=32.0, min_area_mm2=0.02, border_um=48.0)
EMPTY_LEVEL = 0                 # largest channel value of an image pixel that counts as empty (fluorescence)
# Black of the box. Matplotlib writes a colour of three equal components to a PDF as a grey level
# (DeviceGray); the last component differs by less than the precision of the file, which makes it
# write 0 0 0 in DeviceRGB.
BOX_BLACK = (0.0, 0.0, 1e-12)

# One entry per panel.
#   run           run folder of the slide (display_names.SLIDES)
#   region        magnified region: x0, x1, y0, y1 in micrometres of the cell coordinates
#   overview      'band': the overview is as high as the magnified region at most and its scale bar is under it;
#                 'tall': it uses the height of the box and its scale bar lies on an empty corner of the image
#   key_lead      word set before the entries of a key of numbered classes
#   image_dpi, resample_dpi   resolution of the tissue image at the printed size (module description)
PANELS = {
    "a": dict(run="CosMx-LiverCancer-1k", region=(16212.0, 17242.0, -4377.0, -3355.0), overview="tall",
              image_dpi=680.0),
    "d": dict(run="Xenium-BreastCancer-300-S1R1", region=(5979.0, 7206.0, 2878.0, 4331.0), overview="band",
              resample_dpi=680.0),
    "g": dict(run="MERFISH-Brain-1K", region=(7788.0, 10664.0, 4936.0, 7616.0), overview="band",
              key_lead="Niche", resample_dpi=680.0),
}

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": FS,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.fallback": None,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "auto", "savefig.transparent": False,
}


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
def whiten_glass(rgb, pixel_um, darkest, saturation, erode_um, min_area_mm2, border_um):
    """Set the open glass of an H&E image to white. Returns the image and the mask of the open glass."""
    from scipy import ndimage
    a = rgb.astype(np.int16)
    low = a.min(axis=-1)
    bright = (low >= darkest) & (a.max(axis=-1) - low <= saturation)
    core = ndimage.binary_erosion(bright, iterations=max(1, int(round(erode_um / pixel_um))), border_value=1)
    lab, n = ndimage.label(core)
    sizes = np.asarray(ndimage.sum(core, lab, range(1, n + 1)))
    seeds = np.isin(lab, 1 + np.flatnonzero(sizes * pixel_um ** 2 >= min_area_mm2 * 1e6))
    glass = ndimage.binary_propagation(seeds, mask=bright)
    border = np.zeros_like(bright)
    border[0] = border[-1] = border[:, 0] = border[:, -1] = True
    glass |= ndimage.binary_dilation(border & bright, iterations=max(1, int(round(border_um / pixel_um))),
                                     mask=bright)
    out = rgb.copy()
    out[glass] = 255
    return out, glass


def block_mean(rgb, b):
    """Mean over b x b blocks; the last row and column of the image are repeated to fill the last blocks."""
    rgb = np.pad(rgb, ((0, -rgb.shape[0] % b), (0, -rgb.shape[1] % b), (0, 0)), mode="edge")
    h, w = rgb.shape[:2]
    return np.rint(rgb.astype(np.float32).reshape(h // b, b, w // b, b, 3).mean(axis=(1, 3))).astype(np.uint8)


def overview_image(slide, dark):
    """RGB image of the overview, its extent (x0, x1, y0, y1 in um, y0 at the first row) and what was done.
    Fluorescence: cut to the bounding box of the imaged area, black outside it. H&E: open glass set to white."""
    rgba = slide["rgba"]
    x0, x1, y0, y1 = slide["extent"]
    res_x, res_y = (x1 - x0) / rgba.shape[1], (y1 - y0) / rgba.shape[0]
    info = {}
    if dark:
        cover = rgba[..., 3] > 0
        rgb = rgba[..., :3].copy()
        rgb[~cover] = 0
        rows, cols = np.flatnonzero(cover.any(axis=1)), np.flatnonzero(cover.any(axis=0))
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        rgb = np.ascontiguousarray(rgb[r0:r1, c0:c1])
        extent = [x0 + c0 * res_x, x0 + c1 * res_x, y0 + r0 * res_y, y0 + r1 * res_y]
        info["imaged_share_of_image"] = round(float(cover[r0:r1, c0:c1].mean()), 4)
        info["pixels_outside_imaged_area_not_black"] = int((rgb[~cover[r0:r1, c0:c1]] != 0).sum())
    else:
        rgb, glass = whiten_glass(rgba[..., :3], res_x, **WHITEN)
        extent = [x0, x1, y0, y1]
        before = rgba[..., :3].astype(np.int16)
        info["glass_to_white"] = dict(
            WHITEN, open_glass_share_of_image=round(float(glass.mean()), 4),
            largest_change_levels=int((255 - before[glass]).max()),
            pixels_changed_outside_the_glass=int(((rgb != rgba[..., :3]).any(axis=-1) & ~glass).sum()))
    return rgb, extent, info


# ---------------------------------------------------------------------------
# Text and key
# ---------------------------------------------------------------------------
_WIDTHS = {}


def text_mm(text):
    """Width (mm) of a text at FS; a number takes the width of as many zeros."""
    probe = "0" * len(text) if text.isdigit() else text
    if probe not in _WIDTHS:
        ext = TextPath((0, 0), probe, size=FS, prop=FontProperties(family="Arial")).get_extents()
        _WIDTHS[probe] = ext.width / PT_PER_MM
    return _WIDTHS[probe]


def entry_widths(labels):
    """Width (mm) of every key entry (patch, gap, text); numbered classes share the width of the widest,
    so that the entries of two lines stand in columns."""
    widths = {lbl: KEY_PATCH + KEY_PATCH_GAP + text_mm(lbl) for lbl in labels}
    if labels and all(lbl.isdigit() for lbl in labels):
        widths = dict.fromkeys(labels, max(widths.values()))
    return widths


def row_mm(labels, widths):
    return sum(widths[lbl] for lbl in labels) + KEY_GAP * (len(labels) - 1) if labels else 0.0


def key_rows(labels, lead, width):
    """Entries on one line if they fit in width (mm), otherwise on the two lines that need the least width.
    Returns the lines, the width they need and the width of every entry; the lead word stands before the
    first line and the second line starts under the first entry."""
    widths = entry_widths(labels)
    indent = text_mm(lead) + KEY_LEAD_GAP if lead else 0.0
    if indent + row_mm(labels, widths) <= width or len(labels) == 1:
        return [labels], indent + row_mm(labels, widths), widths
    best = min(range(1, len(labels)),
               key=lambda k: (max(row_mm(labels[:k], widths), row_mm(labels[k:], widths)), -k))
    need = max(row_mm(labels[:best], widths), row_mm(labels[best:], widths))
    return [labels[:best], labels[best:]], indent + need, widths


def bar_label(length_um):
    return f"{int(length_um):,} µm"


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------
def canvas_axes(fig, zorder):
    """Axes over the whole canvas, in mm from its top-left corner."""
    ax = fig.add_axes([0, 0, 1, 1], zorder=zorder)
    ax.set_xlim(0, CANVAS[0])
    ax.set_ylim(CANVAS[1], 0)
    ax.axis("off")
    ax.patch.set_visible(False)
    return ax


def map_axes(fig, x, y, w, h, zorder):
    ax = fig.add_axes([x / CANVAS[0], 1 - (y + h) / CANVAS[1], w / CANVAS[0], h / CANVAS[1]], zorder=zorder)
    ax.axis("off")
    ax.patch.set_visible(False)
    ax.set_aspect("auto")
    return ax


def draw_panel(letter, spec, cache, out, disc_scale=1.0, image_dpi=None, resample_dpi=None, flip=False):
    """Draw one panel from the cache of its slide and write its files; returns the record of the JSON file.
    image_dpi and resample_dpi replace the values of the panel when given (0: every pixel of the cache)."""
    image_dpi = spec.get("image_dpi") if image_dpi is None else image_dpi
    resample_dpi = spec.get("resample_dpi") if resample_dpi is None else resample_dpi
    slide = sp.load_slide(cache, spec["run"])
    meta, cells = slide["meta"], slide["cells"]
    dark = meta["image"]["kind"] != "xenium_he"
    ink = "#FFFFFF" if dark else "#000000"
    rx0, rx1, ry0, ry1 = spec["region"]

    rgb, extent, image_info = overview_image(slide, dark)
    ex0, ex1, ey0, ey1 = extent
    width_um, height_um = ex1 - ex0, ey1 - ey0
    if not (ex0 <= rx0 < rx1 <= ex1 and ey0 <= ry0 < ry1 <= ey1):
        sys.exit(f"2{letter}: the region is not inside the image")

    # geometry (mm from the top left corner of the canvas)
    left = LEFT_EMPTY + PAD
    right = CANVAS[0] - PAD
    zoom_h = VIEW_H
    zoom_w = zoom_h * (rx1 - rx0) / (ry1 - ry0)
    zoom_x, zoom_y = right - zoom_w, PAD
    area_w = zoom_x - VIEW_GAP - left
    area_h = CANVAS[1] - 2 * PAD if spec["overview"] == "tall" else VIEW_H
    s_ov = min(area_w / width_um, area_h / height_um)              # mm per um
    ov_w, ov_h = width_um * s_ov, height_um * s_ov
    ov_x = left
    ov_y = PAD if spec["overview"] == "tall" else PAD + (VIEW_H - ov_h) / 2
    s_zoom = zoom_w / (rx1 - rx0)

    def on_overview(x_um, y_um):
        return ov_x + (x_um - ex0) * s_ov, ov_y + ((ey1 - y_um) if flip else (y_um - ey0)) * s_ov

    # image: every pixel of the cache, whole blocks of them, or resampled by area averaging
    block = 1
    extent_img = list(extent)
    if image_dpi:
        block = max(1, int(rgb.shape[1] / (ov_w * MM) // image_dpi))
    if block > 1:
        res_x, res_y = width_um / rgb.shape[1], height_um / rgb.shape[0]
        rgb = block_mean(rgb, block)
        extent_img = [ex0, ex0 + rgb.shape[1] * block * res_x, ey0, ey0 + rgb.shape[0] * block * res_y]
    dpi = rgb.shape[1] / ((extent_img[1] - extent_img[0]) * s_ov * MM)
    if resample_dpi and dpi > 1.05 * resample_dpi:
        from PIL import Image
        width_px = int(round((extent_img[1] - extent_img[0]) * s_ov * MM * resample_dpi))
        height_px = int(round(rgb.shape[0] * width_px / rgb.shape[1]))
        as_bytes = rgb.dtype == np.uint8
        picture = rgb if as_bytes else np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        picture = np.asarray(Image.fromarray(picture).resize((width_px, height_px), Image.BOX))
        rgb = picture if as_bytes else picture.astype(np.float32) / 255.0
        dpi = rgb.shape[1] / ((extent_img[1] - extent_img[0]) * s_ov * MM)

    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(CANVAS[0] * MM, CANVAS[1] * MM))
        fig.patch.set_visible(False)
        back, front = canvas_axes(fig, 0), canvas_axes(fig, 10)
        back.set_gid("box")
        front.set_gid("frame_bars_key")
        if dark:
            back.add_patch(FancyBboxPatch((LEFT_EMPTY, 0.0), CANVAS[0] - LEFT_EMPTY, CANVAS[1],
                                          boxstyle=f"round,pad=0,rounding_size={BOX_RADIUS}",
                                          facecolor=BOX_BLACK, edgecolor="none", linewidth=0))

        # overview
        ax_ov = map_axes(fig, ov_x, ov_y, ov_w, ov_h, 2)
        image = ax_ov.imshow(rgb, extent=(extent_img[0], extent_img[1], extent_img[3], extent_img[2]),
                             origin="upper", interpolation="none", aspect="auto")
        ax_ov.set_gid("overview")
        image.set_gid("tissue_image")
        ax_ov.set_xlim(ex0, ex1)
        ax_ov.set_ylim((ey0, ey1) if flip else (ey1, ey0))

        # magnified region: discs in the drawing order of the supplementary figures
        order = np.random.default_rng(0).permutation(len(cells))
        c = cells.iloc[order]
        radius = c["r_um"].fillna(c["r_um"].median()).values * disc_scale
        x, y = c["x_um"].values, c["y_um"].values
        touch = (x + radius > rx0) & (x - radius < rx1) & (y + radius > ry0) & (y - radius < ry1)
        inside = (x >= rx0) & (x <= rx1) & (y >= ry0) & (y <= ry1)
        grey = sp.grey_label(meta)
        labels = c["label"].fillna(grey)
        colours = sp.figure_colours([slide])
        ax_zoom = map_axes(fig, zoom_x, zoom_y, zoom_w, zoom_h, 3)
        ax_zoom.set_xlim(rx0, rx1)
        ax_zoom.set_ylim((ry0, ry1) if flip else (ry1, ry0))
        discs = EllipseCollection(2 * radius[touch], 2 * radius[touch], np.zeros(int(touch.sum())), units="xy",
                                  offsets=np.column_stack([x[touch], y[touch]]), offset_transform=ax_zoom.transData,
                                  facecolors=labels[touch].map(colours).values, edgecolors="none", linewidths=0)
        ax_zoom.add_collection(discs)
        ax_zoom.set_gid("magnified_region")
        discs.set_gid("cells")

        # frame, rectangle on the overview and the two lines that join them
        line = dict(color=RED, linewidth=FRAME_LW, solid_capstyle="butt", solid_joinstyle="miter")
        front.add_patch(Rectangle((zoom_x, zoom_y), zoom_w, zoom_h, fill=False, edgecolor=RED,
                                  linewidth=FRAME_LW, joinstyle="miter"))
        (qx0, qa), (qx1, qb) = on_overview(rx0, ry0), on_overview(rx1, ry1)
        qy0, qy1 = min(qa, qb), max(qa, qb)
        front.add_patch(Rectangle((qx0, qy0), qx1 - qx0, qy1 - qy0, fill=False, edgecolor=RED,
                                  linewidth=FRAME_LW, joinstyle="miter"))
        front.add_line(Line2D([qx1, zoom_x], [qy0, zoom_y], **line))
        front.add_line(Line2D([qx1, zoom_x], [qy1, zoom_y + zoom_h], **line))

        # scale bars: line with its label under it; the labels stand on the second line under the views
        base2 = ROW1 + ROW_PITCH + CAP / 2
        bar_y = base2 - CAP - BAR_TO_LABEL
        bar_ov = sp.nice_bar(width_um)
        bar_zoom = sp.nice_bar(rx1 - rx0)
        text = dict(fontsize=FS, color=ink, va="baseline", fontfamily="Arial")
        front.add_line(Line2D([ov_x, ov_x + bar_ov * s_ov], [bar_y, bar_y], color=ink, linewidth=BAR_LW,
                              solid_capstyle="butt"))
        front.text(ov_x, base2, bar_label(bar_ov), ha="left", **text)
        front.add_line(Line2D([right - bar_zoom * s_zoom, right], [bar_y, bar_y], color=ink, linewidth=BAR_LW,
                              solid_capstyle="butt"))
        front.text(right, base2, bar_label(bar_zoom), ha="right", **text)
        unit_ov = max(bar_ov * s_ov, text_mm(bar_label(bar_ov)))
        unit_zoom = max(bar_zoom * s_zoom, text_mm(bar_label(bar_zoom)))

        # key of the classes drawn: from the left edge of the frame where it fits, otherwise it ends at the
        # scale bar of the magnified region and starts as far left as it needs
        drawn = set(labels[touch])
        present = sorted(drawn - {grey}, key=sp.label_sort_key) + ([grey] if grey in drawn else [])
        lead = spec.get("key_lead")
        key_right = right - unit_zoom - BAR_TO_KEY
        rows, key_w, widths = key_rows(present, lead, key_right - zoom_x)
        key_x = min(zoom_x, key_right - key_w)
        key_note = None
        if len(rows) > 2 or key_x < ov_x + unit_ov + KEY_CLEAR:
            key_note = "the classes do not fit on two lines beside the scale bars: no key"
            print(f"2{letter}: {key_note}")
        else:
            centres = [ROW1, ROW1 + ROW_PITCH] if len(rows) == 2 else [ROW1 + ROW_PITCH]
            indent = text_mm(lead) + KEY_LEAD_GAP if lead else 0.0
            if lead:
                front.text(key_x, centres[0] + CAP / 2, lead, ha="left", **text)
            for row, yc in zip(rows, centres):
                xx = key_x + indent
                for lbl in row:
                    front.add_patch(Rectangle((xx, yc - KEY_PATCH / 2), KEY_PATCH, KEY_PATCH, facecolor=colours[lbl],
                                              edgecolor="none", linewidth=0))
                    front.text(xx + KEY_PATCH + KEY_PATCH_GAP, yc + CAP / 2, lbl, ha="left", **text)
                    xx += widths[lbl] + KEY_GAP

        # texts and bars that lie over the image must lie on empty image
        covered = []
        boxes = [("scale bar of the overview", ov_x, bar_y - 0.3, unit_ov, base2 + 0.5 - bar_y + 0.3)]
        if key_note is None:
            boxes.append(("key", key_x, centres[0] - CAP / 2 - 0.2, key_w, centres[-1] - centres[0] + CAP + 0.9))
        for name, bx, by, bw, bh in boxes:
            ix0, ix1 = max(bx, ov_x), min(bx + bw, ov_x + ov_w)
            iy0, iy1 = max(by, ov_y), min(by + bh, ov_y + ov_h)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            cols = slice(int((ix0 - ov_x) / ov_w * rgb.shape[1]), int(np.ceil((ix1 - ov_x) / ov_w * rgb.shape[1])))
            rws = slice(int((iy0 - ov_y) / ov_h * rgb.shape[0]), int(np.ceil((iy1 - ov_y) / ov_h * rgb.shape[0])))
            part = rgb[::-1][rws, cols] if flip else rgb[rws, cols]
            if not dark or part.max() > EMPTY_LEVEL:
                covered.append(name)
        if covered:
            sys.exit(f"2{letter}: over the tissue image: " + ", ".join(covered))

        check(fig, f"figure2{letter}")
        base = os.path.join(out, f"figure2{letter}")
        fig.savefig(base + ".pdf")
        fig.savefig(base + ".svg")
        svg_text.set_svg_arial(base + ".svg")
        smooth_svg_image(base + ".svg")
        image.set_interpolation("antialiased")
        fig.savefig(base + ".png", dpi=300)
        plt.close(fig)

    if dark and not box_is_rgb_black(base + ".pdf"):
        sys.exit(f"2{letter}: the box is not filled with 0 0 0 rg in the PDF")
    alpha = plt.imread(base + ".png")[..., 3]
    strip = int(LEFT_EMPTY * 300 / 25.4)
    if alpha[:, :strip].max() > 0:
        sys.exit(f"2{letter}: ink in the left {LEFT_EMPTY:g} mm of the canvas")
    corner = alpha[:int(CORNER[1] * 300 / 25.4), :int(CORNER[0] * 300 / 25.4)]

    counts = labels[inside].value_counts()
    record = dict(
        panel=f"2{letter}", slide=meta["name"], run=spec["run"], platform=meta["platform"],
        canvas_mm=list(CANVAS),
        region_um=dict(x0=rx0, x1=rx1, y0=ry0, y1=ry1), region_size_um=[rx1 - rx0, ry1 - ry0],
        y_axis="up" if flip else "down, as in Supplementary Figs. 2 to 4",
        scale_bar_overview_um=int(bar_ov), scale_bar_magnified_um=int(bar_zoom),
        overview=dict(box_mm=[round(v, 3) for v in (ov_x, ov_y, ov_w, ov_h)],
                      extent_um=[round(float(v), 2) for v in extent], mm_per_um=round(s_ov, 6),
                      image_pixels=[int(rgb.shape[1]), int(rgb.shape[0])], image_dpi=round(dpi, 1),
                      cache_pixel_um=round(float(meta["image_info"]["pixel_um"]), 4), block_mean=block,
                      image=meta["image"]["kind"], channels=meta["image"].get("channels") or [],
                      display_gamma=meta.get("display_gamma"), **image_info),
        magnified=dict(box_mm=[round(v, 3) for v in (zoom_x, zoom_y, zoom_w, zoom_h)], mm_per_um=round(s_zoom, 6),
                       times_the_overview=round(s_zoom / s_ov, 2), background="black" if dark else "white",
                       disc_scale=disc_scale, discs_drawn=int(touch.sum()), cells_in_region=int(inside.sum()),
                       disc_radius_um_median=round(float(np.median(radius[inside])), 2),
                       disc_diameter_mm_median=round(float(2 * np.median(radius[inside]) * s_zoom), 3),
                       annotation_source=meta["annotation_source"],
                       cells_per_class={k: int(v) for k, v in counts.items()},
                       colours={k: colours[k] for k in present}),
        key=dict(lines=rows, lead=lead, x_mm=round(key_x, 2), width_mm=round(key_w, 2),
                 left_of_the_frame_mm=round(max(0.0, zoom_x - key_x), 2)) if key_note is None else key_note,
        red=RED, corner_4p5x4_has_ink=bool(corner.max() > 0),
        cache=os.path.join(cache, spec["run"]),
    )
    with open(base + "_region.json", "w") as fh:
        json.dump(record, fh, indent=1, ensure_ascii=False)
    print(f"saved {base}: overview {ov_w:.1f} x {ov_h:.1f} mm, image {rgb.shape[1]} x {rgb.shape[0]} px = "
          f"{dpi:.0f} dpi; magnified {zoom_w:.1f} x {zoom_h:.1f} mm, {int(touch.sum())} discs; "
          f"bars {bar_ov} and {bar_zoom} um")
    return record


def smooth_svg_image(svg_path):
    """Remove the request for pixelated rendering from the image of the SVG, so that a viewer averages
    its pixels when it shows the image smaller than its pixel size."""
    with open(svg_path, encoding="utf-8") as fh:
        text = fh.read()
    text, n = re.subn(r' style="image-rendering:[^"]*"', "", text)
    if n != 1:
        sys.exit(f"{svg_path}: {n} images with a rendering style")
    with open(svg_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def box_is_rgb_black(pdf_path):
    """True if the first path of the PDF (the box) is filled with black stated in DeviceRGB."""
    with open(pdf_path, "rb") as fh:
        data = fh.read()
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        try:
            content = zlib.decompress(match.group(1))
        except zlib.error:
            continue
        if b" re W n" in content[:200]:
            head = content[:content.index(b"\nf\n") + 1] if b"\nf\n" in content else content[:2000]
            return b"0 0 0 rg" in head and b" g\n" not in head and not re.search(rb"\d g ", head)
    return False


def check(fig, name):
    """Stop if a text is not Arial or outside the allowed sizes, if anything but the tissue image is raster,
    or if something is drawn beyond the canvas."""
    fig.canvas.draw()
    problems = []
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        if not TEXT_SIZES[0] <= text.get_fontsize() <= TEXT_SIZES[1]:
            problems.append(f"text {text.get_text()!r} of {text.get_fontsize():g} pt")
        if text.get_fontweight() not in ("normal", 400):
            problems.append(f"text {text.get_text()!r} is not regular")
        font = os.path.basename(font_manager.findfont(text.get_fontproperties(), fallback_to_default=False))
        if not font.lower().startswith("arial"):
            problems.append(f"text {text.get_text()!r} in {font}")
    images = fig.findobj(mpl.image.AxesImage)
    if len(images) != 1:
        problems.append(f"{len(images)} images")
    for artist in fig.findobj():
        if artist.get_rasterized():
            problems.append(f"rasterized element {artist!r}")
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    edges = (box.x0 / MM, box.y0 / MM, CANVAS[0] - box.x1 / MM, CANVAS[1] - box.y1 / MM)
    if min(edges) < -0.05:
        problems.append("drawing beyond the canvas: left %.2f, bottom %.2f, right %.2f, top %.2f mm inside" % edges)
    if problems:
        sys.exit(f"{name}: " + "; ".join(problems))


def arial_installed():
    try:
        path = font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError:
        return False
    return os.path.basename(path).lower().startswith("arial")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="cache of supp_figure_pairs.py prepare (one folder per slide)")
    ap.add_argument("--out", default=None, help="folder of the panels (default <BISTRO_FIGURES_DIR>/panels)")
    ap.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    ap.add_argument("--disc-scale", type=float, default=1.0,
                    help="disc radius over the radius of a circle of the cell area (the supplementary figures use 2)")
    ap.add_argument("--image-dpi", type=float, default=None,
                    help="largest resolution of the embedded image at the printed size, for every panel drawn; the "
                         "cache pixels are averaged in whole blocks to stay at or above it (0: every pixel of the cache)")
    ap.add_argument("--resample-dpi", type=float, default=None,
                    help="resolution of the tissue image at the printed size, for every panel drawn: an image that "
                         "stays above it is resampled to this value by area averaging (0: no resampling)")
    ap.add_argument("--flip-y", nargs="*", default=[], choices=list(PANELS),
                    help="panels drawn with the y axis pointing up")
    args = ap.parse_args()
    if not arial_installed():
        sys.exit("Arial is not found by matplotlib: install the font and rebuild the font cache of matplotlib")
    if args.out:
        out = args.out
    else:
        from bistro_benchmark_paths import figure_path
        out = figure_path("panels")
    os.makedirs(out, exist_ok=True)
    for letter in args.panels:
        draw_panel(letter, PANELS[letter], args.cache, out, disc_scale=args.disc_scale, image_dpi=args.image_dpi,
                   resample_dpi=args.resample_dpi, flip=letter in args.flip_y)


if __name__ == "__main__":
    main()
