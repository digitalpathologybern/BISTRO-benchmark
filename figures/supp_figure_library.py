#!/usr/bin/env python
"""
Supplementary Figures 5 and 6 from the tables of aggregate/aggregate_runs.py.

  5  Mean library size (total transcripts per cell, raw counts) per tissue
     annotation, one bar plot per slide, error bars the standard error of the
     mean (std_ls / sqrt(n_cells) of tissue_ls.csv). Cells without an annotation
     are left out.
  6  Mean library size per FOV, one map per slide: every FOV a rectangle at its
     centre (fov_summary.csv), coloured by the mean transcripts per cell of its
     cells. The rectangle size is the median step between neighbouring FOV
     centres along x and along y.

Both figures are one page 180 mm wide and at most 185 mm high, so that the page of the
Supplementary Information (170 mm wide, image height capped at 175 mm) prints them at
the scale of the other 180 mm figures. The slides take the names and the order of
Figure 1C (figures/display_names.py): CosMx, Xenium, then MERSCOPE, each platform
starting a new row under a group label and a rule in the colour of the platform, and
the slides of a platform split over as few rows as the column limit allows, with equal
rows (Figure 5: at most seven panels per row, so 5 + 5, 7 and 4; Figure 6: at most five,
so 5 + 5, 4 + 3 and 4). The panel of a slide carries only its name. In Figure 5 the bars
of one row share one width, so that the panels of a row are as wide as their number of
bars asks and fill the row.
Outputs, under --out: supp-figure5/ and supp-figure6/ with the figure as SVG
(text kept as text), PDF and PNG (300 dpi), and the plotted values as CSV.

Usage:
  python supp_figure_library.py --tables <aggregate folder> --out <figures folder>
         [--svg-text <svg_text.py>] [--overwrite]
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from display_names import PLATFORM_COLORS, RUNS, SLIDE_PLATFORM, slide_name  # noqa: E402

FONT = ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]
INK = "#222222"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": FONT, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
MM = 1 / 25.4
WIDTH_MM = 180.0
MAX_HEIGHT_MM = 185.0
COLS_FIG5 = 5          # most panels in one row of Figure 5
COLS_FIG6 = 5          # panels in one row of Figure 6
FS_NAME = 7.0          # slide name over a panel
FS_GROUP = 7.5         # platform label of a group of rows
FS_LABEL = 6.5         # axis and colour-bar labels
FS_TICK = 6.0          # numbers on the axes, annotation names under bars of 2.6 mm or more
FS_TICK_SMALL = 5.0    # annotation names under narrower bars

PREFERRED_COLORS = {
    "Tumour": "#e15759", "Tumour Subtype": "#59a14f", "Stroma": "#59a14f",
    "Immune": "#b07aa1", "Interface": "#b07aa1", "Vessel": "#f28e2b",
    "Non-malignant": "#f28e2b", "Unassigned": "#4a4a4a",
}


def _natural_sort_key(x):
    try:
        return (0, int(float(x)))
    except (ValueError, TypeError):
        return (1, str(x))


def build_color_map(annotations):
    """Annotation to colour, in natural order of the names (tab20)."""
    uniq = sorted(pd.unique(pd.Series(annotations).dropna()), key=_natural_sort_key)
    cmap = plt.get_cmap("tab20")
    out, idx = {}, 0
    for ann in uniq:
        if ann in PREFERRED_COLORS:
            out[ann] = PREFERRED_COLORS[ann]
        else:
            out[ann] = mcolors.to_hex(cmap(idx % 20))
            idx += 1
    return out


def neighbour_pitch(x, y):
    """Median step between neighbouring FOV centres along x and along y: for every
    centre, the nearest centre on the same row (or column) in the positive
    direction."""
    from scipy.spatial import cKDTree
    xy = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    if len(xy) < 3:
        return None, None
    rough = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
    out = []
    for axis in (0, 1):
        other = 1 - axis
        steps = []
        for p in xy:
            d = xy[:, axis] - p[axis]
            near = d[(np.abs(xy[:, other] - p[other]) < 0.25 * rough) & (d > 0.25 * rough)]
            if len(near):
                steps.append(near.min())
        out.append(float(np.median(steps)) if steps else None)
    return out[0], out[1]


def load_save_figure(path):
    if not path:
        return lambda figure, target, **kwargs: figure.savefig(target, **kwargs)
    spec = importlib.util.spec_from_file_location("svg_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.save_figure


def text_width_mm(text, size, weight="normal"):
    """Width of a text line in mm, from the outline of its glyphs."""
    prop = FontProperties(family=FONT, size=size, weight=weight)
    return TextPath((0, 0), str(text), size=size, prop=prop).get_extents().width / 72 * 25.4


def platform_rows(runs, max_cols):
    """The slides in rows, each platform starting a new row and split over as few rows
    of at most max_cols as possible, the rows as equal as possible: a list of
    (platform, first row of the platform, runs of the row)."""
    rows = []
    for platform in dict.fromkeys(SLIDE_PLATFORM[r] for r in runs):
        group = [r for r in runs if SLIDE_PLATFORM[r] == platform]
        n_rows = -(-len(group) // max_cols)
        per_row = -(-len(group) // n_rows)
        for k in range(0, len(group), per_row):
            rows.append((platform, k == 0, group[k:k + per_row]))
    return rows


class Page:
    """Axes placed in mm from the top left corner of a page WIDTH_MM wide."""

    def __init__(self, height_mm):
        self.h = height_mm
        self.fig = plt.figure(figsize=(WIDTH_MM * MM, height_mm * MM))
        self.fig.patch.set_facecolor("white")

    def axes(self, x, y_top, w, h):
        return self.fig.add_axes((x / WIDTH_MM, (self.h - y_top - h) / self.h, w / WIDTH_MM, h / self.h))

    def text(self, x, y_top, s, **kw):
        return self.fig.text(x / WIDTH_MM, (self.h - y_top) / self.h, s, **kw)

    def group_header(self, y_top, platform, x0=0.0, x1=WIDTH_MM - 0.5):
        """The platform name in its colour, followed by a rule in the same colour to the right edge."""
        colour = PLATFORM_COLORS[platform]
        self.text(x0, y_top, platform, fontsize=FS_GROUP, fontweight="bold", color=colour, ha="left",
                  va="baseline")
        start = x0 + text_width_mm(platform, FS_GROUP, "bold") + 1.5
        yy = (self.h - y_top + 0.9) / self.h
        self.fig.add_artist(matplotlib.lines.Line2D([start / WIDTH_MM, x1 / WIDTH_MM], [yy, yy], color=colour,
                                                    linewidth=0.6, transform=self.fig.transFigure))


# ---------------------------------------------------------------- figure 5
def tissue_table(tables):
    t = pd.read_csv(os.path.join(tables, "tissue_ls.csv"), keep_default_na=False)
    t["tissue_region"] = t["tissue_region"].astype(str).str.replace("\\/", "/", regex=False)
    t = t[t["tissue_region"].str.strip() != ""].copy()
    t = t[t["run"].isin(RUNS)].copy()
    for col in ("mean_ls", "std_ls", "n_cells"):
        t[col] = pd.to_numeric(t[col])
    t["sem_ls"] = t["std_ls"] / np.sqrt(t["n_cells"])
    t["slide"] = t["run"].map(slide_name)
    t["platform"] = t["run"].map(SLIDE_PLATFORM)
    # rows in the order of the panels: slides as in Figure 1C, annotations in natural order within a slide
    t = pd.concat([t[t["run"] == r].iloc[sorted(range((t["run"] == r).sum()),
                                                 key=lambda i, r=r: _natural_sort_key(
                                                     t.loc[t["run"] == r, "tissue_region"].iloc[i]))]
                   for r in RUNS if (t["run"] == r).any()])
    return t[["run", "slide", "platform", "tissue_region", "mean_ls", "sem_ls", "std_ls", "n_cells"]]


def draw_figure5(table, runs):
    left, right, gap = 13.0, 0.5, 8.0           # mm: y label of the first column, right margin, between panels
    pitch_max, min_bars = 4.6, 7                # largest bar slot (mm); panels narrower than min_bars slots are widened
    header_h, name_h, ax_h, row_gap = 5.0, 4.0, 14.5, 2.0
    rows = platform_rows(runs, COLS_FIG5)
    layout, y = [], 0.0
    for platform, first, row_runs in rows:
        bars = {r: sorted(table.loc[table["run"] == r, "tissue_region"], key=_natural_sort_key) for r in row_runs}
        slots = {r: max(len(bars[r]), min_bars) for r in row_runs}
        avail = WIDTH_MM - left - right - gap * (len(row_runs) - 1)
        pitch = min(pitch_max, avail / sum(slots.values()))
        # the annotation names stand one per bar slot: the smaller size where a slot is narrower than 2.6 mm
        tick = {r: FS_TICK if pitch >= 2.6 else FS_TICK_SMALL for r in row_runs}
        label_h = max(text_width_mm(a, tick[r]) for r in row_runs for a in bars[r]) + 1.2
        if first:
            y += header_h
        layout.append((platform, first, row_runs, bars, slots, pitch, tick, y))
        y += name_h + ax_h + label_h + row_gap
    page = Page(y - row_gap + 0.5)
    for platform, first, row_runs, bars, slots, pitch, tick, y_row in layout:
        if first:
            page.group_header(y_row - header_h + 3.2, platform)
        x = left
        for col, run in enumerate(row_runs):
            w = slots[run] * pitch
            ax = page.axes(x, y_row + name_h, w, ax_h)
            sub = table[table["run"] == run].set_index("tissue_region")
            annotations = bars[run]
            colours = build_color_map(annotations)
            mean_vals = np.array([sub.loc[a, "mean_ls"] for a in annotations])
            sem_vals = np.array([sub.loc[a, "sem_ls"] for a in annotations])
            xs = np.arange(len(annotations))
            ax.bar(xs, mean_vals, width=0.65, color=[colours[a] for a in annotations], edgecolor="black",
                   linewidth=0.4, yerr=sem_vals, capsize=1.2,
                   error_kw=dict(elinewidth=0.5, capthick=0.5, ecolor="black"))
            # the bar slots of a row are equal: a panel with few bars keeps its slots, centred
            pad = (slots[run] - len(annotations)) / 2
            ax.set_xlim(-0.5 - pad, len(annotations) - 0.5 + pad)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(a) for a in annotations], fontsize=tick[run], rotation=90, ha="center", va="top")
            ax.tick_params(axis="x", length=0, pad=1.5)
            ax.tick_params(axis="y", width=0.5, length=2, labelsize=FS_TICK, pad=1.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_linewidth(0.5)
            ax.set_ylim(0, (mean_vals + sem_vals).max() * 1.08)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, min_n_ticks=2))
            ax.yaxis.grid(True, linestyle="--", linewidth=0.3, color="#cccccc")
            ax.set_axisbelow(True)
            page.text(x + w / 2, y_row + name_h - 1.2, slide_name(run), fontsize=FS_NAME, fontweight="bold",
                      ha="center", va="baseline")
            if col == 0:
                ax.set_ylabel("Mean transcripts\nper cell", fontsize=FS_LABEL, labelpad=2)
            x += w + gap
    return page.fig


# ---------------------------------------------------------------- figure 6
def fov_table(tables):
    f = pd.read_csv(os.path.join(tables, "fov_summary.csv"))
    f = f.dropna(subset=["fov_center_x_um", "fov_center_y_um"]).copy()
    f = f[f["run"].isin(RUNS)].copy()
    f["slide"] = f["run"].map(slide_name)
    f["platform"] = f["run"].map(SLIDE_PLATFORM)
    f["order"] = f["run"].map({r: i for i, r in enumerate(RUNS)})
    f = f.sort_values(["order", "fov"]).drop(columns="order")
    return f[["run", "slide", "platform", "fov", "fov_center_x_um", "fov_center_y_um", "mean_ls", "n_cells"]]


def draw_figure6(table, runs, cmap="plasma"):
    colormap = plt.get_cmap(cmap)
    gap = 2.5
    cell_w = (WIDTH_MM - 0.5 - gap * (COLS_FIG6 - 1)) / COLS_FIG6
    bar_w, bar_pad, bar_room = 1.6, 1.0, 10.5   # colour bar width, its distance to the map, room for bar, ticks, label
    map_w = cell_w - bar_room
    header_h, name_h, map_h, row_gap = 5.0, 4.0, 27.0, 2.5
    rows = platform_rows(runs, COLS_FIG6)
    layout, y = [], 0.0
    for platform, first, row_runs in rows:
        if first:
            y += header_h
        layout.append((platform, first, row_runs, y))
        y += name_h + map_h + row_gap
    page = Page(y - row_gap + 0.5)
    sizes = []
    for platform, first, row_runs, y_row in layout:
        if first:
            page.group_header(y_row - header_h + 3.2, platform)
        for col, run in enumerate(row_runs):
            x = col * (cell_w + gap)
            ax = page.axes(x, y_row + name_h, map_w, map_h)
            stats = table[table["run"] == run].sort_values(["fov_center_y_um", "fov_center_x_um"])
            fx = stats["fov_center_x_um"].to_numpy(float)
            fy = stats["fov_center_y_um"].to_numpy(float)
            ml = stats["mean_ls"].to_numpy(float)
            px, py = neighbour_pitch(fx, fy)
            span_x = (fx.max() - fx.min()) or 1.0
            span_y = (fy.max() - fy.min()) or 1.0
            fov_w = px if px else (py if py else span_x * 0.03)
            fov_h = py if py else (px if px else span_y * 0.03)
            sizes.append({"run": run, "fov_width_um": fov_w, "fov_height_um": fov_h})
            norm = mcolors.Normalize(vmin=ml.min(), vmax=ml.max())
            many = len(fx) > 500
            # white FOV edges only where a FOV spans several printed points; dense maps are rasterized
            ax.add_collection(PatchCollection(
                [Rectangle((fx[i] - fov_w / 2, fy[i] - fov_h / 2), fov_w, fov_h) for i in range(len(fx))],
                facecolors=colormap(norm(ml)), edgecolors="white", linewidths=0.0 if many else 0.25,
                rasterized=many))
            margin = max(fov_w, fov_h) * 0.5
            ax.set_xlim(fx.min() - fov_w / 2 - margin, fx.max() + fov_w / 2 + margin)
            ax.set_ylim(fy.min() - fov_h / 2 - margin, fy.max() + fov_h / 2 + margin)
            ax.set_aspect("equal")
            ax.set_anchor("E")
            ax.axis("off")
            ax.apply_aspect()
            pos = ax.get_position()
            # the colour bar takes the height of the drawn map, beside its right edge
            cax = page.fig.add_axes((pos.x1 + bar_pad / WIDTH_MM, pos.y0, bar_w / WIDTH_MM, pos.height))
            cb = page.fig.colorbar(matplotlib.cm.ScalarMappable(cmap=colormap, norm=norm), cax=cax)
            cb.set_label("Mean transcripts per cell", fontsize=FS_TICK, labelpad=2)
            cb.outline.set_linewidth(0.4)
            cb.ax.tick_params(labelsize=FS_TICK_SMALL + 0.5, width=0.4, length=1.5, pad=1)
            cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            # the name centred over the map, moved inside the cell of the slide where the map is narrower
            half = text_width_mm(slide_name(run), FS_NAME, "bold") / 2
            centre = min(max((pos.x0 + pos.x1) / 2 * WIDTH_MM, max(x, 0.5) + half), x + cell_w - half)
            page.text(centre, y_row + name_h - 1.2, slide_name(run), fontsize=FS_NAME, fontweight="bold",
                      ha="center", va="baseline")
    return page.fig, pd.DataFrame(sizes)


def check_height(fig, number):
    """Stops when a page is higher than MAX_HEIGHT_MM."""
    height = fig.get_size_inches()[1] * 25.4
    if height > MAX_HEIGHT_MM:
        sys.exit(f"Figure {number}: page {height:.1f} mm high, more than {MAX_HEIGHT_MM:.0f} mm; nothing written")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True, help="folder of the aggregate tables")
    ap.add_argument("--out", required=True, help="figures folder (supp-figure5/, supp-figure6/)")
    ap.add_argument("--svg-text", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    save_figure = load_save_figure(args.svg_text)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    targets = {
        5: os.path.join(args.out, "supp-figure5", "supp_fig5_library_size_per_tissue"),
        6: os.path.join(args.out, "supp-figure6", "supp_fig6_library_size_per_fov"),
    }
    for stem in targets.values():
        os.makedirs(os.path.dirname(stem), exist_ok=True)
        if not args.overwrite and any(os.path.exists(stem + e) for e in (".svg", ".pdf", ".png")):
            sys.exit(f"{stem}.* exists already; give --overwrite")

    t5 = tissue_table(args.tables)
    missing = sorted(set(RUNS) - set(t5["run"]))
    if missing:
        sys.exit(f"slides without tissue rows: {missing}")
    fig = draw_figure5(t5, RUNS)
    check_height(fig, 5)
    save_figure(fig, targets[5] + ".svg", dpi=600, facecolor="white")
    fig.savefig(targets[5] + ".pdf", dpi=600, facecolor="white")
    fig.savefig(targets[5] + ".png", dpi=300, facecolor="white")
    size5 = [round(v * 25.4, 1) for v in fig.get_size_inches()]
    plt.close(fig)
    t5.to_csv(targets[5] + "_source_data.csv", index=False)

    t6 = fov_table(args.tables)
    missing = sorted(set(RUNS) - set(t6["run"]))
    if missing:
        sys.exit(f"runs without FOV centres: {missing}")
    fig, sizes = draw_figure6(t6, RUNS)
    check_height(fig, 6)
    save_figure(fig, targets[6] + ".svg", dpi=600, facecolor="white")
    fig.savefig(targets[6] + ".pdf", dpi=600, facecolor="white")
    fig.savefig(targets[6] + ".png", dpi=300, facecolor="white")
    size6 = [round(v * 25.4, 1) for v in fig.get_size_inches()]
    plt.close(fig)
    t6.merge(sizes, on="run").to_csv(targets[6] + "_source_data.csv", index=False)

    manifest = {"script": os.path.abspath(__file__), "command": " ".join(sys.argv),
                "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "tables": os.path.abspath(args.tables),
                "matplotlib": matplotlib.__version__, "pandas": pd.__version__,
                "slides_figure5": int(t5["run"].nunique()), "slides_figure6": int(t6["run"].nunique()),
                "page_mm_figure5": size5, "page_mm_figure6": size6,
                "cells_with_annotation_figure5": int(t5["n_cells"].sum()),
                "fovs_figure6": int(len(t6))}
    for stem in targets.values():
        json.dump(manifest, open(stem + "_manifest.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
