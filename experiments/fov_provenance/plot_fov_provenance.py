#!/usr/bin/env python
"""
The pseudo-FOV grid (FOV, field of view, by rasterized cell centroid) against the vendor FOVs.

  A  Cells (grey), the vendor FOVs (colour of the platform) and the pseudo-FOV
     grid (dark), for one Xenium and one MERSCOPE slide. A vendor FOV is drawn
     as the bounding box of its cells; with --tile-geometry the Xenium tiles are
     drawn at their extent over all transcripts instead.
  B  Agreement between the two assignments per slide (agreement.csv): the
     adjusted Rand index as one horizontal bar per slide, its value at the end of
     the bar, and beside the bars the number of vendor FOVs and of pseudo-FOVs.
     The purities stay in the Source Data.
  C  FOV variance component (var_random_intercept_reml) on vendor FOVs against
     the one on pseudo-FOVs, on logarithmic axes with the same range, one point
     per slide with the 95 percent interval of the vendor side and the line of
     equal estimates.
     --panel-c raw (default): one scatter plot for raw counts, every point
     labelled with its slide name (leader lines where the label sits apart).
     --panel-c layers: four small scatter plots (raw counts, Area, DESeq2,
     SpaNorm-logpac) without slide labels; a pair whose layer differs between
     the two sets of runs is drawn open.

The platforms keep one colour each (CosMx green, Xenium blue, MERSCOPE orange), with
group labels in B and marker shape in C (Xenium circles, MERSCOPE squares) as the second
channel. Slide names, slide order, platform colours and layer names come from
figures/display_names.py. The panels carry a lower-case letter and no title. The key of
A sits under the two maps; the key of C sits in its empty lower right corner (raw) or in
one row under the shared axis name of the four plots (layers). The script stops if a
label or a key overlaps a point, an interval, the line of equal estimates, another label
or an axis name.

Inputs
  --agreement  agreement.csv written by agreement.py
  --tile-geometry  tile_geometry.csv written by straddle_recount.py (optional)
  <root>/<run>/norm/*_metadata.csv                              cells and vendor FOVs (A)
  <pseudo-root>/<run>/batch_effectV0/*_fov_centers_row.csv      pseudo grid (A)
  <pseudo-root>/<run>/batch_effectV0/*_batch_effect_summary.csv pseudo-FOV estimates (C)
  vendor-FOV estimates (C): <model-root>/<run>/*_batch_effect_summary.csv when
  --model-root is given, otherwise <root>/<run>/evaluation/batch_effect/

Final and preview
  Without --preview the figure is the final one and the script stops unless
  --root is given, every one of the seven slides has a vendor-side summary
  written by the batch-effect model with layer classes (columns response_class,
  fit_status, code_version, n_boot_ci), raw counts are fitted on every slide and every
  estimate drawn has a bootstrap interval (n_boot_ci above 0). A final figure
  carries no note; what a mark means goes to its legend (notes_for_the_legend in
  the manifest).
  With --preview any vendor-side summary is drawn, a note under the figure says
  that it is a preview, and the tag cannot start with "final".

A layer is drawn for a slide when the vendor-side summary marks it as a fitted
library-size response; a summary without the class columns (preview only) draws
the four layers none, areaNorm, deseq2 and spanorm-logpac. tmm and the
Pearson-residual layers are never drawn. A pair is drawn open when the model
without the FOV term does not fit the same data on the two sides (other cells, or
an AIC that differs by more than AIC_TOLERANCE): the layer itself then differs, not
only the assignment. The Source Data of C keep every layer of the summaries, with
its name as the figures print it (normalization) and the column drawn for the points
of the figure.

Outputs, under --out (never overwritten unless --overwrite)
  <stem>.svg (text kept as text), <stem>.pdf (the cell clouds rasterized at
  600 dpi), <stem>.png (300 dpi), the Source Data of the three panels and a
  manifest. <stem> is fov_provenance_<tag> unless --stem names it.

No random draw. Usage:
  python plot_fov_provenance.py --agreement <agreement.csv> --out <folder> --tag <name>
                   --root <cohort root> [--preview] [--pseudo-root <root>]
                   [--model-root <folder>] [--tile-geometry <tile_geometry.csv>]
                   [--panel-c raw|layers] [--stem <name>] [--svg-text <svg_text.py>]
                   [--note <text>] [--overwrite]
--pseudo-root defaults to BISTRO_OUTPUT_ROOT, and so does --root with --preview.
"""
import argparse
import glob
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures"))
from common import (DEFAULT_ROOT, PSEUDO_BATCH_DIR, code_version,  # noqa: E402
                    file_record, metadata_file, need_root, one_file, write_manifest)
# Slide names, slide order, platform colours and method names of every figure.
from display_names import PLATFORM_COLORS, SLIDE_ORDER, method_name, slide_name  # noqa: E402

INK = "#29343C"
INK_2 = "#66737C"
AXIS = "#A9B1B7"
RULE = "#E3E6E8"
CELL = "#C4C8CC"

LAYERS = ["none", "areaNorm", "deseq2", "spanorm-logpac", "scran"]
FIXED_LAYERS = ["none", "areaNorm", "deseq2", "spanorm-logpac"]
LAYER_NAME = {layer: method_name(layer) for layer in LAYERS}
PANEL_A = ("Xenium-BreastCancer-300-S2", "MERFISH-LungCancer-500-P1")

# Columns that the batch-effect model with layer classes writes; a summary without them comes
# from the model without layer classes.
CLASS_COLUMNS = ("response_class", "fit_status", "code_version", "n_boot_ci")
CLASS_MODEL = "model with layer classes"
PLAIN_MODEL = "model without layer classes"
# Largest difference between the AIC of the model without the FOV term on the two
# sides for which the response is taken to be the same. The same cells and the
# same layer give the same likelihood; the model with layer classes counts one parameter
# more (measured differences 1.99 to 2.07), a recomputed layer differs by
# thousands.
AIC_TOLERANCE = 5.0
# Layout in inches. Vertical: one row of panel B, the space under the axes of B and C
# (tick labels, axis names and, for the four plots, the row of their key), the space
# between the top of the axes and the line of the letters b and c, and the blocks above.
ROW_IN = {"raw": 0.2526, "layers": 0.262}
BOTTOM_IN = 0.475
KEY_ROW_IN = {"raw": 0.0, "layers": 0.075}  # row of the key of C under the axis names
KEY_GAP_IN = 0.05        # key of C (layers): upper edge under the shared axis name
KEY_MARGIN_IN = 0.03     # key of C (layers): least space to the edges of the figure
HEAD_GAP_IN = 0.25
A_BOTTOM_GAP_IN = 0.488  # letters b, c up to the bottom of the maps of A
FIG_WIDTH_IN = 7.2
PAGE_RIGHT = 0.985       # right edge of panel A, as a fraction of the width
B_LEFT_IN = 1.12         # left edge of the bars of B (slide names to its left)
B_BARS_IN = 1.38         # width of the bars of B
B_TABLE_IN = 1.25        # the two columns of FOV counts right of the bars
B_TABLE_GAP_IN = 0.06
C_LEFT_IN = 4.55         # left edge of the axes of C
C_LAYERS_GAP_IN = (0.40, 0.42)  # horizontal and vertical space between the four plots of C
C_LAYERS = ["none", "areaNorm", "deseq2", "spanorm-logpac"]
LABEL_PT = 6.0           # slide labels of C
LABEL_PAD_PT = 1.0       # least distance between a label and anything else
LEADER_GAP_PT = 4.0      # a label farther than this from its marker and interval gets a leader
# Preferred place of each slide label in C (raw): offset from the point in points and
# the alignment of the text. A label that collides there takes the first free place
# of the automatic candidates instead.
LABEL_PLACE = {
    "Xenium-BreastCancer-5K": (-6.5, 7.0, "right", "center"),
    "Xenium-BreastCancer-300-S2": (-8.0, -1.0, "right", "center"),
    "Xenium-Colon-300": (-9.0, 10.5, "right", "center"),
    "MERFISH-LungCancer-500-P1": (0.0, 6.6, "center", "bottom"),
    "MERFISH-LiverCancer-500-P1": (-5.0, -6.5, "center", "top"),
    "MERFISH-ColonCancer-500-P1": (-7.0, 8.5, "left", "bottom"),
    "MERFISH-Brain-1K": (-5.0, 0.0, "right", "center"),
}
A_HEIGHT_IN = 2.85
A_KEY_DROP_IN = 0.124    # key of A: upper edge under the bottom of the maps
A_LETTER_IN = 0.17
TOP_MARGIN_IN = 0.23
NO_ROOT = ("--root is not given: a final figure names its cohort root (BISTRO_OUTPUT_ROOT "
           "is the default only with --preview)")
INTERVAL_NAME = {"bootstrap_cluster": "95% interval, FOVs resampled",
                 "bootstrap_within": "95% interval, cells resampled within FOVs",
                 "bootstrap": "95% bootstrap interval"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "xtick.major.size": 2.5, "xtick.minor.size": 1.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": AXIS,
})


# ---------------------------------------------------------------- panel A
def panel_a_tables(run, root, pseudo_root, agr, tile_geometry=None):
    """Cells, vendor FOV boxes and pseudo tiles of one slide, in the coordinates
    of the metadata of the vendor-FOV run."""
    meta_path = metadata_file(os.path.join(root, run))
    header = pd.read_csv(meta_path, nrows=0).columns
    cols = ["fov", "x_local_um", "y_local_um"] + (["fov_name"] if "fov_name" in header else [])
    cells = pd.read_csv(meta_path, usecols=cols, dtype={"fov_name": str})
    vendor = (cells.groupby("fov").agg(x0=("x_local_um", "min"), x1=("x_local_um", "max"),
                                       y0=("y_local_um", "min"), y1=("y_local_um", "max"),
                                       n_cells=("fov", "size")).reset_index())
    vendor["box"] = "bounding box of the cells of the FOV"
    vendor["fov_name"] = ""
    if "fov_name" in cells.columns:
        # The tile label identifies a Xenium tile; its integer depends on the order of the map.
        vendor["fov_name"] = vendor["fov"].map(cells.groupby("fov")["fov_name"].first())
        if tile_geometry is not None:
            tiles = tile_geometry[tile_geometry["run"] == run].set_index("fov_name")
            ext = tiles.reindex(vendor["fov_name"].to_numpy())
            if ext["x_min"].notna().all():
                vendor["x0"], vendor["x1"] = ext["x_min"].to_numpy(), ext["x_max"].to_numpy()
                vendor["y0"], vendor["y1"] = ext["y_min"].to_numpy(), ext["y_max"].to_numpy()
                vendor["box"] = "extent of the tile over all transcripts"
    centers_path = one_file(os.path.join(pseudo_root, run, PSEUDO_BATCH_DIR,
                                         "*_fov_centers_row.csv"))
    c = pd.read_csv(centers_path)
    # The coordinates of the pseudo-FOV run times the measured ratio give the scale of the vendor-FOV run.
    tx, ty = agr["pseudo_tile_x_current_um"], agr["pseudo_tile_y_current_um"]
    cx = c["fov_center_x_um"] * agr["coord_ratio_x"]
    cy = c["fov_center_y_um"] * agr["coord_ratio_y"]
    pseudo = pd.DataFrame({"fov": c["fov"], "x0": cx - tx / 2, "x1": cx + tx / 2,
                           "y0": cy - ty / 2, "y1": cy + ty / 2})
    return cells, vendor, pseudo, [file_record(meta_path), file_record(centers_path)]


def boxes(ax, table, **style):
    patches = [Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0) for r in table.itertuples()]
    ax.add_collection(PatchCollection(patches, facecolor="none", **style))


def draw_panel_a(ax, cells, vendor, pseudo, title, vendor_colour):
    ax.scatter(cells["x_local_um"], cells["y_local_um"], s=0.12, c=CELL, linewidths=0,
               rasterized=True, zorder=1)
    boxes(ax, vendor, edgecolor=vendor_colour, linewidth=0.4, zorder=2)
    boxes(ax, pseudo, edgecolor=INK, linewidth=0.9, zorder=3)
    x0 = min(vendor["x0"].min(), pseudo["x0"].min())
    x1 = max(vendor["x1"].max(), pseudo["x1"].max())
    y0 = min(vendor["y0"].min(), pseudo["y0"].min())
    y1 = max(vendor["y1"].max(), pseudo["y1"].max())
    pad = 0.02 * max(x1 - x0, y1 - y0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y1 + pad + 0.06 * (y1 - y0), y0 - pad)  # y grows downwards, room for the bar
    ax.set_aspect("equal")
    ax.axis("off")
    # 1 mm scale bar under the lower left corner.
    by = y1 + pad + 0.03 * (y1 - y0)
    ax.plot([x0, x0 + 1000], [by, by], color=INK, linewidth=1.2, solid_capstyle="butt")
    ax.text(x0 + 1000 + 0.012 * (x1 - x0), by, "1 mm", va="center", ha="left", fontsize=6.5,
            color=INK)
    ax.set_title(title, fontsize=7, color=INK, loc="left", pad=3)


def map_aspect(vendor, pseudo):
    """Width over height of the area a map of panel A covers."""
    w = max(vendor["x1"].max(), pseudo["x1"].max()) - min(vendor["x0"].min(), pseudo["x0"].min())
    h = max(vendor["y1"].max(), pseudo["y1"].max()) - min(vendor["y0"].min(), pseudo["y0"].min())
    return w / (1.1 * h)


# ---------------------------------------------------------------- panel C
def read_summary(path):
    return pd.read_csv(path, dtype={"code_version": str}).set_index("layer")


def number(value):
    """A cell of a summary as a float; NaN when absent or not a number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def panel_c_table(agreement, root, pseudo_root, model_root):
    """One line per slide and layer with the two estimates, and one record per
    slide that says which file and which model the vendor side comes from."""
    rows, inputs, vendor_side = [], [], []
    for a in agreement.itertuples():
        pseudo_path = one_file(os.path.join(pseudo_root, a.run, PSEUDO_BATCH_DIR,
                                            "*_batch_effect_summary.csv"))
        if model_root:
            pattern = os.path.join(model_root, a.run, "*_batch_effect_summary.csv")
        else:
            pattern = os.path.join(root, a.run, "evaluation", "batch_effect",
                                   "*_batch_effect_summary.csv")
        hits = sorted(glob.glob(pattern))
        pseudo = read_summary(pseudo_path)
        inputs.append(file_record(pseudo_path))
        vendor, side = None, {"run": a.run, "slide": a.slide, "file": None, "model": None,
                              "columns_lacking": [], "files_found": len(hits)}
        if len(hits) == 1:
            vendor = read_summary(hits[0])
            inputs.append(file_record(hits[0]))
            lacking = [c for c in CLASS_COLUMNS if c not in vendor.columns]
            side.update({"file": hits[0], "columns_lacking": lacking,
                         "model": PLAIN_MODEL if lacking else CLASS_MODEL})
            for col in ("code_version", "n_boot_ci", "ci_method"):
                if col in vendor.columns:
                    side[col] = sorted({str(v) for v in vendor[col].dropna()})
        vendor_side.append(side)
        for layer in LAYERS:
            row = {"run": a.run, "platform": a.platform, "slide": a.slide, "layer": layer,
                   "pseudo_fovs": a.n_pseudo, "vendor_fovs": a.n_vendor,
                   "tau2_pseudo": np.nan, "tau2_vendor": np.nan, "drawn": False,
                   # A slide without a vendor-side summary shows its pseudo-FOV estimate alone.
                   "pseudo_only": bool(vendor is None and layer in FIXED_LAYERS
                                       and layer in pseudo.index),
                   "layer_check": "not checked"}
            if layer in pseudo.index:
                p = pseudo.loc[layer]
                row.update({"tau2_pseudo": number(p["var_random_intercept_reml"]),
                            "pseudo_ci_low": p.get("var_ci_lower"),
                            "pseudo_ci_high": p.get("var_ci_upper"),
                            "pseudo_ci_method": p.get("ci_method"),
                            "pseudo_model": "pseudo-FOV runs",
                            "pseudo_aic_no_fov": number(p.get("aic_no_fov")),
                            "pseudo_n_cells": int(a.cells_archive)})
            if vendor is not None and layer in vendor.index:
                v = vendor.loc[layer]
                if side["model"] == CLASS_MODEL:
                    ok = v["response_class"] == "library_size" and v["fit_status"] == "fitted"
                else:
                    ok = layer in FIXED_LAYERS
                n_cells = number(v.get("n_cells"))
                row.update({"tau2_vendor": number(v["var_random_intercept_reml"]),
                            "vendor_ci_low": v.get("var_ci_lower"),
                            "vendor_ci_high": v.get("var_ci_upper"),
                            "vendor_ci_method": v.get("ci_method"),
                            "vendor_n_boot": v.get("n_boot_ci"),
                            "vendor_response_class": v.get("response_class"),
                            "vendor_fit_status": v.get("fit_status"),
                            "vendor_code_version": v.get("code_version"),
                            "vendor_model": side["model"],
                            "vendor_aic_no_fov": number(v.get("aic_no_fov")),
                            "vendor_n_cells": int(n_cells if np.isfinite(n_cells)
                                                  else a.cells_current)})
                row["drawn"] = bool(ok and np.isfinite(row["tau2_pseudo"])
                                    and np.isfinite(row["tau2_vendor"]))
                # Same cells and same fit without the FOV term: only the assignment differs.
                d = row["vendor_aic_no_fov"] - row.get("pseudo_aic_no_fov", np.nan)
                row["aic_no_fov_difference"] = d
                row["same_cells"] = bool(row["vendor_n_cells"] == row.get("pseudo_n_cells"))
                if np.isfinite(d):
                    row["layer_check"] = ("same" if row["same_cells"] and abs(d) <= AIC_TOLERANCE
                                          else "differs")
            row["ratio_vendor_over_pseudo"] = row["tau2_vendor"] / row["tau2_pseudo"]
            rows.append(row)
    table = pd.DataFrame(rows)
    for col in ("vendor_ci_low", "vendor_ci_high", "pseudo_ci_low", "pseudo_ci_high",
                "vendor_n_boot"):
        if col not in table.columns:
            table[col] = np.nan
        table[col] = pd.to_numeric(table[col], errors="coerce")
    if "vendor_ci_method" not in table.columns:
        table["vendor_ci_method"] = np.nan
    return table, inputs, vendor_side


def vendor_model_of(vendor_side):
    """The one model the vendor side comes from; stops on a mixture, which no
    legend can describe."""
    models = sorted({s["model"] for s in vendor_side if s["model"]})
    if len(models) > 1:
        detail = "; ".join(f"{s['slide']}: {s['model']}" for s in vendor_side if s["model"])
        sys.exit("Stopped: the vendor-side summaries of panel C come from two models "
                 f"({detail}). Draw one model at a time.")
    return models[0] if models else None


def interval_methods(table):
    """ci_method of the vendor-side intervals that are drawn."""
    shown = table[table["drawn"] & table["vendor_ci_low"].notna()
                  & table["vendor_ci_high"].notna()]
    return sorted({str(m) for m in shown["vendor_ci_method"].dropna()})


def final_problems(table, vendor_side, root_given):
    """Everything that keeps the vendor side of panel C from being the model with
    layer classes and its intervals. An empty list means the figure is final."""
    problems = []
    if not root_given:
        problems.append(NO_ROOT)
    for s in vendor_side:
        if s["file"] is None:
            problems.append(f"{s['slide']}: {s['files_found']} vendor-side summaries found, "
                            "one expected")
        elif s["columns_lacking"]:
            problems.append(f"{s['slide']}: {s['file']} lacks the columns "
                            f"{s['columns_lacking']}: it was written by the {PLAIN_MODEL}")
    for s in vendor_side:
        if s["model"] != CLASS_MODEL:
            continue
        rows = table[table["run"] == s["run"]]
        if not rows.loc[rows["layer"] == "none", "drawn"].any():
            problems.append(f"{s['slide']}: raw counts are not a fitted library-size layer "
                            "in the vendor-side summary")
        for r in rows[rows["drawn"]].itertuples():
            where = f"{s['slide']}, {r.layer}"
            if not (np.isfinite(r.vendor_n_boot) and r.vendor_n_boot > 0):
                problems.append(f"{where}: n_boot_ci is {r.vendor_n_boot}, no bootstrap interval")
            elif not (np.isfinite(r.vendor_ci_low) and np.isfinite(r.vendor_ci_high)
                      and r.vendor_ci_low < r.vendor_ci_high):
                problems.append(f"{where}: the interval [{r.vendor_ci_low}, "
                                f"{r.vendor_ci_high}] is not a finite interval")
            elif not str(r.vendor_ci_method).startswith("bootstrap"):
                problems.append(f"{where}: ci_method is {r.vendor_ci_method!r}")
            if pd.isna(r.vendor_code_version) or not str(r.vendor_code_version).strip():
                problems.append(f"{where}: no code_version")
    if len(interval_methods(table)) > 1:
        problems.append(f"the intervals drawn use several methods: {interval_methods(table)}")
    return problems


# ---------------------------------------------------------------- rows of B and C
def slide_rows(agreement):
    """y position of every slide, with a header line per platform."""
    ypos, ticks, labels, bold = {}, [], [], []
    y = 0.0
    for platform in agreement["platform"].drop_duplicates():
        ticks.append(y); labels.append(platform); bold.append(True)
        y -= 1
        for a in agreement[agreement["platform"] == platform].itertuples():
            ypos[a.run] = y
            ticks.append(y); labels.append(a.slide); bold.append(False)
            y -= 1
        y -= 0.35
    return ypos, ticks, labels, bold, (0.45, y + 0.65)


def key_is_clear(fig, legend, axes, texts, margin_in=KEY_MARGIN_IN):
    """True when the key stays inside the figure with a margin, lies under the given
    texts (the axis names above it) and overlaps none of the axes with their tick
    labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = legend.get_window_extent(renderer)
    margin = margin_in * fig.dpi
    frame = fig.bbox
    if (box.x0 < frame.x0 + margin or box.x1 > frame.x1 - margin
            or box.y0 < frame.y0 + margin):
        return False
    if any(box.y1 >= t.get_window_extent(renderer).y0 for t in texts):
        return False
    return not any(box.overlaps(ax.get_tightbbox(renderer)) for ax in axes)


def style_rows(ax, ypos, ylim, show_labels, ticks=None, labels=None, bold=None):
    for y in ypos.values():
        ax.axhline(y, color=RULE, linewidth=0.5, zorder=0)
    ax.set_ylim(ylim[1], ylim[0])  # rows run downwards from 0
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK_2, which="both")
    ax.tick_params(axis="y", length=0)
    if show_labels:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        for text, is_bold in zip(ax.get_yticklabels(), bold):
            text.set_color(INK)
            if is_bold:
                # A platform header: its name in the colour of its markers.
                text.set_fontweight("bold")
                text.set_color(PLATFORM_COLORS.get(text.get_text(), INK))
    else:
        ax.set_yticks([])


# ---------------------------------------------------------------- panel B
def ari_text(value):
    """The ARI as printed at the end of its bar."""
    return f"{value:.2f}"


def fov_count(value):
    """A number of FOVs with a thousands separator."""
    return f"{int(value):,}"


def draw_panel_b(ax, table_ax, agreement, ypos, ylim, ticks, labels, bold):
    """One bar per slide for the ARI, its value at the end of the bar, and the
    number of vendor FOVs and of pseudo-FOVs in two columns right of the bars."""
    style_rows(ax, ypos, ylim, True, ticks, labels, bold)
    y = agreement["run"].map(ypos).to_numpy()
    colour = agreement["platform"].map(PLATFORM_COLORS).to_numpy()
    ax.barh(y, agreement["ari"], height=0.56, color=colour, linewidth=0, zorder=2)
    # Numbers sit on a white ground, so that the rules of the rows stop at them.
    ground = dict(facecolor="white", edgecolor="none", pad=0.8)
    for yy, value in zip(y, agreement["ari"]):
        ax.text(value + 0.015, yy, ari_text(value), ha="left", va="center", fontsize=6.5,
                color=INK, zorder=3, bbox=ground)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Agreement of the two assignments (adjusted Rand index)", color=INK)
    # The two columns of counts share the rows and their rules.
    style_rows(table_ax, ypos, ylim, False)
    table_ax.spines["bottom"].set_visible(False)
    table_ax.set_xticks([])
    table_ax.set_xlim(0, 1)
    columns = [(0.44, "Vendor FOVs", "n_vendor"), (1.0, "Pseudo-FOVs", "n_pseudo")]
    for x, header, col in columns:
        for yy, n in zip(y, agreement[col]):
            table_ax.text(x, yy, fov_count(n), ha="right", va="center", fontsize=6.5, color=INK,
                          bbox=ground)
        table_ax.text(x, ylim[0], header, ha="right", va="bottom", fontsize=6.5, color=INK)
    return [x for x, _, _ in columns]


# ---------------------------------------------------------------- panel C
MARKER = {"CosMx": "^", "Xenium": "o", "MERSCOPE": "s"}


def log_limits(values, margin=1.8):
    """The same lower and upper limit for both axes of a scatter plot."""
    v = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    return v.min() / margin, v.max() * margin


def plain_log_axis(axis, minor=True):
    """Decades as plain decimals (0.001, 0.01, 0.1), minor ticks without labels."""
    axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
    if minor:
        axis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1,
                                                            numticks=12))
    else:
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def pair_is_open(row):
    """A pair whose layer differs between the two sets of runs is drawn open."""
    return row.layer_check != "same"


def draw_scatter(ax, rows, lims, size, minor=True):
    """Vendor-FOV estimate against pseudo-FOV estimate, one point per slide with the
    95 percent interval of the vendor side, and the dashed line of equal estimates.
    Returns the drawn points as (run, x, y, low, high, marker radius in points)."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    for axis in (ax.xaxis, ax.yaxis):
        plain_log_axis(axis, minor)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", which="both", colors=INK_2, labelsize=6.5)
    ax.plot(lims, lims, color=INK_2, linewidth=0.6, dashes=(3, 2), zorder=1)
    points = []
    for r in rows.itertuples():
        c = PLATFORM_COLORS[r.platform]
        lo, hi = r.vendor_ci_low, r.vendor_ci_high
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([r.tau2_pseudo] * 2, [lo, hi], color=c, linewidth=0.8, zorder=2,
                    solid_capstyle="butt")
            ax.plot([r.tau2_pseudo] * 2, [lo, hi], linestyle="none", marker="_",
                    markersize=3.2, markeredgewidth=0.8, color=c, zorder=2)
        is_open = pair_is_open(r)
        ax.scatter([r.tau2_pseudo], [r.tau2_vendor], marker=MARKER[r.platform], s=size,
                   facecolors="white" if is_open else c, edgecolors=c if is_open else "white",
                   linewidths=0.9 if is_open else 0.4, zorder=4)
        points.append((r.run, r.tau2_pseudo, r.tau2_vendor, lo, hi, np.sqrt(size) / 2))
    return points


def platform_handles(platforms, size_pt=4.2):
    return [Line2D([], [], linestyle="none", marker=MARKER[p], markersize=size_pt,
                   markerfacecolor=PLATFORM_COLORS[p], markeredgecolor="white",
                   markeredgewidth=0.4, label=p) for p in platforms]


def equal_handle():
    return Line2D([], [], color=INK_2, linewidth=0.6, dashes=(3, 2), label="Equal estimates")


# ---- labels of the points: the first free place in a fixed order of candidates
def _boxes_overlap(a, b, pad=0.0):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1]
                or b[3] + pad <= a[1])


def _box_distance(a, b):
    """Distance between two display boxes; 0 when they overlap."""
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return float(np.hypot(dx, dy))


def _segment_hits_box(p, q, box, pad=0.0):
    for t in np.linspace(0, 1, 41):
        x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
        if box[0] - pad <= x <= box[2] + pad and box[1] - pad <= y <= box[3] + pad:
            return True
    return False


def _diagonal_hits_box(ax, box, pad=0.0):
    """True when the line of equal estimates (y = x in data) crosses a display box."""
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(box[0] - pad, box[1] - pad),
                                        (box[2] + pad, box[3] + pad)])
    return max(x0, y0) <= min(x1, y1)


def _label_candidates():
    """(dx, dy, ha, va) in points around a point, nearest and side-on first."""
    out = []
    for r in (4.5, 11.0, 18.0, 26.0):
        d = r / np.sqrt(2)
        out += [(r, 0, "left", "center"), (-r, 0, "right", "center"),
                (d, d, "left", "bottom"), (-d, d, "right", "bottom"),
                (d, -d, "left", "top"), (-d, -d, "right", "top"),
                (0, r, "center", "bottom"), (0, -r, "center", "top")]
    return out


def obstacle_boxes(ax, points):
    """Display boxes of the markers and of the intervals."""
    px = ax.figure.dpi / 72.0
    boxes = []
    for _, x, y, lo, hi, radius in points:
        cx, cy = ax.transData.transform((x, y))
        rr = (radius + 0.4) * px
        boxes.append((cx - rr, cy - rr, cx + rr, cy + rr))
        if np.isfinite(lo) and np.isfinite(hi):
            _, ylo = ax.transData.transform((x, lo))
            _, yhi = ax.transData.transform((x, hi))
            boxes.append((cx - 1.7 * px, ylo - 0.5 * px, cx + 1.7 * px, yhi + 0.5 * px))
    return boxes


def place_labels(ax, points, names, extra_boxes=(), pad_pt=LABEL_PAD_PT, fontsize=LABEL_PT):
    """Write the name of every point at the first candidate place where it overlaps
    no marker, interval, other label, leader line, key or the line of equal
    estimates, and stays inside the axes; a label set apart from its point gets a
    leader line that crosses no other marker or label. Returns the runs whose label
    found no free place."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    pad = pad_pt * px
    frame = ax.get_window_extent(renderer)
    centres = {run: ax.transData.transform((x, y)) for run, x, y, *_ in points}
    radius = {run: rad * px for run, _, _, _, _, rad in points}
    marks = {p[0]: obstacle_boxes(ax, [p]) for p in points}
    fixed = [tuple(b) for b in extra_boxes]
    placed = []  # (run, label box, leader or None)
    failed = []

    def crowd(p):
        c = centres[p[0]]
        return -sum(np.hypot(*(centres[q[0]] - c)) < 40 * px for q in points)

    for run, x, y, *_ in sorted(points, key=crowd):  # the most crowded point chooses first
        cx, cy = centres[run]
        text = ax.text(x, y, names[run], fontsize=fontsize, color=INK, zorder=6)
        others = [b for r, bs in marks.items() if r != run for b in bs]
        # A leader starts at its own marker; markers that touch it (and their
        # intervals) are crossed there anyway and do not count for the leader.
        touching = {r for r in centres if r != run
                    and np.hypot(*(centres[r] - centres[run])) < radius[run] + radius[r]}
        apart = [b for r, bs in marks.items() if r != run and r not in touching for b in bs]
        chosen = None
        candidates = ([LABEL_PLACE[run]] if run in LABEL_PLACE else []) + _label_candidates()
        for dx, dy, ha, va in candidates:
            text.set_ha(ha)
            text.set_va(va)
            text.set_position(ax.transData.inverted().transform((cx + dx * px, cy + dy * px)))
            bb = text.get_window_extent(renderer)
            box = (bb.x0, bb.y0, bb.x1, bb.y1)
            inside = (frame.x0 <= box[0] and box[2] <= frame.x1 and frame.y0 <= box[1]
                      and box[3] <= frame.y1)
            if not inside or _diagonal_hits_box(ax, box, pad):
                continue
            if any(_boxes_overlap(box, b, pad) for b in others + marks[run] + fixed
                   + [pb for _, pb, _ in placed]):
                continue
            if any(lead and _segment_hits_box(lead[0], lead[1], box, pad)
                   for _, _, lead in placed):
                continue
            leader = None
            if min(_box_distance(box, b) for b in marks[run]) > LEADER_GAP_PT * px:
                # From just outside the marker to the nearest point of the label box.
                qx, qy = min(max(cx, box[0]), box[2]), min(max(cy, box[1]), box[3])
                d = np.hypot(qx - cx, qy - cy)
                ux, uy = (qx - cx) / d, (qy - cy) / d
                leader = ((cx + ux * radius[run] * 1.4, cy + uy * radius[run] * 1.4),
                          (qx - ux * 1.0 * px, qy - uy * 1.0 * px))
                if any(_segment_hits_box(leader[0], leader[1], b)
                       for b in apart + fixed + [pb for _, pb, _ in placed]):
                    continue
            chosen = (box, leader)
            if run in LABEL_PLACE and (dx, dy, ha, va) != LABEL_PLACE[run]:
                print(f"label of {run}: preferred place taken, placed at {(dx, dy, ha, va)}")
            break
        if chosen is None:
            failed.append(run)
            text.remove()
            continue
        placed.append((run,) + chosen)
        leader = chosen[1]
        if leader:
            (sx, sy), (ex, ey) = ax.transData.inverted().transform([leader[0], leader[1]])
            ax.plot([sx, ex], [sy, ey], color=INK_2, linewidth=0.4, zorder=5)
    return failed


def draw_panel_c_raw(ax, rows, names):
    """One scatter plot for raw counts, every point labelled with its slide name."""
    lims = log_limits(pd.concat([rows["tau2_pseudo"], rows["tau2_vendor"],
                                 rows["vendor_ci_low"], rows["vendor_ci_high"]]), margin=1.4)
    points = draw_scatter(ax, rows, lims, size=20)
    ax.set_xlabel("FOV variance component on pseudo-FOVs", color=INK)
    ax.set_ylabel("FOV variance component on vendor FOVs", color=INK)
    platforms = [p for p in PLATFORM_COLORS if p in set(rows["platform"])]
    key = ax.legend(handles=platform_handles(platforms) + [equal_handle()], loc="lower right",
                    frameon=False, borderpad=0.2, borderaxespad=0.3, handlelength=1.8,
                    handletextpad=0.5, labelspacing=0.35, fontsize=6.5)
    ax.figure.canvas.draw()
    kb = key.get_window_extent(ax.figure.canvas.get_renderer())
    key_box = (kb.x0, kb.y0, kb.x1, kb.y1)
    if _diagonal_hits_box(ax, key_box) or any(
            _boxes_overlap(key_box, b) for b in obstacle_boxes(ax, points)):
        sys.exit("Stopped: the key of panel C covers a point, an interval or the line of "
                 "equal estimates.")
    failed = place_labels(ax, points, names, extra_boxes=[key_box])
    if failed:
        sys.exit(f"Stopped: no free place for the labels of {failed} in panel C.")
    return points


def draw_panel_c_layers(fig, spec, ctab, layers):
    """Four small scatter plots, one per layer, each with its own range (the same on
    both axes) and without slide labels."""
    axes = []
    for k, layer in enumerate(layers):
        ax = fig.add_subplot(spec[k // 2, k % 2])
        rows = ctab[(ctab["layer"] == layer) & ctab["drawn"]]
        lims = log_limits(pd.concat([rows["tau2_pseudo"], rows["tau2_vendor"],
                                     rows["vendor_ci_low"], rows["vendor_ci_high"]]))
        draw_scatter(ax, rows, lims, size=11, minor=False)
        ax.set_title(LAYER_NAME[layer], color=INK, fontsize=7, pad=3)
        axes.append(ax)
    return axes


def source_data_c(ctab, shown):
    """The Source Data of C: every layer of the summaries with its printed name
    (normalization) beside its key, drawn for the points of this figure,
    estimated_on_both for the pairs with both estimates, the change of the
    estimate in percent and whether the pseudo-FOV estimate lies inside the
    interval of the vendor-FOV estimate."""
    c_out = ctab.rename(columns={"drawn": "estimated_on_both"})
    c_out.insert(c_out.columns.get_loc("layer") + 1, "normalization",
                 c_out["layer"].map(method_name))
    c_out.insert(c_out.columns.get_loc("estimated_on_both"), "drawn", np.asarray(shown))
    c_out["change_percent"] = 100.0 * (c_out["tau2_vendor"] / c_out["tau2_pseudo"] - 1.0)
    c_out["pseudo_inside_vendor_interval"] = ((c_out["tau2_pseudo"] >= c_out["vendor_ci_low"])
                                              & (c_out["tau2_pseudo"] <= c_out["vendor_ci_high"]))
    c_out.loc[~c_out["estimated_on_both"], ["change_percent",
                                            "pseudo_inside_vendor_interval"]] = np.nan
    return c_out


def load_save_figure(path):
    """save_figure of an svg_text.py file (explicit text attributes in the SVG),
    or the plain savefig when no file is given."""
    if not path:
        return lambda figure, target, **kwargs: figure.savefig(target, **kwargs)
    import importlib.util
    spec = importlib.util.spec_from_file_location("svg_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.save_figure


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agreement", required=True, help="agreement.csv of agreement.py")
    p.add_argument("--root", default=None,
                   help="cohort output root (vendor FOVs). Required for a final figure; "
                        "with --preview it defaults to BISTRO_OUTPUT_ROOT")
    p.add_argument("--pseudo-root", default=DEFAULT_ROOT,
                   help="root with the batch_effectV0 folders of the pseudo-FOV runs "
                        "(default: BISTRO_OUTPUT_ROOT)")
    p.add_argument("--model-root", default=None,
                   help="folder with <run>/*_batch_effect_summary.csv of the model with layer classes; "
                        "default <root>/<run>/evaluation/batch_effect/")
    p.add_argument("--tile-geometry", default=None,
                   help="tile_geometry.csv of straddle_recount.py: draws the Xenium tiles of "
                        "panel A at their extent over all transcripts")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--tag", required=True, help="suffix of the output file names")
    p.add_argument("--stem", default=None,
                   help="name of the figure files without extension (default fov_provenance_<tag>); "
                        "the Source Data files then read <stem>_source_data_<panel>.csv")
    p.add_argument("--svg-text", default=None,
                   help="svg_text.py whose save_figure writes the text attributes of the SVG")
    p.add_argument("--preview", action="store_true",
                   help="draw whatever vendor-side summaries exist and label the figure as "
                        "a preview; without it the vendor side must be the model with layer classes "
                        "with bootstrap intervals on all seven slides")
    p.add_argument("--panel-c", choices=["raw", "layers"], default="raw",
                   help="raw: one scatter plot for raw counts with slide labels (default); "
                        "layers: four small scatter plots (raw counts, Area, DESeq2, "
                        "SpaNorm-logpac) without slide labels")
    p.add_argument("--note", default="", help="small note printed under a preview")
    p.add_argument("--overwrite", action="store_true",
                   help="replace the outputs of a tag that already exist in --out")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    code = code_version()
    root_given = args.root is not None
    if args.preview and args.tag.lower().startswith("final"):
        sys.exit("Stopped: a preview cannot carry a tag that starts with 'final'.")
    if not args.preview and not root_given:
        sys.exit(f"Stopped: {NO_ROOT}. Nothing written.")
    args.root = need_root(args.root or DEFAULT_ROOT)
    args.pseudo_root = need_root(args.pseudo_root, "--pseudo-root")

    if args.stem:
        stem = os.path.join(args.out, args.stem)
        src = {k: f"{stem}_source_data_{k}.csv" for k in "abc"}
        manifest_name = f"{args.stem}_manifest.json"
    else:
        stem = os.path.join(args.out, f"fov_provenance_{args.tag}")
        src = {k: os.path.join(args.out, f"source_data_panel_{k}_{args.tag}.csv") for k in "abc"}
        manifest_name = f"manifest_{args.tag}.json"
    outputs = [stem + ".svg", stem + ".pdf", stem + ".png", src["a"], src["b"], src["c"]]
    existing = [f for f in outputs + [os.path.join(args.out, manifest_name)]
                if os.path.exists(f)]
    if existing and not args.overwrite:
        sys.exit(f"Stopped: outputs of the tag {args.tag!r} exist already ({existing[0]} and "
                 f"{len(existing) - 1} more). Choose another tag or give --overwrite.")
    save_figure = load_save_figure(args.svg_text)

    agreement = pd.read_csv(args.agreement)
    agreement["slide"] = agreement["run"].map(slide_name)
    agreement = agreement.sort_values("run", key=lambda s: s.map(SLIDE_ORDER)).reset_index(drop=True)
    inputs = [file_record(args.agreement)]

    # ---- panel C first: the checks of a final figure fail before anything is drawn
    ctab, recs, vendor_side = panel_c_table(agreement, args.root, args.pseudo_root,
                                            args.model_root)
    inputs.extend(recs)
    vendor_model = vendor_model_of(vendor_side)
    if not args.preview:
        problems = final_problems(ctab, vendor_side, root_given)
        if problems:
            sys.exit("Stopped: the vendor side of panel C is not the model with layer classes and "
                     "its intervals, so this is not the final figure. Nothing written.\n  - "
                     + "\n  - ".join(problems)
                     + "\nGive --preview to draw it as a preview, or --model-root with the "
                       "folder of the batch-effect summaries.")
    missing = [s["run"] for s in vendor_side if s["file"] is None]
    methods = interval_methods(ctab)
    versions = sorted({v for s in vendor_side for v in s.get("code_version", [])})
    if len(versions) > 1:
        print(f"WARNING: the vendor-side summaries come from several code versions: {versions}",
              flush=True)
    layers = [layer for layer in LAYERS if ctab.loc[ctab["layer"] == layer, "drawn"].any()]
    if not layers:
        layers = FIXED_LAYERS

    # ---- data of panel A
    tile_geometry = None
    if args.tile_geometry:
        tile_geometry = pd.read_csv(args.tile_geometry, dtype={"fov_name": str})
        inputs.append(file_record(args.tile_geometry))
    a_data = []
    for run in PANEL_A:
        agr = agreement.set_index("run").loc[run]
        cells, vendor, pseudo, recs = panel_a_tables(run, args.root, args.pseudo_root, agr,
                                                     tile_geometry)
        inputs.extend(recs)
        a_data.append((run, agr, cells, vendor, pseudo))

    # ---- points of panel C: raw counts alone, or the four layers of the alternative
    mode = args.panel_c
    shown_layers = ["none"] if mode == "raw" else [k for k in C_LAYERS if k in layers]
    shown = ctab["drawn"] & ctab["layer"].isin(shown_layers)
    if mode == "raw" and not args.preview and not shown.any():
        sys.exit("Stopped: no raw-count pair to draw in panel C.")
    flagged = {"differs": [], "not checked": []}
    for r in ctab[shown].itertuples():
        if r.layer_check != "same":
            flagged[r.layer_check].append(f"{r.slide}, {LAYER_NAME[r.layer]}")
    any_interval = bool((ctab.loc[shown, "vendor_ci_low"].notna()
                         & ctab.loc[shown, "vendor_ci_high"].notna()).any())

    # ---- layout (7.2 in wide, a two-column page; heights in inches from the bottom)
    os.makedirs(args.out, exist_ok=True)
    # Panel letters only, no titles: what each panel shows goes to the legend.
    ypos, ticks, labels, bold, ylim = slide_rows(agreement)
    rows_in = ROW_IN[mode] * (ylim[0] - ylim[1])
    bottom_in = BOTTOM_IN + KEY_ROW_IN[mode]
    rows_top_in = bottom_in + rows_in
    head_in = rows_top_in + HEAD_GAP_IN
    a_bottom_in = head_in + A_BOTTOM_GAP_IN
    a_top_in = a_bottom_in + A_HEIGHT_IN
    height = a_top_in + A_LETTER_IN + TOP_MARGIN_IN
    fy = lambda inches: inches / height  # noqa: E731
    fx = lambda inches: inches / FIG_WIDTH_IN  # noqa: E731
    fig = plt.figure(figsize=(FIG_WIDTH_IN, height))
    fig.patch.set_facecolor("white")
    top = fig.add_gridspec(1, 2, left=0.02, right=PAGE_RIGHT, top=fy(a_top_in),
                           bottom=fy(a_bottom_in),
                           width_ratios=[map_aspect(v, q) for _, _, _, v, q in a_data],
                           wspace=0.05)
    letter = dict(fontsize=8, fontweight="bold", va="baseline", ha="left", color=INK)
    key_row = dict(frameon=False, borderpad=0.0, handletextpad=0.4, columnspacing=1.6,
                   borderaxespad=0.0, fontsize=6.5)

    # ---- A: one map per slide, the vendor FOVs in the colour of the platform
    a_src, a_axes = [], []
    for i, (run, agr, cells, vendor, pseudo) in enumerate(a_data):
        ax = fig.add_subplot(top[0, i])
        draw_panel_a(ax, cells, vendor, pseudo, f"{agr['platform']}, {agr['slide']}",
                     PLATFORM_COLORS[agr["platform"]])
        a_axes.append(ax)
        a_src.append(vendor.assign(run=run, assignment="vendor FOV"))
        a_src.append(pseudo.assign(run=run, assignment="pseudo-FOV",
                                   box="tile of the pseudo grid", fov_name=""))
    fig.text(0.012, fy(a_top_in + A_LETTER_IN), "a", **letter)
    # The key of the two maps: one row under both, centred on the panel.
    platforms = [agr["platform"] for _, agr, _, _, _ in a_data]
    vendor_handle = tuple(Line2D([], [], color=PLATFORM_COLORS[p], linewidth=1.0)
                          for p in dict.fromkeys(platforms))
    fig.legend(
        handles=[vendor_handle,
                 Line2D([], [], color=INK, linewidth=1.3),
                 Line2D([], [], color=CELL, marker="o", markersize=2.5, linewidth=0)],
        labels=["Vendor FOVs", "Pseudo-FOVs", "Cells"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
        loc="upper center", bbox_to_anchor=(0.5, fy(a_bottom_in - A_KEY_DROP_IN)), ncol=3,
        handlelength=2.2, **key_row)

    # ---- B: the ARI as one bar per slide, the two FOV counts beside it
    rect = lambda x0, w, y0, h: [fx(x0), fy(y0), fx(w), fy(h)]  # noqa: E731
    axb = fig.add_axes(rect(B_LEFT_IN, B_BARS_IN, bottom_in, rows_in))
    axt = fig.add_axes(rect(B_LEFT_IN + B_BARS_IN + B_TABLE_GAP_IN, B_TABLE_IN, bottom_in,
                            rows_in))
    draw_panel_b(axb, axt, agreement, ypos, ylim, ticks, labels, bold)
    head_y = fy(head_in)
    fig.text(0.012, head_y, "b", **letter)
    key_b = "none: the bars carry the colour of the platform and the rows its name"

    # ---- C
    c_letter_x = fx(C_LEFT_IN - 0.62)
    fig.text(c_letter_x, head_y, "c", **letter)
    names = dict(zip(agreement["run"], agreement["slide"]))
    if mode == "raw":
        side = rows_in
        axc = fig.add_axes(rect(C_LEFT_IN, side, bottom_in, side))
        draw_panel_c_raw(axc, ctab[shown], names)
        c_axes = [axc]
        key_c = "inside the axes, in the empty lower right corner"
    else:
        hgap, vgap = C_LAYERS_GAP_IN
        side = (rows_in - vgap) / 2
        width = 2 * side + hgap
        if C_LEFT_IN + width > FIG_WIDTH_IN - 0.05:
            sys.exit("Stopped: the four plots of panel C do not fit the page width.")
        grid = fig.add_gridspec(2, 2, left=fx(C_LEFT_IN), right=fx(C_LEFT_IN + width),
                                bottom=fy(bottom_in), top=fy(rows_top_in),
                                wspace=hgap / side, hspace=vgap / side)
        c_axes = draw_panel_c_layers(fig, grid, ctab.assign(drawn=shown), shown_layers)
        cx0 = c_axes[0].get_position().x0
        cx1 = c_axes[1].get_position().x1
        # the axis name of the four plots on the baseline of the axis name of B
        fig.canvas.draw()
        label_b = axb.xaxis.label.get_window_extent()
        y_label = fig.transFigure.inverted().transform((0, label_b.y0))[1]
        label_c = fig.text((cx0 + cx1) / 2, y_label,
                           "FOV variance component on pseudo-FOVs",
                           ha="center", va="bottom", fontsize=7, color=INK)
        fig.text(fx(C_LEFT_IN - 0.42), fy(bottom_in + rows_in / 2),
                 "FOV variance component on vendor FOVs", rotation=90, ha="center",
                 va="center", fontsize=7, color=INK)
        handles_c = platform_handles([p for p in PLATFORM_COLORS
                                      if p in set(ctab.loc[shown, "platform"])])
        handles_c.append(equal_handle())
        if flagged["differs"] or flagged["not checked"]:
            handles_c.append(Line2D([], [], linestyle="none", marker="o", markersize=4.0,
                                    markerfacecolor="white", markeredgecolor=INK_2,
                                    markeredgewidth=0.9, label="Layer differs"))
        # The key of the four plots: one row under their shared axis name, centred on it.
        fig.canvas.draw()
        label_c_bottom = fig.transFigure.inverted().transform(
            (0, label_c.get_window_extent().y0))[1]
        key_y = label_c_bottom - fy(KEY_GAP_IN)
        legend_c = fig.legend(handles=handles_c, loc="upper center",
                              bbox_to_anchor=((cx0 + cx1) / 2, key_y),
                              ncol=len(handles_c), handlelength=1.6, columnspacing=0.9,
                              **{k: v for k, v in key_row.items() if k != "columnspacing"})
        # A key wider than the room right of its centre ends at the right edge of panel A.
        fig.canvas.draw()
        overhang = fig.transFigure.inverted().transform(
            (legend_c.get_window_extent().x1, 0))[0] - PAGE_RIGHT
        if overhang > 0:
            legend_c.set_bbox_to_anchor(((cx0 + cx1) / 2 - overhang, key_y),
                                        transform=fig.transFigure)
        if not key_is_clear(fig, legend_c, c_axes + [axb, axt], [label_c, axb.xaxis.label]):
            sys.exit("Stopped: the key of panel C leaves the figure or reaches the plots or "
                     "the axis names above it.")
        key_c = "outside the four plots, one row under their shared axis name"
    interval_label = None
    if any_interval:
        interval_label = (INTERVAL_NAME.get(methods[0], f"95% interval ({methods[0]})")
                          if len(methods) == 1 else f"95% interval ({', '.join(methods)})")

    # ---- notes: a preview says so under the figure; a final figure carries none
    notes = []
    if flagged["differs"]:
        notes.append("Open marker: the normalized layer differs between the two sets of runs "
                     "(the model without the FOV term fits differently): "
                     + "; ".join(flagged["differs"]) + ".")
    if flagged["not checked"]:
        notes.append("Open marker: the fit without the FOV term could not be compared: "
                     + "; ".join(flagged["not checked"]) + ".")
    if args.preview:
        text = "Preview: vendor side of panel C from the " + (vendor_model or "(no summary)")
        text += "." if any_interval else ", no interval computed."
        notes.append(text)
    if missing:
        slides = ", ".join(agreement.set_index("run").loc[missing, "slide"])
        notes.append(f"No vendor-FOV estimate yet for {slides}.")
    if args.note:
        notes.append(args.note)
    if args.preview:
        for k, text in enumerate(reversed(notes)):
            fig.text(0.985, 0.002 + 0.0125 * k, text, ha="right", va="bottom", fontsize=5.5,
                     color=INK_2)

    # ---- files
    save_figure(fig, stem + ".svg", dpi=600)
    fig.savefig(stem + ".pdf", dpi=600)
    fig.savefig(stem + ".png", dpi=300)
    plt.close(fig)
    pd.concat(a_src, ignore_index=True)[
        ["run", "assignment", "box", "fov", "fov_name", "x0", "x1", "y0", "y1",
         "n_cells"]].to_csv(src["a"], index=False)
    agreement[["run", "platform", "slide", "cells_joined", "n_pseudo", "n_vendor", "ari",
               "purity_vendor_in_pseudo", "purity_pseudo_in_vendor"]].to_csv(src["b"],
                                                                             index=False)
    # no path column: the manifest names the files
    source_data_c(ctab, shown).to_csv(src["c"], index=False)
    import matplotlib.font_manager as font_manager
    write_manifest(args.out, __file__, args, inputs, outputs, started, name=manifest_name,
                   code=code,
                   extra={"matplotlib": matplotlib.__version__,
                          "font_of_pdf_and_png": os.path.basename(font_manager.findfont(
                              font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]))),
                          "mode": "preview" if args.preview else "final",
                          "panel_c_mode": mode,
                          "panel_c_layers": shown_layers,
                          "panel_c_layers_estimated_on_both": layers,
                          "panel_c_vendor_model": vendor_model,
                          "panel_c_vendor_side": vendor_side,
                          "panel_c_vendor_code_versions": versions,
                          "panel_c_interval_methods": methods,
                          "panel_c_interval_label": interval_label,
                          "panel_c_runs_without_vendor_summary": missing,
                          "panel_c_has_intervals": bool(any_interval),
                          "panel_c_pairs_with_another_layer": flagged["differs"],
                          "panel_c_pairs_not_checked": flagged["not checked"],
                          "aic_tolerance": AIC_TOLERANCE,
                          "key_of_panel_b": key_b, "key_of_panel_c": key_c,
                          "notes_for_the_legend": notes})
    print(f"Wrote {stem}.svg, .pdf and .png ({'preview' if args.preview else 'final'}); vendor "
          f"side: {vendor_model}; intervals: {interval_label or 'none'}; panel C layers "
          f"{shown_layers}; "
          f"runs without a vendor-side summary: {missing or 'none'}; pairs with another "
          f"layer: {flagged['differs'] or 'none'}")


if __name__ == "__main__":
    main()
