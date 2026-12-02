"""Tests of the panels of Figure 5 that figure_tma.py draws at their printed size (--panels 5f-annotation,
5-celltype-key, 5g-composition, 5h-proportions, 5f-maps): page sizes, text sizes, the free corner of the panel
letter, the colours shared by the maps, the key and the stacks, the subset of the proportions block, and the
square field, the scale and the scale bar of the single annotation maps.

In process, on synthetic tables, without network:
    python -m pytest -p no:cacheprovider figures/test_figure_tma_pages.py
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import PatchCollection, PathCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_tma as ft  # noqa: E402

MM = 25.4
GROUP_SIZES = {"Right colon": 7, "Left / Rectum": 5, "Liver metastasis": 7}


@pytest.fixture(autouse=True)
def style():
    with plt.rc_context(ft.RC):
        yield
    plt.close("all")


# ---------------------------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------------------------
def proportions_table():
    """One row per unit, group and cell type, as the composition script writes it for the three groups."""
    rng = np.random.default_rng(3)
    rows = []
    for group, size in GROUP_SIZES.items():
        shares = rng.dirichlet(np.ones(len(ft.CELLTYPES)), size=size)
        rows += [{"panel_group": group, "point": "patient", "cell_type": c, "percent": 100 * shares[u, j]}
                 for u in range(size) for j, c in enumerate(ft.CELLTYPES)]
    return pd.DataFrame(rows)


def cores_table(n=24):
    rng = np.random.default_rng(5)
    shares = rng.dirichlet(np.ones(len(ft.CELLTYPES)), size=n)
    table = pd.DataFrame({"position": np.arange(n), "patient": [f"u{k // 3}" for k in range(n)],
                          "location": ["Metastasis"] * 6 + ["Normal"] + ["Primary tumor"] * (n - 7),
                          "origin": ["Liver"] * 6 + ["Left (Descending)"] * 7 + ["Right"] * 8 + ["Rectum"] * (n - 21),
                          "n_cells": rng.integers(200, 2400, n)})
    for j, c in enumerate(ft.CELLTYPES):
        table[f"fraction {c}"] = shares[:, j]
    return table


def core_cells(n=60):
    rng = np.random.default_rng(7)
    x, y = rng.uniform(0, 420, n), rng.uniform(0, 500, n)
    x, y = x - x.min(), y - y.min()
    present = [c for c in ft.CELLTYPES if c not in ("Erythroid", "Hepatocytes")]
    labels = {layer: pd.Series(rng.choice(present, n), name="sup.clust") for layer, _ in ft.ANNOTATION_LAYERS}
    return x, y, rng.uniform(2, 11, n), labels


def map_cells():
    """The cells of core_cells without those of the top-left corner, and one label per cell for each single map."""
    x, y, radius, _ = core_cells()
    keep = (x > 190) | (y < 380)
    x, y, radius = x[keep], y[keep], radius[keep]
    rng = np.random.default_rng(13)
    present = [c for c in ft.CELLTYPES if c not in ("Erythroid", "Hepatocytes")]
    labels = {layer: pd.Series(rng.choice(present, x.size), name="sup.clust") for layer, _ in ft.MAP_LAYERS}
    return x, y, radius, labels


def map_page(layer="none"):
    x, y, radius, labels = map_cells()
    return ft.annotation_map_page(x, y, radius, labels[layer], dict(ft.MAP_LAYERS)[layer])


def pages():
    return {"annotation": (ft.annotation_page(*core_cells()), 47, 76),
            "map": (map_page(), 37.7, 41.6),
            "key": (ft.celltype_key_page(), 117, 8),
            "composition": (ft.composition_page(cores_table()), 117, 70),
            "proportions": (ft.proportions_page(proportions_table(), 11), 112, 48)}


def texts_of(fig):
    """The texts the page shows: tick labels only inside the limits of their axis."""
    fig.canvas.draw()
    found = list(fig.texts) + [t for legend in fig.legends for t in legend.get_texts()]
    for ax in fig.axes:
        found += list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
        for axis in (ax.xaxis, ax.yaxis) if ax.axison else ():
            low, high = sorted(axis.get_view_interval())
            found += [tick.label1 for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high]
    return [t for t in found if t.get_visible() and t.get_text().strip()]


def left_to_right(fig):
    return sorted(fig.axes, key=lambda ax: ax.get_position().x0)


# ---------------------------------------------------------------------------------------------
# Every page
# ---------------------------------------------------------------------------------------------
def test_pages_have_the_printed_size_and_text_between_5_6_and_7_5_points():
    for name, (fig, width, height) in pages().items():
        assert np.allclose(fig.get_size_inches() * MM, (width, height), atol=0.01), name
        sizes = {t.get_fontsize() for t in texts_of(fig)}
        assert sizes and min(sizes) >= 5.6 and max(sizes) <= 7.5, (name, sizes)
        assert not any(t.get_fontweight() == "bold" for t in texts_of(fig)), name


def test_corner_of_the_panel_letter_and_page_edges_stay_free():
    for name, (fig, width, height) in pages().items():
        to_mm = MM / fig.dpi
        boxes = [t.get_window_extent() for t in texts_of(fig)]
        boxes += [ax.get_window_extent() for ax in fig.axes if ax.axison and to_rgba(ax.get_facecolor())[:3] == (0, 0, 0)]
        for box in boxes:
            x0, x1, top, bottom = box.x0 * to_mm, box.x1 * to_mm, height - box.y1 * to_mm, height - box.y0 * to_mm
            assert x0 >= 0 and x1 <= width + 0.05 and top >= 0 and bottom <= height + 0.05, name
            assert x0 >= 4.5 or top >= 4.0, (name, x0, top)


def test_pages_hold_no_raster_layer_and_no_legend_of_cell_types():
    for name, (fig, _, _) in pages().items():
        assert not any(a.get_rasterized() for a in fig.findobj() if hasattr(a, "get_rasterized")), name
        assert not fig.findobj(matplotlib.image.AxesImage), name
    for name in ("annotation", "composition", "proportions"):
        words = {t.get_text() for t in texts_of(pages()[name][0])}
        assert not words & ({ft.label_of(c) for c in ft.CELLTYPES} - {"Stromal cells", "Myeloid cells", "T/NK cells",
                                                                         "Plasma cells", "B cells"}), name


def test_save_page_writes_the_whole_canvas_without_background(tmp_path):
    lines = []
    ft.save_page(ft.celltype_key_page(), str(tmp_path), "key", lines.append)
    pdf = (tmp_path / "key.pdf").read_bytes()
    box = [float(v) for v in re.search(rb"/MediaBox \[ *([\d. ]+)\]", pdf).group(1).split()]
    assert np.allclose(np.array(box[2:]) / 72 * MM, (117, 8), atol=0.05)
    svg = (tmp_path / "key.svg").read_text()
    assert "font-family=\"Arial\"" in svg and ">B cells<" in svg
    image = plt.imread(tmp_path / "key.png")
    assert np.allclose(image.shape[:2], (8 / MM * 300, 117 / MM * 300), atol=1)
    assert image.shape[2] == 4 and image[0, 0, 3] == 0
    assert lines and lines[0].startswith("figure:")


# ---------------------------------------------------------------------------------------------
# Key of the cell types, maps and stacks: one colour per cell type
# ---------------------------------------------------------------------------------------------
def key_entries(fig):
    """Names and colours of the key, read by columns from the left."""
    ax = fig.axes[0]
    squares = sorted(ax.patches, key=lambda p: (round(p.get_x(), 3), p.get_y()))
    names = sorted(ax.texts, key=lambda t: (round(t.get_position()[0], 3), t.get_position()[1]))
    return [t.get_text() for t in names], [p.get_facecolor() for p in squares]


def test_key_lists_every_cell_type_of_the_stacks_in_their_order_in_two_rows():
    fig = ft.celltype_key_page()
    names, colors = key_entries(fig)
    assert names == [ft.label_of(c) for c in ft.CELLTYPES]
    assert colors == [to_rgba(ft.CELLTYPE_COLORS[c]) for c in ft.CELLTYPES]
    assert len({round(t.get_position()[1], 3) for t in fig.axes[0].texts}) == 2
    assert len(texts_of(fig)) == len(ft.CELLTYPES)


def test_stacks_and_discs_use_the_colours_of_the_key():
    src = cores_table()
    stack = ft.composition_page(src).axes[1]
    n = len(src)
    for j, c in enumerate(ft.CELLTYPES):
        bars = stack.patches[j * n:(j + 1) * n]
        assert {b.get_facecolor() for b in bars} == {to_rgba(ft.CELLTYPE_COLORS[c])}
        assert np.allclose([b.get_height() for b in bars], src[f"fraction {c}"])
    x, y, radius, labels = core_cells()
    fig = ft.annotation_page(x, y, radius, labels)
    for ax, (layer, name) in zip(fig.axes, ft.ANNOTATION_LAYERS):
        (discs,) = [c for c in ax.collections if isinstance(c, PatchCollection)]
        assert len(discs.get_paths()) == len(x)
        assert np.allclose(discs.get_facecolor(), [to_rgba(ft.CELLTYPE_COLORS[v]) for v in labels[layer]])
        assert to_rgba(ax.get_facecolor()) == (0, 0, 0, 1)
    assert [t.get_text() for t in fig.texts] == [name for _, name in ft.ANNOTATION_LAYERS]
    assert [t.get_text() for ax in fig.axes for t in ax.texts] == ["100 µm"]


def test_scale_bar_is_100_micrometres_long_at_the_scale_of_the_discs():
    x, y, radius, labels = core_cells()
    fig = ft.annotation_page(x, y, radius, labels)
    ax = fig.axes[1]
    (bar,) = ax.lines
    assert np.isclose(np.ptp(bar.get_xdata()), 100)
    box = ax.get_position()
    per_mm_x = np.ptp(ax.get_xlim()) / (box.width * 47)
    per_mm_y = np.ptp(ax.get_ylim()) / (box.height * 76)
    assert np.isclose(per_mm_x, per_mm_y)
    assert min(bar.get_xdata()) > (x + radius).max()


# ---------------------------------------------------------------------------------------------
# Annotation maps as single squares
# ---------------------------------------------------------------------------------------------
def map_parts(fig):
    """Axes, discs, scale bar and its length of a single map."""
    (ax,) = fig.axes
    (discs,) = [c for c in ax.collections if isinstance(c, PatchCollection)]
    (bar,) = ax.lines
    (length,) = ax.texts
    return ax, discs, bar, length


def gaps_to_discs(box, x, y, radius):
    """Distance between the box (x0, y0, x1, y1) and each disc."""
    dx = np.maximum(np.maximum(box[0] - x, 0), x - box[2])
    dy = np.maximum(np.maximum(box[1] - y, 0), y - box[3])
    return np.hypot(dx, dy) - radius


def gap_to_discs(box, x, y, radius):
    return gaps_to_discs(box, x, y, radius).min()


def grid_cells(step=13.0, side=494.0, radius=3.0):
    """Cells on a grid that fills a square of side µm: their map has no corner without cells."""
    ticks = np.arange(0, side + 1, step)
    x, y = [v.ravel() for v in np.meshgrid(ticks, ticks)]
    return x, y, np.full(x.size, radius)


def without(cells, box):
    """The cells whose disc lies outside the box (x0, y0, x1, y1)."""
    x, y, radius = cells
    keep = gaps_to_discs(box, x, y, radius) > 0
    return x[keep], y[keep], radius[keep]


def test_map_page_is_one_black_square_with_the_name_centred_over_it():
    for layer, name in ft.MAP_LAYERS:
        fig = map_page(layer)
        ax, _, _, length = map_parts(fig)
        assert np.allclose(fig.get_size_inches() * MM, (37.7, 41.6), atol=0.01)
        box = ax.get_position()
        assert np.allclose([box.x0 * 37.7, (1 - box.y1) * 41.6, box.width * 37.7, box.height * 41.6],
                           [0.45, 4.2, 36.8, 36.8], atol=0.005)
        assert to_rgba(ax.get_facecolor()) == (0, 0, 0, 1) and not ax.get_xticks().size and not ax.get_yticks().size
        (title,) = fig.texts
        assert title.get_text() == name and title.get_fontsize() == 7 and to_rgba(title.get_color()) == (0, 0, 0, 1)
        fig.canvas.draw()
        extent, to_mm = title.get_window_extent(), MM / fig.dpi
        assert 0.6 <= 41.6 - extent.y1 * to_mm and 41.6 - extent.y0 * to_mm <= 3.6
        assert np.isclose((extent.x0 + extent.x1) / 2 * to_mm, 0.45 + 36.8 / 2, atol=0.1)
        assert length.get_fontsize() == 6 and to_rgba(length.get_color()) == (1, 1, 1, 1)
    assert [name for _, name in ft.MAP_LAYERS] == ["SpaNorm-pearson", "scTransform", "Raw counts"]
    assert ft.ANNOTATION_LAYERS == ft.MAP_LAYERS[:2]


def test_name_of_the_map_stands_on_the_same_baseline_in_every_map():
    heights = set()
    for layer, _ in ft.MAP_LAYERS:
        (title,) = map_page(layer).texts
        assert title.get_verticalalignment() == "baseline" and title.get_horizontalalignment() == "center"
        heights.add(title.get_position())
    assert len(heights) == 1


def test_cells_fill_the_square_at_equal_aspect_with_one_millimetre_around_the_longer_side():
    x, y, radius, labels = map_cells()
    ax, discs, _, _ = map_parts(ft.annotation_map_page(x, y, radius, labels["none"], "Raw counts"))
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    um_per_mm = np.ptp(xlim) / 36.8
    assert np.isclose(np.ptp(xlim), np.ptp(ylim)) and xlim[0] < xlim[1] and ylim[0] < ylim[1]
    margins = np.array([(x - radius).min() - xlim[0], xlim[1] - (x + radius).max(),
                        (y - radius).min() - ylim[0], ylim[1] - (y + radius).max()]) / um_per_mm
    assert np.isclose(margins.min(), 1.0) and np.isclose(margins[0], margins[1]) and np.isclose(margins[2], margins[3])
    assert len(discs.get_paths()) == len(x)
    limits = ft.square_limits(x, y, radius, 36.8)
    assert np.allclose(limits[0], xlim) and np.allclose(limits[1], ylim) and np.isclose(limits[2], um_per_mm)


def test_maps_of_the_same_cells_match_disc_for_disc_and_differ_only_in_the_colours():
    x, y, radius, labels = map_cells()
    drawn = [map_parts(ft.annotation_map_page(x, y, radius, labels[layer], name)) for layer, name in ft.MAP_LAYERS]
    first = drawn[0]
    for (ax, discs, bar, length), (layer, _) in zip(drawn, ft.MAP_LAYERS):
        assert ax.get_xlim() == first[0].get_xlim() and ax.get_ylim() == first[0].get_ylim()
        assert all(np.array_equal(a.vertices, b.vertices) for a, b in zip(discs.get_paths(), first[1].get_paths()))
        assert np.array_equal(bar.get_xydata(), first[2].get_xydata())
        assert length.get_text() == first[3].get_text() and length.get_position() == first[3].get_position()
        assert np.allclose(discs.get_facecolor(), [to_rgba(ft.CELLTYPE_COLORS[v]) for v in labels[layer]])
    assert len({tuple(labels[layer]) for layer, _ in ft.MAP_LAYERS}) == len(ft.MAP_LAYERS)


def test_scale_bar_is_100_micrometres_in_a_corner_without_cells():
    cells = grid_cells()
    xlim, ylim, um_per_mm = ft.square_limits(*cells, 36.8)
    hole = (xlim[1] - 170, ylim[1] - 90, xlim[1], ylim[1])
    x, y, radius = without(cells, hole)
    fig = ft.annotation_map_page(x, y, radius, ["B cells"] * x.size, "Raw counts")
    ax, _, bar, length = map_parts(fig)
    assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
    assert length.get_text() == "100 µm" and np.isclose(np.ptp(bar.get_xdata()), 100) and np.ptp(bar.get_ydata()) == 0
    fig.canvas.draw()
    text = ax.transData.inverted().transform_bbox(length.get_window_extent())
    line = (bar.get_xdata().min(), bar.get_ydata()[0], bar.get_xdata().max(), bar.get_ydata()[0])
    for box in (line, (text.x0, text.y0, text.x1, text.y1)):
        assert gap_to_discs(box, x, y, radius) > ft.BAR_CLEAR * um_per_mm
        assert box[0] >= hole[0] and box[1] >= hole[1]
        assert xlim[1] - box[2] >= (ft.BAR_INSET - 0.05) * um_per_mm and ylim[1] - box[3] >= (ft.BAR_INSET - 0.05) * um_per_mm
    assert text.y0 > line[1] and np.isclose((text.x0 + text.x1) / 2, (line[0] + line[2]) / 2, atol=0.05 * um_per_mm)


def test_scale_bar_is_50_micrometres_where_the_longer_bar_would_touch_a_cell():
    cells = grid_cells()
    xlim, ylim, um_per_mm = ft.square_limits(*cells, 36.8)
    inset, clear = ft.BAR_INSET * um_per_mm, ft.BAR_CLEAR * um_per_mm
    short = max(50.0, ft.text_width_mm(ft.page_figure(37.7, 41.6), "50 µm", 6) * um_per_mm)
    edge = xlim[0] + inset + short + clear + 2
    x, y, radius = without(cells, (xlim[0], ylim[0], edge, ylim[0] + 90))
    x, y, radius = np.append(x, edge + 3), np.append(y, ylim[0] + inset + 20), np.append(radius, 3.0)
    ax, _, bar, length = map_parts(ft.annotation_map_page(x, y, radius, ["B cells"] * x.size, "Raw counts"))
    assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
    assert length.get_text() == "50 µm" and np.isclose(np.ptp(bar.get_xdata()), 50)
    assert bar.get_xdata().max() < edge - clear and bar.get_ydata()[0] < ylim[0] + 90
    assert ft.free_corner(x, y, radius, xlim, ylim, 100.0, ft.BAR_BLOCK * um_per_mm, inset, clear) is None
    assert np.allclose(ft.free_corner(x, y, radius, xlim, ylim, short, ft.BAR_BLOCK * um_per_mm, inset, clear),
                       (xlim[0] + inset, ylim[0] + inset))


def test_map_without_a_free_corner_is_not_drawn():
    x, y, radius = grid_cells()
    with pytest.raises(ValueError, match="no corner"):
        ft.annotation_map_page(x, y, radius, ["B cells"] * x.size, "Raw counts")


def test_free_corner_tries_bottom_right_bottom_left_top_left_top_right():
    xlim = ylim = (0.0, 500.0)
    blockers = {"bottom right": (450.0, 50.0), "bottom left": (50.0, 50.0), "top left": (50.0, 450.0),
                "top right": (450.0, 450.0)}
    expected = {"bottom right": (380.0, 20.0), "bottom left": (20.0, 20.0), "top left": (20.0, 440.0),
                "top right": (380.0, 440.0)}
    blocked = []
    for corner in blockers:
        x, y = (np.array(v) for v in zip(*[blockers[c] for c in blocked] or [(250.0, 250.0)]))
        assert ft.free_corner(x, y, np.full(x.size, 5.0), xlim, ylim, 100.0, 40.0, 20.0, 10.0) == expected[corner]
        blocked.append(corner)
    x, y = (np.array(v) for v in zip(*blockers.values()))
    assert ft.free_corner(x, y, np.full(4, 5.0), xlim, ylim, 100.0, 40.0, 20.0, 10.0) is None
    # one disc inside the bottom-right box and 10 away from the bottom-left box
    near = (np.array([135.0]), np.array([40.0]), np.array([5.0]))
    assert ft.free_corner(*near, (0.0, 240.0), ylim, 100.0, 40.0, 20.0, 9.9) == (20.0, 20.0)
    assert ft.free_corner(*near, (0.0, 240.0), ylim, 100.0, 40.0, 20.0, 10.0) == (20.0, 440.0)


def test_panel_5f_maps_writes_one_file_and_one_table_per_pipeline(tmp_path, monkeypatch):
    cells = map_cells()
    asked = []
    monkeypatch.setattr(ft, "annotation_core", lambda args, layers: asked.append(layers) or cells)
    lines = []
    assert ft.PANELS["5f-maps"] == ("", ft.figure5f_maps) and ft.PANELS["5f-annotation"] == ("", ft.figure5f_annotation)
    ft.figure5f_maps(None, str(tmp_path), lines.append)
    assert asked == [ft.MAP_LAYERS]
    stems = ["figure5f_map_spanorm-pearson", "figure5f_map_sctransform", "figure5f_map_none"]
    assert [ft.map_stem(layer) for layer, _ in ft.MAP_LAYERS] == stems
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted(
        f"{stem}{end}" for stem in stems for end in (".pdf", ".svg", ".png", "_source_data.csv"))
    for stem, (layer, name) in zip(stems, ft.MAP_LAYERS):
        pdf = (tmp_path / f"{stem}.pdf").read_bytes()
        box = [float(v) for v in re.search(rb"/MediaBox \[ *([\d. ]+)\]", pdf).group(1).split()]
        assert np.allclose(np.array(box[2:]) / 72 * MM, (37.7, 41.6), atol=0.05)
        svg = (tmp_path / f"{stem}.svg").read_text(encoding="utf-8")
        assert f">{name}<" in svg and "font-family=\"Arial\"" in svg and "<image" not in svg
        image = plt.imread(tmp_path / f"{stem}.png")
        assert np.allclose(image.shape[:2], (41.6 / MM * 300, 37.7 / MM * 300), atol=1)
        assert image[0, 0, 3] == 0 and tuple(image[image.shape[0] // 2, 8]) == (0, 0, 0, 1)
        table = pd.read_csv(tmp_path / f"{stem}_source_data.csv")
        assert list(table.columns) == ["x_um", "y_um", "radius_um", "label"]
        assert np.allclose(table[["x_um", "y_um", "radius_um"]], np.column_stack(cells[:3]))
        assert list(table["label"]) == [ft.label_of(v) for v in cells[3][layer]]
    assert len(lines) == 6


def test_annotation_core_reads_the_labels_of_the_pipelines_it_is_asked_for(tmp_path):
    rng = np.random.default_rng(17)
    n = 12
    cells = pd.DataFrame({"cell_id": [f"c{k}" for k in range(n)], "fov": [1] * 8 + [2] * 4,
                          "location": ["Normal"] * 8 + ["Primary tumor"] * 4, "x_local_um": rng.uniform(50, 400, n),
                          "y_local_um": rng.uniform(50, 400, n), "area_um2": rng.uniform(20, 200, n)})
    (tmp_path / "norm").mkdir()
    (tmp_path / "annotation").mkdir()
    cells.to_csv(tmp_path / "norm" / "run_filtered_filtered_metadata.csv", index=False)
    written = {}
    for layer, _ in ft.MAP_LAYERS:
        written[layer] = rng.choice(ft.CELLTYPES[:4], n)
        pd.DataFrame({"sup.clust": ["Reference_" + v for v in written[layer]]}, index=cells["cell_id"]).to_csv(
            tmp_path / "annotation" / f"0.75_HVG_{layer}_annotation.csv")
    args = type("Args", (), {"run_dir": str(tmp_path), "fraction": "0.75"})()
    x, y, radius, labels = ft.annotation_core(args, ft.MAP_LAYERS)
    assert list(labels) == [layer for layer, _ in ft.MAP_LAYERS] and len(x) == len(y) == len(radius) == 8
    assert x.min() == 0 and y.min() == 0
    assert np.allclose(radius, 0.6 * np.sqrt(cells["area_um2"][:8] / np.pi))
    for layer, values in written.items():
        assert list(labels[layer]) == list(values[:8])
    assert list(ft.annotation_core(args)[3]) == [layer for layer, _ in ft.ANNOTATION_LAYERS]


# ---------------------------------------------------------------------------------------------
# Composition of the cores
# ---------------------------------------------------------------------------------------------
def test_composition_page_keeps_the_keys_of_the_tracks_under_them():
    src = cores_table()
    fig = ft.composition_page(src)
    count, stack, *tracks, key = fig.axes
    assert [a.get_ylabel() for a in tracks] == ["Location", "Patient", "Origin"]
    assert np.allclose([b.get_height() for b in count.patches], src["n_cells"])
    words = [t.get_text() for t in key.texts]
    assert words == (["Location"] + list(ft.SITE_LABELS.values()) + ["Origin"] + list(ft.ORIGIN_COLORS)
                     + ["Patient: one colour per patient"])
    lowest_track = min(a.get_position().y0 for a in tracks) * 70
    assert all(70 - t.get_position()[1] < lowest_track for t in key.texts)
    bars_right = stack.get_position().x1 * 117
    assert bars_right > 116 and stack.get_position().width * 117 > 105


# ---------------------------------------------------------------------------------------------
# Proportions per unit: subset of the block
# ---------------------------------------------------------------------------------------------
def points_by_title(axes):
    return {ax.get_title().replace("\n", ""): [c.get_offsets().copy() for c in ax.collections if isinstance(c, PathCollection)]
            for ax in axes}


def test_subset_of_the_block_draws_the_points_of_the_whole_block():
    table = proportions_table()
    whole = plt.figure(figsize=(7, 4))
    all_axes, handles = ft.draw_composition_block(whole, whole.add_gridspec(2, 6), table, ft.SITE_GROUPS,
                                                  {g: f"{n} units" for g, n in GROUP_SIZES.items()}, 11, "a")
    assert [ax.get_title() for ax in all_axes] == [ft.label_of(c) for c in ft.CELLTYPES]
    assert [h.get_label() for h in handles] == [f"{g} ({n} units)" for g, n in GROUP_SIZES.items()]
    assert len(whole.legends) == 1 and [t.get_text() for t in whole.texts] == ["a"]
    part = ft.proportions_page(table, 11)
    reference, drawn = points_by_title(all_axes), points_by_title(left_to_right(part))
    assert list(drawn) == [ft.label_of(c) for c in ft.PROPORTION_CELLTYPES]
    for title, groups in drawn.items():
        assert [len(g) for g in groups] == list(GROUP_SIZES.values())
        for a, b in zip(groups, reference[title]):
            assert np.allclose(a, b)


def test_proportions_page_has_the_group_key_on_top_without_sizes():
    fig = ft.proportions_page(proportions_table(), 11)
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == ft.SITE_GROUPS
    assert not fig.texts
    assert [ax.get_ylabel() for ax in left_to_right(fig)] == ["Cells (%)"] + [""] * 5
    for ax in fig.axes:
        boxes = [p for p in ax.patches if isinstance(p, Rectangle)]
        assert len(boxes) == 3 and not ax.get_xticks().size
    fig.canvas.draw()
    top_of_titles = max(ax.title.get_window_extent().y1 for ax in fig.axes)
    assert legend.get_window_extent().y0 > top_of_titles
