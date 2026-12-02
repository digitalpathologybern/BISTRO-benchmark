"""In-process tests of the cell maps of supp_figure_pairs.py that draw only annotated cells."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supp_figure_pairs as sp  # noqa: E402


def make_slide(registered, labels, x, y):
    cells = pd.DataFrame({"x_um": np.asarray(x, float), "y_um": np.asarray(y, float),
                          "r_um": np.full(len(x), 5.0), "label": labels})
    frame = sp.cell_frame(cells["x_um"].values, cells["y_um"].values)
    meta = dict(name="slide", run="run", registered=registered, cell_frame_um=frame,
                annotation_source="pathologist", image=dict(kind="czi_he"), view={})
    extent = [0.0, 2000.0, 0.0, 1000.0]
    return dict(meta=meta, cells=cells, rgba=np.zeros((10, 20, 4), np.uint8), extent=extent)


def two_sections(n=200, seed=1):
    """Annotated cells in x 0 to 1000, cells without annotation in x 3000 to 4000."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.uniform(0, 1000, n), rng.uniform(3000, 4000, n)])
    y = rng.uniform(0, 1000, 2 * n)
    labels = ["TVA"] * n + [None] * n
    return x, y, labels


def test_keep_annotated_drops_cells_without_annotation_and_keeps_order():
    x, y, labels = two_sections()
    slide = make_slide(False, labels, x, y)
    full = slide["cells"].copy()
    out = sp.keep_annotated(slide)
    assert out["cells"]["label"].notna().all()
    assert out["meta"]["n_drawn"] == 200 and out["meta"]["n_not_drawn"] == 200
    order = full.iloc[np.random.default_rng(0).permutation(len(full))]
    expected = order[order["label"].notna()]
    assert list(out["cells"].index) == list(expected.index)
    assert out["meta"]["cells_in_draw_order"]


def test_unregistered_map_takes_the_frame_of_the_drawn_cells():
    x, y, labels = two_sections()
    out = sp.keep_annotated(make_slide(False, labels, x, y))
    frame = out["meta"]["map_frame_um"]
    assert frame[1] < 1100.0
    assert out["meta"]["cell_frame_um"][1] > 3900.0


def test_registered_map_keeps_the_shared_frame_when_the_drawn_cells_span_it():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 1000, 500), rng.uniform(0, 1000, 500)
    labels = ["L4"] * 500
    for i in np.flatnonzero((x > 400) & (x < 600))[:10]:
        labels[i] = None
    out = sp.keep_annotated(make_slide(True, labels, x, y))
    assert "map_frame_um" not in out["meta"]


def test_registered_map_gets_its_own_frame_and_scale_bar_when_a_section_is_left_out():
    x, y, labels = two_sections()
    slide = sp.keep_annotated(make_slide(True, labels, x, y))
    assert "map_frame_um" in slide["meta"]
    g = sp.pair_geometry(slide, sp.LAYOUTS[2], 86.7)
    assert "bar_right" in g


def test_fit_maps_to_rows_does_not_make_a_row_taller():
    layout, cell_w = sp.LAYOUTS[2], 86.7
    x, y, labels = two_sections()
    y = y * 3.0                                   # tall sections: the map is limited by height
    tall = make_slide(False, labels, x, y)
    other = make_slide(False, ["REF"] * len(x), x, y / 3.0)
    before = max(sp.pair_geometry(s, layout, cell_w)["height"] for s in (tall, other))
    slides = [sp.keep_annotated(tall), sp.keep_annotated(other)]
    sp.fit_maps_to_rows(slides, layout, cell_w, 2)
    after = max(sp.pair_geometry(s, layout, cell_w)["height"] for s in slides)
    assert after <= before + 1e-9
    g = sp.pair_geometry(slides[0], layout, cell_w)
    assert g["right"]["h"] <= layout["box_h"] + 1e-9


def test_classes_have_no_grey_entry_after_keep_annotated():
    x, y, labels = two_sections()
    slide = make_slide(False, labels, x, y)
    assert sp.dn.OUTSIDE_REGIONS in sp.classes_of(slide)
    assert sp.dn.OUTSIDE_REGIONS not in sp.classes_of(sp.keep_annotated(slide))
