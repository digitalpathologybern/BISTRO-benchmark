"""Tests of the drawing of panels B and C of plot_fov_provenance.py: the numbers printed in B,
the slide labels of C (no overlap, inside the axes, clear of the line of equal
estimates) and the open marker of a pair whose layer differs.

In process, on synthetic tables, without network:
  python -m pytest -p no:cacheprovider test_plot_fov_provenance_panels.py
"""
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_fov_provenance as pfp  # noqa: E402

# Slide-level estimates of the size of those of the seven slides: two pairs of points
# that nearly coincide, one point far left, intervals of very different widths.
POINTS = [
    ("Xenium-BreastCancer-300-S2", "Xenium", 0.1076, 0.1063, 0.0548, 0.1511),
    ("Xenium-Colon-300", "Xenium", 0.0542, 0.0542, 0.0381, 0.0724),
    ("Xenium-BreastCancer-5K", "Xenium", 0.1108, 0.1138, 0.0899, 0.1406),
    ("MERFISH-LiverCancer-500-P1", "MERSCOPE", 0.0094, 0.0365, 0.0332, 0.0395),
    ("MERFISH-ColonCancer-500-P1", "MERSCOPE", 0.0008, 0.0356, 0.0291, 0.0426),
    ("MERFISH-LungCancer-500-P1", "MERSCOPE", 0.0101, 0.0402, 0.0361, 0.0445),
    ("MERFISH-Brain-1K", "MERSCOPE", 0.0109, 0.0152, 0.0135, 0.0171),
]


def rows(layer="none", differs=()):
    out = pd.DataFrame(POINTS, columns=["run", "platform", "tau2_pseudo", "tau2_vendor",
                                        "vendor_ci_low", "vendor_ci_high"])
    out["slide"] = out["run"].map(pfp.slide_name)
    out["layer"] = layer
    out["drawn"] = True
    out["layer_check"] = np.where(out["run"].isin(differs), "differs", "same")
    return out


def label_boxes(ax, names):
    renderer = ax.figure.canvas.get_renderer()
    texts = [t for t in ax.texts if t.get_text() in names]
    return [(t.get_text(), t.get_window_extent(renderer)) for t in texts]


def test_numbers_of_panel_b():
    assert pfp.ari_text(0.6308082) == "0.63"
    assert pfp.ari_text(0.0198354) == "0.02"
    assert pfp.fov_count(2499) == "2,499"
    assert pfp.fov_count(72) == "72"


def test_panel_b_prints_the_ari_and_both_counts():
    agreement = pd.DataFrame({"run": [p[0] for p in POINTS], "platform": [p[1] for p in POINTS],
                              "ari": [0.63, 0.75, 0.70, 0.016, 0.020, 0.016, 0.016],
                              "n_vendor": [72, 113, 340, 2499, 1777, 1094, 2281],
                              "n_pseudo": [99, 123, 339, 33, 24, 15, 27]})
    agreement["slide"] = agreement["run"].map(pfp.slide_name)
    ypos, ticks, labels, bold, ylim = pfp.slide_rows(agreement)
    fig = plt.figure(figsize=(4, 3))
    axb, axt = fig.add_axes([0.3, 0.2, 0.35, 0.7]), fig.add_axes([0.66, 0.2, 0.3, 0.7])
    pfp.draw_panel_b(axb, axt, agreement, ypos, ylim, ticks, labels, bold)
    bar_texts = {t.get_text() for t in axb.texts}
    table_texts = [t.get_text() for t in axt.texts]
    assert {"0.63", "0.75", "0.70", "0.02"} <= bar_texts
    assert "2,499" in table_texts and "15" in table_texts
    assert "Vendor FOVs" in table_texts and "Pseudo-FOVs" in table_texts
    assert axb.get_xlim() == (0, 1)
    plt.close(fig)


def test_every_point_of_raw_counts_is_labelled_without_overlap():
    fig = plt.figure(figsize=(3.2, 3.2))
    ax = fig.add_axes([0.2, 0.2, 2.4 / 3.2, 2.4 / 3.2])
    table = rows()
    names = dict(zip(table["run"], table["slide"]))
    pfp.draw_panel_c_raw(ax, table, names)
    fig.canvas.draw()
    boxes = label_boxes(ax, set(names.values()))
    assert sorted(n for n, _ in boxes) == sorted(names.values())
    frame = ax.get_window_extent(fig.canvas.get_renderer())
    for (n1, b1), (n2, b2) in itertools.combinations(boxes, 2):
        assert not b1.overlaps(b2), (n1, n2)
    for name, b in boxes:
        assert frame.x0 <= b.x0 and b.x1 <= frame.x1 and frame.y0 <= b.y0 and b.y1 <= frame.y1
        assert not pfp._diagonal_hits_box(ax, (b.x0, b.y0, b.x1, b.y1)), name
    plt.close(fig)


def test_a_slide_without_a_preferred_place_finds_a_free_one():
    fig = plt.figure(figsize=(3.2, 3.2))
    ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
    lims = (1e-3, 1.0)
    pts = pd.DataFrame({"run": ["p1", "p2", "p3"], "platform": "Xenium",
                        "tau2_pseudo": [0.010, 0.011, 0.012], "tau2_vendor": [0.20, 0.21, 0.19],
                        "vendor_ci_low": np.nan, "vendor_ci_high": np.nan,
                        "layer_check": "same"})
    points = pfp.draw_scatter(ax, pts, lims, size=20)
    failed = pfp.place_labels(ax, points, {"p1": "First slide", "p2": "Second slide",
                                              "p3": "Third slide"})
    assert failed == []
    fig.canvas.draw()
    boxes = label_boxes(ax, {"First slide", "Second slide", "Third slide"})
    assert len(boxes) == 3
    for (_, b1), (_, b2) in itertools.combinations(boxes, 2):
        assert not b1.overlaps(b2)
    plt.close(fig)


def test_a_pair_whose_layer_differs_is_drawn_open():
    fig = plt.figure(figsize=(3, 3))
    spec = fig.add_gridspec(2, 2)
    table = pd.concat([rows(layer, differs=("Xenium-BreastCancer-5K",)
                            if layer == "spanorm-logpac" else ())
                       for layer in pfp.C_LAYERS])
    axes = pfp.draw_panel_c_layers(fig, spec, table, pfp.C_LAYERS)
    assert [ax.get_title() for ax in axes] == ["Raw counts", "Area", "DESeq2", "SpaNorm-logpac"]
    open_markers = []
    for ax in axes:
        for coll in ax.collections:
            face = coll.get_facecolor()
            if len(face) and np.allclose(face[0][:3], 1.0):
                open_markers.append((ax.get_title(), tuple(coll.get_offsets()[0])))
    assert open_markers == [("SpaNorm-logpac", (0.1108, 0.1138))]
    # the same range on both axes of every plot
    for ax in axes:
        assert ax.get_xlim() == ax.get_ylim()
    plt.close(fig)


def test_the_key_under_an_axis_name_is_checked():
    fig = plt.figure(figsize=(4, 3))
    ax = fig.add_axes([0.2, 0.35, 0.7, 0.6])
    name = fig.text(0.55, 0.15, "Axis name", ha="center", va="bottom", fontsize=7)
    handles = pfp.platform_handles(["Xenium", "MERSCOPE"]) + [pfp.equal_handle()]
    under = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.13),
                       ncol=3, frameon=False, fontsize=6.5)
    assert pfp.key_is_clear(fig, under, [ax], [name])
    under.remove()
    over = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.19),
                      ncol=3, frameon=False, fontsize=6.5)
    assert not pfp.key_is_clear(fig, over, [ax], [name])
    over.remove()
    outside = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.8, 0.13),
                         ncol=3, frameon=False, fontsize=6.5)
    assert not pfp.key_is_clear(fig, outside, [ax], [name])
    plt.close(fig)
