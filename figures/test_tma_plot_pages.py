"""Tests of the plots of Figure 5 drawn at their printed size: figure_tma.py --panels 5d-tradeoff 5e-ccc and
point_summaries.py --panels 5i. Page sizes, text sizes and weights, file names, the labels of the methods and the
names of the classes, and the layouts without a page size under their own names.

In process, on synthetic tables, without network:
    python -m pytest -p no:cacheprovider figures/test_tma_plot_pages.py
"""
import os
import re
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_tma as ft  # noqa: E402
import point_summaries as ps  # noqa: E402
from display_names import RUNS  # noqa: E402

PT_PER_MM = 72 / 25.4
LAYERS = list(ft.METHOD_LABELS)
GROUPS = {"Right colon": 7, "Left / Rectum": 5, "Metastasis-R": 3, "Metastasis-L": 4}


@pytest.fixture(autouse=True)
def style():
    with plt.rc_context(ft.RC):
        yield
    plt.close("all")


# ---------------------------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------------------------
def tma_inputs(folder):
    """Tables of six public slides and of a microarray run, with the arguments that point at them."""
    rng = np.random.default_rng(11)
    tables, run_dir, morphology = folder / "tables", folder / "run", folder / "morphology"
    (run_dir / "evaluation" / "transformation").mkdir(parents=True)
    (morphology / "hvg_0.75").mkdir(parents=True)
    tables.mkdir()

    def transformation(layer):
        return "raw" if layer in ft.SELF_TRANSFORMED else ft.TRANSFORMATION
    pd.DataFrame([{"run": run, "normalization": layer, "transformation": transformation(layer),
                   "binned_cv": rng.uniform(0.1, 2.5)} for run in RUNS[:6] for layer in LAYERS]
                 ).to_csv(tables / "transformation_summary.csv", index=False)
    pd.DataFrame([{"run": run, "normalization": layer, "hvg_fraction": 0.75, "spatial_coherence": rng.uniform(0.2, 0.6)}
                  for run in RUNS[:6] for layer in LAYERS]).to_csv(tables / "hvg_benchmark.csv", index=False)
    pd.DataFrame([{"normalization": layer, "transformation": transformation(layer), "binned_cv": rng.uniform(0.0, 2.8)}
                  for layer in LAYERS]
                 ).to_csv(run_dir / "evaluation" / "transformation" / "run_transformation_summary.csv", index=False)
    rows = []
    for rank, layer in enumerate(LAYERS, start=1):
        for cls in ft.CLASS_ORDER:
            ccc = rng.uniform(0.1, 0.5)
            rows.append({"layer": layer, "class": cls, "ccc": ccc, "ci_lower": ccc - 0.25, "ci_upper": ccc + 0.25,
                         "ci_level": 0.95, "ci_method": "cluster bootstrap", "unit": "block", "n_blocks": 9,
                         "n_cores": 12, "n_patients": 5, "hvg_threshold": 0.75,
                         "mean_ccc_across_classes": 0.5 - 0.01 * rank, "rank_by_mean_ccc": rank})
    pd.DataFrame(rows).to_csv(morphology / "hvg_0.75" / "figure5D_source_data.csv", index=False)
    return SimpleNamespace(tables=str(tables), run_dir=str(run_dir), run_name="run", morphology=str(morphology),
                           fraction="0.75")


def proximity_table(folder):
    """Per-unit neighbour fractions of every centre type, with the sizes of the groups two folders above."""
    rng = np.random.default_rng(13)
    types = list(ft.CELLTYPES)
    rows, unit = [], 0
    for group, size in GROUPS.items():
        for _ in range(size):
            unit += 1
            for centre in types:
                shares = rng.dirichlet(np.ones(len(types)))
                rows.append({"patient": f"u{unit}", "site": "site", "group": group, "centre_type": centre,
                             **dict(zip(types, shares)), "n_cores": 3, "n_cells": 500})
    (folder / "hvg_0.75").mkdir(parents=True)
    path = folder / "hvg_0.75" / "proximity_per_patient.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame({"group": list(GROUPS), "patients": list(GROUPS.values()), "cores": [3 * n for n in GROUPS.values()]}
                 ).to_csv(folder / "group_sizes.csv", index=False)
    return str(path)


def page_mm(svg):
    return tuple(float(re.search(rf'<svg[^>]*\b{side}="([\d.]+)pt"', svg)[1]) / PT_PER_MM for side in ("width", "height"))


def text_sizes(svg):
    return {float(size) for size in re.findall(r'font-size="([\d.]+)px"', svg)}


def draw(panel, args, out):
    lines = []
    folder, run = ft.PANELS[panel]
    assert folder == ""
    run(args, str(out), lines.append)
    return lines


# ---------------------------------------------------------------------------------------------
# figure_tma.py
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("panel, stem, size", [("5d-tradeoff", "figure5d", (97, 48)), ("5e-ccc", "figure5e", (101, 48))])
def test_plot_pages_have_the_printed_size_and_the_text_of_the_page(tmp_path, panel, stem, size):
    draw(panel, tma_inputs(tmp_path), tmp_path / "out")
    svg = (tmp_path / "out" / f"{stem}.svg").read_text()
    assert np.allclose(page_mm(svg), size, atol=0.01)
    box = re.search(rb"/MediaBox \[ 0 0 ([\d.]+) ([\d.]+) \]", (tmp_path / "out" / f"{stem}.pdf").read_bytes())
    assert np.allclose([float(box[1]) / PT_PER_MM, float(box[2]) / PT_PER_MM], size, atol=0.01)
    assert text_sizes(svg) == {6.0, 7.0}
    assert set(re.findall(r'font-weight="([^"]+)"', svg)) == {"400"}
    assert set(re.findall(r'font-family="([^"]+)"', svg)) == {"Arial"}
    assert "<image" not in svg
    image = plt.imread(tmp_path / "out" / f"{stem}.png")
    assert image.shape[2] == 4 and image[0, 0, 3] == 0


def test_tradeoff_page_labels_every_method_in_both_plots_and_names_its_tables(tmp_path):
    lines = draw("5d-tradeoff", tma_inputs(tmp_path), tmp_path / "out")
    svg = (tmp_path / "out" / "figure5d.svg").read_text()
    for name in ft.METHOD_LABELS.values():
        assert len(re.findall(rf">{re.escape(name)}</text>", svg)) == 2, name
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == ["figure5d.pdf", "figure5d.png", "figure5d.svg", "figure5d_left_source_data.csv",
                       "figure5d_left_source_data_per_slide.csv", "figure5d_right_source_data.csv"]
    assert any(line.startswith("figure:") for line in lines)


def test_ccc_page_is_drawn_once_with_class_names_in_the_colour_of_the_text(tmp_path):
    draw("5e-ccc", tma_inputs(tmp_path), tmp_path / "out")
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == ["figure5e.pdf", "figure5e.png", "figure5e.svg", "figure5e_source_data.csv"]
    svg = (tmp_path / "out" / "figure5e.svg").read_text().lower()
    for cls, colour in ft.CLASS_COLORS.items():
        assert f">{cls.lower()}</text>" in svg
        assert colour.lower() not in svg


def test_layouts_without_page_keep_their_names_and_coloured_class_names(tmp_path):
    args, lines = tma_inputs(tmp_path), []
    ft.figure5d(args, str(tmp_path / "out"), lines.append)
    ft.figure5c(args, str(tmp_path / "out"), lines.append)
    written = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"figure5D.svg", "figure5D_highest_highlighted.svg", "figure5D_source_data.csv", "figure5C.svg",
            "figure5C_left_source_data.csv", "figure5C_right_source_data.csv"} <= written
    assert not any(name.startswith(("figure5d", "figure5e")) for name in written)
    svg = (tmp_path / "out" / "figure5D.svg").read_text().lower()
    assert all(colour.lower() in svg for colour in ft.CLASS_COLORS.values())


def test_label_clashes_names_overlapping_labels_and_covered_points():
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    xs, ys, names = np.array([2.0, 2.2, 8.0]), np.array([5.0, 5.0, 2.0]), ["first", "second", "third"]
    boxes = ft.place_labels(ax, xs, ys, names, ["black"] * 3, ["normal"] * 3, fontsize=6,
                            pinned={"first": (5, 0), "second": (5, 0), "third": (0, 0.5, "center")})
    assert len(boxes) == 3
    found = ft.label_clashes(ax, names, boxes, xs, ys)
    assert "first overlaps second" in found
    assert "third covers the point of third" in found
    apart = ft.place_labels(ax, xs, ys, names, ["black"] * 3, ["normal"] * 3, fontsize=6,
                            pinned={"first": (-6, 12), "second": (6, -12), "third": (6, 0)})
    assert ft.label_clashes(ax, names, apart, xs, ys) == []


# ---------------------------------------------------------------------------------------------
# point_summaries.py
# ---------------------------------------------------------------------------------------------
def test_proximity_page_has_the_printed_size_two_line_labels_and_its_own_file_names(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    ps.figure5g(str(out), proximity_table(tmp_path / "composition"), page=True)
    svg = (out / "figure5i.svg").read_text()
    assert np.allclose(page_mm(svg), (85, 48), atol=0.01)
    assert text_sizes(svg) == {6.0, 7.0}
    assert set(re.findall(r'font-weight="([^"]+)"', svg)) == {"400"}
    assert ">Fraction of the 20</text>" in svg and ">nearest neighbours</text>" in svg
    assert sorted(p.name for p in out.iterdir()) == [
        "figure5i.pdf", "figure5i.png", "figure5i.svg", "figure5i_caption.txt", "figure5i_source_data.csv",
        "figure5i_source_data_all_pairs.csv", "figure5i_source_data_summary.csv"]
    assert (out / "figure5i_caption.txt").read_text().startswith("i. ")
    source = pd.read_csv(out / "figure5i_source_data.csv")
    assert list(source.columns) == ["group", "centre_type", "neighbour_type", "fraction"]
    assert len(source) == len(ps.PAIRS) * sum(GROUPS.values())
