"""Tests of figure4_clustering_stability.py (Figure 4b) on a synthetic HVG (highly variable gene) table. ARI
is the adjusted Rand index, IQR the interquartile range.

In process, without network:
    python -m pytest -p no:cacheprovider figures/tests/test_figure4_clustering_stability.py
The panel needs Arial; the tests are skipped where it is not installed.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import display_names as names
import figure4
import figure4_clustering_stability as stability
import panel_canvas as pc

pytestmark = pytest.mark.skipif(not pc.arial_installed(), reason="Arial is not installed")
RUNS = names.RUNS[::5]


@pytest.fixture(autouse=True)
def default_style():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        yield
        plt.close("all")


def hvg_table():
    rng = np.random.default_rng(3)
    rows = []
    for run in RUNS:
        for layer in figure4.METHODS:
            for fraction in figure4.FRACTIONS:
                random_values = rng.uniform(0.2, 0.6, 8)
                rows.append(dict(run=run, technology=names.platform_of(run), layer=layer, hvg_fraction=fraction,
                                 hvg_stability=rng.uniform(0.5, 0.9), random_stability_mean=random_values.mean(),
                                 random_stability_values=json.dumps(list(random_values)),
                                 clustering_stability_mc_se=0.01, random_stability_mc_se=0.01, phase3_n_cells=5000))
    return pd.DataFrame(rows)


@pytest.fixture()
def drawn(tmp_path, monkeypatch):
    table = hvg_table()
    monkeypatch.setattr(figure4, "load_table", lambda name: table.copy())
    captured = {}
    save = stability.save

    def keep(fig, base):
        captured["boxes"] = [ax.get_position().bounds for ax in fig.axes]
        captured["key"] = [text.get_text() for text in fig.legends[0].get_texts()]
        captured["x_labels"] = [text.get_text() for text in fig.texts]
        save(fig, base)

    monkeypatch.setattr(stability, "save", keep)
    stability.panel_b(str(tmp_path), figure4)
    return tmp_path, table, captured


def test_files_and_canvas(drawn):
    out, _, _ = drawn
    for suffix in (".pdf", ".svg", ".png"):
        assert (out / f"figure4b{suffix}").stat().st_size > 0
    image = plt.imread(out / "figure4b.png")
    assert image.shape[1] == pytest.approx(126.0 / 25.4 * 300, abs=1)
    assert image.shape[0] == pytest.approx(60.0 / 25.4 * 300, abs=1)
    assert "<image" not in (out / "figure4b.svg").read_text()


def test_plots_stand_in_one_row_between_the_margins(drawn):
    _, _, captured = drawn
    boxes = captured["boxes"]
    width, height = stability.SIZE
    left, right, bottom, top = stability.MARGINS
    assert len(boxes) == len(figure4.FRACTIONS)
    assert boxes[0][0] * width == pytest.approx(left)
    assert (boxes[-1][0] + boxes[-1][2]) * width == pytest.approx(width - right)
    assert {round(box[1] * height, 6) for box in boxes} == {bottom}
    assert {round((box[1] + box[3]) * height, 6) for box in boxes} == {round(height - top, 6)}
    gaps = [(b[0] - (a[0] + a[2])) * width for a, b in zip(boxes, boxes[1:])]
    assert gaps == pytest.approx([stability.GAP] * (len(boxes) - 1))
    assert captured["x_labels"] == ["Clustering stability (ARI)"]
    assert captured["key"] == ["random gene sets", "random median", "HVG set (median, IQR)"]


def test_source_data(drawn):
    out, table, _ = drawn
    summary = pd.read_csv(out / "figure4b_source_data.csv")
    assert len(summary) == len(figure4.METHODS) * len(figure4.FRACTIONS)
    assert (summary["n_slides"] == len(RUNS)).all()
    row = summary[(summary["method"] == "scTransform") & np.isclose(summary["hvg_fraction"], 0.25)].iloc[0]
    values = table[(table["layer"] == "scTransform") & np.isclose(table["hvg_fraction"], 0.25)]["hvg_stability"]
    assert row["hvg_median_ari"] == pytest.approx(np.median(values))
    assert row["method_name"] == names.method_name("scTransform")
    per_slide = pd.read_csv(out / "figure4b_source_data_per_slide.csv")
    assert len(per_slide) == len(table)
    assert set(per_slide["slide_name"]) == {names.slide_name(run) for run in RUNS}
