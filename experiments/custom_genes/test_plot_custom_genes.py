"""Tests of plot_custom_genes.py on small synthetic tables: panel c drawn alone (--panel c) holds
the sub-panels, the key and the plotted values of row c of the figure, without a panel letter,
marker_visibility measures what the drawing order hides, and --width-mm and --print-size set the
canvas, the text sizes and the line widths of the panel placed at 100 percent.

In process, without network:
  python -m pytest -p no:cacheprovider test_plot_custom_genes.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, "figures"))
sys.path.insert(0, HERE)
sys.path.insert(0, FIGURES)
import plot_custom_genes as P  # noqa: E402

LAYERS = [m[0] for m in P.METHODS]
N_RET = {"breast": 10, "ovarian": 9, "cervical": 10}
SLIDE_NAMES = ["BreastCancer-5k", "CancerOvarian-5k", "CancerCervical-5k"]
METHOD_NAMES = ["Raw counts", "CPM", "CP10K", "CP100", "TMM", "scran", "DESeq2", "Area", "scTransform",
                "SpaNorm-logpac", "SpaNorm-pearson"]


def recovery():
    """Counts of selected targets that rise with the threshold and differ between the layers; two
    layers select the same number everywhere."""
    rows = []
    for s, slide in enumerate(P.SLIDES):
        for i, layer in enumerate(LAYERS):
            for f in P.FRACTIONS:
                n_sel = 46 if layer in ("none", "deseq2") and f == 0.1 else int(round(100 * f)) + 2 * i - s
                rows.append({"slide": slide, "layer": layer, "fraction": f, "ranking": "masks",
                             "n_ret": N_RET[slide] * 10 - 5, "n_sel": min(n_sel, 95)})
    return pd.DataFrame(rows)


def write_tables(folder):
    """The three tables the figure reads: 12 add-on targets per slide, two of them under the QC
    threshold, and 40 predesigned genes."""
    fate, mv = [], []
    for slide in P.SLIDES:
        targets = [(f"GENE{i}", "human gene", 400 * (i + 1) ** 2) for i in range(N_RET[slide])]
        targets += [("HPV16-E6", "HPV16 or HPV18 probe", 30), ("Human_PTEN_G129E_WT:A", "SNV allele probe", 0)]
        targets += [("GENE_LOW", "human gene", 20)] * (10 - N_RET[slide])
        for gene, kind, total in targets:
            fate.append({"slide": slide, "gene": gene, "total": total, "addon": True, "type": kind,
                         "threshold": 50.0, "retained_by_run": total >= 50})
            if total >= 50:
                mean = total / 1e5
                mv.append({"slide": slide, "gene": gene, "mean": mean, "variance": 1.5 * mean, "addon": True,
                           "type": kind, "trend_variance": 1.2 * mean})
        for i in range(40):
            mean = 10 ** (-3.5 + i / 10)
            fate.append({"slide": slide, "gene": f"P{i}", "total": int(mean * 1e5), "addon": False,
                         "type": "predesigned gene", "threshold": 50.0, "retained_by_run": True})
            mv.append({"slide": slide, "gene": f"P{i}", "mean": mean, "variance": 1.2 * mean * (1 + 0.01 * i),
                       "addon": False, "type": "predesigned gene", "trend_variance": 1.2 * mean})
    pd.DataFrame(fate).to_csv(os.path.join(folder, "qc_fate_all_genes.csv"), index=False)
    pd.DataFrame(mv).to_csv(os.path.join(folder, "mean_variance_raw.csv"), index=False)
    recovery().to_csv(os.path.join(folder, "recovery.csv"), index=False)


@pytest.fixture
def drawing():
    """Keeps the drawing settings and the random state of the session as they were."""
    state = np.random.get_state()
    path = list(sys.path)
    with matplotlib.rc_context():
        yield
    plt.close("all")
    np.random.set_state(state)
    sys.path[:] = path


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["plot_custom_genes.py", "--figures-dir", FIGURES, *arguments])
    P.main()


def test_panel_c_alone_holds_row_c_without_a_letter(drawing):
    fig, key, table, reports = P.draw_c_alone(recovery(), "masks", "add-on targets")
    width, height = fig.get_size_inches() * 25.4
    assert (round(width, 2), round(height, 2)) == (180.0, 52.0)
    assert [ax.get_title() for ax in fig.axes] == SLIDE_NAMES
    assert fig.texts == [] and fig._suptitle is None
    assert [ax.get_ylabel() for ax in fig.axes] == ["Add-on targets selected", "", ""]
    assert all(ax.get_xlabel() == "HVG threshold (% of genes)" for ax in fig.axes)
    # the axes have the widths of the figure and stand side by side
    boxes = [ax.get_position() for ax in fig.axes]
    assert all(abs(b.width * width - (P.W_MM - P.LEFT - P.RIGHT - 2 * P.GAP) / 3) < 1e-6 for b in boxes)
    assert len({round(b.y0, 9) for b in boxes}) == 1 and boxes[0].x1 < boxes[1].x0 < boxes[1].x1 < boxes[2].x0
    # one key above the axes: every normalization and the random expectation, nothing else
    assert sorted(t.get_text() for t in key.get_texts()) == sorted(METHOD_NAMES + ["Random expectation"])
    assert all(ax.get_legend() is None for ax in fig.axes) and len(fig.legends) == 1
    renderer = fig.canvas.get_renderer()
    assert key.get_window_extent(renderer).y0 > max(ax.get_tightbbox(renderer).y1 for ax in fig.axes)
    placed = P.keys_touching_axes(fig, {"c": key})["c"]
    assert placed["axes_touched"] == [] and placed["inside_canvas"]
    assert P.overlapping_texts(fig) == ([], [])
    # eleven lines of four points and the four segments of the random expectation per sub-panel
    for ax, report in zip(fig.axes, reports.values()):
        assert report["layers"] == LAYERS
        assert len(ax.collections) == 11 and all(len(c.get_offsets()) == 4 for c in ax.collections)
        assert len(ax.lines) == 11 + 4
    sizes = {t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()}
    assert min(sizes) >= 5 and max(sizes) <= 7


def test_panel_c_alone_plots_the_values_of_the_table(drawing):
    rec = recovery()
    _, _, table, _ = P.draw_c_alone(rec, "masks", "add-on targets")
    assert len(table) == 3 * 11 * 4
    merged = table.merge(rec.assign(hvg_threshold_percent=(rec["fraction"] * 100).round().astype(int)),
                         on=["slide", "layer", "hvg_threshold_percent"], validate="one_to_one")
    assert len(merged) == len(table)
    assert (merged["n_selected"] == merged["n_sel"]).all() and (merged["n_retained"] == merged["n_ret"]).all()
    assert np.allclose(merged["random_expectation"], merged["fraction"] * merged["n_ret"])
    assert list(table["normalization"].unique()) == METHOD_NAMES


def test_the_height_of_the_canvas_changes_the_axes_only(drawing):
    rec = recovery()
    low, _, table_low, _ = P.draw_c_alone(rec, "masks", "add-on targets", 52)
    high, _, table_high, _ = P.draw_c_alone(rec, "masks", "add-on targets", 66)
    pd.testing.assert_frame_equal(table_low, table_high)
    mm = lambda fig: fig.axes[0].get_position().height * fig.get_size_inches()[1] * 25.4
    assert mm(high) - mm(low) == pytest.approx(14)
    for a, b in zip(low.axes, high.axes):
        assert a.get_xlim() == b.get_xlim() and a.get_ylim() == b.get_ylim()
        assert a.get_position().x0 == b.get_position().x0 and a.get_position().width == b.get_position().width
    with pytest.raises(SystemExit):
        P.draw_c_alone(rec, "masks", "add-on targets", 15)


def test_marker_visibility_follows_the_drawing_order(drawing):
    fig = plt.figure(figsize=(3, 2))
    ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    ax.set_xlim(-1, 4)
    ax.set_ylim(0, 100)
    step = 2.0 / 72 * fig.dpi / (ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    # under: at the same place, two points to the side, far away, cut by the lower edge of the axes
    ax.scatter([0, 1, 2, 3], [50, 50, 50, 0], s=16, marker="s", linewidth=0)
    ax.scatter([0, 1 + step, 2, 3], [50, 50, 90, 50], s=16, marker="s", linewidth=0)
    fig.canvas.draw()
    seen = P.marker_visibility(ax, ["under", "over"])
    assert seen["over"] == [1.0, 1.0, 1.0, 1.0]
    assert seen["under"][0] == 0.0
    assert seen["under"][1] == pytest.approx(0.5, abs=0.03)
    assert seen["under"][2] == 1.0
    assert seen["under"][3] == pytest.approx(0.5, abs=0.03)


def test_markers_of_panel_c_stay_visible(drawing):
    _, _, _, reports = P.draw_c_alone(recovery(), "masks", "add-on targets")
    for report in reports.values():
        seen = report["marker_visible_fraction"]
        assert list(seen) == LAYERS and all(len(v) == 4 for v in seen.values())
        assert all(0 < v <= 1 for values in seen.values() for v in values)
        assert seen["spanorm-pearson"] == [1.0, 1.0, 1.0, 1.0]        # drawn last


def test_command_line_writes_the_table_of_row_c(drawing, monkeypatch, tmp_path):
    tables, whole, alone = (str(tmp_path / name) for name in ("tables", "whole", "alone"))
    os.makedirs(tables)
    write_tables(tables)
    run(monkeypatch, "--tables", tables, "--out", whole, "--ranking", "masks", "--stem", "figure")
    run(monkeypatch, "--tables", tables, "--out", alone, "--ranking", "masks", "--stem", "panel", "--panel", "c")
    assert sorted(os.listdir(alone)) == ["panel.pdf", "panel.png", "panel.svg", "panel_metadata.json",
                                         "panel_source_data.csv"]
    with open(os.path.join(alone, "panel_source_data.csv"), "rb") as a, \
            open(os.path.join(whole, "figure_source_data_C.csv"), "rb") as b:
        assert a.read() == b.read()
    with open(os.path.join(alone, "panel_metadata.json")) as fh:
        meta = json.load(fh)
    assert meta["size_mm"] == [180.0, 52.0] and meta["ranking_of_panel_c"] == "masks"
    assert meta["keys"]["c"]["entries"] == METHOD_NAMES + ["Random expectation"]
    assert meta["keys"]["c"]["lines_without_entry"] == [] and meta["keys"]["c"]["axes_touched"] == []
    assert meta["overlapping_texts"] == [] and meta["texts_leaving_the_canvas"] == []
    assert min(meta["text_sizes_pt"]) >= 5 and max(meta["text_sizes_pt"]) <= 7
    image = plt.imread(os.path.join(alone, "panel.png"))
    assert image.shape[0] == pytest.approx(52 / 25.4 * 300, abs=1)
    assert image.shape[1] == pytest.approx(180 / 25.4 * 300, abs=1)
    with open(os.path.join(alone, "panel.svg")) as fh:
        svg = fh.read()
    assert all(f">{name}<" in svg for name in SLIDE_NAMES + METHOD_NAMES + ["Random expectation"])
    assert 'font-family="Arial"' in svg


def test_panel_c_alone_reads_the_recovery_table_only(drawing, monkeypatch, tmp_path):
    tables, out = str(tmp_path / "tables"), str(tmp_path / "out")
    os.makedirs(tables)
    recovery().to_csv(os.path.join(tables, "recovery.csv"), index=False)
    run(monkeypatch, "--tables", tables, "--out", out, "--ranking", "masks", "--panel", "c", "--height-mm", "60")
    with open(os.path.join(out, "fig_custom_genes_masks_c_metadata.json")) as fh:
        assert json.load(fh)["size_mm"] == [180.0, 60.0]


def test_height_is_an_option_of_the_single_panel(drawing, monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--tables", str(tmp_path), "--out", str(tmp_path / "out"), "--height-mm", "60")
    assert not os.path.exists(tmp_path / "out")


def test_print_size_sets_the_canvas_the_text_and_the_lines(drawing):
    rec = recovery()
    _, _, table_figure, _ = P.draw_c_alone(rec, "masks", "add-on targets")
    fig, key, table, reports = P.draw_c_alone(rec, "masks", "add-on targets", 48, 200, P.PRINT_STYLE)
    pd.testing.assert_frame_equal(table, table_figure)
    width, height = fig.get_size_inches() * 25.4
    assert (round(width, 2), round(height, 2)) == (200.0, 48.0)
    # the three axes share the width left by the margins of the figure
    boxes = [ax.get_position() for ax in fig.axes]
    assert all(b.width * width == pytest.approx((200 - P.LEFT - P.RIGHT - 2 * P.GAP) / 3) for b in boxes)
    assert boxes[0].x0 * width == pytest.approx(P.LEFT) and boxes[2].x1 * width == pytest.approx(200 - P.RIGHT)
    # labels and slide names 7 points, ticks and key 6 points
    assert {ax.title.get_fontsize() for ax in fig.axes} == {7.0}
    assert {ax.xaxis.label.get_fontsize() for ax in fig.axes} == {7.0}
    assert fig.axes[0].yaxis.label.get_fontsize() == 7.0
    assert {t.get_fontsize() for t in key.get_texts()} == {6.0}
    sizes = {t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()}
    assert sizes == {6.0, 7.0}
    # axes and ticks 0.5 points, the lines of the methods 0.75 points, in the plots and in the key
    for ax in fig.axes:
        assert ax.spines["left"].get_linewidth() == 0.5 and ax.spines["bottom"].get_linewidth() == 0.5
        assert {tick.tick1line.get_markeredgewidth() for tick in ax.xaxis.get_major_ticks()} == {0.5}
        assert [line.get_linewidth() for line in ax.lines].count(0.75) == 11
    assert sorted(h.get_linewidth() for h in key.legend_handles) == [0.75] * 11 + [0.8]
    # the key stays above the axes and inside the canvas, and the y label keeps its distance from the axes
    placed = P.keys_touching_axes(fig, {"c": key})["c"]
    assert placed["axes_touched"] == [] and placed["inside_canvas"]
    assert P.overlapping_texts(fig) == ([], [])
    label_x = fig.axes[0].yaxis.label.get_position()[0] * boxes[0].width * width
    assert label_x == pytest.approx(-P.PRINT_STYLE["ylabel"])


def test_command_line_draws_the_panel_at_its_printed_size(drawing, monkeypatch, tmp_path):
    tables, out = str(tmp_path / "tables"), str(tmp_path / "out")
    os.makedirs(tables)
    recovery().to_csv(os.path.join(tables, "recovery.csv"), index=False)
    run(monkeypatch, "--tables", tables, "--out", out, "--ranking", "masks", "--stem", "panel", "--panel", "c",
        "--width-mm", "200", "--height-mm", "48", "--print-size")
    with open(os.path.join(out, "panel_metadata.json")) as fh:
        meta = json.load(fh)
    assert meta["size_mm"] == [200.0, 48.0] and meta["print_size"] is True
    assert meta["text_sizes_pt"] == [6.0, 7.0]
    assert meta["overlapping_texts"] == [] and meta["texts_leaving_the_canvas"] == []
    # the PNG keeps a white background; the SVG has the size of the canvas and no rectangle behind the panel
    image = plt.imread(os.path.join(out, "panel.png"))
    assert image.shape[0] == pytest.approx(48 / 25.4 * 300, abs=1)
    assert image.shape[1] == pytest.approx(200 / 25.4 * 300, abs=1)
    assert np.allclose(image[0, 0, :3], 1.0) and (image.shape[2] == 3 or image[0, 0, 3] == 1.0)
    with open(os.path.join(out, "panel.svg")) as fh:
        svg = fh.read()
    assert 'width="566.929134pt"' in svg and 'height="136.062992pt"' in svg
    assert "M 0 136.062992" not in svg and 'style="fill: #ffffff"' not in svg
    assert 'font-family="Arial"' in svg


def test_width_and_print_size_are_options_of_the_single_panel(drawing, monkeypatch, tmp_path):
    for option in (["--width-mm", "200"], ["--print-size"]):
        with pytest.raises(SystemExit):
            run(monkeypatch, "--tables", str(tmp_path), "--out", str(tmp_path / "out"), *option)
    assert not os.path.exists(tmp_path / "out")
