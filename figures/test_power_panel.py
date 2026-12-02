"""Tests of the power curve of the TMA drift test drawn alone (batch_effect_figures.py, --only figure5power):
the values equal those of panel g of Supplementary Fig. 14, the canvas and the text sizes, the place of the key
and the options of the command line. Tests of the same curve with the slope axis in percent per core, as
panel 5c at its printed size (--only panels).

In process, on synthetic tables, without network:
    python -m pytest -p no:cacheprovider figures/test_power_panel.py
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.text import Text  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_effect_figures as bef  # noqa: E402
from display_names import RUNS, platform_of, slide_name  # noqa: E402

MM = 25.4
TMA_RUN = "private-run"
KEY_NAMES = {"TMA slope", "Benchmark median", "Benchmark largest", "80% power"}
MEDIAN, LARGEST = 0.0011, 0.0049
RATES = [0.0, 0.0, 0.004, 0.013, 0.04, 0.10, 0.16, 0.32, 0.63, 0.75, 0.89, 0.985]
MULTIPLES = [0.0, MEDIAN / LARGEST, 1, 1.5, 2, 2.5, 3, 4, 6, 7, 8, 10]


# ---------------------------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------------------------
def curve_table():
    """Power curve as the power analysis writes it: three blocks of twelve slopes, of which the panel draws
    the block of the rank axis and the response u_j."""
    blocks = []
    for axis, response, shift in (("rank", "u_j", 0.0), ("rank", "relative_bias", 0.01), ("fov_identifier", "u_j", 0.02)):
        rate = np.clip(np.array(RATES) + shift, 0, 1)
        n = 1000
        detected = np.round(rate * n).astype(int)
        ci = np.array([bef.wilson(k, n) for k in detected])
        blocks.append(pd.DataFrame(dict(
            axis=axis, response=response, slope_index=np.arange(len(RATES)), slope=np.array(MULTIPLES) * LARGEST,
            slope_label=[f"slope {i}" for i in range(len(RATES))], slope_over_median=np.array(MULTIPLES) * LARGEST / MEDIAN,
            slope_over_largest=MULTIPLES, n_total=n, n_failed=0, n_detected=detected, detection_rate=detected / n,
            wilson_lower=ci[:, 0], wilson_upper=ci[:, 1], null_critical_abs_t=1.0, n_detected_size_corrected=detected,
            detection_rate_size_corrected=detected / n, wilson_lower_size_corrected=ci[:, 0], wilson_upper_size_corrected=ci[:, 1])))
    return pd.concat(blocks, ignore_index=True)


@pytest.fixture
def power(tmp_path):
    folder = tmp_path / "power"
    folder.mkdir()
    curve_table().to_csv(folder / "power_curve.csv", index=False)
    summary = dict(benchmark_median_abs_slope=MEDIAN, benchmark_largest_abs_slope=LARGEST,
                   minimum_detectable_slope_80=dict(slope=0.0359))
    (folder / "power_summary.json").write_text(json.dumps(summary))
    return str(folder)


def tma_tables():
    """Tables of the TMA as read_tma returns them, with the columns that panels f and g read."""
    rows = [dict(run=bef.TMA_LABEL, slide=bef.TMA_LABEL, platform="CosMx", layer=layer, n_fov=107, drift_slope=slope,
                 drift_slope_se=0.0018, drift_pearson_p=0.77) for layer, slope in (("scTransform", 0.002), ("none", -0.00054))]
    return {"batch_effect_summary": pd.DataFrame(rows)}


def benchmark_tables():
    """Drift table of the benchmark slides as read_tables returns it, with the columns that panel f reads."""
    rng = np.random.default_rng(1)
    rows = [dict(run=run, slide=slide_name(run), platform=platform_of(run), run_order=i, layer="none", n_fovs=100 + 90 * i,
                 slope_intercept_vs_index=rng.normal(0, 0.002), se_intercept_vs_index=0.0004, p_intercept_vs_index=rng.uniform(0, 0.2),
                 drift_q_bh=rng.uniform(0, 0.2)) for i, run in enumerate(RUNS)]
    return {"fov_drift": pd.DataFrame(rows)}


@pytest.fixture
def simulations(tmp_path):
    rng = np.random.default_rng(2)
    rows = []
    for condition, low in (("degraded", 0.0), ("raw", 0.2)):
        for n_fov in np.repeat(np.arange(100, 1700, 100), 5):
            rows.append(dict(condition=condition, status="refitted", has_summary_simstudy=True, n_fov=n_fov,
                             drift_pearson_p=rng.uniform(low, low + 0.2)))
    path = tmp_path / "simulations.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def writer(tmp_path):
    return bef.Writer(str(tmp_path / "out"), bef.load_save_figure(None))


def panel(power, **kwargs):
    curve, marks = bef.power_inputs(tma_tables(), power)
    with matplotlib.rc_context(bef.RC):
        return bef.power_panel(curve, marks, **kwargs)


def drawn_values(ax):
    """Coordinates of every line and every line collection of the axes, in data units, in drawing order."""
    lines = [np.column_stack([np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)]) for line in ax.lines]
    segments = [np.asarray(segment, dtype=float) for c in ax.collections if isinstance(c, LineCollection) for segment in c.get_segments()]
    return lines + segments


def texts_of(fig):
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def key_of(fig):
    return fig.axes[0].get_legend() or fig.legends[0]


def boxes_mm(fig, artists):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return [np.array(a.get_window_extent(renderer).extents) / fig.dpi * MM for a in artists]


# ---------------------------------------------------------------------------------------------
# Same values as the supplementary panel
# ---------------------------------------------------------------------------------------------
def test_inputs_are_the_curve_and_the_four_marked_slopes(power):
    curve, marks = bef.power_inputs(tma_tables(), power)
    assert len(curve) == 36
    assert marks == dict(tma=0.00054, median=MEDIAN, largest=LARGEST, mde=0.0359)


def test_panel_draws_the_values_of_the_supplementary_panel(power):
    curve, marks = bef.power_inputs(tma_tables(), power)
    with matplotlib.rc_context(bef.RC):
        reference_fig, reference_ax = plt.subplots(figsize=(62 / MM, 54 / MM))
        reference = bef.panel_14g(reference_ax, curve, marks)
        fig, data, _ = bef.power_panel(curve, marks)
    pd.testing.assert_frame_equal(data, reference)
    own, expected = drawn_values(fig.axes[0]), drawn_values(reference_ax)
    assert len(own) == len(expected) and len(own) > 6
    for a, b in zip(own, expected):
        np.testing.assert_array_equal(a, b)
    assert fig.axes[0].get_ylabel() == reference_ax.get_ylabel()
    assert list(fig.axes[0].get_yticks()) == list(reference_ax.get_yticks())
    assert fig.axes[0].get_xlim() == reference_ax.get_xlim()
    plt.close("all")


def test_source_data_equal_the_files_of_the_supplementary_panel(tmp_path, power, simulations):
    w = writer(tmp_path)
    bef.supp_figure14(w, benchmark_tables(), tma_tables(), power, simulations)
    bef.figure5_power(w, tma_tables(), power)
    out = tmp_path / "out"
    for own, supplementary in (("figure5_power_source_data.csv", "supp_figure14G_source_data.csv"),
                               ("figure5_power_source_data_marks.csv", "supp_figure14G_source_data_marks.csv")):
        assert (out / "figure5" / own).read_bytes() == (out / "supp-figure14" / supplementary).read_bytes()
    table = pd.read_csv(out / "figure5" / "figure5_power_source_data.csv")
    assert len(table) == 12 and list(table["detection_rate"]) == [round(r * 1000) / 1000 for r in RATES]
    plt.close("all")


# ---------------------------------------------------------------------------------------------
# Canvas, text and key
# ---------------------------------------------------------------------------------------------
def test_files_canvas_and_text_sizes(tmp_path, power):
    w = writer(tmp_path)
    bef.figure5_power(w, tma_tables(), power)
    folder = tmp_path / "out" / "figure5"
    assert sorted(p.name for p in folder.iterdir()) == ["figure5_power.pdf", "figure5_power.png", "figure5_power.svg",
                                                         "figure5_power_source_data.csv", "figure5_power_source_data_marks.csv"]
    svg = (folder / "figure5_power.svg").read_text(encoding="utf-8")
    width, height = (float(v) for v in re.search(r'<svg[^>]*?width="([\d.]+)pt"[^>]*?height="([\d.]+)pt"', svg, re.S).groups())
    assert width == pytest.approx(50 / MM * 72, abs=0.01) and height == pytest.approx(44 / MM * 72, abs=0.01)
    sizes = [float(v) for v in re.findall(r'font-size="([\d.]+)px"', svg)]
    assert sizes and min(sizes) >= 5 and max(sizes) <= 7
    written = re.findall(r"<text[^>]*>([^<]+)", svg)
    assert KEY_NAMES <= set(written)
    assert "−2" in written and not any(re.search(r"-\d", text) for text in written)
    assert set(re.findall(r'font-family="([^"]+)"', svg)) == {"Arial"}
    for name in ("figure5_power.svg", "figure5_power_source_data.csv", "figure5_power_source_data_marks.csv"):
        assert TMA_RUN not in (folder / name).read_text(encoding="utf-8")
    plt.close("all")


def test_x_axis_label_is_set_from_the_label_of_the_supplementary_panel():
    label = r"Simulated |drift slope| per core ($\times10^{-2}$)"
    assert bef.split_power_of_ten(label) == ("Simulated |drift slope| per core (×10", "−2", ")")
    assert bef.split_power_of_ten("Number of FOVs") == ("Number of FOVs", "", "")


def test_key_stays_above_the_curve_on_the_default_canvas(power):
    fig, _, placed = panel(power)
    assert placed == "inside"
    np.testing.assert_allclose(fig.get_size_inches() * MM, [50, 44])
    key = key_of(fig)
    assert key is fig.axes[0].get_legend()
    assert {t.get_text() for t in key.get_texts()} == KEY_NAMES and len(key.get_texts()) == 4
    fig.canvas.draw()
    assert bef.key_is_clear(fig.axes[0], key)
    (x0, y0, x1, y1), = boxes_mm(fig, [key])
    assert 0.3 <= x0 and x1 <= 50 - 0.3 and y1 <= 44 - 0.3
    # the key lies above the upper end of the vertical lines
    assert y0 > fig.axes[0].transData.transform((0, 1.0))[1] / fig.dpi * MM
    plt.close("all")


def test_texts_inside_the_canvas_and_apart(power):
    for key in ("inside", "below"):
        fig, _, _ = panel(power, key=key)
        width, height = fig.get_size_inches() * MM
        texts = texts_of(fig)
        boxes = boxes_mm(fig, texts)
        assert {t.get_fontsize() for t in texts} <= {5.0, 5.5, 6.0, 7.0}
        for box in boxes:
            assert box[0] >= 0.2 and box[1] >= 0.2 and box[2] <= width - 0.2 and box[3] <= height - 0.2
        shrunk = [box + np.array([0.2, 0.2, -0.2, -0.2]) for box in boxes]
        for i, a in enumerate(shrunk):
            for b in shrunk[i + 1:]:
                assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
        plt.close(fig)


def test_key_moves_under_the_axis_label_when_it_does_not_fit_above(power):
    fig, _, placed = panel(power, size=(46.0, 44.0, 52.0))
    assert placed == "below"
    width, height = fig.get_size_inches() * MM
    assert width == pytest.approx(46) and 44 < height <= 52 and (2 * height) == pytest.approx(round(2 * height))
    ax = fig.axes[0]
    assert ax.get_legend() is None and len(fig.legends) == 1
    assert ax.get_ylim() == (-0.03, 1.03)
    key_box, label_box, axes_box = boxes_mm(fig, [fig.legends[0], *[t for t in texts_of(fig) if t.get_text().startswith("Simulated")], ax])
    assert key_box[3] < label_box[1] and key_box[1] >= 0.3 and key_box[0] >= 0.3 and key_box[2] <= width - 0.3
    left, bottom, right, top = bef.POWER_AXES_MM
    np.testing.assert_allclose(axes_box, [left, height - 44 + bottom, width - right, height - top], atol=0.02)
    plt.close("all")


def test_key_place_can_be_named(power):
    fig, _, placed = panel(power, key="below")
    assert placed == "below" and fig.get_size_inches()[1] * MM <= 52
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["TMA slope", "Benchmark median", "Benchmark largest", "80% power"]
    plt.close("all")


def test_stops_when_the_key_has_no_place(power):
    with pytest.raises(SystemExit, match="no place for the key"):
        panel(power, size=(46.0, 44.0, 52.0), key="inside")
    with pytest.raises(SystemExit, match="no place for the key"):
        panel(power, size=(50.0, 44.0, 46.0), key="below")
    plt.close("all")


def test_key_is_not_clear_over_a_line():
    with matplotlib.rc_context(bef.RC):
        fig, ax = plt.subplots(figsize=(50 / MM, 44 / MM))
        ax.plot([0, 1], [0, 1], marker="o")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        handles = [plt.Line2D([], [], label="a line")]
        over = ax.legend(handles=handles, loc="center", frameon=False)
        fig.canvas.draw()
        assert not bef.key_is_clear(ax, over)
        over.remove()
        free = ax.legend(handles=handles, loc="lower right", frameon=False)
        fig.canvas.draw()
        assert bef.key_is_clear(ax, free)
        free.remove()
        outside = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.0, 0.5), frameon=False)
        fig.canvas.draw()
        assert not bef.key_is_clear(ax, outside)
    plt.close("all")


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def table_folders(tmp_path):
    """Folders of aggregated tables: the benchmark slides, and the same with one more run for the TMA."""
    summary = pd.DataFrame([dict(run=run, layer="none", drift_slope=0.001, n_fov=100) for run in RUNS])
    intercepts = pd.DataFrame([dict(run=run, layer="none", fov=1, random_intercept=0.0) for run in RUNS])
    drift = pd.DataFrame([dict(run=run, layer="none", n_fovs=100) for run in RUNS])
    extra = dict(run=TMA_RUN, layer="none", drift_slope=-0.00054, n_fov=107, n_fovs=107)
    folders = {}
    for name, more in (("benchmark", False), ("with_tma", True)):
        folder = tmp_path / name
        folder.mkdir()
        for stem, frame in (("batch_effect_summary", summary), ("random_intercepts", intercepts), ("fov_drift", drift)):
            if more and stem != "random_intercepts":
                frame = pd.concat([frame, pd.DataFrame([{c: extra[c] for c in frame.columns}])], ignore_index=True)
            frame.to_csv(folder / f"{stem}.csv", index=False)
        folders[name] = str(folder)
    return folders


def run_main(monkeypatch, arguments):
    """Runs main with every drawing function replaced by a recorder; returns the calls."""
    calls = []
    for name in ("figure2", "supp_figure8", "supp_figure9", "supp_figure14", "supp_figure15", "figure5_power", "main_panels"):
        monkeypatch.setattr(bef, name, lambda *args, _name=name, **kwargs: calls.append((_name, args, kwargs)))
    monkeypatch.setattr(sys, "argv", ["batch_effect_figures.py", *arguments])
    bef.main()
    return calls


def test_default_command_does_not_draw_the_power_panel(monkeypatch, tmp_path, table_folders, power, simulations):
    calls = run_main(monkeypatch, ["--tables", table_folders["benchmark"], "--tma-tables", table_folders["with_tma"], "--power", power,
                                   "--simulations", simulations, "--out", str(tmp_path / "out")])
    assert [name for name, _, _ in calls] == ["figure2", "supp_figure8", "supp_figure9", "supp_figure14", "supp_figure15"]


def test_option_draws_the_power_panel_alone(monkeypatch, tmp_path, table_folders, power):
    common = ["--tables", table_folders["benchmark"], "--tma-tables", table_folders["with_tma"], "--power", power,
              "--out", str(tmp_path / "out"), "--only", "figure5power"]
    (name, args, kwargs), = run_main(monkeypatch, common)
    assert name == "figure5_power" and args[2] == power and kwargs == dict(size=(50.0, 44.0, 52.0), key="auto")
    assert set(args[1]["batch_effect_summary"]["run"]) == {bef.TMA_LABEL}
    (name, args, kwargs), = run_main(monkeypatch, common + ["--power-panel-mm", "60", "45", "50", "--power-panel-key", "below"])
    assert kwargs == dict(size=(60.0, 45.0, 50.0), key="below")


def test_option_needs_the_tma_tables_and_the_power_folder(monkeypatch, tmp_path, table_folders):
    with pytest.raises(SystemExit, match="figure5power needs"):
        run_main(monkeypatch, ["--tables", table_folders["benchmark"], "--out", str(tmp_path / "out"), "--only", "figure5power"])


# ---------------------------------------------------------------------------------------------
# Slope axis in percent per core, and panel 5c at its printed size
# ---------------------------------------------------------------------------------------------
LOG_LABEL = r"Simulated |drift slope| per core ($\times10^{-2}$)"
PERCENT_LABEL = "Simulated |drift slope| (% per core)"
KEY_ORDER = ["TMA slope", "Benchmark median", "Benchmark largest", "80% power"]
needs_arial = pytest.mark.skipif(font_manager.get_font(font_manager.findfont("Arial")).family_name != "Arial",
                                 reason="the panels are set in Arial, which is not installed")


def percent(slope):
    return 100 * (np.exp(np.asarray(slope, dtype=float)) - 1)


def vertical_lines(ax):
    """x of the vertical lines that mark a slope (from below 0% to 100%), in drawing order."""
    return [segment[0, 0] for segment in drawn_values(ax) if len(segment) == 2 and tuple(segment[:, 1]) == (-0.03, 1.0)]


def curve_x(ax):
    return np.asarray(ax.lines[0].get_xdata(), dtype=float)


def error_bars(ax):
    """x of the vertical segments of the error bars, sorted."""
    return sorted(segment[0, 0] for segment in drawn_values(ax)
                  if len(segment) == 2 and segment[0, 0] == segment[1, 0] and tuple(segment[:, 1]) != (-0.03, 1.0))


def test_slope_axis_in_percent_per_core_converts_the_curve_and_every_line(power):
    curve, marks = bef.power_inputs(tma_tables(), power)
    slopes = np.array(MULTIPLES) * LARGEST
    with matplotlib.rc_context(bef.RC):
        _, log_ax = plt.subplots(figsize=(62 / MM, 54 / MM))
        log_data = bef.panel_14g(log_ax, curve, marks)
        _, ax = plt.subplots(figsize=(62 / MM, 54 / MM))
        data = bef.panel_14g(ax, curve, marks, percent=True)
    pd.testing.assert_frame_equal(data, log_data)
    # default axis: the slope on the log scale in units of 0.01, as the supplementary panel draws it
    assert log_ax.get_xlabel() == LOG_LABEL
    np.testing.assert_array_equal(curve_x(log_ax), slopes * 1e2)
    np.testing.assert_array_equal(vertical_lines(log_ax), [marks[k] * 1e2 for k in ("tma", "median", "largest", "mde")])
    # percent axis: 100 (exp(slope) - 1) for the simulated slopes, the error bars and the four marked slopes
    assert ax.get_xlabel() == PERCENT_LABEL == bef.POWER_PERCENT_LABEL
    np.testing.assert_allclose(curve_x(ax), percent(slopes), rtol=1e-12)
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), log_ax.lines[0].get_ydata())
    np.testing.assert_allclose(vertical_lines(ax), percent([marks[k] for k in ("tma", "median", "largest", "mde")]), rtol=1e-12)
    np.testing.assert_allclose(error_bars(ax), percent(slopes), rtol=1e-12)
    np.testing.assert_array_equal(error_bars(log_ax), slopes * 1e2)
    # 0.049 on the log scale is 5.02 percent per core, not 4.9
    assert curve_x(ax)[-1] == pytest.approx(5.0220, abs=1e-4) and curve_x(log_ax)[-1] == pytest.approx(4.9)
    assert ax.get_xlim() == pytest.approx((-0.06, percent(slopes[-1]) * 1.03))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [t.get_text() for t in log_ax.get_legend().get_texts()] == KEY_ORDER
    plt.close("all")


@needs_arial
def test_percent_panel_has_the_printed_size_and_the_key_of_the_supplementary_panel(power):
    curve, marks = bef.power_inputs(tma_tables(), power)
    with matplotlib.rc_context(bef.PANEL_RC):
        fig, data, lines = bef.power_percent_panel(curve, marks)
        assert bef.panel_problems(fig, "5c") == []
        ax = fig.axes[0]
        np.testing.assert_allclose(fig.get_size_inches() * MM, [52, 46])
        # the key: the entries of the supplementary panel, in its order and its two columns, under the x-axis label
        assert ax.get_legend() is None and len(fig.legends) == 1
        key = fig.legends[0]
        assert [t.get_text() for t in key.get_texts()] == KEY_ORDER and key._ncols == 2
        assert {t.get_fontsize() for t in key.get_texts()} == {6.0}
        text_boxes = boxes_mm(fig, key.get_texts())
        left_column, right_column = text_boxes[:2], text_boxes[2:]
        assert left_column[0][0] == pytest.approx(left_column[1][0], abs=0.05) and right_column[0][0] == pytest.approx(right_column[1][0], abs=0.05)
        assert left_column[0][0] < right_column[0][0] and left_column[0][1] > left_column[1][1]
        key_box, label_box, axes_box = boxes_mm(fig, [key, ax.xaxis.label, ax])
        assert 0.5 <= key_box[1] and key_box[3] < label_box[1] and key_box[0] >= 1.0 and key_box[2] <= 52 - 1.0
        # the x-axis label lies 1 mm or more inside the page
        assert ax.get_xlabel() == PERCENT_LABEL and ax.xaxis.label.get_fontsize() == 7.0
        assert label_box[0] >= 1.0 and label_box[2] <= 52 - 1.0 and label_box[3] < axes_box[1]
        assert ax.get_ylabel() == "Detection rate of\nthe drift test"
        assert ax.get_ylim() == (-0.03, 1.03) and list(ax.get_xticks()) == [0, 1, 2, 3, 4, 5]
        assert min(t.get_fontsize() for t in bef.drawn_texts(fig)) >= 5.6
    np.testing.assert_allclose(curve_x(ax), percent(np.array(MULTIPLES) * LARGEST), rtol=1e-12)
    np.testing.assert_allclose(vertical_lines(ax), percent([marks[k] for k in ("tma", "median", "largest", "mde")]), rtol=1e-12)
    assert ax.lines[0].get_linewidth() == 1.0
    # Source Data: the values of the supplementary panel, with the slope in percent per core beside the slope
    assert list(data.columns[:2]) == ["slope", "slope_pct_per_core"] and len(data) == 12
    np.testing.assert_allclose(data["slope_pct_per_core"], percent(data["slope"]), rtol=1e-12)
    assert list(lines["mark"]) == ["tma", "median", "largest", "mde"]
    np.testing.assert_allclose(lines["slope_per_core"], [0.00054, MEDIAN, LARGEST, 0.0359])
    np.testing.assert_allclose(lines["slope_pct_per_core"], percent(lines["slope_per_core"]), rtol=1e-12)
    assert lines["slope_pct_per_core"].iloc[3] == pytest.approx(3.6552, abs=1e-4)
    plt.close("all")


@needs_arial
def test_percent_panel_files(tmp_path, power):
    w = writer(tmp_path)
    bef.main_panels(w, ["5c"], None, tma=tma_tables(), power=power)
    folder = tmp_path / "out"
    assert sorted(p.name for p in folder.iterdir()) == ["figure5c.pdf", "figure5c.png", "figure5c.svg", "figure5c_source_data.csv",
                                                         "figure5c_source_data_marks.csv"]
    svg = (folder / "figure5c.svg").read_text(encoding="utf-8")
    width, height = (float(v) for v in re.search(r'<svg[^>]*?width="([\d.]+)pt"[^>]*?height="([\d.]+)pt"', svg, re.S).groups())
    assert width == pytest.approx(52 / MM * 72, abs=0.01) and height == pytest.approx(46 / MM * 72, abs=0.01)
    sizes = [float(v) for v in re.findall(r'font-size="([\d.]+)px"', svg)]
    assert sizes and min(sizes) >= 5.6 and max(sizes) <= 7.5
    written = re.findall(r"<text[^>]*>([^<]+)", svg)
    assert set(KEY_ORDER) <= set(written) and PERCENT_LABEL in written and "×10" not in "".join(written)
    assert set(re.findall(r'font-family="([^"]+)"', svg)) == {"Arial"} and "<image" not in svg
    marks = pd.read_csv(folder / "figure5c_source_data_marks.csv")
    assert list(marks.columns) == ["mark", "slope_per_core", "slope_pct_per_core"]
    for name in ("figure5c.svg", "figure5c_source_data.csv", "figure5c_source_data_marks.csv"):
        assert TMA_RUN not in (folder / name).read_text(encoding="utf-8")
    plt.close("all")


def test_panels_need_their_inputs(tmp_path, power):
    w = writer(tmp_path)
    with pytest.raises(SystemExit, match="panel 5c needs --tma-tables and --power"):
        bef.main_panels(w, ["5c"], None, tma=tma_tables())
    with pytest.raises(SystemExit, match="panel 5b needs --tma-tables"):
        bef.main_panels(w, ["5b"], None, tma=tma_tables(), power=power)
    plt.close("all")


def test_option_draws_the_panels_at_their_printed_size(monkeypatch, tmp_path, table_folders, power):
    common = ["--tables", table_folders["benchmark"], "--tma-tables", table_folders["with_tma"], "--power", power,
              "--out", str(tmp_path / "out"), "--only", "panels"]
    (name, args, kwargs), = run_main(monkeypatch, common + ["--panels", "2b", "5c"])
    assert name == "main_panels" and args[1] == ["2b", "5c"] and set(args[2]) == {"batch_effect_summary", "random_intercepts", "fov_drift"}
    assert kwargs["power"] == power and kwargs["tma_intercepts"] is None and set(kwargs["tma"]["batch_effect_summary"]["run"]) == {bef.TMA_LABEL}
    (name, args, kwargs), = run_main(monkeypatch, ["--tables", table_folders["benchmark"], "--out", str(tmp_path / "out"), "--only", "panels",
                                                    "--panels", "2j", "2k"])
    assert args[1] == ["2j", "2k"] and kwargs == dict(tma=None, tma_intercepts=None, power=None)
    # every panel by default
    monkeypatch.setattr(bef, "read_tma_intercepts", lambda folder, runs: "intercepts of the TMA")
    (name, args, kwargs), = run_main(monkeypatch, common)
    assert args[1] == ["2b", "2e", "2h", "2c", "2f", "2i", "2j", "2k", "5b", "5c"] == list(bef.PANEL_MM)
    assert kwargs["tma_intercepts"] == "intercepts of the TMA"
