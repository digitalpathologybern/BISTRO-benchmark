"""Tests of panel_canvas.py: placement in millimetres, the checks before a panel is written and its files.

In process, on synthetic figures, without network:
    python -m pytest -p no:cacheprovider figures/tests/test_panel_canvas.py
The tests that write a panel need Arial and are skipped where it is not installed.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel_canvas as pc

needs_arial = pytest.mark.skipif(not pc.arial_installed(), reason="Arial is not installed")


@pytest.fixture(autouse=True)
def default_style():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        yield
        plt.close("all")


def one_plot(size=(60.0, 44.0), margins=(13.5, 3.0, 8.5, 1.5)):
    left, right, bottom, top = margins
    fig = plt.figure(figsize=(size[0] * pc.MM, size[1] * pc.MM))
    ax = fig.add_axes((0, 0, 1, 1))
    pc.place(fig, ax, left, bottom, size[0] - left - right, size[1] - bottom - top)
    return fig, ax


def test_place_puts_the_axes_at_the_margins():
    fig, ax = one_plot()
    assert pc.canvas_mm(fig) == pytest.approx((60.0, 44.0))
    box = ax.get_position()
    assert box.x0 * 60.0 == pytest.approx(13.5)
    assert (1 - box.x1) * 60.0 == pytest.approx(3.0)
    assert box.y0 * 44.0 == pytest.approx(8.5)
    assert (1 - box.y1) * 44.0 == pytest.approx(1.5)
    pc.set_canvas(fig, (80.0, 50.0))
    assert pc.canvas_mm(fig) == pytest.approx((80.0, 50.0))


def test_grid_boxes_fill_the_canvas_between_the_margins():
    size, margins, gaps = (140.0, 105.0), (20.5, 1.5, 9.5, 4.5), (1.5, 8.5)
    boxes = pc.grid_boxes(size, margins, 2, 5, gaps)
    assert len(boxes) == 2 and all(len(row) == 5 for row in boxes)
    widths = {round(box[2], 9) for row in boxes for box in row}
    heights = {round(box[3], 9) for row in boxes for box in row}
    assert len(widths) == 1 and len(heights) == 1
    first, last = boxes[0][0], boxes[1][4]
    assert first[0] == pytest.approx(margins[0])
    assert first[1] + first[3] == pytest.approx(size[1] - margins[3])
    assert last[0] + last[2] == pytest.approx(size[0] - margins[1])
    assert last[1] == pytest.approx(margins[2])
    assert boxes[0][1][0] - (boxes[0][0][0] + boxes[0][0][2]) == pytest.approx(gaps[0])
    assert boxes[0][0][1] - (boxes[1][0][1] + boxes[1][0][3]) == pytest.approx(gaps[1])


def test_key_over_data_and_place_key():
    fig, ax = one_plot()
    ax.fill_between([0, 0.6], 0.5, 1, label="area at the top left")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    key = ax.legend(loc="upper left", frameon=False)
    assert pc.key_over_data(fig, ax, key)
    key.remove()
    key = pc.place_key(fig, ax, ax.get_legend_handles_labels()[0], ("upper left", "lower right"))
    assert not pc.key_over_data(fig, ax, key)
    assert key.get_window_extent().y1 < ax.transData.transform((0, 0.5))[1]


def test_place_key_raises_the_upper_limit_of_a_linear_axis():
    fig, ax = one_plot()
    x = np.linspace(0, 1, 400)
    ax.fill_between(x, 0, 1, label="filled area")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    pc.place_key(fig, ax, ax.get_legend_handles_labels()[0], ("upper left",), fontsize=6)
    assert ax.get_ylim()[1] > 1.0


def test_kept_holds_the_figure_and_restores_the_function():
    class Module:
        @staticmethod
        def write(fig, name):
            raise AssertionError("the original function was called")

    original = Module.write
    with pc.kept(Module, "write") as (calls, keep):
        keep.result = "base"
        assert Module.write("figure", "name", dpi=300) == "base"
    assert calls == [("figure", ("name",), {"dpi": 300})]
    assert Module.write is original


def test_plain_ticks_on_a_logarithmic_axis():
    fig, ax = one_plot()
    ax.plot([1e-4, 1e3], [1e-4, 1e3])
    ax.set(xscale="log", yscale="log", xlim=(1e-4, 1e3), ylim=(1e-4, 1e3))
    pc.plain_ticks(ax)
    fig.canvas.draw()
    assert list(ax.get_xticks()) == pytest.approx([0.001, 0.1, 10.0, 1000.0])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0.001", "0.1", "10", "1000"]
    assert len(ax.xaxis.get_minorticklocs()) == 0


@needs_arial
def test_save_writes_three_files_of_the_canvas_size(tmp_path):
    with matplotlib.rc_context(pc.STYLE):
        fig, ax = one_plot()
        ax.plot([0, 1], [0, 1])
        ax.set(xlabel="Mean", ylabel="Variance")
        pc.y_label_below_corner(fig, ax)
        pc.save(fig, str(tmp_path / "panel"))
    for suffix in (".pdf", ".svg", ".png"):
        assert (tmp_path / f"panel{suffix}").stat().st_size > 0
    image = plt.imread(tmp_path / "panel.png")
    assert image.shape[1] == pytest.approx(60.0 / 25.4 * 300, abs=1)
    assert image.shape[0] == pytest.approx(44.0 / 25.4 * 300, abs=1)
    assert image[..., 3][:int(4.0 * 300 / 25.4), :int(4.5 * 300 / 25.4)].max() == 0
    svg = (tmp_path / "panel.svg").read_text()
    assert 'font-family="Arial"' in svg and "<image" not in svg


@needs_arial
def test_check_stops_on_a_text_that_is_too_large_and_on_a_raster_element():
    with matplotlib.rc_context(pc.STYLE):
        fig, ax = one_plot()
        ax.set_xlabel("Mean", fontsize=9)
        with pytest.raises(SystemExit, match="9 pt"):
            pc.check(fig, "panel")
        fig, ax = one_plot()
        ax.scatter([0.5], [0.5], rasterized=True)
        with pytest.raises(SystemExit, match="rasterized"):
            pc.check(fig, "panel")


@needs_arial
def test_save_stops_when_the_corner_is_not_empty(tmp_path):
    with matplotlib.rc_context(pc.STYLE):
        fig, ax = one_plot()
        fig.text(0.01, 0.99, "x", va="top", fontsize=6)
        with pytest.raises(SystemExit, match="corner"):
            pc.save(fig, str(tmp_path / "panel"))
