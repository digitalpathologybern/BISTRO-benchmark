"""Tests of panel M drawn alone on a page of fixed size (figure2MN.py, --m-size-mm): the page size of the
three files, the place of the axes, the text sizes, the empty corner, the drawn values and the Source Data.

In process, on a synthetic table, without network:
    python -m pytest -p no:cacheprovider figures/test_figure2MN.py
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure2MN as fig2  # noqa: E402

WIDTH, HEIGHT = 62.0, 50.0


def table():
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "condition": ["raw"] * 40 + ["degraded"] * 50,
        "estimated_total_degradation": np.concatenate([rng.normal(0, 0.001, 40), rng.normal(-0.11, 0.012, 50)]),
    })


@pytest.fixture()
def page():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        matplotlib.rcParams.update(fig2.RC)
        matplotlib.rcParams.update(fig2.PAGE_RC)
        matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]      # machines without Arial
        sims = table()
        fig, ax = fig2.page_panel_m(sims, WIDTH, HEIGHT)
        yield fig, ax, sims
        plt.close(fig)


def test_page_and_axes_place(page):
    fig, ax, _ = page
    assert fig.get_figwidth() * 25.4 == pytest.approx(WIDTH)
    assert fig.get_figheight() * 25.4 == pytest.approx(HEIGHT)
    box = ax.get_position()
    m = fig2.PAGE_MARGINS
    assert box.x0 * WIDTH == pytest.approx(m["left"])
    assert (1 - box.x1) * WIDTH == pytest.approx(m["right"])
    assert box.y0 * HEIGHT == pytest.approx(m["bottom"])
    assert (1 - box.y1) * HEIGHT == pytest.approx(m["top"])
    assert not fig.patch.get_visible() and not ax.patch.get_visible()


def test_text_sizes_and_corner(page):
    fig, ax, _ = page
    sizes = {text.get_fontsize() for text in fig.findobj(matplotlib.text.Text) if text.get_text().strip()}
    assert sizes == {6.0, 7.0}
    assert ax.yaxis.label.get_fontsize() == 7
    assert ax.get_title() == "" and not fig.texts
    for text, x0, y0, x1, y1 in fig2.text_boxes(fig):
        assert x0 >= 0 and y0 >= 0 and x1 <= WIDTH and y1 <= HEIGHT, text
        assert not (x0 < fig2.PAGE_CORNER[0] and y0 < fig2.PAGE_CORNER[1]), text
    assert ax.spines["left"].get_linewidth() == 0.5 and ax.spines["bottom"].get_linewidth() == 0.5


def test_drawn_values(page):
    _, ax, sims = page
    groups = [sims.loc[sims["condition"] == c, "estimated_total_degradation"].to_numpy() for c in ("raw", "degraded")]
    dots = [c.get_offsets() for c in ax.collections]
    assert [len(d) for d in dots] == [40, 50]
    for position, (values, drawn) in enumerate(zip(groups, dots)):
        assert np.allclose(np.asarray(drawn[:, 1], dtype=float), values)
        assert np.all(np.abs(np.asarray(drawn[:, 0], dtype=float) - position) <= 0.17)
    medians = sorted(line.get_ydata()[0] for line in ax.lines if line.get_color() == "white")
    assert medians == pytest.approx(sorted(np.median(v) for v in groups))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["No degradation", "Degradation"]
    assert fig2.GROUND_TRUTH in [line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == "--"]


def test_command_writes_only_the_panel(tmp_path, monkeypatch):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    table().to_csv(source / "figure2M_source_data.csv", index=False)
    monkeypatch.setitem(fig2.PAGE_RC, "font.sans-serif", ["Arial", "DejaVu Sans"])
    monkeypatch.setattr(sys, "argv", ["figure2MN.py", "--source", str(source), "--out", str(out),
                                      "--m-size-mm", str(WIDTH), str(HEIGHT)])
    with matplotlib.rc_context():
        fig2.main()
    assert sorted(os.listdir(out)) == ["figure2m.pdf", "figure2m.png", "figure2m.svg", "figure2m_source_data.csv"]
    pd.testing.assert_frame_equal(pd.read_csv(out / "figure2m_source_data.csv"), table())
    svg = (out / "figure2m.svg").read_text()
    width, height = re.search(r'<svg[^>]*?width="([\d.]+)pt" height="([\d.]+)pt"', svg, re.S).groups()
    assert float(width) / 72 * 25.4 == pytest.approx(WIDTH, abs=0.01)
    assert float(height) / 72 * 25.4 == pytest.approx(HEIGHT, abs=0.01)
    assert "<image" not in svg and "<text" in svg
    box = re.search(rb"/MediaBox \[ ?([\d. ]+)\]", (out / "figure2m.pdf").read_bytes()).group(1).split()
    assert float(box[2]) / 72 * 25.4 == pytest.approx(WIDTH, abs=0.01)
    assert float(box[3]) / 72 * 25.4 == pytest.approx(HEIGHT, abs=0.01)
    from matplotlib.image import imread
    pixels = imread(out / "figure2m.png")
    assert abs(pixels.shape[1] - WIDTH / 25.4 * 300) < 1 and abs(pixels.shape[0] - HEIGHT / 25.4 * 300) < 1
    assert pixels.shape[2] == 4 and pixels[0, 0, 3] == 0          # transparent page
