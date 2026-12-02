"""Tests of the labels of batch_effect_figures.py: the name of the slide above a panel and the slope printed
in the drift panels, in percent per FOV; and of the panels of Figures 2 and 5 drawn at their printed size
(--only panels): page size, place of the axes, text, vector marks and the checks that stop a run.

In process, on synthetic tables, without network:
    python -m pytest -p no:cacheprovider figures/test_batch_effect_figures.py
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
from matplotlib import font_manager  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_effect_figures as bef  # noqa: E402
from display_names import METHOD_KEYS, PLATFORMS, method_name, platform_of, slide_name  # noqa: E402

RUNS = ["CosMx-LiverCancer-1k", "Xenium-BreastCancer-300-S1R1", "MERFISH-Brain-1K"]


def intercepts(run, slope, n=120, noise=0.0, seed=0):
    """Random intercepts of one run on raw counts, as read_tables returns them: a line along the FOV index
    plus noise."""
    rng = np.random.default_rng(seed)
    index = np.arange(n)
    u = slope * (index - index.mean()) + rng.normal(0, noise, n)
    return pd.DataFrame(dict(run=run, slide=slide_name(run), platform=platform_of(run), layer="none", fov=index + 1,
                             random_intercept=u, n_cells=500))


def bic_rows(run):
    """Summary rows of one run for the eleven layers: three layers with a constant library size, two
    Pearson-residual layers and six fitted library-size layers."""
    rows = []
    for i, layer in enumerate(METHOD_KEYS):
        constant = layer in ("cpm", "cp10k", "cp100")
        residual = layer in ("scTransform", "spanorm-pearson")
        rows.append(dict(run=run, slide=slide_name(run), platform=platform_of(run), layer=layer, method=method_name(layer),
                         response_class="pearson_residual" if residual else "library_size",
                         fit_status="not_applicable_constant_library_size" if constant else "fitted",
                         delta_bic=np.nan if constant else 1000.0 * (i + 1), lrt_statistic=np.nan, lrt_pvalue=np.nan,
                         n_cells=60000, n_fov=120))
    return pd.DataFrame(rows)


def texts_of(artist):
    return [t.get_text() for t in artist.findobj(Text) if t.get_text()]


def printed_number(base):
    return float(base.replace("slope = ", "").replace("−", "-"))


# ---------------------------------------------------------------------------------------------
# Slope in the unit of the relative-bias axis
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("slope, base", [
    (-1.4e-3, "slope = −0.14"), (4.9e-3, "slope = 0.49"), (-4.1e-3, "slope = −0.41"), (9.7e-4, "slope = 0.097"),
    (-1.6e-4, "slope = −0.016"), (2.8e-5, "slope = 0.0028"), (-2.2e-5, "slope = −0.0022"), (1.6e-5, "slope = 0.0016"),
    (0.02, "slope = 2.0"), (0.1, "slope = 11"), (0.0, "slope = 0"),
])
def test_slope_is_a_plain_decimal_in_percent_per_fov(slope, base):
    assert bef.slope_parts(slope) == (base, "", "% per FOV")


def test_slope_percent_is_the_relative_change_per_fov():
    for slope in (-4.1e-3, -2.2e-5, 0.0, 1.6e-5, 4.9e-3, 0.3):
        assert bef.slope_percent(slope) == pytest.approx(100 * (np.exp(slope) - 1), rel=1e-9, abs=1e-15)
    # a slope of 0.001 on the natural-log scale is close to 0.1 percent per FOV, not equal to it
    assert bef.slope_percent(1e-3) == pytest.approx(0.10005, abs=1e-5)


def test_printed_slope_has_two_significant_digits():
    for slope in np.concatenate([np.geomspace(1.2e-5, 0.5, 60), -np.geomspace(1.2e-5, 0.5, 60)]):
        base, exponent, unit = bef.slope_parts(slope)
        assert exponent == "" and unit == "% per FOV"
        value, shown = bef.slope_percent(slope), printed_number(base)
        digits = re.sub(r"^0+", "", base.split("= ")[1].lstrip("−").replace(".", ""))
        assert len(digits.rstrip("0")) <= 2 and len(digits) >= 2
        assert abs(shown - value) <= 0.5 * 10 ** (np.floor(np.log10(abs(shown))) - 1) * (1 + 1e-9)


def test_exponent_only_below_one_thousandth_of_a_percent():
    assert bef.slope_parts(1e-5) == ("slope = 0.0010", "", "% per FOV")
    assert bef.slope_parts(9.96e-6) == ("slope = 0.0010", "", "% per FOV")
    assert bef.slope_parts(9.9e-6) == ("slope = 9.9 × 10", "−4", "% per FOV")
    assert bef.slope_parts(3e-7) == ("slope = 3.0 × 10", "−5", "% per FOV")
    assert bef.slope_parts(-4.2e-8) == ("slope = −4.2 × 10", "−6", "% per FOV")


def test_printed_slope_uses_the_minus_sign():
    for slope in (-4.1e-3, -2.2e-5, -4.2e-8):
        base, exponent, _ = bef.slope_parts(slope)
        assert "-" not in base + exponent and "−" in base


@pytest.mark.parametrize("adjusted, label", [(True, "P_adj"), (False, "P")])
def test_statistics_box_prints_slope_unit_and_p(adjusted, label):
    box, printed = bef.statistics_box(-1.4e-3, 0.0004, 6, "right", "upper right", adjusted=adjusted)
    assert printed == f"slope = −0.14% per FOV; {label} < 0.001"
    texts = texts_of(box)
    assert "slope = −0.14% per FOV" in texts and "P" in texts
    assert ("adj" in texts) == adjusted
    assert min(t.get_fontsize() for t in box.findobj(Text) if t.get_text()) >= 5


def test_statistics_box_keeps_the_unit_after_an_exponent():
    box, printed = bef.statistics_box(3e-7, 0.5, 5.5, "left", "upper left")
    assert printed == "slope = 3.0 × 10^−5% per FOV; P = 0.500"
    assert texts_of(box)[:3] == ["slope = 3.0 × 10", "−5", "% per FOV"]
    assert min(t.get_fontsize() for t in box.findobj(Text) if t.get_text()) >= 5


@pytest.mark.parametrize("run, slope, small", [(RUNS[0], -1.4e-3, False), (RUNS[1], 2.3e-3, False), (RUNS[2], 1.6e-5, True)])
def test_drift_panel_prints_the_slope_of_its_fit_in_the_axis_unit(run, slope, small):
    with matplotlib.rc_context(bef.RC):
        fig = plt.figure(figsize=(49 * bef.MM, 45 * bef.MM))
        ax = fig.add_axes([0.25, 0.21, 0.71, 0.66])
        sub = intercepts(run, slope, noise=0.05, seed=3)
        points, row = bef.draw_drift(ax, sub, small=small, q=0.01)
        # the Source Data keep the slope on the log scale and hold the printed value in percent per FOV
        keys = list(row)
        assert keys.index("slope_pct_per_fov") == keys.index("slope_per_fov") + 1
        least_squares = np.polyfit(np.arange(len(sub), dtype=float), sub["random_intercept"].to_numpy(), 1)[0]
        assert row["slope_per_fov"] == pytest.approx(least_squares, rel=1e-8)
        assert row["slope_pct_per_fov"] == pytest.approx(100 * np.expm1(row["slope_per_fov"]), rel=1e-12)
        base, exponent, unit = bef.slope_parts(row["slope_per_fov"])
        assert exponent == "" and row["printed_in_panel"] == f"{base}{unit}; P_adj = 0.010"
        assert printed_number(base) == pytest.approx(row["slope_pct_per_fov"], rel=0.05)
        assert f"{base}% per FOV" in texts_of(ax)
        # the y axis is labelled in percent: a tick p sits at log(1 + p / 100)
        for position, label in zip(ax.get_yticks(), ax.get_yticklabels()):
            percent = float(label.get_text().replace("−", "-"))
            assert position == pytest.approx(np.log1p(percent / 100), abs=1e-12)
        assert list(points["relative_bias_pct"]) == pytest.approx(list(100 * np.expm1(points["random_intercept"])))
        plt.close(fig)


def test_statistics_box_covers_no_point_and_no_line():
    for slope, noise, seed in ((-1.4e-3, 0.25, 1), (2.3e-3, 0.25, 2), (1.6e-5, 0.15, 3), (0.0, 0.3, 4)):
        with matplotlib.rc_context(bef.RC):
            fig = plt.figure(figsize=(49 * bef.MM, 45 * bef.MM))
            ax = fig.add_axes([0.25, 0.21, 0.71, 0.66])
            sub = intercepts(RUNS[0], slope, n=300, noise=noise, seed=seed)
            bef.draw_drift(ax, sub, q=0.2)
            renderer = fig.canvas.get_renderer()
            box = ax.artists[0].get_window_extent(renderer)
            (x0, y0), (x1, y1) = ax.transData.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
            _, x, y, grid, line, lo, hi, _ = bef.drift_fit(sub)
            assert not np.any((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
            inside = (grid >= x0) & (grid <= x1)
            assert not np.any((hi[inside] >= y0) & (lo[inside] <= y1))
            assert not (y0 <= 0 <= y1)
            axes_box = ax.get_window_extent(renderer)
            assert box.x0 >= axes_box.x0 and box.x1 <= axes_box.x1 and box.y1 <= axes_box.y1
            plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Name of the slide above a panel
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("run", RUNS)
def test_facet_label_is_the_slide_name_alone(run):
    fig, ax = plt.subplots(figsize=(2, 2))
    before = len(ax.patches)
    bef.facet_label(ax, run, fontsize=7)
    assert [t.get_text() for t in ax.texts] == [slide_name(run)]
    label = ax.texts[0]
    assert label.get_bbox_patch() is None and len(ax.patches) == before
    assert not set(texts_of(fig)) & set(PLATFORMS)
    renderer = fig.canvas.get_renderer()
    extent, axes_box = label.get_window_extent(renderer), ax.get_window_extent(renderer)
    # left-aligned at the left end of the axes, above them
    assert extent.x0 == pytest.approx(axes_box.x0, abs=0.5)
    assert extent.y0 > axes_box.y1
    plt.close(fig)


def test_drift_panel_carries_no_platform_name():
    with matplotlib.rc_context(bef.RC):
        fig = plt.figure(figsize=(49 * bef.MM, 45 * bef.MM))
        ax = fig.add_axes([0.25, 0.21, 0.71, 0.66])
        bef.draw_drift(ax, intercepts(RUNS[2], 1.6e-5, noise=0.1), q=0.01)
        bef.facet_label(ax, RUNS[2], fontsize=7)
        assert not set(texts_of(fig)) & set(PLATFORMS)
        assert slide_name(RUNS[2]) in texts_of(fig)
        plt.close(fig)


def test_slide_name_of_a_delta_bic_panel_starts_at_the_method_labels():
    with matplotlib.rc_context({**bef.RC, "ytick.labelsize": 5.2}):
        fig = plt.figure(figsize=(45 * bef.MM, 36 * bef.MM))
        ax = fig.add_axes([0.42, 0.15, 0.55, 0.72])
        data = bef.draw_bic(ax, bic_rows(RUNS[1]), small=True)
        bef.facet_label(ax, RUNS[1], fontsize=6.5, offset=2.0, x=bef.label_column_start(ax))
        renderer = fig.canvas.get_renderer()
        name = [t for t in ax.texts if t.get_text() == slide_name(RUNS[1])]
        assert len(name) == 1
        labels_left = min(t.get_window_extent(renderer).x0 for t in ax.get_yticklabels() if t.get_text())
        assert name[0].get_window_extent(renderer).x0 == pytest.approx(labels_left, abs=0.5)
        assert not set(texts_of(fig)) & set(PLATFORMS)
        assert list(data["method"]) == [t.get_text() for t in ax.get_yticklabels()] and len(data) == len(METHOD_KEYS)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Panels at their printed size (--only panels)
# ---------------------------------------------------------------------------------------------
MM = 25.4
FIGURE2_PANELS = ["2b", "2c", "2e", "2f", "2h", "2i", "2j", "2k"]
needs_arial = pytest.mark.skipif(font_manager.get_font(font_manager.findfont("Arial")).family_name != "Arial",
                                 reason="the panels are set in Arial, which is not installed")


def benchmark_tables():
    """Tables of the three example slides as read_tables returns them; the last slide has 2,000 FOVs."""
    summary = pd.concat([bic_rows(run) for run in RUNS], ignore_index=True)
    summary["run_order"] = summary["run"].map({run: i for i, run in enumerate(RUNS)})
    summary["bic_no_fov"], summary["bic_melm"] = 5e5, 5e5 - summary["delta_bic"]
    raw = pd.concat([intercepts(RUNS[0], -1.4e-3, n=380, noise=0.25, seed=1), intercepts(RUNS[1], 2.3e-3, n=90, noise=0.2, seed=2),
                     intercepts(RUNS[2], 1.6e-5, n=2000, noise=0.1, seed=3)], ignore_index=True)
    fits = [bef.drift_fit(raw[raw["run"] == run])[-1] for run in RUNS]
    drift = pd.DataFrame(dict(
        run=RUNS, slide=[slide_name(run) for run in RUNS], platform=[platform_of(run) for run in RUNS], layer="none",
        n_fovs=[f["n_fov"] for f in fits], slope_intercept_vs_index=[f["slope_per_fov"] for f in fits],
        bias_shift_pct=[100 * np.expm1((f["n_fov"] - 1) * abs(f["slope_per_fov"])) for f in fits],
        p_intercept_vs_index=[f["p_unadjusted"] for f in fits],
        drift_q_bh=stats.false_discovery_control([f["p_unadjusted"] for f in fits], method="bh")))
    return {"batch_effect_summary": summary, "random_intercepts": raw, "fov_drift": drift}


def core_intercepts(slope=-5.4e-4, n=107, seed=5):
    """Raw-count intercepts of the TMA as read_tma_intercepts returns them: one row per core."""
    rng = np.random.default_rng(seed)
    rank = np.arange(n)
    return pd.DataFrame(dict(run=bef.TMA_LABEL, slide=bef.TMA_LABEL, platform="CosMx", layer="none", fov=1000 + 7 * rng.permutation(n),
                             random_intercept=slope * (rank - rank.mean()) + rng.normal(0, 0.6, n), n_cells=900,
                             fov_index=np.nan)).sample(frac=1, random_state=seed)


def axes_box_mm(fig):
    """Left, top, right and bottom edge of the axes, in mm from the top-left corner of the page."""
    width, height = fig.get_size_inches() * MM
    box = fig.axes[0].get_position()
    return np.array([box.x0 * width, (1 - box.y1) * height, box.x1 * width, (1 - box.y0) * height])


@needs_arial
def test_panel_files_have_the_printed_size_and_form(tmp_path):
    w = bef.Writer(str(tmp_path), bef.load_save_figure(None))
    bef.main_panels(w, FIGURE2_PANELS + ["5b"], benchmark_tables(), tma_intercepts=core_intercepts())
    names = FIGURE2_PANELS + ["5b"]
    expected = {f"figure{n}{end}" for n in names for end in (".svg", ".pdf", ".png", "_source_data.csv")}
    assert {p.name for p in tmp_path.iterdir()} == expected | {"figure2cfi_fit.csv", "figure5b_fit.csv"}
    for name in names:
        width, height = bef.PANEL_MM[name]
        svg = (tmp_path / f"figure{name}.svg").read_text(encoding="utf-8")
        page = [float(v) for v in re.search(r'<svg[^>]*?width="([\d.]+)pt"[^>]*?height="([\d.]+)pt"', svg, re.S).groups()]
        assert page == pytest.approx([width / MM * 72, height / MM * 72], abs=0.01)
        sizes = [float(v) for v in re.findall(r'font-size="([\d.]+)px"', svg)]
        assert sizes and min(sizes) >= 5.6 and max(sizes) <= 7.5
        assert set(re.findall(r'font-family="([^"]+)"', svg)) == {"Arial"}
        assert set(re.findall(r'font-weight="([^"]+)"', svg)) <= {"400", "normal"}
        # every mark is vector and nothing lies behind the panel
        assert "<image" not in svg and b"/Subtype /Image" not in (tmp_path / f"figure{name}.pdf").read_bytes()
        # no rectangle from the origin of the page spans its width
        spans = [float(v) for v in re.findall(r'<path d="M 0 [\d.]+\s*L ([\d.]+) [\d.]+\s*L [\d.]+ 0\s*L 0 0\s*z', svg)]
        assert all(span < page[0] - 1 for span in spans)
    fits = pd.read_csv(tmp_path / "figure2cfi_fit.csv")
    assert list(fits["panel"]) == ["c", "f", "i"] and list(fits["run"]) == RUNS
    assert all(text.endswith(tuple(f"P_adj {p}" for p in ("< 0.001", "= 0.001"))) or "P_adj = " in text for text in fits["printed_in_panel"])
    plt.close("all")


@needs_arial
def test_delta_bic_panels_share_the_axes_and_the_last_holds_the_key():
    summary = benchmark_tables()["batch_effect_summary"]
    with matplotlib.rc_context(bef.PANEL_RC):
        figs = {name: bef.bic_panel(name, bef.PANEL_KINDS[name][1], summary)[0] for name in ("2b", "2e", "2h")}
    boxes = {name: axes_box_mm(fig) for name, fig in figs.items()}
    np.testing.assert_allclose(boxes["2e"], boxes["2b"], atol=1e-6)
    np.testing.assert_allclose(boxes["2h"], boxes["2b"], atol=1e-6)
    sizes = {name: tuple(fig.get_size_inches() * MM) for name, fig in figs.items()}
    assert sizes["2b"] == pytest.approx((54, 43)) and sizes["2e"] == pytest.approx((54, 43)) and sizes["2h"] == pytest.approx((54, 47))
    assert not figs["2b"].legends and not figs["2e"].legends
    key, = figs["2h"].legends
    assert [t.get_text() for t in key.get_texts()] == ["no variability between FOVs"]
    with matplotlib.rc_context(bef.PANEL_RC):
        for name, fig in figs.items():
            assert bef.panel_problems(fig, name) == []
        fig = figs["2h"]
        renderer = fig.canvas.get_renderer()
        key_box, label_box = key.get_window_extent(renderer), fig.axes[0].xaxis.label.get_window_extent(renderer)
        assert key_box.y1 < label_box.y0 and key_box.y0 > 0
    plt.close("all")


@needs_arial
def test_drift_panels_share_the_axes_and_draw_every_point_as_vector():
    tables = benchmark_tables()
    q = bef.drift_q_by_run(tables)
    with matplotlib.rc_context(bef.PANEL_RC):
        drawn = {name: bef.drift_panel(name, bef.PANEL_KINDS[name][1], tables["random_intercepts"], q[bef.PANEL_KINDS[name][1]])
                 for name in ("2c", "2f", "2i")}
    boxes = [axes_box_mm(fig) for fig, _, _ in drawn.values()]
    np.testing.assert_allclose(boxes[1], boxes[0], atol=1e-6)
    np.testing.assert_allclose(boxes[2], boxes[0], atol=1e-6)
    for name, (fig, points, row) in drawn.items():
        assert tuple(fig.get_size_inches() * MM) == pytest.approx((52, 43))
        assert not any(artist.get_rasterized() for artist in fig.findobj())
        assert len(fig.axes[0].collections[0].get_offsets()) == len(points) == row["n_fov"]
        assert "adj" in texts_of(fig) and row["printed_in_panel"].split("; ")[1].startswith("P_adj")
        assert min(t.get_fontsize() for t in bef.drawn_texts(fig)) >= 5.6
        assert bef.panel_problems(fig, name) == []
    assert drawn["2i"][2]["n_fov"] == 2000
    plt.close("all")


def test_points_of_a_slide_with_many_fovs_are_one_raster_layer_unless_vector_is_set():
    sub = intercepts(RUNS[2], 1.6e-5, n=2000, noise=0.1, seed=3)
    for vector in (False, True):
        fig, ax = plt.subplots(figsize=(2, 2))
        bef.draw_drift(ax, sub, q=0.01, vector=vector)
        assert bool(ax.collections[0].get_rasterized()) is (not vector)
        plt.close(fig)


@needs_arial
def test_core_drift_panel_prints_the_slope_in_percent_per_fov_and_the_unadjusted_p():
    sub = core_intercepts()
    with matplotlib.rc_context(bef.PANEL_RC):
        fig, points, row = bef.core_drift_panel(sub)
    ax = fig.axes[0]
    assert tuple(fig.get_size_inches() * MM) == pytest.approx((52, 46))
    # the cores are ranked along the FOV number, from 1
    ordered = sub.sort_values("fov")["random_intercept"].to_numpy()
    assert list(points["fov_index"]) == list(range(1, 108))
    np.testing.assert_array_equal(points["core_intercept_u"], ordered)
    np.testing.assert_allclose(points["relative_bias_percent"], 100 * np.expm1(ordered))
    fit = stats.linregress(np.arange(1, 108, dtype=float), ordered)
    assert row["slope_per_core"] == pytest.approx(fit.slope, rel=1e-12) and row["p_value"] == pytest.approx(fit.pvalue, rel=1e-12)
    assert row["pearson_r"] == pytest.approx(fit.rvalue, rel=1e-12) and row["n_cores"] == 107
    assert row["slope_pct_per_core"] == pytest.approx(100 * (np.exp(fit.slope) - 1), rel=1e-9)
    base, exponent, unit = bef.slope_parts(fit.slope)
    assert exponent == "" and unit == "% per FOV"
    assert row["printed_in_panel"] == f"{base}% per FOV; {bef.p_text(fit.pvalue)}" and "P_adj" not in row["printed_in_panel"]
    assert printed_number(base) == pytest.approx(100 * (np.exp(fit.slope) - 1), rel=0.05)
    texts = texts_of(fig)
    assert f"{base}% per FOV" in texts and "P" in texts and bef.p_text(fit.pvalue)[2:] in texts and "adj" not in texts
    assert ax.get_xlabel() == "FOV index" and ax.get_ylabel() == "Core relative bias (%)"
    assert list(ax.get_xticks()) == [1, 30, 60, 90, 107]
    for position, label in zip(ax.get_yticks(), ax.get_yticklabels()):
        assert position == pytest.approx(np.log1p(float(label.get_text().replace("−", "-")) / 100), abs=1e-12)
    # the box of the slope and the P value covers no point and not the zero line
    with matplotlib.rc_context(bef.PANEL_RC):
        assert bef.panel_problems(fig, "5b") == []
        box = ax.artists[0].get_window_extent(fig.canvas.get_renderer())
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
    x, y = points["fov_index"].to_numpy(float), points["core_intercept_u"].to_numpy()
    assert not np.any((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)) and not (y0 <= 0 <= y1)
    plt.close("all")


@needs_arial
def test_panel_problems_name_each_departure():
    with matplotlib.rc_context(bef.PANEL_RC):
        fig, ax = bef.panel_axes("2k", bef.PANEL_MARGINS_MM["2k"])
        ax.plot([0, 1], [0, 1])
        assert bef.panel_problems(fig, "2k") == []
        additions = [
            (lambda: fig.text(0.5, 0.5, "small", fontsize=5), "'small' at 5 pt"),
            (lambda: fig.text(0.5, 0.6, "large", fontsize=8), "'large' at 8 pt"),
            (lambda: fig.text(0.5, 0.7, "heavy", fontsize=6, fontweight="bold"), "'heavy' in bold"),
            (lambda: fig.text(0.99, 0.5, "leaves the page", fontsize=6, ha="left"), "'leaves the page' outside the page"),
            (lambda: fig.text(0.01, 0.99, "a", fontsize=6, va="top"), "ink in the top-left 4.5 by 4 mm of the page"),
            (lambda: ax.scatter([0.5], [0.5], rasterized=True), "raster layer"),
        ]
        for add, problem in additions:
            artist = add()
            assert problem in bef.panel_problems(fig, "2k")
            artist.remove()
        assert bef.panel_problems(fig, "2k") == []
        ax.patch.set_visible(True)
        ax.patch.set_facecolor("white")
        assert bef.panel_problems(fig, "2k") == ["page or axes background"]
        with pytest.raises(SystemExit, match="panel 2k: page or axes background"):
            bef.check_panel(fig, "2k")
        ax.patch.set_visible(False)
        assert "page of 78.00 by 50.00 mm, not 52 by 46 mm" in bef.panel_problems(fig, "5b")
    plt.close("all")


@needs_arial
def test_axis_labels_sit_at_a_fixed_distance_from_the_page_edges():
    tables = benchmark_tables()
    q = bef.drift_q_by_run(tables)
    with matplotlib.rc_context(bef.PANEL_RC):
        figs = [bef.drift_panel(name, bef.PANEL_KINDS[name][1], tables["random_intercepts"], q[bef.PANEL_KINDS[name][1]])[0]
                for name in ("2c", "2f", "2i")]
        centres = []
        for fig in figs:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            y_label, x_label = (label.get_window_extent(renderer) for label in (fig.axes[0].yaxis.label, fig.axes[0].xaxis.label))
            centres.append(((y_label.x0 + y_label.x1) / 2 / fig.dpi * MM, (x_label.y0 + x_label.y1) / 2 / fig.dpi * MM))
    np.testing.assert_allclose(centres, [(2.0, 1.9)] * 3, atol=0.15)
    plt.close("all")


def test_tma_intercepts_keep_the_columns_of_the_drift_panel(tmp_path):
    rows = pd.concat([intercepts(RUNS[0], 1e-3, n=5).drop(columns=["slide", "platform"]).assign(dataset="public", shrinkage=0.9),
                      pd.DataFrame(dict(run="private-run", layer=["none", "none", "scTransform"], fov=[3, 1, 1],
                                        random_intercept=[0.2, -0.1, 0.0], n_cells=10, dataset="private-run", shrinkage=[0.8, 0.7, 0.7],
                                        technology="CosMx"))], ignore_index=True)
    rows.to_csv(tmp_path / "random_intercepts.csv", index=False)
    table = bef.read_tma_intercepts(str(tmp_path), [dict(run=RUNS[0])])
    assert list(table.columns) == ["run", "layer", "fov", "random_intercept", "n_cells", "platform", "slide"]
    assert len(table) == 2 and set(table["run"]) == {bef.TMA_LABEL} == set(table["slide"]) and set(table["layer"]) == {"none"}
    assert sorted(table["fov"]) == [1, 3] and "private-run" not in table.to_csv()
    with pytest.raises(SystemExit, match="expected one run outside datasets.csv in random_intercepts.csv"):
        bef.read_tma_intercepts(str(tmp_path), [dict(run=RUNS[0]), dict(run="private-run")])
