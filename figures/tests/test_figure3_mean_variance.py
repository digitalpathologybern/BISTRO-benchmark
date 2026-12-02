"""Tests of figure3_mean_variance.py (Figure 3, panels a to d) on synthetic per-gene statistics. The trends
are LOWESS (locally weighted scatterplot smoothing) curves.

In process, without network:
    python -m pytest -p no:cacheprovider figures/tests/test_figure3_mean_variance.py
The tests that draw a panel need Arial and are skipped where it is not installed.
"""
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
import figure3_mean_variance as mv
import panel_canvas as pc

needs_arial = pytest.mark.skipif(not pc.arial_installed(), reason="Arial is not installed")


@pytest.fixture(autouse=True)
def default_style():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        yield
        plt.close("all")


def statistics(members, column, seed, alpha=0.5, n_genes=300):
    """Per-gene mean and variance of a negative binomial with overdispersion alpha; every member covers its
    own range of means: (name, lowest mean, highest mean)."""
    rng = np.random.default_rng(seed)
    frames = []
    for name, lo, hi in members:
        mean = np.geomspace(lo, hi, n_genes)
        variance = (mean + alpha * mean ** 2) * rng.uniform(0.95, 1.05, n_genes)
        frames.append(pd.DataFrame({column: name, "mean": mean, "variance": variance}))
    return pd.concat(frames, ignore_index=True)


def test_group_curves_keep_each_curve_inside_its_own_range():
    table = statistics([("narrow", 0.1, 1.0), ("wide", 0.01, 10.0)], "dataset", seed=1, alpha=0.0)
    grid, curves, members = mv.group_curves(table, "dataset", raw=True)
    assert members == ["narrow", "wide"]
    assert len(grid) == mv.GRID_POINTS and curves.shape == (2, mv.GRID_POINTS)
    assert grid[0] == pytest.approx(0.01) and grid[-1] == pytest.approx(10.0)
    narrow, wide = curves
    assert np.isfinite(wide).all()
    inside = (grid >= 0.1) & (grid <= 1.0)
    assert np.isfinite(narrow[inside]).all() and np.isnan(narrow[~inside]).all()
    np.testing.assert_allclose(wide, grid, rtol=0.05)


def test_group_curves_on_the_linear_scale_use_a_linear_grid():
    table = statistics([("one", 0.5, 4.0), ("two", 1.0, 6.0)], "dataset", seed=2)
    grid, curves, _ = mv.group_curves(table, "dataset", raw=False)
    np.testing.assert_allclose(np.diff(grid), (6.0 - 0.5) / (mv.GRID_POINTS - 1))
    assert np.isnan(curves[1][grid < 1.0]).all() and np.isnan(curves[0][grid > 4.0]).all()


def test_genes_without_expression_do_not_enter():
    table = statistics([("one", 0.1, 5.0)], "dataset", seed=3)
    extra = pd.DataFrame({"dataset": "one", "mean": [0.0, 2.0], "variance": [0.0, 0.0]})
    with_zeros = pd.concat([table, extra], ignore_index=True)
    np.testing.assert_array_equal(mv.group_curves(table, "dataset", True)[1],
                                  mv.group_curves(with_zeros, "dataset", True)[1])


def test_summary_is_the_median_of_the_curves_that_reach_a_point():
    curves = np.array([[1.0, 2.0, np.nan], [3.0, np.nan, np.nan], [5.0, 6.0, 9.0]])
    median, lower, upper = mv.summarize(curves)
    np.testing.assert_allclose(median, [3.0, 4.0, 9.0])
    np.testing.assert_allclose(lower, [1.1, 2.1, 9.0])
    np.testing.assert_allclose(upper, [4.9, 5.9, 9.0])
    table = mv.curve_table(np.array([0.1, 1.0, 10.0]), curves, ["a", "b", "c"])
    assert list(table.columns) == ["a", "b", "c", "mean", "summary_of_curves", "percentile_low", "percentile_high"]
    np.testing.assert_allclose(table["summary_of_curves"], median)


def test_nb_alpha_recovers_the_overdispersion():
    mean = np.geomspace(0.01, 50, 400)
    assert mv.nb_alpha(mean, mean + 0.8 * mean ** 2) == pytest.approx(0.8, rel=1e-3)
    assert np.isnan(mv.nb_alpha(mean[:30], mean[:30]))


@needs_arial
def test_scrnaseq_panels_write_the_files_and_the_curves(tmp_path):
    members = [(f"dataset_{k}", 0.01 * (k + 1), 20.0 / (k + 1)) for k in range(5)]
    counts = statistics(members, "dataset", seed=4, alpha=1.5)
    logged = statistics(members, "dataset", seed=5, alpha=0.1)
    rows = mv.draw_scrnaseq("a", counts, str(tmp_path)) + mv.draw_scrnaseq("c", logged, str(tmp_path))
    assert [(r["panel"], r["quantity"], r["value"]) for r in rows] == [
        ("a", "nb_alpha_reference", mv.NB_ALPHA_SCRNASEQ), ("a", "scrnaseq_datasets", 5),
        ("c", "scrnaseq_datasets", 5)]
    for panel in "ac":
        for suffix in (".pdf", ".svg", ".png"):
            assert (tmp_path / f"figure3{panel}{suffix}").stat().st_size > 0
        image = plt.imread(tmp_path / f"figure3{panel}.png")
        assert image.shape[0] == pytest.approx(44.0 / 25.4 * 300, abs=1)
        assert image.shape[1] == pytest.approx(60.0 / 25.4 * 300, abs=1)
        curves = pd.read_csv(tmp_path / f"figure3{panel}_curves_scRNA-seq.csv")
        assert list(curves.columns[:5]) == [name for name, _, _ in members]
        assert len(curves) == mv.GRID_POINTS
    svg = (tmp_path / "figure3a.svg").read_text()
    assert "Median LOWESS" in svg and "Negative binomial" in svg
    assert "Negative binomial" not in (tmp_path / "figure3c.svg").read_text()


@needs_arial
def test_spatial_panels_draw_one_group_per_platform(tmp_path):
    runs = [run for platform in names.PLATFORMS for run in names.RUNS if names.platform_of(run) == platform][::4]
    members = [(run, 0.01 * (k + 1), 30.0 / (k + 1)) for k, run in enumerate(runs)]
    raw = statistics(members, "run", seed=6, alpha=2.0)
    rows = mv.draw_spatial("b", raw, str(tmp_path)) + mv.draw_spatial("d", statistics(members, "run", 7, 0.05), str(tmp_path))
    by_quantity = {(r["panel"], r["quantity"]): r for r in rows}
    assert by_quantity["b", "nb_alpha_median_over_slides"]["value"] == pytest.approx(2.0, rel=0.05)
    assert by_quantity["b", "nb_alpha_median_over_slides"]["n_slides"] == len(runs)
    assert ("d", "nb_alpha_median_over_slides") not in by_quantity
    for platform in names.PLATFORMS:
        expected = [names.slide_name(run) for run in sorted(runs) if names.platform_of(run) == platform]
        assert by_quantity["b", f"slides_{platform}"]["value"] == len(expected)
        for panel in "bd":
            curves = pd.read_csv(tmp_path / f"figure3{panel}_curves_{platform}.csv")
            assert list(curves.columns[:len(expected)]) == expected
    for panel in "bd":
        assert (tmp_path / f"figure3{panel}.pdf").stat().st_size > 0
        text = (tmp_path / f"figure3{panel}.svg").read_text()
        assert all(platform in text for platform in names.PLATFORMS)
