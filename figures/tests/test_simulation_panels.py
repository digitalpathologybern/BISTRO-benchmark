"""Tests of simulation_panels.py (Figure 2l and Figure 3f) on small simulated archives written by the test.

In process, without network:
    python -m pytest -p no:cacheprovider figures/tests/test_simulation_panels.py
The tests that draw a panel need Arial and are skipped where it is not installed.
"""
import os
import sys
from argparse import Namespace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

zarr = pytest.importorskip("zarr")
pytest.importorskip("anndata")
from anndata.experimental import write_elem  # noqa: E402
from scipy import sparse  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel_canvas as pc  # noqa: E402
import simulation_panels as sim  # noqa: E402

needs_arial = pytest.mark.skipif(not pc.arial_installed(), reason="Arial is not installed")
N_GENES, N_CELLS, N_SIMULATIONS = 40, 300, 3


@pytest.fixture(autouse=True)
def default_style():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        yield
        plt.close("all")


def write_archive(path, counts=None, cells=None):
    group = zarr.open_group(os.path.join(path, "tables", "filtered"), mode="w")
    if counts is not None:
        write_elem(group, "X", counts)
    if cells is not None:
        write_elem(group, "obs", cells)


def layout(seed=0, n=400, domains=("Immune", "Stroma", "Tumor")):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.uniform(0, 1500, n), "y": rng.uniform(0, 1000, n),
                         "cell_type": pd.Categorical(rng.choice(list(domains), n))},
                        index=[f"{k}_{k % 6}" for k in range(n)])


@pytest.fixture()
def simulations(tmp_path):
    """Three simulations per source; the first one of every source is stored as a sparse matrix."""
    rng = np.random.default_rng(11)
    root = tmp_path / "simulations"
    counts = {}
    for k_source, (name, folder) in enumerate(sim.SOURCES):
        for k in range(N_SIMULATIONS):
            rates = np.geomspace(0.05, 20.0 + 5 * k_source, N_GENES)
            matrix = rng.poisson(rates, size=(N_CELLS, N_GENES)).astype(np.float32)
            base = root / folder / f"sim_{k:04d}"
            write_archive(str(base / f"sim_{k:04d}_raw.zarr"), sparse.csr_matrix(matrix) if k == 0 else matrix)
            counts[name, k] = matrix
    return root, counts


def test_gene_moments_of_dense_and_sparse_counts(simulations):
    root, counts = simulations
    name, folder = sim.SOURCES[0]
    for k in (0, 1):
        archive = root / folder / f"sim_{k:04d}" / f"sim_{k:04d}_raw.zarr"
        label, cells, mean, variance, mean_log, variance_log = sim.gene_moments(str(archive))
        matrix = counts[name, k].astype(np.float64)
        assert label == f"sim_{k:04d}_raw.zarr" and cells == N_CELLS
        np.testing.assert_allclose(mean, matrix.mean(axis=0), rtol=1e-5)
        np.testing.assert_allclose(variance, matrix.var(axis=0), rtol=1e-4)
        np.testing.assert_allclose(mean_log, np.log1p(matrix).mean(axis=0), rtol=1e-5)
        np.testing.assert_allclose(variance_log, np.log1p(matrix).var(axis=0), rtol=1e-4)


def test_moments_step_writes_one_file_per_source(simulations, tmp_path):
    root, _ = simulations
    out = tmp_path / "moments"
    args = Namespace(simulations=str(root), out=str(out), workers=2, overwrite=False)
    sim.step_moments(args)
    for name, _ in sim.SOURCES:
        data = np.load(out / f"moments_{name}.npz")
        assert list(data["simulation"]) == [f"sim_{k:04d}_raw.zarr" for k in range(N_SIMULATIONS)]
        assert list(data["cells"]) == [N_CELLS] * N_SIMULATIONS
        for key in ("mean_raw", "variance_raw", "mean_log", "variance_log"):
            assert data[key].shape == (N_SIMULATIONS, N_GENES)
    stamp = (out / "moments_CosMx.npz").stat().st_mtime_ns
    sim.step_moments(args)
    assert (out / "moments_CosMx.npz").stat().st_mtime_ns == stamp


def test_moments_step_stops_without_simulations(tmp_path):
    with pytest.raises(SystemExit, match="no sim_"):
        sim.step_moments(Namespace(simulations=str(tmp_path), out=str(tmp_path / "moments"), workers=1,
                                   overwrite=False))


def test_trends_follow_the_relationship_of_the_moments():
    means = np.vstack([np.geomspace(0.01, 10, 100), np.geomspace(0.02, 20, 100), np.geomspace(0.01, 5, 100)])
    grid, median, lower, upper, n = sim.trends(means, means.copy(), logarithmic=True)
    assert n == 3 and len(grid) == sim.GRID_POINTS
    assert grid[0] == pytest.approx(0.01) and grid[-1] == pytest.approx(20.0)
    drawn = np.isfinite(median)
    np.testing.assert_allclose(median[drawn], grid[drawn], rtol=1e-6)
    assert (lower[drawn] <= median[drawn] + 1e-12).all() and (upper[drawn] >= median[drawn] - 1e-12).all()
    # only one of the three trends reaches beyond a mean of 10: fewer than MIN_SHARE of them
    assert np.isnan(median[grid > 10.0]).all() and np.isfinite(median[(grid > 0.03) & (grid < 4.0)]).all()


def test_trends_on_the_linear_scale_and_simulations_with_few_genes():
    means = np.vstack([np.linspace(0.1, 4, 60), np.linspace(0.1, 4, 60)])
    few = np.zeros(60)
    few[:sim.MIN_GENES - 1] = np.linspace(0.5, 1, sim.MIN_GENES - 1)
    means = np.vstack([means, few])
    grid, median, _, _, n = sim.trends(means, 2 * means, logarithmic=False)
    assert n == 2
    np.testing.assert_allclose(np.diff(grid), (4 - 0.1) / (sim.GRID_POINTS - 1))
    np.testing.assert_allclose(median, 2 * grid, rtol=1e-6)


@needs_arial
def test_trend_panel_from_the_moments(simulations, tmp_path):
    root, _ = simulations
    moments, out = tmp_path / "moments", tmp_path / "panels"
    sim.step_moments(Namespace(simulations=str(root), out=str(moments), workers=2, overwrite=False))
    sim.step_3f(Namespace(moments=str(moments), out=str(out), name="figure3f", width=140.0))
    for suffix in (".pdf", ".svg", ".png"):
        assert (out / f"figure3f{suffix}").stat().st_size > 0
    image = plt.imread(out / "figure3f.png")
    assert image.shape[1] == pytest.approx(140.0 / 25.4 * 300, abs=1)
    assert image.shape[0] == pytest.approx(42.0 / 25.4 * 300, abs=1)
    source = pd.read_csv(out / "figure3f_source_data.csv")
    assert list(source.columns) == ["source", "scale", "simulations", "genes_per_simulation", "mean",
                                    "median_variance", "percentile_2.5", "percentile_97.5"]
    assert set(source["source"]) == {name for name, _ in sim.SOURCES}
    assert set(source["scale"]) == {"raw counts", "log(x + 1)"}
    assert (source["simulations"] == N_SIMULATIONS).all() and (source["genes_per_simulation"] == N_GENES).all()
    raw = source[source["scale"] == "raw counts"]
    np.testing.assert_allclose(raw["median_variance"], raw["mean"], rtol=0.5)
    svg = (out / "figure3f.svg").read_text()
    assert all(name in svg for name, _ in sim.SOURCES) and "Var = Mean" in svg


@needs_arial
def test_layout_panel(tmp_path):
    cells = layout()
    archive = tmp_path / "sim_0000_degraded.zarr"
    write_archive(str(archive), cells=cells)
    out = tmp_path / "panels"
    sim.step_2l(Namespace(layout=str(archive), out=str(out), name="figure2l", no_gradient=False))
    image = plt.imread(out / "figure2l.png")
    assert image.shape[0] == pytest.approx(50.0 / 25.4 * 300, abs=1)
    assert image.shape[1] == pytest.approx(50.0 / 25.4 * 300, abs=1)
    source = pd.read_csv(out / "figure2l_source_data.csv")
    assert list(source.columns) == ["cell", "x", "y", "domain"]
    assert list(source["cell"]) == list(cells.index)
    np.testing.assert_allclose(source["x"], cells["x"])
    assert list(source["domain"]) == list(cells["cell_type"].astype(str))
    svg = (out / "figure2l.svg").read_text()
    assert "Degradation" in svg and "Tumour" in svg and "<image" not in svg
    sim.step_2l(Namespace(layout=str(archive), out=str(out), name="figure2l_plain", no_gradient=True))
    assert "Degradation" not in (out / "figure2l_plain.svg").read_text()


def test_layout_panel_stops_on_a_domain_without_a_colour(tmp_path):
    archive = tmp_path / "sim_0000_degraded.zarr"
    write_archive(str(archive), cells=layout(domains=("Immune", "Vessel")))
    with pytest.raises(SystemExit, match="Vessel"):
        sim.step_2l(Namespace(layout=str(archive), out=str(tmp_path / "panels"), name="figure2l", no_gradient=False))
