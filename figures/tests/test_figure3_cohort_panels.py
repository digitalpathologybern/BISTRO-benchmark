"""Tests of figure3_cohort_panels.py (Figure 3e, 3g and 3h) on synthetic tables and scRNA-seq (single-cell
RNA sequencing) statistics. PC1 is the loading of a gene on the first principal component, CV the
coefficient of variation.

In process, without network:
    python -m pytest -p no:cacheprovider figures/tests/test_figure3_cohort_panels.py
The panels need Arial; the tests are skipped where it is not installed.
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
import figure3_cohort as cohort
import figure3_cohort_panels as panels
import panel_canvas as pc

pytestmark = pytest.mark.skipif(not pc.arial_installed(), reason="Arial is not installed")
RUNS = [run for platform in names.PLATFORMS for run in names.RUNS if names.platform_of(run) == platform][::3]
DATASETS = [f"study-{k}_human" for k in range(5)]


@pytest.fixture(autouse=True)
def default_style():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        yield
        plt.close("all")


def canvas_of(path):
    image = plt.imread(path)
    return image.shape[1] / 300 * 25.4, image.shape[0] / 300 * 25.4


@pytest.fixture()
def stats_dir(tmp_path):
    """Folder of scRNA-seq statistics: cohort.csv and, per dataset, per-gene mean, variance and PC1 loading
    of the counts and of the log-normalized expression."""
    rng = np.random.default_rng(5)
    folder = tmp_path / "scrnaseq"
    folder.mkdir()
    pd.DataFrame({"dataset": DATASETS, "status": "included", "organism": "Homo sapiens"}).to_csv(
        folder / "cohort.csv", index=False)
    for k, dataset in enumerate(DATASETS):
        mean = np.geomspace(1e-3, 30.0 + 10 * k, 400)
        for suffix, variance in (("counts_stats", mean + (0.5 + 0.2 * k) * mean ** 2),
                                 ("logcounts_stats", np.log1p(mean) * rng.uniform(0.5, 1.5, 400))):
            table = pd.DataFrame({"mean": mean if suffix == "counts_stats" else np.log1p(mean), "variance": variance,
                                  "pc1": rng.normal(0, 1, 400) + 0.01 * k * mean},
                                 index=[f"gene{g}" for g in range(400)])
            table.to_csv(folder / f"{dataset}_{suffix}.csv")
    return str(folder)


def correlations():
    rng = np.random.default_rng(8)
    rows = []
    for k_norm, norm in enumerate(cohort.NORM_ORDER):
        for transformation in cohort.DOT_TRANSFORMS:
            centre = 0.0 if (norm, transformation) == ("scran", "raw") else 0.2 + 0.05 * k_norm
            for run in RUNS:
                rows.append(dict(run=run, dataset=run, technology=names.platform_of(run), normalization=norm,
                                 transformation=transformation, correlation=centre + rng.uniform(-0.02, 0.02)))
    spatial = pd.DataFrame(rows)
    scrnaseq = pd.DataFrame([dict(normalization="scRNAseq", transformation=transformation, dataset=dataset,
                                  correlation=rng.uniform(0.5, 0.9))
                             for transformation in ("raw", "log(x+1)") for dataset in DATASETS])
    return spatial, scrnaseq


def test_panel_g_draws_one_plot_per_transformation_and_marks_the_row_closest_to_zero(tmp_path):
    spatial, scrnaseq = correlations()
    panels.panel_g(str(tmp_path), cohort, spatial, scrnaseq)
    assert canvas_of(tmp_path / "figure3g.png") == pytest.approx(panels.SIZES["g"], abs=0.1)
    source = pd.read_csv(tmp_path / "figure3g_source_data.csv")
    n_spatial = len(cohort.NORM_ORDER) * len(cohort.DOT_TRANSFORMS)
    assert len(source) == n_spatial + 2
    assert (source.loc[source["normalization"] != "scRNAseq", "n"] == len(RUNS)).all()
    assert (source.loc[source["normalization"] == "scRNAseq", "n"] == len(DATASETS)).all()
    raw = source[source["transformation"] == "raw"]
    assert list(raw.loc[raw["closest_to_zero"], "normalization"]) == ["scran"]
    assert not source.loc[source["normalization"] == "scRNAseq", "closest_to_zero"].any()
    values = spatial[(spatial["normalization"] == "tmm") & (spatial["transformation"] == "sqrt")]["correlation"]
    row = source[(source["normalization"] == "tmm") & (source["transformation"] == "sqrt")].iloc[0]
    assert row["median"] == pytest.approx(np.median(values))
    assert row["ci_lo"] <= row["median"] <= row["ci_hi"]
    assert row["method_name"] == names.method_name("tmm")
    svg = (tmp_path / "figure3g.svg").read_text()
    assert "closest to 0" in svg and "square root" in svg and "<image" not in svg


def test_panel_e_draws_one_box_per_slide_and_one_for_the_scrnaseq_datasets(tmp_path, stats_dir, monkeypatch):
    rng = np.random.default_rng(9)
    # the slides lie right of the lowest means of the scRNA-seq datasets, where the key stands
    table = pd.concat([pd.DataFrame({"run": run, "dataset": run, "technology": names.platform_of(run),
                                     "layer": layer, "geneID": [f"g{k}" for k in range(200)],
                                     "mean": rng.lognormal(1.5, 0.6, 200), "variance": 1.0})
                       for run in RUNS for layer in ("none", "cpm")], ignore_index=True)
    monkeypatch.setattr(cohort, "load_table", lambda name: table.copy())
    panels.panel_e(str(tmp_path), cohort, stats_dir)
    assert canvas_of(tmp_path / "figure3e.png") == pytest.approx(panels.SIZES["e"], abs=0.1)
    source = pd.read_csv(tmp_path / "figure3e_source_data.csv")
    expected = [names.slide_name(run) for run in sorted(RUNS, key=names.SLIDE_ORDER.get)] + [cohort.SCRNASEQ_LABEL]
    assert list(source["row"]) == expected
    assert list(source["n_genes"]) == [200] * len(RUNS) + [400 * len(DATASETS)]
    first = table[(table["run"] == sorted(RUNS, key=names.SLIDE_ORDER.get)[0]) & (table["layer"] == "none")]["mean"]
    assert source.loc[0, "median"] == pytest.approx(np.median(first))
    assert source.loc[0, "minimum"] == pytest.approx(first.min())
    assert "<image" not in (tmp_path / "figure3e.svg").read_text()


def test_panel_h_draws_the_three_transformations(tmp_path, stats_dir, monkeypatch):
    rng = np.random.default_rng(10)
    rows = [dict(run=run, dataset=run, technology=names.platform_of(run), normalization=norm,
                 transformation=transformation, binned_cv=cv, cv_capped5=min(cv, 5.0))
            for norm in cohort.NORM_ORDER for transformation in ("raw", "log(x+1)", "sqrt", "log(x+10)")
            for run in RUNS for cv in [rng.uniform(0.2, 3.0)]]
    table = pd.DataFrame(rows)
    monkeypatch.setattr(cohort, "load_table", lambda name: table.copy())
    panels.panel_h(str(tmp_path), cohort, stats_dir)
    assert canvas_of(tmp_path / "figure3h.png") == pytest.approx(panels.SIZES["h"], abs=0.1)
    source = pd.read_csv(tmp_path / "figure3h_source_data.csv")
    assert set(source["transformation"]) == set(panels.H_TRANSFORMATIONS)
    assert len(source) == len(cohort.NORM_ORDER) * 3 * len(RUNS)
    assert set(source["slide_name"]) == {names.slide_name(run) for run in RUNS}
    reference = pd.read_csv(tmp_path / "figure3h_source_data_scrnaseq.csv")
    assert set(reference["dataset"]) == set(DATASETS) and set(reference["transformation"]) == {"raw", "log(x+1)"}
    assert (reference["method_name"] == cohort.SCRNASEQ_LABEL).all()


def test_panel_h_stops_on_an_incomplete_scrnaseq_reference(tmp_path, stats_dir, monkeypatch):
    table = pd.DataFrame(columns=["run", "dataset", "technology", "normalization", "transformation", "binned_cv",
                                  "cv_capped5"])
    monkeypatch.setattr(cohort, "load_table", lambda name: table.copy())
    # a dataset with fewer than 20 genes of positive mean and variance has no binned CV
    path = Path(stats_dir) / f"{DATASETS[0]}_logcounts_stats.csv"
    pd.read_csv(path, index_col=0).head(10).to_csv(path)
    with pytest.raises(ValueError, match="incomplete scRNA-seq reference"):
        panels.panel_h(str(tmp_path), cohort, stats_dir)
