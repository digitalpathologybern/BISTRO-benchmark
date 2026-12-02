"""Tests of figure2_simulation_tables.py (Source Data of Figure 2m and 2n) and of figure2_detection_rate.py
(Figure 2n) on synthetic refit tables.

In process, without network:
    python -m pytest -p no:cacheprovider figures/tests/test_figure2_simulation_panels.py
The test that draws the panel needs Arial and is skipped where it is not installed.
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
import figure2MN as mn
import figure2_detection_rate as detection
import figure2_simulation_tables as tables
import panel_canvas as pc

needs_arial = pytest.mark.skipif(not pc.arial_installed(), reason="Arial is not installed")
NO_FIT = ["cp100", "cp10k", "cpm"]


@pytest.fixture(autouse=True)
def default_style():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        yield
        plt.close("all")


def rates_file(detected, fitted=True):
    """detection_rates.csv of one layer: the rows of the summary set and rows of another set."""
    rows = []
    for simulation_set, n in (("simulations_with_simstudy_summary", 40), ("all_simulations", 50)):
        for technology in ("all", "CosMx"):
            for condition in ("raw", "degraded"):
                k = detected[condition]
                rows.append(dict(simulation_set=simulation_set, technology=technology, condition=condition,
                                 n_simulations=n, n_detected=k if fitted else np.nan,
                                 detection_rate=k / n if fitted else np.nan,
                                 wilson95_lower=max(0.0, k / n - 0.1) if fitted else np.nan,
                                 wilson95_upper=min(1.0, k / n + 0.1) if fitted else np.nan,
                                 n_library_size_class=n if fitted else 0, n_pearson_residual_class=0))
    return pd.DataFrame(rows)


def refits(folder, tag="t1"):
    """Refit folders of every layer but those of NO_FIT and the layers the simulations do not hold; the
    layer cp100 has a folder without a fit."""
    for k, layer in enumerate(mn.LAYERS):
        if layer in tables.NOT_IN_SIMULATIONS or layer in NO_FIT[1:]:
            continue
        target = Path(tables.layer_folder(str(folder), layer, tag))
        target.mkdir(parents=True)
        rates_file({"raw": 2, "degraded": 30 + k}, fitted=layer != "cp100").to_csv(
            target / tables.RATES_FILE, index=False)
    sims = pd.DataFrame({
        "condition": ["raw", "raw", "degraded", "degraded", "degraded", "raw"],
        "has_summary_simstudy": [True, True, True, "True", False, True],
        "fit_status": ["fitted", "fitted", "fitted", "fitted", "fitted", "failed"],
        "n_fov": [101, 101, 101, 51, 101, 101],
        "drift_slope": [0.0, 1e-5, -1.6e-3, -3.0e-3, -2e-3, np.nan],
    })
    sims.to_csv(Path(tables.layer_folder(str(folder), "none", tag)) / tables.PER_SIMULATION_FILE, index=False)
    return sims


def test_degradation_table_keeps_the_fitted_simulations_with_a_summary(tmp_path):
    sims = refits(tmp_path)
    out = tables.degradation_table(sims)
    assert list(out.columns) == ["condition", "estimated_total_degradation"]
    assert list(out["condition"]) == ["raw", "raw", "degraded", "degraded"]
    expected = [0.0, np.expm1(100 * 1e-5), np.expm1(100 * -1.6e-3), np.expm1(50 * -3.0e-3)]
    np.testing.assert_allclose(out["estimated_total_degradation"], expected, atol=1e-15)


def test_detection_table_rows(tmp_path):
    sims = refits(tmp_path)
    rates_of, simulations = tables.read_refits(str(tmp_path), "t1")
    assert len(simulations) == len(sims)
    assert {layer for layer, table in rates_of.items() if table is None} == set(NO_FIT[1:]) | set(tables.NOT_IN_SIMULATIONS)
    out = tables.detection_table(rates_of)
    assert list(out.columns) == tables.COLUMNS
    assert list(dict.fromkeys(out["layer"])) == mn.LAYERS
    bars = out[out["shown_as"] == "bar"]
    assert set(bars["layer"]) == set(mn.LAYERS) - set(NO_FIT) - set(tables.NOT_IN_SIMULATIONS)
    assert (bars.groupby("layer").size() == 2).all() and (bars["n_simulations"] == 40).all()
    row = bars[(bars["layer"] == "none") & (bars["condition"] == "degraded")].iloc[0]
    assert row["n_detected"] == 30 + mn.LAYERS.index("none")
    assert row["detection_rate"] == pytest.approx((30 + mn.LAYERS.index("none")) / 40)
    for layer in NO_FIT:
        rows = out[out["layer"] == layer]
        assert (rows["shown_as"] == "no data").all() and (rows["reason"] == tables.NO_MODEL).all()
        assert (rows["detection_rate"] == "").all()
    assert list(out.loc[out["layer"] == "cp100", "n_simulations"]) == [40, 40]
    assert list(out.loc[out["layer"] == "cpm", "condition"]) == [""]
    for layer, reason in tables.NOT_IN_SIMULATIONS.items():
        assert list(out.loc[out["layer"] == layer, "reason"]) == [reason]


def test_file_names_are_those_the_refit_script_writes():
    script = Path(__file__).resolve().parents[2] / "experiments" / "batch_effect_stage" / "sctransform_refit.py"
    if not script.exists():
        pytest.skip("experiments/batch_effect_stage/sctransform_refit.py is not in this tree")
    source = script.read_text()
    assert f'"{tables.RATES_FILE}"' in source
    assert 'f"{LAYER.lower()}_refit_per_simulation.csv"' in source
    assert tables.PER_SIMULATION_FILE == "none_refit_per_simulation.csv"


def run_command(monkeypatch, refit_folder, out, tag="t1"):
    monkeypatch.setattr(sys, "argv", ["figure2_simulation_tables.py", "--refits", str(refit_folder), "--tag", tag,
                                      "--out", str(out)])
    tables.main()


def test_command_writes_the_two_tables(tmp_path, monkeypatch):
    refits(tmp_path / "refits")
    out = tmp_path / "out"
    run_command(monkeypatch, tmp_path / "refits", out)
    degradation = pd.read_csv(out / "figure2M_source_data.csv")
    assert len(degradation) == 4
    detection_rows = pd.read_csv(out / "figure2N_source_data.csv")
    assert set(mn.LAYERS) == set(detection_rows["layer"])
    assert detection_rows.loc[detection_rows["shown_as"] == "no data", "detection_rate"].isna().all()


def test_command_writes_nothing_for_a_folder_without_refits(tmp_path, monkeypatch):
    (tmp_path / "refits").mkdir()
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="nothing written"):
        run_command(monkeypatch, tmp_path / "refits", out)
    assert not out.exists()


def test_command_writes_nothing_for_another_tag(tmp_path, monkeypatch):
    refits(tmp_path / "refits")
    out = tmp_path / "out"
    out.mkdir()
    (out / "figure2N_source_data.csv").write_text("kept\n")
    with pytest.raises(SystemExit, match=tables.RATES_FILE):
        run_command(monkeypatch, tmp_path / "refits", out, tag="t2")
    assert (out / "figure2N_source_data.csv").read_text() == "kept\n"
    assert not (out / "figure2M_source_data.csv").exists()


def test_command_writes_nothing_without_the_raw_count_table(tmp_path, monkeypatch):
    refits(tmp_path / "refits")
    (Path(tables.layer_folder(str(tmp_path / "refits"), "none", "t1")) / tables.PER_SIMULATION_FILE).unlink()
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=tables.PER_SIMULATION_FILE):
        run_command(monkeypatch, tmp_path / "refits", out)
    assert not out.exists()


@needs_arial
def test_detection_rate_panel(tmp_path):
    refits(tmp_path / "refits")
    rates_of, _ = tables.read_refits(str(tmp_path / "refits"), "t1")
    source = tmp_path / "figure2N_source_data.csv"
    tables.detection_table(rates_of).to_csv(source, index=False)
    rates = pd.read_csv(source)
    out = tmp_path / "panels"
    out.mkdir()
    detection.panel_n(str(out), rates)
    for suffix in (".pdf", ".svg", ".png"):
        assert (out / f"figure2n{suffix}").stat().st_size > 0
    image = plt.imread(out / "figure2n.png")
    assert image.shape[1] == pytest.approx(80.0 / 25.4 * 300, abs=1)
    assert image.shape[0] == pytest.approx(50.0 / 25.4 * 300, abs=1)
    written = pd.read_csv(out / "figure2n_source_data.csv")
    assert list(written["method_name"]) == [names.method_name(layer) for layer in rates["layer"]]
    assert list(written.columns[:-1]) == list(rates.columns)
    svg = (out / "figure2n.svg").read_text()
    assert all(f">{names.method_name(layer)}<" in svg for layer in mn.LAYERS)
    assert svg.count(">no data<") == len(NO_FIT) + len(tables.NOT_IN_SIMULATIONS)


def test_detection_rate_panel_stops_on_a_missing_layer(tmp_path):
    rates = pd.DataFrame({"layer": mn.LAYERS[:-1], "condition": "raw", "detection_rate": 0.1, "shown_as": "bar"})
    with pytest.raises(SystemExit, match=mn.LAYERS[-1]):
        detection.panel_n(str(tmp_path), rates)
