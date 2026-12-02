"""Tests of the derived drift table (fov_drift.csv), in process and on synthetic frames.

    python -m pytest aggregate/test_fov_drift.py
"""
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from aggregate_runs import add_drift_q, check_bias_shift, collect_fov_drift

N_FOV = 40


def one_run(run, seed, slope, nested=False, old_summary=False):
    """Intercepts and summary of one run as the batch-effect stage writes them: a
    library-size layer (none), a Pearson-residual layer, a constant-sum layer without
    intercepts and a failed layer without any intercept row."""
    rng = np.random.default_rng(seed)
    fov = np.arange(1, N_FOV + 1)
    u = slope * np.arange(N_FOV) + rng.normal(0, 0.05, N_FOV)
    base = dict(run=run, dataset=run, technology="CosMx")
    intercepts = pd.concat([
        pd.DataFrame(dict(fov=fov, random_intercept=u, relative_bias=np.exp(u) - 1, layer="none", **base)),
        pd.DataFrame(dict(fov=fov, random_intercept=rng.normal(0, 0.3, N_FOV), relative_bias=np.nan,
                          layer="scTransform", **base)),
        pd.DataFrame(dict(fov=fov, random_intercept=np.nan, relative_bias=np.nan, layer="cp10k", **base)),
    ], ignore_index=True)
    fit = sp_stats.linregress(np.arange(N_FOV, dtype=float), u)
    shift = 100 * (np.exp((N_FOV - 1) * abs(fit.slope)) - 1)
    structure = "fov_in_patient" if nested else "fov"
    rows = [
        dict(layer="none", response_class="library_size", fit_status="fitted", drift_slope=fit.slope,
             drift_pearson_p=fit.pvalue, drift_response="random_intercept", bias_shift_pct=shift,
             icc_reml=0.1, model_structure=structure, response_is_library_size=True),
        dict(layer="scTransform", response_class="pearson_residual", fit_status="fitted", drift_slope=0.0,
             drift_pearson_p=0.5, drift_response="random_intercept", bias_shift_pct=np.nan,
             icc_reml=0.2, model_structure=structure, response_is_library_size=False),
        dict(layer="cp10k", response_class="constant_sum", fit_status="not_applicable_constant_library_size",
             drift_response="random_intercept", model_structure=structure, response_is_library_size=True),
        dict(layer="tmm", response_class="library_size", fit_status="failed: MemoryError: ",
             model_structure=structure),
    ]
    summary = pd.DataFrame(rows).assign(**base)
    if old_summary:
        summary = summary.drop(columns=["response_class", "fit_status", "bias_shift_pct", "icc_reml"])
    return summary, intercepts, shift


def test_shift_equals_the_pipeline_on_the_library_size_class_only():
    summary, intercepts, shift = one_run("A", 1, 0.004)
    drift = collect_fov_drift(summary, intercepts).set_index("layer")
    assert np.isclose(drift.loc["none", "bias_shift_pct"], shift, rtol=1e-12)
    assert np.isclose(drift.loc["none", "bias_shift_pct"], drift.loc["none", "pipeline_bias_shift_pct"], rtol=1e-12)
    assert np.isnan(drift.loc["scTransform", "bias_shift_pct"])          # residual units: no shift
    assert np.isfinite(drift.loc["scTransform", "slope_intercept_vs_index"])
    assert np.isnan(drift.loc["cp10k", ["slope_intercept_vs_index", "bias_shift_pct"]].astype(float)).all()
    assert drift.loc["cp10k", "pipeline_fit_status"] == "not_applicable_constant_library_size"
    assert drift.loc["tmm", "pipeline_fit_status"].startswith("failed")   # kept without intercepts
    assert drift.loc["tmm", "run"] == "A"
    check = check_bias_shift(drift.reset_index())
    assert check["n_compared"] == 1 and check["max_relative_difference"] < 1e-12


def test_a_summary_without_the_layer_classes_is_aggregated():
    summary, intercepts, shift = one_run("A", 1, 0.004, old_summary=True)
    drift = collect_fov_drift(summary, intercepts).set_index("layer")
    assert np.isclose(drift.loc["none", "bias_shift_pct"], shift, rtol=1e-12)
    assert np.isnan(drift.loc["scTransform", "bias_shift_pct"])
    assert "pipeline_response_class" not in drift.columns


def test_drift_q_is_benjamini_hochberg_over_the_slides_without_the_nested_run():
    frames, pvals = [], []
    for n, slope in enumerate([0.0, 0.0005, 0.001, 0.002, 0.004, 0.008]):
        summary, intercepts, _ = one_run(f"S{n}", n, slope)
        frames.append(collect_fov_drift(summary, intercepts))
        pvals.append(float(summary.loc[summary["layer"] == "none", "drift_pearson_p"].iloc[0]))
    summary, intercepts, _ = one_run("TMA", 99, 0.01, nested=True)
    frames.append(collect_fov_drift(summary, intercepts))
    summary, intercepts, _ = one_run("LISTED", 98, 0.01)
    frames.append(collect_fov_drift(summary, intercepts))
    drift, family = add_drift_q(pd.concat(frames, ignore_index=True), {"LISTED"})
    assert family["n"] == 6 and "TMA" not in family["runs"] and "LISTED" not in family["runs"]
    q = drift[(drift["layer"] == "none") & drift["run"].str.startswith("S")].set_index("run")["drift_q_bh"]
    expected = sp_stats.false_discovery_control(np.array(pvals), method="bh")
    assert np.allclose(q.to_numpy(), expected, rtol=1e-12)
    assert drift.loc[drift["layer"] != "none", "drift_q_bh"].isna().all()
    assert drift.loc[drift["run"].isin(["TMA", "LISTED"]), "drift_q_bh"].isna().all()
    assert family["n_q_below_alpha"] == int((expected < 0.05).sum())
    assert family["n_q_below_alpha_u_on_index"] == family["n_q_below_alpha"]


def test_drift_follows_the_fov_index_of_the_stage_where_it_is_written():
    plain_s, plain_i, _ = one_run("A", 5, -0.004)
    ordered_s, ordered_i, _ = one_run("B", 5, -0.004)
    rng = np.random.default_rng(11)
    index = rng.permutation(N_FOV)
    ordered_i["fov_index"] = ordered_i["fov"].map(dict(zip(np.arange(1, N_FOV + 1), index)))
    u = ordered_i.loc[ordered_i["layer"] == "none", "random_intercept"].to_numpy(dtype=float)
    fit = sp_stats.linregress(index.astype(float), u)

    plain = collect_fov_drift(plain_s, plain_i).set_index("layer")
    ordered = collect_fov_drift(ordered_s, ordered_i).set_index("layer")
    assert np.isclose(ordered.loc["none", "slope_intercept_vs_index"], fit.slope, rtol=1e-12)
    assert np.isclose(ordered.loc["none", "p_intercept_vs_index"], fit.pvalue, rtol=1e-12)
    assert np.isclose(ordered.loc["none", "bias_shift_pct"],
                      100 * (np.exp((N_FOV - 1) * abs(fit.slope)) - 1), rtol=1e-12)
    assert not np.isclose(ordered.loc["none", "slope_intercept_vs_index"],
                          plain.loc["none", "slope_intercept_vs_index"], rtol=1e-3)
    # a table of several runs: the run without the column keeps the rank of the identifier
    both = pd.concat([plain_i, ordered_i], ignore_index=True)
    again = collect_fov_drift(plain_s, both[both["run"] == "A"]).set_index("layer")
    assert again.loc["none", "slope_intercept_vs_index"] == plain.loc["none", "slope_intercept_vs_index"]
