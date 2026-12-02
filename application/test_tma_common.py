"""In-process checks of the exact rank tests of tma_common.py (no data, no network):
    python -m pytest application/test_tma_common.py
"""
import math

import numpy as np
from scipy import stats

import tma_common as tc


def _rank_sum(x, y):
    r = stats.rankdata(np.concatenate([x, y]))
    return r[:len(x)].sum()


def _w_plus(d):
    r = stats.rankdata(np.abs(d))
    return r[d > 0].sum()


def test_rank_sum_equals_scipy_without_ties():
    rng = np.random.default_rng(1)
    for _ in range(100):
        x, y = rng.normal(size=7), rng.normal(0.5, 1, size=5)
        ours = tc.rank_sum_exact(x, y)
        assert not ours["ties"]
        assert np.isclose(ours["p"], stats.mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue)


def test_rank_sum_is_the_exact_permutation_test_with_ties():
    rng = np.random.default_rng(2)
    for _ in range(30):
        x, y = np.round(rng.normal(size=7)), np.round(rng.normal(0.5, 1, size=5))
        ref = stats.permutation_test((x, y), _rank_sum, permutation_type="independent", n_resamples=np.inf,
                                     alternative="two-sided")
        assert np.isclose(tc.rank_sum_exact(x, y)["p"], ref.pvalue)


def test_signed_rank_equals_scipy_without_zeros_or_ties():
    rng = np.random.default_rng(3)
    for _ in range(100):
        d = rng.normal(0.3, 1, size=7)
        assert np.isclose(tc.signed_rank_exact(d)["p"], stats.wilcoxon(d, alternative="two-sided", method="exact").pvalue)


def test_signed_rank_with_zeros_and_ties():
    rng = np.random.default_rng(4)
    for _ in range(30):
        d = np.round(rng.normal(0.4, 1, size=7))
        nz = d[d != 0]
        ours = tc.signed_rank_exact(d)
        if len(nz) == 0:
            assert np.isnan(ours["p"])
            continue
        if len(nz) == 1:    # the reference needs two observations; one nonzero difference gives p = 1
            assert ours["p"] == 1.0
            continue
        ref = stats.permutation_test((nz,), _w_plus, permutation_type="samples", n_resamples=np.inf, alternative="two-sided")
        assert np.isclose(ours["p"], ref.pvalue)


def test_floors():
    assert np.isclose(tc.rank_sum_exact(np.arange(7) + 10.0, np.arange(5.0))["p"], 2 / math.comb(12, 5))
    assert np.isclose(tc.rank_sum_exact(np.arange(3) + 10.0, np.arange(4.0))["floor"], 2 / math.comb(7, 3))
    assert np.isclose(tc.signed_rank_exact(np.arange(1, 8.0))["p"], 2 / 2 ** 7)
    assert np.isclose(tc.signed_rank_exact(np.arange(1, 8.0))["floor"], 2 / 2 ** 7)


def test_rank_sum_floor_is_the_p_of_the_most_extreme_allocation_with_ties():
    rng = np.random.default_rng(5)
    for _ in range(30):
        pooled = np.sort(np.round(rng.normal(size=12)))      # many ties, as several patients at zero
        res = tc.rank_sum_exact(pooled[:7], pooled[7:])
        extremes = [tc.rank_sum_exact(pooled[5:], pooled[:5])["p"], tc.rank_sum_exact(pooled[:7], pooled[7:])["p"]]
        assert np.isclose(res["floor"], min(extremes))
        assert res["floor"] >= res["floor_no_ties"] - 1e-12
    # nine of twelve patients at zero: 36 allocations give the smallest U, so the floor is 72 / 792
    x, y = np.array([0, 0, 0, 0, 0, 0, 1.0]), np.array([0, 0, 0, 2.0, 3.0])
    assert np.isclose(tc.rank_sum_exact(x, y)["floor"], 2 * math.comb(9, 7) / math.comb(12, 5))


def test_signed_rank_floor_counts_the_nonzero_differences_only():
    d = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    res = tc.signed_rank_exact(d)
    assert res["n_nonzero"] == 5
    assert np.isclose(res["floor"], 2 / 2 ** 5) and np.isclose(res["p"], 2 / 2 ** 5)
    assert np.isclose(res["floor_no_zeros"], 2 / 2 ** 7)


def test_annotation_without_a_label_is_refused(tmp_path):
    import pandas as pd
    import pytest
    folder = tmp_path / "annotation"
    folder.mkdir()
    pd.DataFrame({"sup.clust": ["Reference_T/NK cells", None, "Reference_B cells"]}, index=["c1", "c2", "c3"]).to_csv(
        folder / "0.75_HVG_layer_annotation.csv")
    with pytest.raises(ValueError):
        tc.load_annotation(str(tmp_path), "0.75", "layer")


def test_bh_keeps_nan_out_of_the_family():
    out = tc.bh_adjust([0.015625, 0.015625, 0.5, np.nan])
    assert np.allclose(out[:3], [0.0234375, 0.0234375, 0.5]) and np.isnan(out[3])


def test_json_holds_no_value_that_is_not_a_number(tmp_path):
    import json
    path = tmp_path / "info.json"
    tc.write_json(str(path), {"a": np.nan, "b": [np.float64(0.5), np.int64(3), (1, float("inf"))], "c": np.bool_(True), 1: "x"})
    assert json.loads(path.read_text()) == {"a": None, "b": [0.5, 3, [1, None]], "c": True, "1": "x"}

