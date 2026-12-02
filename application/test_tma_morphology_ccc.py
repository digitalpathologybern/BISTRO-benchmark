"""In-process checks of the bootstrap of tma_morphology_ccc.py (no data, no network):
    python -m pytest application/test_tma_morphology_ccc.py
"""
import itertools
import math

import numpy as np

import tma_morphology_ccc as mc


def test_weighted_ccc_equals_ccc_of_the_repeated_units():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(size=9), rng.uniform(size=9)
    weights = rng.integers(0, 4, size=(50, 9))
    weights[weights.sum(axis=1) == 0, 0] = 1
    ours = mc.weighted_ccc(weights, x, y)
    for w, value in zip(weights, ours):
        idx = np.repeat(np.arange(9), w)
        assert np.isclose(value, mc.lin_ccc(x[idx], y[idx]), equal_nan=True)


def test_resamples_do_not_depend_on_their_number():
    a, b = mc.draw_resamples(11, 200, 42), mc.draw_resamples(11, 50, 42)
    assert (a[:50] == b).all() and (a.sum(axis=1) == 11).all()


def test_enumeration_is_the_distribution_of_every_ordered_resample():
    n = 4
    counts, prob = mc.enumerate_resamples(n)
    assert len(counts) == math.comb(2 * n - 1, n) and (counts.sum(axis=1) == n).all() and np.isclose(prob.sum(), 1.0)
    rng = np.random.default_rng(2)
    cluster = np.array([0, 0, 1, 2, 2, 3])                     # six units in four clusters
    x, y = rng.uniform(size=6), rng.uniform(size=6)
    exact = mc.weighted_ccc(counts[:, cluster], x, y)
    brute = []
    for draw in itertools.product(range(n), repeat=n):         # the 4^4 ordered resamples, equally likely
        idx = np.concatenate([np.where(cluster == c)[0] for c in draw])
        brute.append(mc.lin_ccc(x[idx], y[idx]))
    brute = np.array(brute)
    ok = ~np.isnan(exact)
    assert np.isclose(np.sum(prob[ok] * exact[ok]) / prob[ok].sum(), np.nanmean(brute))
    for q in (0.025, 0.5, 0.975):
        ref = np.sort(brute[~np.isnan(brute)])
        expected = ref[int(np.ceil(q * len(ref) - 1e-9)) - 1]
        assert np.isclose(mc.weighted_quantiles(exact, prob, [q])[0], expected)
