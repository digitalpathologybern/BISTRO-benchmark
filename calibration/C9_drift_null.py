#!/usr/bin/env python
"""Supplementary Methods, paragraph "Drift test": the drift test on the REML BLUPs under
the null (no drift, FOV
variance present), and its power under a true drift.

Variants (single design, sigma2 = 1.0): a) J = 200, about 50 cells per FOV, tissue
composition varying by FOV; b) J = 200, cells per FOV lognormal (10 to several
hundred, so shrinkage differs strongly between FOVs); c) J = 200, tissue composition
drifting along the FOV rank (a confound the fixed effect must absorb); d) J = 100,
no FOV variance beyond a true linear drift of 0.002 per rank (power); e) J = 400,
tau2 = 0.005 (heavy shrinkage); f) J = 100, tau2 = 0.03, 100 cells per FOV; g) as d)
with the FOV variance 0.03 added. The drift is regressed on exp(u) - 1 against the
rank, as the code does for a library-size layer, and also on u.
Outputs: out/C9_drift_null_sims.csv, out/C9_drift_null_summary.csv.
"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from C_lib import (BASE_SEED, N_WORKERS, OUT, drift_stats, fit_melm, fov_random_effects,
                   sim_single)

VARIANTS = [  # name, J, n_per, tau2, composition, n_dist, drift_slope, n_sims
    ('a_J200_n50_fovcomp', 200, 50, 0.03, 'fov', 'uniform', 0.0, 300),
    ('b_J200_lognormal_cells', 200, 50, 0.03, 'fov', 'lognormal', 0.0, 300),
    ('c_J200_composition_gradient', 200, 50, 0.03, 'gradient', 'uniform', 0.0, 300),
    ('d_J100_true_drift_0.002_tau0', 100, 50, 0.0, 'fov', 'uniform', 0.002, 100),
    ('e_J400_tau0.005', 400, 50, 0.005, 'fov', 'uniform', 0.0, 200),
    ('f_J100_n100_tau0.03', 100, 100, 0.03, 'fov', 'uniform', 0.0, 300),
    ('g_J100_true_drift_0.002_tau0.03', 100, 50, 0.03, 'fov', 'uniform', 0.002, 100),
]
OFFSET = 800000


def worker(args):
    name, J, n_per, tau2, comp, n_dist, slope, seed = args
    df, u = sim_single(J, n_per, tau2, 1.0, seed, composition=comp, drift_slope=slope,
                       n_dist=n_dist)
    reml = fit_melm(df, reml=True)
    re_df = fov_random_effects(reml)
    re_df['relative_bias'] = np.exp(re_df['random_intercept']) - 1
    r1, p1, s1, se1 = drift_stats(re_df, 'relative_bias')
    r2, p2, s2, se2 = drift_stats(re_df, 'random_intercept')
    re_df = re_df.sort_values('fov')
    truth = u[re_df.fov.values]
    # the same regression on the true intercepts (what the test would see without
    # estimation) and on the raw FOV means of the OLS residual
    from scipy.stats import linregress
    x = np.arange(len(truth), dtype=float)
    rt = linregress(x, truth) if truth.std() > 0 else None
    return dict(
        variant=name, J=J, n_per=n_per, tau2=tau2, composition=comp, n_dist=n_dist,
        true_slope=slope, seed=seed, n_cells=len(df),
        tau2_reml=float(reml.cov_re.iloc[0, 0]), sigma2_reml=float(reml.scale),
        drift_r=r1, drift_p=p1, drift_slope=s1, drift_se=se1,
        drift_r_u=r2, drift_p_u=p2, drift_slope_u=s2,
        truth_drift_p=(float(rt.pvalue) if rt is not None else np.nan),
        truth_drift_slope=(float(rt.slope) if rt is not None else np.nan),
        blup_sd=float(np.std(re_df.random_intercept.values, ddof=1)),
        true_sd=float(np.std(truth, ddof=1)),
        blup_true_corr=(float(np.corrcoef(re_df.random_intercept.values, truth)[0, 1])
                        if truth.std() > 0 else np.nan),
        cells_min=int(df.groupby('fov').size().min()),
        cells_max=int(df.groupby('fov').size().max()),
    )


def frac(mask):
    return float(np.mean(mask))


if __name__ == '__main__':
    t0 = time.time()
    tasks = []
    for k, v in enumerate(VARIANTS):
        name, J, n_per, tau2, comp, n_dist, slope, n_sims = v
        for i in range(n_sims):
            tasks.append((name, J, n_per, tau2, comp, n_dist, slope,
                          BASE_SEED + OFFSET + 1000 * k + i))
    with Pool(N_WORKERS) as pool:
        rows = list(pool.imap_unordered(worker, tasks, chunksize=2))
    sims = pd.DataFrame(rows)
    sims.to_csv(f'{OUT}/C9_drift_null_sims.csv', index=False)
    out = []
    for v in VARIANTS:
        name = v[0]
        g = sims[sims.variant == name]
        n = len(g)
        f05 = frac(g.drift_p < 0.05)
        out.append(dict(
            variant=name, J=v[1], n_per=v[2], tau2=v[3], composition=v[4], n_dist=v[5],
            true_slope=v[6], n_sims=n,
            frac_drift_p_lt_005=f05, se=float(np.sqrt(f05 * (1 - f05) / n)),
            frac_drift_p_lt_001=frac(g.drift_p < 0.01),
            frac_drift_p_u_lt_005=frac(g.drift_p_u < 0.05),
            frac_truth_p_lt_005=frac(g.truth_drift_p < 0.05),
            mean_drift_slope=float(g.drift_slope.mean()),
            mean_true_slope_realised=float(g.truth_drift_slope.mean()),
            mean_blup_sd=float(g.blup_sd.mean()), mean_true_sd=float(g.true_sd.mean()),
            mean_blup_true_corr=float(g.blup_true_corr.mean()),
            mean_tau2_reml=float(g.tau2_reml.mean()),
            cells_min=int(g.cells_min.min()), cells_max=int(g.cells_max.max()),
            expected_null=0.05 if v[6] == 0 else np.nan,
        ))
    summ = pd.DataFrame(out)
    summ.to_csv(f'{OUT}/C9_drift_null_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.T.to_string())
    print(f'elapsed {time.time() - t0:.0f} s')
