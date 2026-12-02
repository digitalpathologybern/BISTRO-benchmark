#!/usr/bin/env python
"""Supplementary Methods, paragraphs "Power" and "Estimation" (and, with C9_drift_null.py,
"Drift test"): power of the LRT at tau2 = 0.005, 0.01, 0.03
for J = 100 and 400 FOVs; ML against REML bias of tau2; the drift test on the REML
BLUPs under no drift (FOV variance present).

Main grid: about 50 cells per FOV, sigma2 = 1.0 (the raw-counts response SD of the
colorectal slides is about 1.0). Paper-like check: 100 cells per FOV, sigma2 = 0.36.
Outputs: out/C3_power_sims.csv, out/C3_power_summary.csv.
"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from C_lib import BASE_SEED, N_WORKERS, OUT, evaluate_single, sim_single

GRID = ([(tau2, J, 50, 1.0, 200) for tau2 in (0.005, 0.01, 0.03) for J in (100, 400)]
        + [(0.005, J, 100, 0.36, 100) for J in (100, 400)])
OFFSET = 200000


def worker(args):
    tau2, J, n_per, sigma2, seed = args
    df, u = sim_single(J, n_per, tau2, sigma2, seed)
    r = evaluate_single(df, with_reml=True, with_drift=True)
    re_df = r.pop('_re_df').sort_values('fov')
    blup = re_df.random_intercept.values
    truth = u[re_df.fov.values]
    r['blup_true_corr'] = float(np.corrcoef(blup, truth)[0, 1])
    r['true_u_var'] = float(np.var(u, ddof=1))
    r['shrink_ratio_sd'] = float(np.std(blup, ddof=1) / np.std(truth, ddof=1))
    r.update(tau2_true=tau2, J=J, n_per=n_per, sigma2_true=sigma2, seed=seed)
    return r


def frac(mask):
    return float(np.mean(mask))


def se_frac(f, n):
    return float(np.sqrt(f * (1 - f) / n))


if __name__ == '__main__':
    t0 = time.time()
    tasks = []
    for k, (tau2, J, n_per, sigma2, n_sims) in enumerate(GRID):
        for i in range(n_sims):
            tasks.append((tau2, J, n_per, sigma2, BASE_SEED + OFFSET + 1000 * k + i))
    with Pool(N_WORKERS) as pool:
        rows = list(pool.imap_unordered(worker, tasks, chunksize=2))
    sims = pd.DataFrame(rows)
    sims.to_csv(f'{OUT}/C3_power_sims.csv', index=False)

    out = []
    for tau2, J, n_per, sigma2, n_sims in GRID:
        g = sims[(sims.tau2_true == tau2) & (sims.J == J) & (sims.n_per == n_per)
                 & (sims.sigma2_true == sigma2)]
        n = len(g)
        power = frac(g.lrt_p < 0.05)
        drift = frac(g.drift_p < 0.05)
        r_ml = g.tau2_ml / tau2
        r_reml = g.tau2_reml / tau2
        out.append(dict(
            tau2_true=tau2, J=J, n_per=n_per, sigma2_true=sigma2, n_sims=n,
            n_cells_mean=float(g.n_cells.mean()),
            power_p_lt_005=power, se_power=se_frac(power, n),
            power_naive_p_lt_005=frac(g.lrt_p_naive < 0.05),
            power_p_lt_001=frac(g.lrt_p < 0.01),
            mean_lrt_stat=float(g.lrt_stat_raw.mean()),
            mean_tau2_ml=float(g.tau2_ml.mean()), mean_tau2_reml=float(g.tau2_reml.mean()),
            ratio_tau2_ml_over_true=float(r_ml.mean()),
            se_ratio_ml=float(r_ml.std(ddof=1) / np.sqrt(n)),
            ratio_tau2_reml_over_true=float(r_reml.mean()),
            se_ratio_reml=float(r_reml.std(ddof=1) / np.sqrt(n)),
            median_tau2_ml=float(g.tau2_ml.median()),
            median_tau2_reml=float(g.tau2_reml.median()),
            ratio_realised_var_over_true=float((g.true_u_var / tau2).mean()),
            ratio_reml_over_realised=float((g.tau2_reml / g.true_u_var).mean()),
            mean_sigma2_reml=float(g.sigma2_reml.mean()),
            frac_tau2_ml_at_boundary=frac(g.tau2_ml < 1e-6),
            drift_frac_p_lt_005=drift, se_drift=se_frac(drift, n),
            drift_frac_p_lt_001=frac(g.drift_p < 0.01),
            mean_blup_true_corr=float(g.blup_true_corr.mean()),
            mean_shrink_ratio_sd=float(g.shrink_ratio_sd.mean()),
            frac_converged=frac(g.converged_ml & g.converged_reml),
        ))
    summ = pd.DataFrame(out)
    summ.to_csv(f'{OUT}/C3_power_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.T.to_string())
    print(f'elapsed {time.time() - t0:.0f} s')
