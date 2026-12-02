#!/usr/bin/env python
"""Supplementary Methods, paragraph "Size of the FOV-effect test": the null distribution
of the LRT p-value under tau2 = 0.

Three single designs, FOV-varying tissue composition, fitted exactly as the pipeline
does (OLS tissue-only against MixedLM ML by Powell; p from helpers.lrt_pvalue).
Outputs: out/C2_null_lrt_sims.csv (one row per simulation),
         out/C2_null_lrt_summary.csv (one row per design).
"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import chi2, kstest

from C_lib import BASE_SEED, N_WORKERS, OUT, evaluate_single, sim_single

DESIGNS = [  # name, J, n_per, sigma2, n_sims
    ('J100_n100_s0.36', 100, 100, 0.36, 500),
    ('J100_n50_s1.0', 100, 50, 1.0, 500),
    ('J400_n100_s0.36', 400, 100, 0.36, 300),
]
OFFSET = 100000


def worker(args):
    name, J, n_per, sigma2, seed = args
    df, u = sim_single(J, n_per, 0.0, sigma2, seed)
    r = evaluate_single(df, with_reml=True, with_drift=False)
    r.pop('_re_df', None)
    stat = r['lrt_stat_raw']
    # the mixture p value without its point mass at zero: 0.5 P(chi2_1 >= stat), so p = 0.5 at a zero statistic
    r['lrt_p_half_chi2'] = float(0.5 * chi2.sf(max(stat, 0.0), 1))
    r.update(design=name, J=J, n_per=n_per, sigma2=sigma2, seed=seed)
    return r


def frac(mask):
    return float(np.mean(mask))


if __name__ == '__main__':
    t0 = time.time()
    tasks = []
    for d, (name, J, n_per, sigma2, n_sims) in enumerate(DESIGNS):
        for i in range(n_sims):
            tasks.append((name, J, n_per, sigma2, BASE_SEED + OFFSET + 1000 * d + i))
    with Pool(N_WORKERS) as pool:
        rows = list(pool.imap_unordered(worker, tasks, chunksize=2))
    sims = pd.DataFrame(rows)
    sims.to_csv(f'{OUT}/C2_null_lrt_sims.csv', index=False)

    out = []
    for name, J, n_per, sigma2, n_sims in DESIGNS:
        g = sims[sims.design == name]
        n = len(g)
        stat = g.lrt_stat_raw.values
        p = g.lrt_p.values
        pn = g.lrt_p_naive.values
        ph = g.lrt_p_half_chi2.values
        pos = stat > 1e-6
        if pos.sum() > 10:
            ks = kstest(stat[pos], 'chi2', args=(1,))
            ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        else:
            ks_stat, ks_p = np.nan, np.nan
        f05 = frac(p < 0.05)
        out.append(dict(
            design=name, n_sims=n, J=J, n_per=n_per, sigma2=sigma2,
            n_cells_mean=float(g.n_cells.mean()),
            frac_stat_le_0=frac(stat <= 0), frac_stat_lt_1e6=frac(stat < 1e-6),
            frac_stat_lt_1e3=frac(stat < 1e-3),
            frac_p_eq_1=frac(p == 1.0), frac_p_in_049_050=frac((p >= 0.49) & (p <= 0.5)),
            frac_p_lt_010=frac(p < 0.10), frac_p_lt_005=f05,
            se_frac_p_lt_005=float(np.sqrt(f05 * (1 - f05) / n)),
            frac_p_lt_001=frac(p < 0.01),
            frac_pnaive_lt_005=frac(pn < 0.05), frac_pnaive_lt_001=frac(pn < 0.01),
            frac_phalfchi2_lt_005=frac(ph < 0.05),
            ks_stat_positive_vs_chi2_1=ks_stat, ks_p=ks_p,
            n_positive_stats=int(pos.sum()),
            mean_stat=float(stat.mean()), max_stat=float(stat.max()),
            min_stat_raw=float(stat.min()),
            frac_tau2_ml_lt_1e6=frac(g.tau2_ml.values < 1e-6),
            mean_tau2_ml=float(g.tau2_ml.mean()), mean_tau2_reml=float(g.tau2_reml.mean()),
            frac_tau2_reml_lt_1e6=frac(g.tau2_reml.values < 1e-6),
            frac_converged_ml=frac(g.converged_ml.values),
            expected_frac_p_lt_005_mixture=0.05, expected_frac_pnaive_lt_005=0.025,
            expected_frac_stat_0_asymptotic=0.5,
        ))
    summ = pd.DataFrame(out)
    summ.to_csv(f'{OUT}/C2_null_lrt_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.T.to_string())
    print(f'elapsed {time.time() - t0:.0f} s')
