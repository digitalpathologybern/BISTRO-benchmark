#!/usr/bin/env python
"""Supplementary Methods, paragraph "Interval": coverage of the bootstrap interval for tau2.

Usage: C5_bootstrap_coverage.py <scheme: cluster|within> <n_sims per setting> [--out DIR]

The draws are produced by the pipeline's own _bootstrap_refit_worker with the
seed scheme of bootstrap_var_ci (seed + boot_idx) and the same percentile rule;
the first simulation also calls bootstrap_var_ci itself and checks that the two
agree. Single design, J = 100 FOVs, about 50 cells per FOV, sigma2 = 1.0,
tau2 = 0.03 and 0.005, n_boot = 100. The seed varies per simulation (the pipeline
fixes 42). Output: out/C5_bootstrap_<scheme>_sims.csv and _summary.csv.
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from C_lib import (BASE_SEED, FORMULA, FOV, N_WORKERS, OUT, boot_tau2,
                   bootstrap_var_ci, fit_melm, sim_single)

SETTINGS = [(0.03, 100, 50, 1.0), (0.005, 100, 50, 1.0)]
N_BOOT = 100


def frac(mask):
    return float(np.mean(mask))


if __name__ == '__main__':
    scheme = sys.argv[1]
    n_sims = int(sys.argv[2])
    offset = 300000 if scheme == 'cluster' else 350000
    t0 = time.time()
    rows = []
    with Pool(N_WORKERS) as pool:
        for k, (tau2, J, n_per, sigma2) in enumerate(SETTINGS):
            for i in range(n_sims):
                seed = BASE_SEED + offset + 1000 * k + i
                df, u = sim_single(J, n_per, tau2, sigma2, seed)
                reml = fit_melm(df, reml=True)
                tau2_hat = float(reml.cov_re.iloc[0, 0])
                args = [(b, df, FORMULA, FOV, seed, scheme, None, None)
                        for b in range(N_BOOT)]
                draws = np.array(pool.map(boot_tau2, args, chunksize=4))
                ok = draws[~np.isnan(draws)]
                lower = float(np.percentile(ok, 2.5))
                upper = float(np.percentile(ok, 97.5))
                if k == 0 and i == 0:
                    ci = bootstrap_var_ci(df, FORMULA, FOV, n_boot=N_BOOT, alpha=0.05,
                                          seed=seed, n_jobs=N_WORKERS, scheme=scheme)
                    ci = np.asarray(ci, dtype=float).ravel()[:2]
                    assert np.allclose(ci, [lower, upper]), (ci, lower, upper)
                    print(f'bootstrap_var_ci agrees with the worker path: {ci}')
                realised = float(np.var(u, ddof=1))
                rows.append(dict(
                    scheme=scheme, tau2_true=tau2, J=J, n_per=n_per, sigma2=sigma2,
                    seed=seed, n_cells=len(df), tau2_reml=tau2_hat,
                    realised_var_u=realised, ci_lower=lower, ci_upper=upper,
                    width=upper - lower, n_nan_draws=int(np.isnan(draws).sum()),
                    boot_mean=float(ok.mean()), boot_median=float(np.median(ok)),
                    boot_sd=float(ok.std(ddof=1)),
                    covers_pop=bool(lower <= tau2 <= upper),
                    covers_realised=bool(lower <= realised <= upper),
                    below_pop=bool(tau2 < lower), above_pop=bool(tau2 > upper),
                    covers_point=bool(lower <= tau2_hat <= upper),
                ))
                if (i + 1) % 10 == 0:
                    print(f'{scheme} tau2={tau2} sim {i + 1}/{n_sims} '
                          f'{time.time() - t0:.0f} s', flush=True)
    sims = pd.DataFrame(rows)
    sims.to_csv(f'{OUT}/C5_bootstrap_{scheme}_sims.csv', index=False)
    out = []
    for tau2, J, n_per, sigma2 in SETTINGS:
        g = sims[sims.tau2_true == tau2]
        n = len(g)
        cp = frac(g.covers_pop)
        cr = frac(g.covers_realised)
        out.append(dict(
            scheme=scheme, tau2_true=tau2, J=J, n_per=n_per, sigma2=sigma2, n_sims=n,
            n_boot=N_BOOT, coverage_population_tau2=cp,
            se_coverage=float(np.sqrt(cp * (1 - cp) / n)),
            coverage_realised_var=cr, frac_truth_below=frac(g.below_pop),
            frac_truth_above=frac(g.above_pop), mean_width=float(g.width.mean()),
            median_width=float(g.width.median()),
            mean_tau2_reml=float(g.tau2_reml.mean()),
            sd_tau2_reml_across_sims=float(g.tau2_reml.std(ddof=1)),
            mean_boot_sd=float(g.boot_sd.mean()),
            mean_boot_mean_minus_point=float((g.boot_mean - g.tau2_reml).mean()),
            mean_nan_draws=float(g.n_nan_draws.mean()),
            max_nan_draws=int(g.n_nan_draws.max()),
        ))
    summ = pd.DataFrame(out)
    summ.to_csv(f'{OUT}/C5_bootstrap_{scheme}_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.T.to_string())
    print(f'elapsed {time.time() - t0:.0f} s')
