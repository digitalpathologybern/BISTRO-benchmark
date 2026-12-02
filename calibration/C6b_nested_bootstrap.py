#!/usr/bin/env python
"""Supplementary Methods, paragraph "Hierarchical TMA design" (the bootstrap interval):
the cluster bootstrap over 13 patients in the nested design.

Patients are resampled with their cores relabelled (the repository's worker with
nested_col = fov_complete, vc_formula carried into every refit); tau2 is vcomp[0].
About 300 cells per core (the interval is driven by the number of patients and
cores, not by the cells per core: sigma2 / n is 0.002 against tau2 of 0.03 or
0.36). n_boot = 100. Output: out/C6b_nested_bootstrap_sims.csv and _summary.csv.
"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from C_lib import (BASE_SEED, FOV, N_WORKERS, NESTED_FORMULA, NESTED_VC, OUT,
                   boot_tau2, fit_melm, sim_nested)

SCEN = [('B_fov0.03_pat0.30', 0.03, 0.30, 30),
        ('C_fov0.36_pat0.006', 0.36, 0.006, 30),
        ('A_fov0_pat0.30', 0.0, 0.30, 10)]
N_PER = 300
SIGMA2 = 0.64
N_BOOT = 100
OFFSET = 500000


def frac(mask):
    return float(np.mean(mask))


if __name__ == '__main__':
    t0 = time.time()
    rows = []
    with Pool(N_WORKERS) as pool:
        for k, (name, tf, tp, n_sims) in enumerate(SCEN):
            for i in range(n_sims):
                seed = BASE_SEED + OFFSET + 1000 * k + i
                df, u_fov, v_pat, cores = sim_nested(seed, n_per=N_PER, tau2_fov=tf,
                                                     tau2_pat=tp, sigma2=SIGMA2)
                reml = fit_melm(df, True, 'patient', NESTED_VC, NESTED_FORMULA)
                tau2_hat = float(reml.vcomp[0])
                args = [(b, df, NESTED_FORMULA, 'patient', seed, 'cluster', NESTED_VC, FOV)
                        for b in range(N_BOOT)]
                draws = np.array(pool.map(boot_tau2, args, chunksize=4))
                ok = draws[~np.isnan(draws)]
                lower = float(np.percentile(ok, 2.5))
                upper = float(np.percentile(ok, 97.5))
                realised = float(np.var(u_fov, ddof=1))
                rows.append(dict(
                    scenario=name, tau2_fov_true=tf, tau2_pat_true=tp, seed=seed,
                    n_cores=int(df[FOV].nunique()), n_cells=int(len(df)),
                    tau2_fov_reml=tau2_hat, pat_reml=float(reml.cov_re.iloc[0, 0]),
                    realised_var_u_fov=realised, ci_lower=lower, ci_upper=upper,
                    width=upper - lower, n_nan_draws=int(np.isnan(draws).sum()),
                    boot_median=float(np.median(ok)), boot_sd=float(ok.std(ddof=1)),
                    covers_pop=bool(lower <= tf <= upper),
                    covers_realised=bool(lower <= realised <= upper),
                    below_pop=bool(tf < lower), above_pop=bool(tf > upper),
                ))
                print(f'{name} sim {i + 1}/{n_sims} tau2_hat {tau2_hat:.4f} '
                      f'[{lower:.4f}, {upper:.4f}] nan {int(np.isnan(draws).sum())} '
                      f'{time.time() - t0:.0f} s', flush=True)
    sims = pd.DataFrame(rows)
    sims.to_csv(f'{OUT}/C6b_nested_bootstrap_sims.csv', index=False)
    out = []
    for name, tf, tp, n_sims in SCEN:
        g = sims[sims.scenario == name]
        n = len(g)
        cp = frac(g.covers_pop)
        out.append(dict(
            scenario=name, tau2_fov_true=tf, tau2_pat_true=tp, n_sims=n, n_boot=N_BOOT,
            n_per=N_PER, coverage_population=cp,
            se_coverage=float(np.sqrt(cp * (1 - cp) / n)),
            coverage_realised=frac(g.covers_realised),
            frac_truth_below=frac(g.below_pop), frac_truth_above=frac(g.above_pop),
            mean_width=float(g.width.mean()), median_width=float(g.width.median()),
            mean_relative_width=float((g.width / g.tau2_fov_reml.clip(lower=1e-12)).mean()),
            mean_tau2_fov_reml=float(g.tau2_fov_reml.mean()),
            sd_tau2_fov_reml=float(g.tau2_fov_reml.std(ddof=1)),
            mean_boot_sd=float(g.boot_sd.mean()),
            mean_nan_draws=float(g.n_nan_draws.mean()), max_nan_draws=int(g.n_nan_draws.max()),
        ))
    summ = pd.DataFrame(out)
    summ.to_csv(f'{OUT}/C6b_nested_bootstrap_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.T.to_string())
    print(f'elapsed {time.time() - t0:.0f} s')
