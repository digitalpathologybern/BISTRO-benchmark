#!/usr/bin/env python
"""Supplementary Methods, paragraph "Hierarchical TMA design" (size of the test given the
patient, recovery of both variances, the FOV-only model): the nested TMA design.

13 patients with 4 to 13 cores each (drawn per simulation), about 900 cells per core,
sigma2 = 0.64 (the TMA's raw-counts response SD is 1.05), location as the 3-level fixed
effect. Scenarios: A no FOV variance with patient variance 0.30 (LRT calibration with
the null that keeps the patient); B FOV 0.03 and patient 0.30 (the recovery
case); C FOV 0.36 and patient 0.006 (the pattern of the real TMA on raw counts).
Every simulation also fits the single design the code would use without vc_column
(FOV as the only group, OLS as the null) to show what ignoring the patient does.
Outputs: out/C6_nested_sims.csv, out/C6_nested_summary.csv.
"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from C_lib import (BASE_SEED, FOV, N_WORKERS, NESTED_FORMULA, NESTED_VC, OUT,
                   drift_stats, fit_melm, fit_ols, fov_random_effects, lrt_pvalue,
                   sim_nested)

SCEN = [('A_fov0_pat0.30', 0.0, 0.30, 200),
        ('B_fov0.03_pat0.30', 0.03, 0.30, 200),
        ('C_fov0.36_pat0.006', 0.36, 0.006, 200)]
N_PER = 900
SIGMA2 = 0.64
OFFSET = 400000


def worker(args):
    name, tau2_fov, tau2_pat, seed = args
    df, u_fov, v_pat, cores = sim_nested(seed, n_per=N_PER, tau2_fov=tau2_fov,
                                         tau2_pat=tau2_pat, sigma2=SIGMA2)
    ml = fit_melm(df, False, 'patient', NESTED_VC, NESTED_FORMULA)
    reml = fit_melm(df, True, 'patient', NESTED_VC, NESTED_FORMULA)
    null = fit_melm(df, False, 'patient', None, NESTED_FORMULA)
    stat = float(2 * (ml.llf - null.llf))
    re_df = fov_random_effects(reml, 'patient')
    re_df['relative_bias'] = np.exp(re_df['random_intercept']) - 1
    r, p, s, se = drift_stats(re_df, 'relative_bias')
    re_df = re_df.sort_values('fov')
    truth = u_fov[re_df.fov.values]
    corr = (float(np.corrcoef(re_df.random_intercept.values, truth)[0, 1])
            if truth.std() > 0 else np.nan)
    # the single design (what the code fits without vc_column): FOV as the only
    # group, OLS as the null
    ols = fit_ols(df, NESTED_FORMULA)
    single = fit_melm(df, False, FOV, None, NESTED_FORMULA)
    return dict(
        scenario=name, tau2_fov_true=tau2_fov, tau2_pat_true=tau2_pat, seed=seed,
        n_cores=int(df[FOV].nunique()), n_cells=int(len(df)),
        cores_min=int(cores.min()), cores_max=int(cores.max()),
        tau2_fov_ml=float(ml.vcomp[0]), tau2_fov_reml=float(reml.vcomp[0]),
        pat_ml=float(ml.cov_re.iloc[0, 0]), pat_reml=float(reml.cov_re.iloc[0, 0]),
        null_pat_ml=float(null.cov_re.iloc[0, 0]),
        sigma2_reml=float(reml.scale),
        llf_full=float(ml.llf), llf_null=float(null.llf), lrt_stat_raw=stat,
        lrt_p=float(lrt_pvalue(null, ml, n_vc=1)),
        lrt_p_naive=float(lrt_pvalue(null, ml, n_vc=1, boundary=False)),
        bic_full=float(ml.bic), bic_null=float(null.bic),
        delta_bic=float(null.bic - ml.bic),
        converged_ml=bool(ml.converged), converged_reml=bool(reml.converged),
        converged_null=bool(null.converged),
        realised_var_u_fov=float(np.var(u_fov, ddof=1)),
        realised_var_v_pat=float(np.var(v_pat, ddof=1)),
        drift_r=r, drift_p=p, drift_slope=s, blup_true_corr=corr,
        single_tau2_ml=float(single.cov_re.iloc[0, 0]),
        single_lrt_stat=float(2 * (single.llf - ols.llf)),
        single_lrt_p=float(lrt_pvalue(ols, single, n_vc=1)),
    )


def frac(mask):
    return float(np.mean(mask))


if __name__ == '__main__':
    t0 = time.time()
    tasks = []
    for k, (name, tf, tp, n_sims) in enumerate(SCEN):
        for i in range(n_sims):
            tasks.append((name, tf, tp, BASE_SEED + OFFSET + 1000 * k + i))
    with Pool(N_WORKERS) as pool:
        rows = list(pool.imap_unordered(worker, tasks, chunksize=1))
    sims = pd.DataFrame(rows)
    sims.to_csv(f'{OUT}/C6_nested_sims.csv', index=False)
    out = []
    for name, tf, tp, n_sims in SCEN:
        g = sims[sims.scenario == name]
        n = len(g)
        f05 = frac(g.lrt_p < 0.05)
        d05 = frac(g.drift_p < 0.05)
        row = dict(
            scenario=name, tau2_fov_true=tf, tau2_pat_true=tp, n_sims=n,
            n_cores_mean=float(g.n_cores.mean()), n_cells_mean=float(g.n_cells.mean()),
            frac_lrt_p_lt_005=f05, se_lrt=float(np.sqrt(f05 * (1 - f05) / n)),
            frac_lrt_p_lt_001=frac(g.lrt_p < 0.01),
            frac_stat_lt_1e6=frac(g.lrt_stat_raw < 1e-6), frac_p_eq_1=frac(g.lrt_p == 1.0),
            frac_pnaive_lt_005=frac(g.lrt_p_naive < 0.05),
            mean_tau2_fov_ml=float(g.tau2_fov_ml.mean()),
            mean_tau2_fov_reml=float(g.tau2_fov_reml.mean()),
            sd_tau2_fov_reml=float(g.tau2_fov_reml.std(ddof=1)),
            mean_realised_var_u_fov=float(g.realised_var_u_fov.mean()),
            mean_pat_ml=float(g.pat_ml.mean()), mean_pat_reml=float(g.pat_reml.mean()),
            sd_pat_reml=float(g.pat_reml.std(ddof=1)),
            mean_realised_var_v_pat=float(g.realised_var_v_pat.mean()),
            mean_null_pat_ml=float(g.null_pat_ml.mean()),
            mean_sigma2_reml=float(g.sigma2_reml.mean()),
            frac_converged_all=frac(g.converged_ml & g.converged_reml & g.converged_null),
            drift_frac_p_lt_005=d05, se_drift=float(np.sqrt(d05 * (1 - d05) / n)),
            mean_blup_true_corr=float(g.blup_true_corr.mean()),
            single_mean_tau2_ml=float(g.single_tau2_ml.mean()),
            single_frac_p_lt_005=frac(g.single_lrt_p < 0.05),
        )
        if tf > 0:
            row['ratio_tau2_fov_ml_over_true'] = float((g.tau2_fov_ml / tf).mean())
            row['ratio_tau2_fov_reml_over_true'] = float((g.tau2_fov_reml / tf).mean())
            row['se_ratio_reml'] = float((g.tau2_fov_reml / tf).std(ddof=1) / np.sqrt(n))
        row['ratio_pat_reml_over_true'] = float((g.pat_reml / tp).mean())
        row['se_ratio_pat_reml'] = float((g.pat_reml / tp).std(ddof=1) / np.sqrt(n))
        out.append(row)
    summ = pd.DataFrame(out)
    summ.to_csv(f'{OUT}/C6_nested_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.T.to_string())
    print(f'elapsed {time.time() - t0:.0f} s')
