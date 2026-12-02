#!/usr/bin/env python
"""Supplementary Methods, paragraph "Hierarchical TMA design" (the drift test on the
within-patient core intercepts): the drift test on the FOV-within-patient BLUPs of the
nested TMA design under no drift, as a function of how the cores of one patient are
arranged along the FOV acquisition index.

C6 (scenario B, cores of each patient consecutive along the FOV index) returned
0 of 200 drift p-values below 0.05 where 10 are expected: the patient intercept
absorbs the between-block trend and the FOV BLUPs are nearly centred within each
block, so the OLS slope on the rank axis has far less variance than its iid standard
error assumes. The real in-house CRC TMA is intermediate: 107 patient-labelled cores
in 13 patients form 39 runs of consecutive same-patient cores along the FOV index
(43 if the four unlabelled FOVs are counted as breaks). That sequence is read from
C6c_tma_fov_patient_sequence.csv (columns fov, patient) in the folder named by
BISTRO_CALIBRATION_DATA; the file is not part of the repository. It is derived from the
cell metadata of the TMA run (columns fov and patient; the four FOVs without a patient
label have an empty patient and are dropped, as batch_effect.py drops them), with the
patient recoded to the rank 1 to 13 of its code: the order of the codes is kept, so
every random draw of this script is assigned as with the codes.
Orderings (same cores per patient as the real TMA, 4 to 13): 'blocked' (the real
sequence sorted by patient), 'real' (the real sequence), 'scattered' (a fresh random
permutation of the real sequence per simulation). Scenarios: B (FOV 0.03, patient
0.30) and C (FOV 0.36, patient 0.006, the real TMA's pattern on raw counts). About
300 cells per core, sigma2 = 0.64, location as the fixed effect. Per simulation the
REML nested fit of the code, the drift regression of the code (exp(u) - 1 against the
rank), and the same regression on u, on u + v (FOV plus patient intercept) and on the
true intercepts. Outputs: out/C6c_nested_drift_sims.csv, out/C6c_nested_drift_summary.csv.
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import linregress

from C_lib import (BASE_SEED, DATA, FOV, LOC_BETA, NESTED_FORMULA, NESTED_VC, OUT, drift_stats,
                   fit_melm, fov_random_effects, frame_nested)

SEQ_FILE = os.path.join(DATA, 'C6c_tma_fov_patient_sequence.csv')
if not os.path.isfile(SEQ_FILE):
    raise SystemExit(f'{SEQ_FILE} not found: set BISTRO_CALIBRATION_DATA to the folder that holds it')
SEQ = pd.read_csv(SEQ_FILE).dropna()
SEQ_REAL = SEQ['patient'].astype(int).to_numpy()          # patient of each core, in FOV order
SCEN = [('B_fov0.03_pat0.30', 0.03, 0.30), ('C_fov0.36_pat0.006', 0.36, 0.006)]
ORDERINGS = ['blocked', 'real', 'scattered']
N_SIMS = 150
N_PER = 300
SIGMA2 = 0.64
OFFSET = 550000
N_WORKERS = 4


def sim_from_sequence(seq, seed, tau2_fov, tau2_pat):
    rng = np.random.default_rng(seed)
    pats = np.unique(seq)
    v = {p: (rng.normal(0.0, np.sqrt(tau2_pat)) if tau2_pat > 0 else 0.0) for p in pats}
    u = rng.normal(0.0, np.sqrt(tau2_fov), size=len(seq)) if tau2_fov > 0 else np.zeros(len(seq))
    parts = []
    for j, p in enumerate(seq):
        loc = rng.choice(list(LOC_BETA))
        n = int(rng.integers(N_PER * 2 // 3, N_PER * 4 // 3 + 1))
        parts.append((p, j, loc, v[p] + u[j] + LOC_BETA[loc], n))
    pat = np.concatenate([[f"P{p:02d}"] * n for p, _, _, _, n in parts])
    fov = np.concatenate([[j] * n for _, j, _, _, n in parts])
    loc = np.concatenate([[l] * n for _, _, l, _, n in parts])
    eta = np.concatenate([[e] * n for _, _, _, e, n in parts])
    y = 6.0 + eta + rng.normal(0.0, np.sqrt(SIGMA2), size=len(eta))
    df = frame_nested(y, fov.astype(int), loc, pat)
    v_fov = np.array([v[p] for p in seq])
    return df, u, v_fov


def pval(x, y):
    if np.std(y) == 0:
        return np.nan, np.nan
    r = linregress(x, y)
    return float(r.pvalue), float(r.slope)


def worker(args):
    scen, tau2_fov, tau2_pat, ordering, seed = args
    rng = np.random.default_rng(seed + 7)
    if ordering == 'blocked':
        seq = np.sort(SEQ_REAL)
    elif ordering == 'real':
        seq = SEQ_REAL
    else:
        seq = SEQ_REAL[rng.permutation(len(SEQ_REAL))]
    df, u, v = sim_from_sequence(seq, seed, tau2_fov, tau2_pat)
    reml = fit_melm(df, True, 'patient', NESTED_VC, NESTED_FORMULA)
    re_df = fov_random_effects(reml, 'patient')
    re_df['relative_bias'] = np.exp(re_df['random_intercept']) - 1
    r_code, p_code, s_code, se_code = drift_stats(re_df, 'relative_bias')
    re_df = re_df.sort_values('fov')
    x = np.arange(len(re_df), dtype=float)
    blup_u = re_df['random_intercept'].to_numpy(dtype=float)
    blup_v = re_df['patient_intercept'].to_numpy(dtype=float)
    truth_u = u[re_df['fov'].to_numpy()]
    truth_v = v[re_df['fov'].to_numpy()]
    p_u, _ = pval(x, blup_u)
    p_uv, _ = pval(x, blup_u + blup_v)
    p_tu, _ = pval(x, truth_u)
    p_tuv, _ = pval(x, truth_u + truth_v)
    runs = int((seq[1:] != seq[:-1]).sum() + 1)
    return dict(
        scenario=scen, tau2_fov_true=tau2_fov, tau2_pat_true=tau2_pat, ordering=ordering,
        seed=seed, n_cores=len(seq), n_cells=int(len(df)), n_runs=runs,
        tau2_fov_reml=float(reml.vcomp[0]), pat_reml=float(reml.cov_re.iloc[0, 0]),
        drift_r=r_code, drift_p=p_code, drift_slope=s_code, drift_se=se_code,
        drift_p_u=p_u, drift_p_u_plus_v=p_uv, drift_p_true_u=p_tu,
        drift_p_true_u_plus_v=p_tuv,
        blup_sd=float(np.std(blup_u, ddof=1)), true_sd=float(np.std(truth_u, ddof=1)),
        within_patient_mean_abs_blup=float(
            re_df.groupby('patient')['random_intercept'].mean().abs().mean()),
    )


def frac(mask):
    return float(np.nanmean(mask))


if __name__ == '__main__':
    t0 = time.time()
    tasks = []
    k = 0
    for scen, tf, tp in SCEN:
        for ordering in ORDERINGS:
            for i in range(N_SIMS):
                tasks.append((scen, tf, tp, ordering, BASE_SEED + OFFSET + 1000 * k + i))
            k += 1
    with Pool(N_WORKERS) as pool:
        rows = list(pool.imap_unordered(worker, tasks, chunksize=2))
    sims = pd.DataFrame(rows)
    sims.to_csv(f'{OUT}/C6c_nested_drift_sims.csv', index=False)
    out = []
    for scen, tf, tp in SCEN:
        for ordering in ORDERINGS:
            g = sims[(sims.scenario == scen) & (sims.ordering == ordering)]
            n = len(g)
            f = frac(g.drift_p < 0.05)
            out.append(dict(
                scenario=scen, tau2_fov_true=tf, tau2_pat_true=tp, ordering=ordering,
                n_sims=n, n_cores=int(g.n_cores.iloc[0]), mean_runs=float(g.n_runs.mean()),
                frac_drift_p_lt_005_code=f, se=float(np.sqrt(f * (1 - f) / n)),
                frac_drift_p_lt_001_code=frac(g.drift_p < 0.01),
                frac_p_lt_005_on_u=frac(g.drift_p_u < 0.05),
                frac_p_lt_005_on_u_plus_v=frac(g.drift_p_u_plus_v < 0.05),
                frac_p_lt_005_true_u=frac(g.drift_p_true_u < 0.05),
                frac_p_lt_005_true_u_plus_v=frac(g.drift_p_true_u_plus_v < 0.05),
                mean_tau2_fov_reml=float(g.tau2_fov_reml.mean()),
                mean_pat_reml=float(g.pat_reml.mean()),
                mean_blup_sd=float(g.blup_sd.mean()), mean_true_sd=float(g.true_sd.mean()),
                mean_within_patient_mean_abs_blup=float(g.within_patient_mean_abs_blup.mean()),
                expected_null=0.05,
            ))
    summ = pd.DataFrame(out)
    summ.to_csv(f'{OUT}/C6c_nested_drift_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.T.to_string())
    print(f'elapsed {time.time() - t0:.0f} s')
