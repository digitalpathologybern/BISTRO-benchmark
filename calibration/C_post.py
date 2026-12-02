#!/usr/bin/env python
"""Supplementary Methods, paragraphs "Size of the FOV-effect test" and "Drift test": the
pooled quantities derived from the per-simulation tables of C2, C3 and C9.
Output: out/C_post_summary.csv and printed lines."""
import numpy as np
import pandas as pd
from scipy.stats import chi2

from C_lib import OUT

rows = []


def add(name, value, note=''):
    rows.append(dict(quantity=name, value=value, note=note))
    print(f'{name}: {value} {note}')


c2 = pd.read_csv(f'{OUT}/C2_null_lrt_sims.csv')
n = len(c2)
f = (c2.lrt_p < 0.05).mean()
add('C2 pooled frac p<0.05 (mixture, code)', f, f'n={n}, se={np.sqrt(f*(1-f)/n):.4f}, asymptotic expectation 0.05')
f = (c2.lrt_p_naive < 0.05).mean()
add('C2 pooled frac p<0.05 (naive chi2_1)', f, f'n={n}, se={np.sqrt(f*(1-f)/n):.4f}, asymptotic expectation 0.025')
f = (c2.lrt_p < 0.01).mean()
add('C2 pooled frac p<0.01 (mixture)', f, f'n={n}')
f = (c2.lrt_stat_raw <= 0).mean()
add('C2 pooled frac stat<=0 (p=1)', f, f'n={n}, asymptotic 0.5')
for d, g in c2.groupby('design'):
    pos = g.lrt_stat_raw[g.lrt_stat_raw > 1e-6]
    add(f'C2 {d} mean of positive statistics', pos.mean(), 'chi2_1 expectation 1.0')
    add(f'C2 {d} 95th percentile of positive statistics', np.percentile(pos, 95),
        f'chi2_1 expectation {chi2.ppf(0.95, 1):.3f}')
    add(f'C2 {d} frac positive stats > 3.841', (pos > chi2.ppf(0.95, 1)).mean(),
        'chi2_1 expectation 0.05')
    add(f'C2 {d} frac positive stats > 2.706', (pos > chi2.ppf(0.90, 1)).mean(),
        'chi2_1 expectation 0.10')

c3 = pd.read_csv(f'{OUT}/C3_power_sims.csv')
c9 = pd.read_csv(f'{OUT}/C9_drift_null_sims.csv')
null9 = c9[c9.true_slope == 0]
pooled = pd.concat([c3[['drift_p']], null9[['drift_p']]])
n = len(pooled)
f = (pooled.drift_p < 0.05).mean()
add('Drift null pooled frac p<0.05 (C3 grid + C9 null variants)', f,
    f'n={n}, se={np.sqrt(f*(1-f)/n):.4f}')
f = (pooled.drift_p < 0.01).mean()
add('Drift null pooled frac p<0.01', f, f'n={n}')
f = (null9.truth_drift_p < 0.05).mean()
add('C9 null variants: frac p<0.05 of the regression on the TRUE intercepts', f,
    f'n={len(null9)} (exactly calibrated by construction; the same seeds)')
f = (null9.drift_p < 0.05).mean()
add('C9 null variants: frac p<0.05 on the BLUP relative bias', f, f'n={len(null9)}')
g = c9[c9.variant.str.startswith('g_')]
att = g.drift_slope.mean() / g.truth_drift_slope.mean()
add('C9 g: slope on BLUPs / slope on true intercepts', att,
    'predicted shrinkage n tau2 / (n tau2 + sigma2) = 50*0.03/(1.5+1) = 0.60')
d = c9[c9.variant.str.startswith('d_')]
add('C9 d: slope on BLUPs / true slope (tau2 = 0 beyond the drift)',
    d.drift_slope.mean() / 0.002, 'REML tau2 absorbs the trend variance (0.0037)')
for (tau2, J, n_per), gg in c3.groupby(['tau2_true', 'J', 'n_per']):
    q = np.percentile(gg.tau2_reml / tau2, [2.5, 50, 97.5])
    add(f'C3 tau2={tau2} J={J} n={n_per}: quantiles of tau2_reml/true (2.5, 50, 97.5)',
        f'{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}', f'sd of ratio {np.std(gg.tau2_reml/tau2, ddof=1):.3f}')
    add(f'C3 tau2={tau2} J={J} n={n_per}: frac REML at boundary (<1e-6)',
        (gg.tau2_reml < 1e-6).mean())
pd.DataFrame(rows).to_csv(f'{OUT}/C_post_summary.csv', index=False)
