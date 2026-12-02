#!/usr/bin/env python
"""Every number the Supplementary Methods calibration section quotes, read from the
per-simulation tables of this folder's scripts.

Usage: C_numbers.py [--out DIR]

Reads the *_sims.csv tables of the output folder and writes
supplementary_methods_numbers.csv there: one row per quoted number with its paragraph,
its value, the number of simulations, the binomial standard error where it is a rate, the
table and the rule that gives it. The drift test of the pipeline regresses the random
intercepts u_j on the FOV index, so the drift rows are computed on u_j; the same rates on
the relative bias exp(u_j) - 1 are written beside them.
"""
import os
import sys

OUT = os.environ.get('BISTRO_CALIBRATION_OUT') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
if '--out' in sys.argv:
    OUT = sys.argv[sys.argv.index('--out') + 1]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

rows = []


def add(paragraph, quantity, value, n=None, table='', rule='', rate=False):
    se = float(np.sqrt(value * (1 - value) / n)) if rate and n else np.nan
    rows.append(dict(paragraph=paragraph, quantity=quantity, value=value, n=n, se=se, table=table, rule=rule))


def read(name):
    return pd.read_csv(os.path.join(OUT, name))


# ---- Size of the FOV-effect test ------------------------------------------------
c2 = read('C2_null_lrt_sims.csv')
P, T = 'Size of the FOV-effect test', 'C2_null_lrt_sims.csv'
for design, g in c2.groupby('design', sort=False):
    add(P, f'{design}: rejected at alpha 0.05', (g.lrt_p < 0.05).mean(), len(g), T, 'lrt_p < 0.05', True)
    add(P, f'{design}: rejected at alpha 0.01', (g.lrt_p < 0.01).mean(), len(g), T, 'lrt_p < 0.01', True)
    add(P, f'{design}: statistic zero (tau2 at its lower bound)', (g.lrt_stat_raw <= 0).mean(), len(g), T,
        'lrt_stat_raw <= 0', True)
add(P, 'pooled: rejected at alpha 0.05', (c2.lrt_p < 0.05).mean(), len(c2), T, 'lrt_p < 0.05', True)
add(P, 'pooled: rejected at alpha 0.01', (c2.lrt_p < 0.01).mean(), len(c2), T, 'lrt_p < 0.01', True)
add(P, 'pooled: rejected at alpha 0.05 with the chi-squared(1) reference alone', (c2.lrt_p_naive < 0.05).mean(),
    len(c2), T, 'lrt_p_naive < 0.05', True)
add(P, 'pooled: statistic above 0 and below 1e-3 (read as zero by a tolerance of 1e-3)',
    ((c2.lrt_stat_raw > 0) & (c2.lrt_stat_raw < 1e-3)).mean(), len(c2), T, '0 < lrt_stat_raw < 1e-3', True)

# ---- Power and Estimation ---------------------------------------------------------
c3 = read('C3_power_sims.csv')
T = 'C3_power_sims.csv'
for (n_per, sigma2, tau2, J), g in c3.groupby(['n_per', 'sigma2_true', 'tau2_true', 'J'], sort=True):
    tag = f'tau2 {tau2:g}, J {J}, FOVs of about {n_per} cells, sigma2 {sigma2:g}'
    add('Power', f'{tag}: power at alpha 0.05', (g.lrt_p < 0.05).mean(), len(g), T, 'lrt_p < 0.05', True)
    add('Estimation', f'{tag}: REML tau2 over true', (g.tau2_reml / tau2).mean(), len(g), T, 'mean(tau2_reml) / tau2')
    add('Estimation', f'{tag}: ML tau2 over true', (g.tau2_ml / tau2).mean(), len(g), T, 'mean(tau2_ml) / tau2')

# ---- Interval ---------------------------------------------------------------------
for scheme in ('cluster', 'within'):
    T = f'C5_bootstrap_{scheme}_sims.csv'
    c5 = read(T)
    for tau2, g in c5.groupby('tau2_true', sort=False):
        add('Interval', f'{scheme} bootstrap, tau2 {tau2:g}: interval contains the true tau2', g.covers_pop.mean(),
            len(g), T, 'ci_lower <= tau2 <= ci_upper', True)
        add('Interval', f'{scheme} bootstrap, tau2 {tau2:g}: true tau2 above the interval', g.above_pop.mean(),
            len(g), T, 'tau2 > ci_upper', True)
        add('Interval', f'{scheme} bootstrap, tau2 {tau2:g}: bootstrap mean minus the point estimate',
            (g.boot_mean - g.tau2_reml).mean(), len(g), T, 'mean(boot_mean - tau2_reml)')

# ---- Drift test -------------------------------------------------------------------
c9 = read('C9_drift_null_sims.csv')
P, T = 'Drift test', 'C9_drift_null_sims.csv'
null = c9[c9.true_slope == 0]
add(P, 'no drift, pooled: rejected at alpha 0.05, u_j on the FOV index', (null.drift_p_u < 0.05).mean(), len(null), T,
    'drift_p_u < 0.05 where true_slope == 0', True)
add(P, 'no drift, pooled: rejected at alpha 0.01, u_j on the FOV index', (null.drift_p_u < 0.01).mean(), len(null), T,
    'drift_p_u < 0.01 where true_slope == 0', True)
add(P, 'no drift, pooled: rejected at alpha 0.05, relative bias on the FOV index', (null.drift_p < 0.05).mean(),
    len(null), T, 'drift_p < 0.05 where true_slope == 0', True)
add(P, 'no drift, pooled: rejected at alpha 0.01, relative bias on the FOV index', (null.drift_p < 0.01).mean(),
    len(null), T, 'drift_p < 0.01 where true_slope == 0', True)
add(P, 'no drift, pooled: rejected at alpha 0.05, the true intercepts', (null.truth_drift_p < 0.05).mean(), len(null),
    T, 'truth_drift_p < 0.05 where true_slope == 0', True)
for variant, g in null.groupby('variant', sort=True):
    add(P, f'{variant}: rejected at alpha 0.05, u_j on the FOV index', (g.drift_p_u < 0.05).mean(), len(g), T,
        'drift_p_u < 0.05', True)
g = c9[c9.variant.str.startswith('g_')]
add(P, 'true drift of 0.002 per rank, tau2 0.03, FOVs of 50 cells: slope of u_j over the slope of the true intercepts',
    g.drift_slope_u.mean() / g.truth_drift_slope.mean(), len(g), T, 'mean(drift_slope_u) / mean(truth_drift_slope)')
add(P, 'same setting: slope of the relative bias over the slope of the true intercepts',
    g.drift_slope.mean() / g.truth_drift_slope.mean(), len(g), T, 'mean(drift_slope) / mean(truth_drift_slope)')
add(P, 'same setting: power at alpha 0.05, u_j on the FOV index', (g.drift_p_u < 0.05).mean(), len(g), T,
    'drift_p_u < 0.05', True)
add(P, 'same setting: power at alpha 0.05, relative bias on the FOV index', (g.drift_p < 0.05).mean(), len(g), T,
    'drift_p < 0.05', True)
add(P, 'same setting: power at alpha 0.05, the true intercepts', (g.truth_drift_p < 0.05).mean(), len(g), T,
    'truth_drift_p < 0.05', True)
add(P, 'same setting: end-to-end drift over 100 FOVs', float(np.exp(0.002 * 99) - 1), None, '', 'exp(0.002 * 99) - 1')

# ---- Hierarchical TMA design ------------------------------------------------------
c6 = read('C6_nested_sims.csv')
P, T = 'Hierarchical TMA design', 'C6_nested_sims.csv'
a = c6[c6.scenario.str.startswith('A_')]
b = c6[c6.scenario.str.startswith('B_')]
c = c6[c6.scenario.str.startswith('C_')]
add(P, 'core variance 0, patient variance 0.30: rejected at alpha 0.05', (a.lrt_p < 0.05).mean(), len(a), T,
    'lrt_p < 0.05', True)
add(P, 'core variance 0.03, patient variance 0.30: detected at alpha 0.05', (b.lrt_p < 0.05).mean(), len(b), T,
    'lrt_p < 0.05', True)
add(P, 'core variance 0.03: REML core variance over true', (b.tau2_fov_reml / 0.03).mean(), len(b), T,
    'mean(tau2_fov_reml) / 0.03')
add(P, 'core variance 0.36: REML core variance over true', (c.tau2_fov_reml / 0.36).mean(), len(c), T,
    'mean(tau2_fov_reml) / 0.36')
add(P, 'patient variance 0.30 (core variance 0.03): REML patient variance over true', (b.pat_reml / 0.30).mean(),
    len(b), T, 'mean(pat_reml) / 0.30')
add(P, 'patient variance 0.006: REML patient variance at the boundary', (c.pat_reml < 1e-6).mean(), len(c), T,
    'pat_reml < 1e-6', True)
add(P, 'core variance 0, patient variance 0.30: tau2 of the FOV-only model', a.single_tau2_ml.mean(), len(a), T,
    'mean(single_tau2_ml)')
T = 'C6b_nested_bootstrap_sims.csv'
c6b = read(T)
for scen, label in (('B_', 'core variance 0.03'), ('C_', 'core variance 0.36')):
    g = c6b[c6b.scenario.str.startswith(scen)]
    add(P, f'bootstrap over the patients, {label}: interval contains the true core variance', g.covers_pop.mean(),
        len(g), T, 'ci_lower <= tau2_fov <= ci_upper', True)
T = 'C6c_nested_drift_sims.csv'
c6c = read(T)
for scen, label in (('C_', 'patient variance 0.006'), ('B_', 'patient variance 0.30')):
    for ordering in ('real', 'blocked', 'scattered'):
        g = c6c[c6c.scenario.str.startswith(scen) & (c6c.ordering == ordering)]
        add(P, f'drift test, {label}, {ordering} patient sequence: rejected at alpha 0.05, u_j on the FOV index',
            (g.drift_p_u < 0.05).mean(), len(g), T, 'drift_p_u < 0.05', True)
        add(P, f'drift test, {label}, {ordering} patient sequence: rejected at alpha 0.05, relative bias',
            (g.drift_p < 0.05).mean(), len(g), T, 'drift_p < 0.05', True)

table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT, 'supplementary_methods_numbers.csv'), index=False)
pd.set_option('display.width', 250)
pd.set_option('display.max_rows', 500)
pd.set_option('display.max_colwidth', 110)
print(table[['paragraph', 'quantity', 'value', 'n', 'se']].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
