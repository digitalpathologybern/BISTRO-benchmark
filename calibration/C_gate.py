#!/usr/bin/env python
"""Gate of the calibration scripts: one simulated dataset per script, in process, in
about a minute. Run it before the job.

Usage: C_gate.py [--out DIR] [--reference DIR]

For C2, C3, C6, C6c and C9 the first seed of the first setting goes through the script's
own worker; for C5 and C6b three bootstrap draws go through the pipeline's worker. Every
column is printed. With --reference (a folder that holds the *_sims.csv tables of
another run) the rows with the same seed are compared number by number: the same seed
must give the same row. Nothing is written.
"""
import sys
import time

REFERENCE = None
if '--reference' in sys.argv:
    _i = sys.argv.index('--reference')
    REFERENCE = sys.argv[_i + 1]
    del sys.argv[_i:_i + 2]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import C2_null_lrt as c2  # noqa: E402
import C3_power_reml_drift as c3  # noqa: E402
import C6_nested_tma as c6  # noqa: E402
import C6b_nested_bootstrap as c6b  # noqa: E402
import C6c_nested_drift_ordering as c6c  # noqa: E402
import C9_drift_null as c9  # noqa: E402
from C_lib import (BASE_SEED, FORMULA, FOV, NESTED_FORMULA, NESTED_VC, boot_tau2,  # noqa: E402
                   fit_melm, sim_nested, sim_single)

worst = 0.0


def compare(table, row):
    """Largest relative difference between a row and the reference row of the same seed."""
    global worst
    if REFERENCE is None:
        return ''
    ref = pd.read_csv(f'{REFERENCE}/{table}')
    ref = ref[ref.seed == row['seed']]
    if 'ordering' in row:
        ref = ref[ref.ordering == row['ordering']]
    if len(ref) != 1:
        return f' | reference: {len(ref)} rows with this seed'
    ref = ref.iloc[0]
    diffs = []
    for key, val in row.items():
        if key not in ref.index or isinstance(val, str):
            continue
        a, b = float(val), float(ref[key])
        if np.isnan(a) and np.isnan(b):
            continue
        diffs.append(abs(a - b) / max(abs(b), 1e-300) if a != b else 0.0)
    d = max(diffs) if diffs else float('nan')
    worst = max(worst, d)
    return f' | max relative difference to the reference over {len(diffs)} numbers: {d:.3g}'


def show(name, table, row, t0):
    row = {k: v for k, v in row.items() if not k.startswith('_')}
    print(f'{name}: {len(row)} columns in {time.time() - t0:.1f} s{compare(table, row)}')
    print('   ' + ', '.join(row))


if __name__ == '__main__':
    t = time.time()
    name, J, n_per, sigma2, _ = c2.DESIGNS[0]
    show('C2', 'C2_null_lrt_sims.csv', c2.worker((name, J, n_per, sigma2, BASE_SEED + c2.OFFSET)), t)

    t = time.time()
    tau2, J, n_per, sigma2, _ = c3.GRID[0]
    show('C3', 'C3_power_sims.csv', c3.worker((tau2, J, n_per, sigma2, BASE_SEED + c3.OFFSET)), t)

    t = time.time()
    v = c9.VARIANTS[0]
    show('C9', 'C9_drift_null_sims.csv', c9.worker(v[:7] + (BASE_SEED + c9.OFFSET,)), t)

    t = time.time()
    name, tf, tp, _ = c6.SCEN[0]
    show('C6', 'C6_nested_sims.csv', c6.worker((name, tf, tp, BASE_SEED + c6.OFFSET)), t)

    t = time.time()
    scen, tf, tp = c6c.SCEN[0]
    show('C6c', 'C6c_nested_drift_sims.csv',
         c6c.worker((scen, tf, tp, 'real', BASE_SEED + c6c.OFFSET + 1000)), t)

    t = time.time()
    seed = BASE_SEED + 300000
    df, _ = sim_single(100, 50, 0.03, 1.0, seed)
    for scheme in ('cluster', 'within'):
        draws = [boot_tau2((b, df, FORMULA, FOV, seed, scheme, None, None)) for b in range(3)]
        print(f'C5 {scheme}: three draws {np.round(draws, 6).tolist()}')
    print(f'C5: {time.time() - t:.1f} s')

    t = time.time()
    seed = BASE_SEED + c6b.OFFSET
    df, _, _, _ = sim_nested(seed, n_per=c6b.N_PER, tau2_fov=0.03, tau2_pat=0.30,
                             sigma2=c6b.SIGMA2)
    reml = fit_melm(df, True, 'patient', NESTED_VC, NESTED_FORMULA)
    draws = [boot_tau2((b, df, NESTED_FORMULA, 'patient', seed, 'cluster', NESTED_VC, FOV))
             for b in range(3)]
    line = f'C6b: tau2_fov_reml {float(reml.vcomp[0]):.6f}, three draws {np.round(draws, 6).tolist()}'
    if REFERENCE is not None:
        ref = pd.read_csv(f'{REFERENCE}/C6b_nested_bootstrap_sims.csv')
        ref = ref[ref.seed == seed]
        if len(ref) == 1:
            d = abs(float(reml.vcomp[0]) - float(ref.tau2_fov_reml.iloc[0]))
            worst = max(worst, d / float(ref.tau2_fov_reml.iloc[0]))
            line += f' | reference tau2_fov_reml {float(ref.tau2_fov_reml.iloc[0]):.6f} (difference {d:.3g})'
    print(f'{line} in {time.time() - t:.1f} s')
    if REFERENCE is not None:
        print(f'largest relative difference to the reference: {worst:.3g}')
