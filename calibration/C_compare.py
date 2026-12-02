#!/usr/bin/env python
"""Compare the calibration tables of two runs, number by number.

Usage: C_compare.py <folder A> <folder B> [--write <csv>]

The per-simulation tables (*_sims.csv) are matched on the seed (and on the ordering in
C6c, where three orderings share a seed); the summary tables row by row. With the same
seeds the same code gives the same tables up to floating-point rounding, so for every
table the script prints the number of rows, the largest absolute and relative difference
over the numeric columns and the number of differing booleans or labels.
"""
import os
import sys

import numpy as np
import pandas as pd

TABLES = [
    'C2_null_lrt_sims.csv', 'C2_null_lrt_summary.csv', 'C3_power_sims.csv', 'C3_power_summary.csv',
    'C5_bootstrap_cluster_sims.csv', 'C5_bootstrap_cluster_summary.csv',
    'C5_bootstrap_within_sims.csv', 'C5_bootstrap_within_summary.csv',
    'C6_nested_sims.csv', 'C6_nested_summary.csv',
    'C6b_nested_bootstrap_sims.csv', 'C6b_nested_bootstrap_summary.csv',
    'C6c_nested_drift_sims.csv', 'C6c_nested_drift_summary.csv',
    'C9_drift_null_sims.csv', 'C9_drift_null_summary.csv', 'C_post_summary.csv',
]


def compare(a, b, name):
    if name.endswith('_sims.csv'):
        keys = ['seed'] + (['ordering'] if 'ordering' in a.columns else [])
        a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
    out = dict(table=name, rows_a=len(a), rows_b=len(b), columns=len(a.columns),
               same_columns=list(a.columns) == list(b.columns))
    if len(a) != len(b) or not out['same_columns']:
        return out
    max_abs = max_rel = 0.0
    n_other = n_numbers = 0
    worst = ''
    for col in a.columns:
        x, y = a[col], b[col]
        xn, yn = pd.to_numeric(x, errors='coerce'), pd.to_numeric(y, errors='coerce')
        numeric = (xn.notna() | x.isna()) & (yn.notna() | y.isna())
        if x.dtype == bool or not numeric.all():
            n_other += int((x.astype(str) != y.astype(str)).sum())
            continue
        xv, yv = xn.to_numpy(dtype=float), yn.to_numpy(dtype=float)
        n_other += int((np.isnan(xv) != np.isnan(yv)).sum())
        m = ~np.isnan(xv) & ~np.isnan(yv)
        n_numbers += int(m.sum())
        d = np.abs(xv[m] - yv[m])
        if len(d) and d.max() > 0:
            rel = d / np.maximum(np.abs(yv[m]), 1e-300)
            if d.max() > max_abs:
                max_abs, worst = float(d.max()), col
            max_rel = max(max_rel, float(rel[d > 1e-12].max()) if (d > 1e-12).any() else 0.0)
    out.update(numbers=n_numbers, max_abs_difference=max_abs, column_of_max=worst,
               max_relative_difference_above_1e12=max_rel, differing_labels_or_missing=n_other)
    return out


if __name__ == '__main__':
    args = [x for x in sys.argv[1:] if not x.startswith('--')]
    folder_a, folder_b = args[0], args[1]
    rows = []
    for name in TABLES:
        pa, pb = os.path.join(folder_a, name), os.path.join(folder_b, name)
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            rows.append(dict(table=name, rows_a=None if not os.path.isfile(pa) else -1,
                             rows_b=None if not os.path.isfile(pb) else -1))
            continue
        rows.append(compare(pd.read_csv(pa), pd.read_csv(pb), name))
    table = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(table.to_string(index=False))
    if '--write' in sys.argv:
        table.to_csv(sys.argv[sys.argv.index('--write') + 1], index=False)
