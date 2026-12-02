#!/usr/bin/env python
"""
Compare the tables of two runs of custom_genes.py, for example on two cohort output roots:
which tables are identical, and for the others which rows changed.

    python compare_outputs.py --a <output folder A> --b <output folder B> [--out <folder>]

Writes comparison_tables.csv (one row per table: rows in A and B, rows that differ) and
comparison_recovery.csv (every slide, layer, fraction and ranking whose n_sel differs) to --out
(default: folder B), and prints both.
"""

import argparse
import os

import pandas as pd

KEYS = {
    "supp_table_custom_genes.csv": ["target"],
    "qc_thresholds.csv": ["slide"],
    "qc_fate_all_genes.csv": ["slide", "gene"],
    "recovery.csv": ["slide", "layer", "fraction", "ranking"],
    "recovery_by_type.csv": ["slide", "layer", "fraction", "ranking", "type"],
    "addon_selection_long.csv": ["slide", "target", "layer", "fraction", "ranking"],
    "addon_selection_by_target.csv": ["slide", "target", "ranking", "fraction"],
    "mask_reproduction.csv": ["slide", "layer", "fraction"],
    "mean_variance_raw.csv": ["slide", "gene"],
    "mean_variance_summary.csv": ["slide"],
    "marker_readout.csv": ["fraction", "layer", "ranking", "cell_group"],
    "marker_readout_summary.csv": ["fraction", "layer", "ranking"],
    "marker_readout_by_group.csv": ["fraction", "ranking", "cell_group"],
    "marker_readout_all_markers.csv": ["fraction", "layer", "ranking", "cell_group"],
    "marker_groups.csv": ["gene", "group"],
    "pathway_membership.csv": ["target"],
    "vendor_metrics.csv": ["slide"],
}


def differing_rows(a, b, keys, rtol=1e-9):
    """Number of key values present in only one table, and of shared keys whose row differs."""
    a, b = a.set_index(keys).sort_index(), b.set_index(keys).sort_index()
    only = len(a.index.symmetric_difference(b.index))
    shared = a.index.intersection(b.index)
    a, b = a.loc[shared], b.loc[shared]
    diff = pd.Series(False, index=shared)
    for col in a.columns.intersection(b.columns):
        x, y = a[col], b[col]
        numeric = all(pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v) for v in (x, y))
        if numeric:
            d = ~(((x - y).abs() <= rtol * (x.abs() + y.abs()) + 1e-12) | (x.isna() & y.isna()))
        else:
            d = ~((x.astype(str) == y.astype(str)) | (x.isna() & y.isna()))
        diff |= d.to_numpy()
    return only, int(diff.sum()), list(a.columns.symmetric_difference(b.columns))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or args.b
    os.makedirs(out, exist_ok=True)
    rows = []
    for name, keys in KEYS.items():
        pa, pb = os.path.join(args.a, name), os.path.join(args.b, name)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            rows.append({"table": name, "status": "missing in A or B"})
            continue
        a, b = pd.read_csv(pa), pd.read_csv(pb)
        only, diff, cols = differing_rows(a, b, keys)
        rows.append({"table": name, "rows_a": len(a), "rows_b": len(b), "keys_in_one_only": only,
                     "rows_differing": diff, "columns_in_one_only": "; ".join(cols),
                     "status": "identical" if not (only or diff or cols) else "differs"})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, "comparison_tables.csv"), index=False)
    print(summary.to_string(index=False))

    keys = KEYS["recovery.csv"]
    a = pd.read_csv(os.path.join(args.a, "recovery.csv")).set_index(keys)
    b = pd.read_csv(os.path.join(args.b, "recovery.csv")).set_index(keys)
    j = a[["n_ret", "n_sel"]].join(b[["n_ret", "n_sel"]], lsuffix="_a", rsuffix="_b", how="outer")
    changed = j[(j["n_sel_a"] != j["n_sel_b"]) | (j["n_ret_a"] != j["n_ret_b"])].reset_index()
    changed.to_csv(os.path.join(out, "comparison_recovery.csv"), index=False)
    print(f"\nrecovery: {len(changed)} of {len(j)} cells differ")
    if len(changed):
        print(changed.to_string(index=False))


if __name__ == "__main__":
    main()
