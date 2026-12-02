#!/usr/bin/env python
"""Check the aggregated pathway table against the per-run pathway tables it was built from.

aggregate/output/pathway_overlap.csv (written by aggregate/aggregate_runs.py) concatenates
<root>/<RUN>/pathway/pathway_analysis_top_<fraction>_HVG_<collection>.csv over the runs. This
script reports, per run of the run list, the rows of the aggregate, the rows of the per-run
files, the rows found on one side only and the rows whose counts differ.

Usage:
    check_aggregate.py --root <cohort root> --aggregate <pathway_overlap.csv> --out <folder>
"""

import argparse
import glob
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASETS = os.path.normpath(os.path.join(HERE, "..", "..", "datasets.csv"))
DEFAULT_AGGREGATE = os.path.normpath(os.path.join(HERE, "..", "..", "aggregate", "output", "pathway_overlap.csv"))
KEY = ["run", "hvg_fraction", "collection", "gs_name", "method"]
RX = re.compile(r"pathway_analysis_top_([0-9.]+)_HVG_([A-Za-z0-9]+)\.csv$")


def read_runs(root, runs):
    parts = []
    for run in runs:
        for p in sorted(glob.glob(os.path.join(root, run, "pathway", "pathway_analysis_top_*_HVG_*.csv"))):
            f, c = RX.search(p).groups()
            t = pd.read_csv(p)
            t["run"], t["hvg_fraction"], t["collection"] = run, f, c
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="cohort output root, one folder per run")
    ap.add_argument("--aggregate", default=DEFAULT_AGGREGATE, help="aggregated pathway_overlap.csv")
    ap.add_argument("--datasets", default=DEFAULT_DATASETS, help="run list (column run)")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args(argv)

    runs = pd.read_csv(args.datasets)["run"].tolist()
    agg = pd.read_csv(args.aggregate, dtype={"hvg_fraction": str})
    per = read_runs(args.root, runs)
    m = agg.merge(per, on=KEY, how="outer", suffixes=("_agg", "_run"), indicator=True)
    both = m["_merge"] == "both"
    m["differs"] = both & ((m["total_genes_overlap_agg"] != m["total_genes_overlap_run"])
                           | (m["total_n_genes_agg"] != m["total_n_genes_run"]))
    rows = []
    for run in runs + sorted(set(agg["run"]) - set(runs)):
        d = m[m["run"] == run]
        rows.append({"run": run, "in_run_list": run in runs, "rows_aggregate": int((agg["run"] == run).sum()),
                     "rows_per_run_files": int((per["run"] == run).sum()),
                     "rows_only_in_aggregate": int((d["_merge"] == "left_only").sum()),
                     "rows_only_in_per_run_files": int((d["_merge"] == "right_only").sum()),
                     "rows_with_differing_counts": int(d["differs"].sum())})
    res = pd.DataFrame(rows)
    res["identical"] = (res["rows_only_in_aggregate"] == 0) & (res["rows_only_in_per_run_files"] == 0) \
        & (res["rows_with_differing_counts"] == 0) & (res["rows_aggregate"] > 0)
    os.makedirs(args.out, exist_ok=True)
    res.to_csv(os.path.join(args.out, "aggregate_check.csv"), index=False)

    held = res[res["rows_aggregate"] > 0]
    print(f"aggregate: {args.aggregate}")
    print(f"  rows {len(agg)}, runs {agg['run'].nunique()}, modified "
          f"{pd.Timestamp(os.path.getmtime(args.aggregate), unit='s', tz='UTC').isoformat(timespec='seconds')}")
    print(f"per-run files under {args.root}: rows {len(per)}, runs {per['run'].nunique()}")
    print(f"runs of the run list absent from the aggregate: {res[(res['rows_aggregate'] == 0) & res['in_run_list']]['run'].tolist()}")
    print(f"runs of the aggregate outside the run list: {res[~res['in_run_list']]['run'].tolist()}")
    print(f"runs held by the aggregate and identical to their per-run files: {int(held['identical'].sum())} of {len(held)}")
    print(f"rows with differing counts: {int(res['rows_with_differing_counts'].sum())}")
    print(res.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
