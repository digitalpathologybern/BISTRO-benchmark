#!/usr/bin/env python
"""Compare two runs of compute_pathway_ratio.py, for example on two cohort roots.

Reports, per run and method, how many rows of pathway_ratio_sets.csv differ in G, n_selected, K
or observed; how many per-slide medians and numbers of summarized sets differ; and the changes of
the across-slide summary. A run and method without a differing row has the same result on both
sides.

Usage:
    compare_outputs.py --a <output folder A> --b <output folder B> --out <folder>
"""

import argparse
import os

import pandas as pd

KEY = ["run", "collection", "gs_name", "method", "fraction"]
COUNTS = ["G", "n_selected", "K", "observed"]
TOL = 1e-9


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="first output folder (reference)")
    ap.add_argument("--b", required=True, help="second output folder")
    ap.add_argument("--out", required=True, help="folder for the comparison tables")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
    print(f"A: {os.path.abspath(args.a)}")
    print(f"B: {os.path.abspath(args.b)}")

    a = pd.read_csv(os.path.join(args.a, "pathway_ratio_sets.csv"), usecols=KEY + COUNTS)
    b = pd.read_csv(os.path.join(args.b, "pathway_ratio_sets.csv"), usecols=KEY + COUNTS)
    print(f"runs only in A: {sorted(set(a['run']) - set(b['run']))}")
    print(f"runs only in B: {sorted(set(b['run']) - set(a['run']))}")
    m = a.merge(b, on=KEY, how="inner", suffixes=("_a", "_b"))
    for c in COUNTS:
        m[f"{c}_differs"] = m[f"{c}_a"] != m[f"{c}_b"]
    m["any_differs"] = m[[f"{c}_differs" for c in COUNTS]].any(axis=1)
    by = m.groupby(["run", "method"], sort=False).agg(
        rows=("any_differs", "size"), rows_differing=("any_differs", "sum"),
        **{f"rows_{c}_differing": (f"{c}_differs", "sum") for c in COUNTS}).reset_index()
    by.to_csv(os.path.join(args.out, "compare_sets_by_run_method.csv"), index=False)
    changed = by[by["rows_differing"] > 0]
    print(f"per-set rows compared: {len(m)}; differing: {int(m['any_differs'].sum())}")
    print(f"run and method pairs with a difference: {len(changed)} of {len(by)}; runs with a difference: "
          f"{changed['run'].nunique()} of {by['run'].nunique()}")
    k = m[m["fraction"] == 1.0].drop_duplicates(["run", "collection", "gs_name"])
    kr = k.groupby(["run", "collection"], sort=False)["K_differs"].sum().unstack("collection")
    kr.to_csv(os.path.join(args.out, "compare_K_by_run.csv"))
    print("sets whose K differs, per run and collection:")
    print(kr.to_string())

    skey = ["run", "collection", "method", "fraction"]
    la = pd.read_csv(os.path.join(args.a, "pathway_ratio_slides.csv"), usecols=skey + ["n_sets", "ratio_median"])
    lb = pd.read_csv(os.path.join(args.b, "pathway_ratio_slides.csv"), usecols=skey + ["n_sets", "ratio_median"])
    sl = la.merge(lb, on=skey, how="inner", suffixes=("_a", "_b"))
    sl = sl[sl["fraction"] < 1]
    sl["change"] = sl["ratio_median_b"] - sl["ratio_median_a"]
    sl["differs"] = sl["change"].abs() > TOL
    sl.to_csv(os.path.join(args.out, "compare_slides.csv"), index=False)
    g = sl.groupby("collection", sort=False)
    print("per-slide medians (fractions below 1):")
    print(pd.DataFrame({"rows": g.size(), "differing": g["differs"].sum(), "share_differing": g["differs"].mean().round(3),
                        "largest_absolute_change": g["change"].apply(lambda x: x.abs().max()).round(3)}).to_string())
    ns = sl.drop_duplicates(["run", "collection"])
    ns = ns[ns["n_sets_a"] != ns["n_sets_b"]]
    print(f"slides whose number of summarized sets differs: {ns.groupby('collection').size().to_dict()}")
    if len(ns):
        print(ns[["run", "collection", "n_sets_a", "n_sets_b"]].to_string(index=False))

    skey = ["collection", "slide_set", "method", "fraction"]
    sa = pd.read_csv(os.path.join(args.a, "pathway_ratio_summary.csv"))
    sb = pd.read_csv(os.path.join(args.b, "pathway_ratio_summary.csv"))
    s = sa.merge(sb, on=skey, how="inner", suffixes=("_a", "_b"))
    for c in ["median_of_slide_medians", "boot_lo", "boot_hi", "n_slides_above_1", "n_slides_below_1"]:
        s[f"{c}_change"] = s[f"{c}_b"] - s[f"{c}_a"]
    s["median_differs_at_two_decimals"] = s["median_of_slide_medians_a"].round(2) != s["median_of_slide_medians_b"].round(2)
    s["counts_against_1_differ"] = (s["n_slides_above_1_change"] != 0) | (s["n_slides_below_1_change"] != 0)
    s["interval_side_of_1_differs"] = (((s["boot_lo_a"] > 1) | (s["boot_hi_a"] < 1)) != ((s["boot_lo_b"] > 1) | (s["boot_hi_b"] < 1)))
    s.to_csv(os.path.join(args.out, "compare_summary.csv"), index=False)
    d = s[(s["slide_set"] == "all") & (s["fraction"] < 1)]
    g = d.groupby("collection", sort=False)
    print("across-slide summary (all slides, fractions below 1):")
    print(pd.DataFrame({"rows": g.size(), "median_differs_at_two_decimals": g["median_differs_at_two_decimals"].sum(),
                        "largest_absolute_change_of_the_median": g["median_of_slide_medians_change"].apply(lambda x: x.abs().max()).round(3),
                        "counts_against_1_differ": g["counts_against_1_differ"].sum(),
                        "interval_side_of_1_differs": g["interval_side_of_1_differs"].sum()}).to_string())
    top = d.assign(a=d["median_of_slide_medians_change"].abs()).sort_values("a", ascending=False).groupby("collection", sort=False).head(3)
    print("largest changes of the across-slide median:")
    print(top[["collection", "method", "fraction", "median_of_slide_medians_a", "median_of_slide_medians_b"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
