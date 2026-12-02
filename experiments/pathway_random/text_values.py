#!/usr/bin/env python
"""Print, from the tables of compute_pathway_ratio.py, the values quoted in the text.

Nothing is computed beyond selecting rows and taking minima, maxima and counts over methods or
slides: every number printed here is a cell of a table in --tables. The first lines give the
status (preview or final), the cohort root and the code commit of those tables.

Usage: text_values.py --tables <output folder of compute_pathway_ratio.py>
"""

import argparse
import json
import os

import pandas as pd

METHODS = ["none", "cpm", "cp10k", "cp100", "tmm", "scran", "deseq2", "areaNorm", "scTransform",
           "spanorm-logpac", "spanorm-pearson"]
FRACTIONS = [0.1, 0.25, 0.5, 0.75]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True)
    args = ap.parse_args(argv)
    pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_rows", 500)

    def read(name):
        return pd.read_csv(os.path.join(args.tables, name))

    man = json.load(open(os.path.join(args.tables, "pathway_ratio_manifest.json")))
    summ, slides, rnd = read("pathway_ratio_summary.csv"), read("pathway_ratio_slides.csv"), read("pathway_ratio_random_slides.csv")
    spread, pairs, sps = read("pathway_ratio_spread_summary.csv"), read("pathway_ratio_spread_pairs.csv"), read("pathway_ratio_spread_slides.csv")
    status = set(summ["status"]) | set(slides["status"]) | {man["status"]}
    if len(status) != 1:
        raise SystemExit(f"the tables of {args.tables} carry more than one status: {sorted(status)}")

    print(f"status: {man['status'].upper()}" + (f" ({man['note']})" if man.get("note") else ""))
    print(f"root: {man['root']}")
    print(f"tables: {os.path.abspath(args.tables)}")
    print(f"created: {man['created']}; code commit {man['code'].get('commit')}"
          f"{' with uncommitted changes' if man['code'].get('uncommitted_changes_in_folder') else ''}")
    print(f"runs: {len(man['runs'])} (missing: {man['runs_missing']}; left out of the second slide set: {man['leave_out_runs']})")
    print(f"bootstrap: {man['n_boot']} resamples over slides, seed {man['seed']}; random reference: {man['n_random']} random "
          f"gene sets per slide, seed {man['seed_random']}")
    print(f"runs with gene names matched only after the replacement: {man['runs_with_genes_matched_only_after_replacement']}")
    check_file = os.path.join(args.tables, "pathway_table_check_runs.csv")
    if os.path.isfile(check_file):
        conv = pd.read_csv(check_file)
        print(f"\n== pathway tables of the runs against the counts of the masks ({check_file})")
        print(f"runs compared {len(conv)}, counts compared {conv['counts'].sum()}, equal to the counts with the gene names "
              f"matched {conv['equal_to_names_matched'].sum()}")
        print(conv[["run", "pathway_tables_hold", "counts", "equal_to_names_matched", "genes_matched_only_after_replacement",
                    "counts_changed_by_name_matching", "total_n_genes_of_table"]].to_string(index=False))
    else:
        print(f"pathway tables of the runs: not compared ({check_file} absent)")

    summ = summ[summ["fraction"].isin(FRACTIONS)]
    for c in summ["collection"].unique():
        for ss in summ["slide_set"].unique():
            d = summ[(summ["collection"] == c) & (summ["slide_set"] == ss)].copy()
            n = d["n_slides"].iloc[0]
            print(f"\n== {c}, slides: {ss} (n = {n})")
            ref = d.drop_duplicates("fraction").set_index("fraction")
            print("random reference of the across-slide median (median [central 95% range] over the random gene sets), and the "
                  "number of slides a random gene set puts above 1 / below 1 (median [95% range]):")
            for f, r in ref.iterrows():
                print(f"  {f:g}: {r.random_median_of_slide_medians:.2f} [{r.random_lo:.2f}, {r.random_hi:.2f}]; above 1: "
                      f"{r.random_n_slides_above_1:g} [{r.random_n_slides_above_1_lo:g}, {r.random_n_slides_above_1_hi:g}]; below 1: "
                      f"{r.random_n_slides_below_1:g} [{r.random_n_slides_below_1_lo:g}, {r.random_n_slides_below_1_hi:g}]")
            same = d.groupby("fraction")[["random_median_of_slide_medians", "random_lo", "random_hi"]].nunique().max().max() == 1
            print(f"  the same reference for the 11 methods at each fraction: {bool(same)}")
            d["cell"] = [f"{r.median_of_slide_medians:.2f} [{r.boot_lo:.2f}, {r.boot_hi:.2f}] "
                         f"{r.n_slides_above_random_range}/{r.n_slides_within_random_range}/{r.n_slides_below_random_range}"
                         for r in d.itertuples()]
            print("median across slides [95% bootstrap interval over slides] slides above/within/below the central 95% range "
                  "of random gene sets on the slide")
            print(d.pivot(index="method", columns="fraction", values="cell").loc[METHODS].to_string())
            print("across-slide median against the 95% range of its random reference:")
            print(d.pivot(index="method", columns="fraction", values="median_vs_random_range").loc[METHODS].to_string())
            d["boot"] = ["above" if r.boot_lo > r.random_median_of_slide_medians else
                         "below" if r.boot_hi < r.random_median_of_slide_medians else "includes" for r in d.itertuples()]
            print("bootstrap interval against the random value of the across-slide median:")
            print(d.pivot(index="method", columns="fraction", values="boot").loc[METHODS].to_string())
            d["vs1"] = [f"{r.n_slides_above_1}/{r.n_slides_below_1}/{r.n_slides_equal_1}" for r in d.itertuples()]
            print("slides above/below/equal to 1 (not calibrated: compare with the random numbers above):")
            print(d.pivot(index="method", columns="fraction", values="vs1").loc[METHODS].to_string())

    print("\n== number of sets with K >= min_k per slide (n_sets), and the random per-slide median at fraction 0.1 "
          "(median [central 95% range])")
    ns = slides.drop_duplicates(["run", "collection"]).pivot(index="run", columns="collection", values="n_sets")
    r10 = rnd[rnd["fraction"] == 0.1].copy()
    r10["cell"] = [f"{r.random_median:.2f} [{r.random_lo:.2f}, {r.random_hi:.2f}]" for r in r10.itertuples()]
    ns = ns.join(r10.pivot(index="run", columns="collection", values="cell"), rsuffix=" random at 0.1")
    print(ns.loc[list(dict.fromkeys(slides["run"]))].to_string())
    print(slides.drop_duplicates(["run", "collection"]).groupby("collection")["n_sets"].agg(["min", "max"]).to_string())

    a = summ[summ["slide_set"] == "all"].set_index(["collection", "method", "fraction"])
    if (summ["slide_set"] == "without_left_out_runs").any():
        print("\n== change of the across-slide median when the left-out runs are left out (largest absolute change per collection)")
        b = summ[summ["slide_set"] == "without_left_out_runs"].set_index(["collection", "method", "fraction"])
        diff = (b["median_of_slide_medians"] - a["median_of_slide_medians"]).abs()
        print(diff.groupby("collection").max().round(4).to_string())
        print("row with the largest change:", diff.idxmax(), f"{diff.max():.4f}")

    print("\n== spread across methods (range of the per-slide median over the 11 methods), median over slides [95% bootstrap "
          "interval], against the spread across as many random gene sets as distinct HVG selections on the slide")
    d = sps.drop_duplicates("run")
    print(f"distinct HVG selections per slide: {d['n_distinct_selections'].value_counts().sort_index().to_dict()}; "
          f"identical selections: {d['identical_selections'].value_counts().to_dict()}")
    spread = spread[spread["fraction"].isin(FRACTIONS)].copy()
    spread["observed"] = [f"{r.median_range:.2f} [{r.boot_lo:.2f}, {r.boot_hi:.2f}]" for r in spread.itertuples()]
    spread["random"] = [f"{r.median_random_range:.2f}" for r in spread.itertuples()]
    spread["observed over random"] = [f"{r.median_range_over_random:.1f} [{r.range_over_random_boot_lo:.1f}, {r.range_over_random_boot_hi:.1f}]"
                                      for r in spread.itertuples()]
    spread["slides above/within/below the random 95% range"] = [
        f"{r.n_slides_range_above_random_range}/{r.n_slides_range_within_random_range}/{r.n_slides_range_below_random_range}"
        for r in spread.itertuples()]
    for col in ["observed", "random", "observed over random", "slides above/within/below the random 95% range"]:
        print(f"{col}:")
        print(spread.pivot(index=["collection", "slide_set"], columns="fraction", values=col).to_string())
    print("\n== spread at fraction_a against fraction_b: slides on which it is narrower (observed; random gene sets, median "
          "[95% range]) and slides on which the spread over its random reference is lower")
    p = pairs.copy()
    p["random narrower"] = [f"{r.random_n_slides_a_narrower:g} [{r.random_n_slides_a_narrower_lo:g}, {r.random_n_slides_a_narrower_hi:g}]"
                            for r in p.itertuples()]
    p["difference over random"] = [f"{r.median_difference_over_random_a_minus_b:.2f} [{r.over_random_boot_lo:.2f}, {r.over_random_boot_hi:.2f}]"
                                   for r in p.itertuples()]
    print(p[["collection", "slide_set", "fraction_a", "fraction_b", "n_slides", "n_slides_a_narrower", "n_slides_a_wider",
             "random narrower", "n_slides_a_lower_over_random", "n_slides_a_higher_over_random",
             "difference over random"]].to_string(index=False))

    print("\n== per-slide median, tmm against none (Hallmarks): slides on which the two are equal, per fraction")
    h = slides[(slides["collection"] == "Hallmarks") & slides["fraction"].isin(FRACTIONS)]
    w = h.pivot(index=["run", "fraction"], columns="method", values="ratio_median")
    eq = (w["tmm"] - w["none"]).abs() < 1e-9
    print(eq.groupby("fraction").sum().to_string())

    print("\n== per-slide median and its random 95% range, Hallmarks, fraction 0.1 and 0.75 (a above, w within, b below)")
    for f in (0.1, 0.75):
        x = h[h["fraction"] == f].copy()
        x["cell"] = [f"{r.ratio_median:.2f}{r.vs_random[0]}" for r in x.itertuples()]
        t = x.pivot(index="run", columns="method", values="cell")[METHODS]
        ref = x.drop_duplicates("run").set_index("run")
        t.insert(0, "random 95% range", [f"[{ref.loc[r, 'random_lo']:.2f}, {ref.loc[r, 'random_hi']:.2f}]" for r in t.index])
        print(f"fraction {f:g}:")
        print(t.loc[list(dict.fromkeys(x["run"]))].to_string())


if __name__ == "__main__":
    main()
