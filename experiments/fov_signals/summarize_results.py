#!/usr/bin/env python
"""Counts for the result sentences: which signals drift, and which share the FOV effect of library size.

    python summarize_results.py --fits <folder with signal_drift_summary.csv> --out <folder> [--alpha 0.05]
                                [--adjustment across_slides|within_slide]

A signal "drifts" on a slide when the Benjamini-Hochberg adjusted P of its rank-axis drift test is below
alpha; it "shares the FOV effect of library size" when the adjusted P of its cross-signal correlation is
below alpha. across_slides (default): one family per question over all slides and the six reported
signals (columns *_bh_across_slides of fit_signal_drift.py --collect); within_slide: across the signals
of each slide, the vendor's other channels included (columns *_bh). The correlations themselves are kept
beside every count, because on slides with thousands of FOVs a small correlation is significant.

Writes results_by_signal.csv, results_by_slide.csv, results_sensitivity.csv and results_digest.md.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAIN = ["negative", "system", "dapi", "area", "density", "assignment"]
LABEL = {"negative": "negative probes", "system": "system probes", "dapi": "DAPI intensity",
         "area": "cell area", "density": "cell density", "assignment": "transcript assignment",
         "other_if": "other fluorescence channels"}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", default=common.default_datasets())
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--adjustment", choices=["across_slides", "within_slide"], default="across_slides")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    a = args.alpha
    datasets = common.read_datasets(args.datasets)
    s = pd.read_csv(os.path.join(args.fits, "signal_drift_summary.csv"))
    suffix, family_col = (("_bh_across_slides", "in_bh_family_across_slides") if args.adjustment == "across_slides"
                          else ("_bh", "in_bh_family"))
    if family_col not in s:
        raise SystemExit(f"{family_col} is not in signal_drift_summary.csv: collect the tables with "
                         "fit_signal_drift.py --collect first")
    runs_done = [r for r in datasets["run"] if r in set(s["run"])]
    main = s[(s["sensitivity"] == "none")].copy()
    ls = main[main["signal"] == "library_size"].set_index("run")
    fit = main[(main["status"] == "fitted") & main[family_col].astype(bool)].copy()
    fit["family"] = np.where(fit["signal"].str.startswith("if_"), "other_if", fit["signal"])
    fit["drifts"] = fit["drift_p_rank" + suffix] < a
    fit["shares"] = fit["cross_p" + suffix] < a
    fit["ls_drift_r"] = fit["run"].map(ls["drift_r_rank"])
    fit["ls_drift_p"] = fit["run"].map(ls["drift_p_rank"])
    fit["same_direction_as_ls"] = np.sign(fit["drift_r_rank"]) == np.sign(fit["ls_drift_r"])

    # by signal
    rows = []
    for fam in MAIN + ["other_if"]:
        d = fit[fit["family"] == fam]
        for plat in ["all"] + sorted(d["platform"].unique()):
            e = d if plat == "all" else d[d["platform"] == plat]
            if e.empty:
                continue
            per_slide = e.groupby("run")
            both = e[e["drifts"] & (e["ls_drift_p"] < a)]
            rows.append({
                "signal": LABEL[fam], "platform": plat,
                "n_slides_with_signal": int(e["run"].nunique()),
                "n_tests": int(len(e)),
                "n_slides_drift": int(per_slide["drifts"].any().sum()),
                "n_slides_share": int(per_slide["shares"].any().sum()),
                "n_slides_drift_and_share": int(per_slide.apply(lambda g: bool((g["drifts"] & g["shares"]).any())).sum()),
                "n_slides_share_abs_r_ge_0.3": int(per_slide.apply(
                    lambda g: bool((g["shares"] & (g["cross_r"].abs() >= 0.3)).any())).sum()),
                "n_slides_share_abs_r_ge_0.5": int(per_slide.apply(
                    lambda g: bool((g["shares"] & (g["cross_r"].abs() >= 0.5)).any())).sum()),
                "n_share_positive": int((e["shares"] & (e["cross_r"] > 0)).sum()),
                "n_share_negative": int((e["shares"] & (e["cross_r"] < 0)).sum()),
                "drift_r_min": float(e["drift_r_rank"].min()), "drift_r_max": float(e["drift_r_rank"].max()),
                "median_abs_drift_r": float(e["drift_r_rank"].abs().median()),
                "cross_r_min": float(e["cross_r"].min()), "cross_r_median": float(e["cross_r"].median()),
                "cross_r_max": float(e["cross_r"].max()),
                "n_drift_where_ls_drifts": int(len(both)),
                "n_drift_same_direction_as_ls": int(both["same_direction_as_ls"].sum()),
            })
    by_signal = pd.DataFrame(rows)
    by_signal.to_csv(os.path.join(args.out, "results_by_signal.csv"), index=False)

    # by slide
    rows = []
    for run in runs_done:
        d = fit[fit["run"] == run]
        ne = main[(main["run"] == run) & main[family_col].astype(bool) & (main["status"] != "fitted")]
        lr = ls.loc[run] if run in ls.index else None

        def names(mask):
            return ", ".join(d.loc[mask, "signal"])

        chem = d["family"].isin(["negative", "system", "dapi", "other_if"])
        seg = d["family"].isin(["area", "density"])
        rows.append({
            "run": run, "platform": datasets.loc[datasets["run"] == run, "platform"].iloc[0],
            "n_fov": int(lr["n_fov"]) if lr is not None else np.nan,
            "library_size_drift_r": float(lr["drift_r_rank"]) if lr is not None else np.nan,
            "library_size_drift_p": float(lr["drift_p_rank"]) if lr is not None else np.nan,
            "n_signals_tested": int(len(d)),
            "signals_not_available": ", ".join(ne["signal"] + " (" + ne["status"] + ")"),
            "signals_drift": names(d["drifts"]), "n_signals_drift": int(d["drifts"].sum()),
            "signals_share": names(d["shares"]), "n_signals_share": int(d["shares"].sum()),
            "shares_probes_or_fluorescence": bool((d["shares"] & chem).any()),
            "shares_area_or_density": bool((d["shares"] & seg).any()),
            "shares_assignment": bool((d["shares"] & (d["family"] == "assignment")).any()),
            "shares_none": bool(not d["shares"].any()),
            "signals_share_abs_r_ge_0.3": names(d["shares"] & (d["cross_r"].abs() >= 0.3)),
            "signals_share_abs_r_ge_0.5": names(d["shares"] & (d["cross_r"].abs() >= 0.5)),
            "probes_or_fluorescence_abs_r_ge_0.5": bool((d["shares"] & chem & (d["cross_r"].abs() >= 0.5)).any()),
            "area_or_density_abs_r_ge_0.5": bool((d["shares"] & seg & (d["cross_r"].abs() >= 0.5)).any()),
            "probes_or_fluorescence_abs_r_ge_0.3": bool((d["shares"] & chem & (d["cross_r"].abs() >= 0.3)).any()),
            "area_or_density_abs_r_ge_0.3": bool((d["shares"] & seg & (d["cross_r"].abs() >= 0.3)).any()),
            "max_abs_cross_r": float(d["cross_r"].abs().max()) if len(d) else np.nan,
            "signal_of_max_abs_cross_r": d.loc[d["cross_r"].abs().idxmax(), "signal"] if d["cross_r"].notna().any() else "",
        })
    by_slide = pd.DataFrame(rows)
    by_slide.to_csv(os.path.join(args.out, "results_by_slide.csv"), index=False)

    # sensitivities of the negative probes
    neg = s[(s["signal"] == "negative") & (s["status"] == "fitted")]
    piv = neg.pivot_table(index="run", columns="sensitivity",
                          values=["n_cells", "drift_r_rank", "drift_p_rank", "cross_r", "cross_p"])
    piv.columns = [f"{v}__{k}" for v, k in piv.columns]
    piv = piv.reindex([r for r in runs_done if r in piv.index]).reset_index()
    piv.to_csv(os.path.join(args.out, "results_sensitivity.csv"), index=False)

    # control of the frame
    ref = main[main["signal"] == "library_size_refit"][["run", "cross_r", "refit_max_abs_difference"]]

    def md(df, floatfmt="{:.3f}"):
        cols = list(df.columns)
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if isinstance(v, (float, np.floating)):
                    cells.append("" if np.isnan(v) else (f"{v:.2e}" if (abs(v) < 1e-3 and v != 0) else floatfmt.format(v)))
                else:
                    cells.append(str(v))
            out.append("| " + " | ".join(cells) + " |")
        return "\n".join(out)

    n = len(runs_done)
    lsd = by_slide["library_size_drift_p"] < a
    lines = [f"# Digest of {os.path.join(args.fits, 'signal_drift_summary.csv')}", "",
             f"Slides with fits: {n} of {len(datasets)}"
             + ("" if n == len(datasets) else f" (missing: {', '.join(r for r in datasets['run'] if r not in runs_done)})") + ".",
             f"alpha = {a}; drift and cross-signal P adjusted by Benjamini-Hochberg "
             + (f"across the slides and the six reported signals, one family per question ({int(fit['drift_p_rank' + suffix].notna().sum())} "
                f"drift tests, {int(fit['cross_p' + suffix].notna().sum())} cross-signal tests)."
                if args.adjustment == "across_slides" else "across the signals within a slide."),
             f"Library size drifts (unadjusted P < {a}, intercepts as given) on {int(lsd.sum())} of {n} slides.", "",
             f"Slides on which no signal shares the FOV effect of library size: {int(by_slide['shares_none'].sum())}.",
             f"Slides on which a control-probe or fluorescence signal shares it: {int(by_slide['shares_probes_or_fluorescence'].sum())}.",
             f"Slides on which cell area or cell density shares it: {int(by_slide['shares_area_or_density'].sum())}.",
             f"Slides on which both of these families share it: {int((by_slide['shares_probes_or_fluorescence'] & by_slide['shares_area_or_density']).sum())}.",
             "With the size of the correlation as well (adjusted P below alpha and |r| at least 0.3, respectively 0.5):",
             f"- control probes or fluorescence: {int(by_slide['probes_or_fluorescence_abs_r_ge_0.3'].sum())} and {int(by_slide['probes_or_fluorescence_abs_r_ge_0.5'].sum())} slides;",
             f"- cell area or cell density: {int(by_slide['area_or_density_abs_r_ge_0.3'].sum())} and {int(by_slide['area_or_density_abs_r_ge_0.5'].sum())} slides.",
             "", "## By signal", "", md(by_signal), "", "## By slide", "",
             md(by_slide[["run", "n_fov", "library_size_drift_r", "library_size_drift_p", "signals_drift",
                          "signals_share", "signals_share_abs_r_ge_0.3", "signals_share_abs_r_ge_0.5",
                          "signal_of_max_abs_cross_r", "max_abs_cross_r", "signals_not_available"]]),
             "", "## Negative probes: sensitivities", "", md(piv), "",
             "## Control: library-size model refitted on the frame (metadata total_counts) against the intercepts given",
             "", md(ref), ""]
    with open(os.path.join(args.out, "results_digest.md"), "w") as fh:
        fh.write("\n".join(lines))
    common.log(f"wrote the digest to {args.out}")


if __name__ == "__main__":
    main()
