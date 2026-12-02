#!/usr/bin/env python
"""
Summary numbers of the batch-effect stage, computed from an output root of the
stage (collect_stage.py must have run):

  - the range of the FOV variance share of the two Pearson-residual layers over
    the public slides;
  - on raw counts, per public slide: the drift p (u_j on the FOV index) with its
    Benjamini-Hochberg q across the public slides, the end-to-end bias shift and
    the shrinkage factor; their range, median and the count of slides with q
    below 0.05;
  - the design of the slides (cells per FOV at the median, FOVs, tau squared)
    and the largest LRT p of the FOV effect on raw counts, as log10 p;
  - the rows of the nested run (the in-house TMA), when present.

    python preview_numbers.py --out <output root> --report <folder> \
        [--nested-label in-house-TMA]

A run is "public" when its model structure is `fov`; a nested run is reported
apart under the label given with --nested-label and never enters a range, a
median, a count or the Benjamini-Hochberg family. Writes
<report>/numbers_per_slide_raw_counts.csv, <report>/numbers_residual_layers.csv
and <report>/numbers_quoted.csv.
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2, false_discovery_control


def log10_mixture_p(stat):
    """log10 of 0.5 P(chi2_1 >= stat), finite where the p value underflows."""
    if not np.isfinite(stat) or stat <= 0:
        return 0.0
    logsf = chi2.logsf(stat, 1)
    if not np.isfinite(logsf):
        # asymptotic expansion of the upper tail of chi2_1
        logsf = (-stat / 2.0 - 0.5 * math.log(stat) - 0.5 * math.log(math.pi / 2.0)
                 + math.log1p(-1.0 / stat + 3.0 / stat ** 2))
    return (logsf + math.log(0.5)) / math.log(10.0)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output root of the stage")
    p.add_argument("--report", required=True)
    p.add_argument("--nested-label", dest="nested_label", default="nested run")
    args = p.parse_args()
    os.makedirs(args.report, exist_ok=True)

    allrows = pd.read_csv(os.path.join(args.out, "all_batch_effect_summaries.csv"),
                          dtype={"code_version": str})
    nested_runs = set(allrows.loc[allrows["model_structure"].astype(str)
                                  .str.startswith("fov_in_"), "run"])
    label = {r: (args.nested_label if r in nested_runs else r) for r in allrows["run"].unique()}
    allrows["slide"] = allrows["run"].map(label)
    public = allrows[~allrows["run"].isin(nested_runs)]
    fitted = allrows["fit_status"].isin(["fitted", "fitted_not_converged"])

    # ---- cells per FOV (modelled frame), from the intercepts tables ----
    design = {}
    for run in allrows["run"].unique():
        hits = [f for f in glob.glob(os.path.join(args.out, run, "*_random_intercepts.csv"))]
        if not hits:
            continue
        ints = pd.read_csv(hits[0])
        ints = ints[ints["layer"] == "none"]
        if len(ints):
            design[run] = {"cells_per_fov_median": float(ints["n_cells"].median()),
                           "cells_per_fov_min": float(ints["n_cells"].min())}

    # ---- raw counts, per slide ----
    raw = allrows[(allrows["layer"] == "none") & fitted].copy()
    raw["cells_per_fov_median"] = raw["run"].map(lambda r: design.get(r, {}).get("cells_per_fov_median"))
    raw["cells_per_fov_min"] = raw["run"].map(lambda r: design.get(r, {}).get("cells_per_fov_min"))
    raw["log10_lrt_p"] = raw["lrt_statistic"].map(log10_mixture_p)
    raw["drift_q_bh"] = np.nan
    pub = ~raw["run"].isin(nested_runs) & raw["drift_pearson_p"].notna()
    if pub.sum():
        raw.loc[pub, "drift_q_bh"] = false_discovery_control(
            raw.loc[pub, "drift_pearson_p"].to_numpy(), method="bh")
    raw["attenuation_pct"] = 100.0 * (1.0 - raw["shrinkage_factor"])
    cols = ["slide", "technology", "n_cells", "n_fov", "cells_per_fov_median",
            "cells_per_fov_min", "var_random_intercept_reml", "var_ci_lower", "var_ci_upper",
            "sigma2_reml", "icc_reml", "icc_ci_lower", "icc_ci_upper", "lrt_statistic",
            "log10_lrt_p", "delta_bic", "drift_pearson_r", "drift_pearson_p", "drift_q_bh",
            "drift_slope", "drift_slope_se", "bias_shift_pct", "shrinkage_factor",
            "attenuation_pct", "var_vc_reml", "icc_patient_reml", "n_patients",
            "n_cells_dropped_missing_labels", "n_fovs_dropped", "n_boot_ci", "n_boot_ok",
            "converged_ml", "converged_reml", "model_structure", "code_version"]
    raw[cols].sort_values("slide").to_csv(
        os.path.join(args.report, "numbers_per_slide_raw_counts.csv"), index=False)

    # ---- the two residual layers ----
    res = allrows[(allrows["response_class"] == "pearson_residual") & fitted].copy()
    res["share_of_entries_clipped"] = res["n_clipped"] / (res["n_cells"] * res["n_genes"])
    res["log10_lrt_p"] = res["lrt_statistic"].map(log10_mixture_p)
    rcols = ["slide", "layer", "n_cells", "n_fov", "n_genes", "icc_reml", "icc_ci_lower",
             "icc_ci_upper", "icc_patient_reml", "lrt_statistic", "log10_lrt_p", "delta_bic",
             "var_random_intercept_reml", "sigma2_reml", "drift_pearson_r", "drift_pearson_p",
             "residual_bound", "n_clipped", "n_cells_clipped", "share_of_entries_clipped",
             "resp_extreme_share", "tau2_at_boundary", "fit_status", "drift_note",
             "model_structure", "code_version"]
    res[rcols].sort_values(["layer", "slide"]).to_csv(
        os.path.join(args.report, "numbers_residual_layers.csv"), index=False)

    # ---- summary numbers ----
    quoted = []

    def add(quantity, value, detail=""):
        quoted.append({"quantity": quantity, "value": value, "detail": detail})

    rpub = raw[~raw["run"].isin(nested_runs)]
    add("public slides with a fitted raw-counts row", len(rpub))
    respub = res[~res["run"].isin(nested_runs)]
    for layer, sub in respub.groupby("layer"):
        add(f"FOV variance share, {layer}: minimum over the public slides",
            float(sub["icc_reml"].min()), sub.loc[sub["icc_reml"].idxmin(), "slide"])
        add(f"FOV variance share, {layer}: maximum over the public slides",
            float(sub["icc_reml"].max()), sub.loc[sub["icc_reml"].idxmax(), "slide"])
        add(f"FOV variance share, {layer}: slides", len(sub))
    if len(respub):
        add("FOV variance share, both residual layers: minimum", float(respub["icc_reml"].min()),
            f"{respub.loc[respub['icc_reml'].idxmin(), 'slide']}, "
            f"{respub.loc[respub['icc_reml'].idxmin(), 'layer']}")
        add("FOV variance share, both residual layers: maximum", float(respub["icc_reml"].max()),
            f"{respub.loc[respub['icc_reml'].idxmax(), 'slide']}, "
            f"{respub.loc[respub['icc_reml'].idxmax(), 'layer']}")
    if len(rpub):
        add("FOV variance share, raw counts: minimum over the public slides",
            float(rpub["icc_reml"].min()), rpub.loc[rpub["icc_reml"].idxmin(), "slide"])
        add("FOV variance share, raw counts: maximum over the public slides",
            float(rpub["icc_reml"].max()), rpub.loc[rpub["icc_reml"].idxmax(), "slide"])
        sig = rpub["drift_q_bh"] < 0.05
        add("slides with drift, Benjamini-Hochberg q below 0.05", int(sig.sum()),
            f"of {len(rpub)}")
        add("slides without drift (q at or above 0.05)", int((~sig).sum()),
            "; ".join(sorted(rpub.loc[~sig, "slide"])))
        add("slides with drift, unadjusted p below 0.05", int((rpub["drift_pearson_p"] < 0.05).sum()),
            f"of {len(rpub)}")
        for name, fn in (("minimum", "idxmin"), ("maximum", "idxmax")):
            i = getattr(rpub["bias_shift_pct"], fn)()
            add(f"end-to-end bias shift, percent: {name}", float(rpub.loc[i, "bias_shift_pct"]),
                rpub.loc[i, "slide"])
        add("end-to-end bias shift, percent: median", float(rpub["bias_shift_pct"].median()),
            f"{len(rpub)} slides")
        i = rpub["shrinkage_factor"].idxmin()
        add("shrinkage factor at the median FOV: minimum", float(rpub.loc[i, "shrinkage_factor"]),
            rpub.loc[i, "slide"])
        rest = rpub.drop(index=i)
        if len(rest):
            j = rest["shrinkage_factor"].idxmin()
            add("shrinkage factor at the median FOV: minimum without that slide",
                float(rest.loc[j, "shrinkage_factor"]), rest.loc[j, "slide"])
            add("largest attenuation without that slide, percent",
                float(100.0 * (1.0 - rest.loc[j, "shrinkage_factor"])), rest.loc[j, "slide"])
        for name, fn in (("minimum", "idxmin"), ("maximum", "idxmax")):
            i = getattr(rpub["cells_per_fov_median"], fn)()
            add(f"cells per FOV at the median: {name}", float(rpub.loc[i, "cells_per_fov_median"]),
                f"{rpub.loc[i, 'slide']} ({int(rpub.loc[i, 'n_fov'])} FOVs)")
            i = getattr(rpub["var_random_intercept_reml"], fn)()
            add(f"raw-count tau squared: {name}", float(rpub.loc[i, "var_random_intercept_reml"]),
                rpub.loc[i, "slide"])
        i = rpub["log10_lrt_p"].idxmax()
        add("largest LRT p of the FOV effect on raw counts, log10",
            float(rpub.loc[i, "log10_lrt_p"]),
            f"{rpub.loc[i, 'slide']} (statistic {rpub.loc[i, 'lrt_statistic']:.1f})")
        slopes = rpub["drift_slope"].abs()
        add("absolute drift slope of u_j per FOV: median over the public slides",
            float(slopes.median()))
        add("absolute drift slope of u_j per FOV: maximum over the public slides",
            float(slopes.max()), rpub.loc[slopes.idxmax(), "slide"])
    for _, r in raw[raw["run"].isin(nested_runs)].iterrows():
        for key, name in (("var_random_intercept_reml", "tau squared of the cores within patients"),
                          ("var_ci_lower", "its interval, lower"), ("var_ci_upper", "its interval, upper"),
                          ("var_vc_reml", "tau squared between patients"),
                          ("sigma2_reml", "residual variance"),
                          ("icc_reml", "core share"), ("icc_ci_lower", "core share, interval lower"),
                          ("icc_ci_upper", "core share, interval upper"),
                          ("icc_patient_reml", "patient share"),
                          ("icc_patient_ci_lower", "patient share, interval lower"),
                          ("icc_patient_ci_upper", "patient share, interval upper"),
                          ("bias_shift_pct", "end-to-end bias shift, percent"),
                          ("shrinkage_factor", "shrinkage factor at the median core"),
                          ("drift_pearson_r", "drift Pearson r (u_j on the FOV index)"),
                          ("drift_pearson_p", "drift p"), ("drift_slope", "drift slope per core"),
                          ("drift_slope_se", "its standard error"), ("n_fov", "cores"),
                          ("n_patients", "patients"), ("n_cells", "cells"),
                          ("n_cells_dropped_missing_labels", "cells without labels dropped"),
                          ("n_fovs_dropped", "cores dropped"), ("n_boot_ok", "bootstrap draws")):
            add(f"{args.nested_label}, raw counts: {name}", r[key])
        if len(rpub):
            rank = int((rpub["var_random_intercept_reml"] > r["var_random_intercept_reml"]).sum()) + 1
            add(f"{args.nested_label}, raw counts: rank of tau squared among all slides", rank,
                f"public maximum {rpub['var_random_intercept_reml'].max():.4f}")
            srank = int((rpub["drift_slope"].abs() > abs(r["drift_slope"])).sum()) + 1
            add(f"{args.nested_label}, raw counts: rank of the absolute slope among all slides",
                srank, f"of {len(rpub) + 1}")
    quoted = pd.DataFrame(quoted)
    quoted.to_csv(os.path.join(args.report, "numbers_quoted.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 110)
    pd.set_option("display.max_rows", 200)
    print(quoted.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
