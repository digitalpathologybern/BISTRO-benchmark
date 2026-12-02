#!/usr/bin/env python
"""Summary values of the FOV batch-effect model across the public slides of the benchmark.

Reads the batch-effect summary of every public slide of datasets.csv (one row per
normalization layer) and writes:

  slides with a trend       raw counts (layer "none"): slides whose trend along the FOV index
                            is detected, Benjamini-Hochberg q < 0.05 across the public slides,
                            on the two-sided p value of the Pearson correlation between the
                            per-FOV random intercept and the rank of the FOV index (column
                            drift_pearson_p, with drift_response = random_intercept and
                            drift_axis = rank)
  within-pair values        for the pairs of slides that share a block or an instrument run:
                            the FOV variance share (icc_reml, with its interval when the stage
                            ran with the bootstrap) and the trend (drift_pearson_r and
                            drift_pearson_p, the unadjusted two-sided p of each slide)
  slides with a FOV effect  raw counts: slides whose FOV variance component is detected
                            (lrt_pvalue < 0.05)
  layers                    per normalization layer other than the raw counts: slides by
                            response class and by fit status, slides fitted and slides with
                            lrt_pvalue < 0.05

Usage
-----
    python batch_effect_values.py --root /path/to/nextflow_output --out output/
    python batch_effect_values.py --stage-root /path/to/stage_outputs --out output/

--root reads <root>/<run>/evaluation/batch_effect/*_batch_effect_summary.csv. --stage-root
reads <stage-root>/<run>/*_batch_effect_summary.csv, the layout of a batch-effect stage run
outside the run folders. One of the two is required.

A count over the slides is written only when every public slide of datasets.csv has one
summary, with one row per layer, whose raw-count row is fitted, has finite p values and
holds the trend of the random intercept along the FOV rank. Otherwise the quantity reads
"not computable", the reason is written in its status and the script exits with status 1.
The Benjamini-Hochberg family is always the public slides of datasets.csv, and slides are
counted, not rows. No random number is drawn.

Outputs (in --out)
------------------
    batch_effect_values.csv            one row per quantity: value, definition, status, label
    batch_effect_values_per_slide.csv  the raw-count row of each slide, with q and its status
    batch_effect_values_per_layer.csv  one row per normalization layer
    batch_effect_values_manifest.json  inputs and options
"""

import argparse
import csv
import glob
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ALPHA = 0.05
RAW_LAYER = "none"
TREND_RESPONSE = "random_intercept"
TREND_AXIS = "rank"
REQUIRED = ["layer", "fit_status", "response_class", "lrt_pvalue", "icc_reml", "drift_pearson_r",
            "drift_pearson_p", "drift_axis", "drift_response"]
KEEP = ["n_cells", "n_fov", "lrt_pvalue", "lrt_reference", "var_random_intercept_reml", "sigma2_reml", "icc_reml",
        "icc_ci_lower", "icc_ci_upper", "n_boot_ci", "drift_pearson_r", "drift_pearson_p", "drift_axis",
        "drift_response", "fit_status", "response_class", "code_version"]
# Pairs of slides that share a block or an instrument run (run folders of datasets.csv).
PAIRS = {
    "Xenium breast serial sections (one block)": ["Xenium-BreastCancer-300-S1R1", "Xenium-BreastCancer-300-S1R2"],
    "CosMx liver slides (one instrument run)": ["CosMx-LiverCancer-1k", "CosMx-LiverNormal-1k"],
}


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p values of a complete family."""
    p = np.asarray(p, dtype=float)
    if p.size == 0 or not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValueError("the p values of the family must be finite and lie between 0 and 1")
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def summary_problem(d):
    """Why the summary of a slide cannot enter the counts; empty when it can."""
    absent = [c for c in REQUIRED if c not in d.columns]
    if absent:
        return "columns absent: " + ", ".join(absent)
    if d["layer"].duplicated().any():
        return "a layer has more than one row"
    raw = d[d["layer"] == RAW_LAYER]
    if len(raw) != 1:
        return "no raw-count row"
    r = raw.iloc[0]
    if str(r["fit_status"]) != "fitted":
        return f"raw counts not fitted (fit_status {r['fit_status']})"
    for col in ("lrt_pvalue", "icc_reml", "drift_pearson_r", "drift_pearson_p"):
        if not np.isfinite(pd.to_numeric(r[col], errors="coerce")):
            return f"{col} of the raw counts is not finite"
    if str(r["drift_response"]) != TREND_RESPONSE or str(r["drift_axis"]) != TREND_AXIS:
        return f"trend computed on {r['drift_response']} along {r['drift_axis']}"
    return ""


def counts_text(series):
    return "; ".join(f"{k}: {v}" for k, v in series.astype(str).value_counts().sort_index().items())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help="BISTRO output root, one folder per run")
    ap.add_argument("--stage-root", default=None, help="outputs of a batch-effect stage run, one folder per run")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--runs", default=os.path.join(REPO, "datasets.csv"))
    ap.add_argument("--label", default="preview", help="written next to every value, for example final or preview")
    a = ap.parse_args(argv)
    if bool(a.root) == bool(a.stage_root):
        ap.error("give exactly one of --root and --stage-root")
    os.makedirs(a.out, exist_ok=True)

    with open(a.runs) as fh:
        slides = list(csv.DictReader(fh))
    runs = [s["run"] for s in slides]
    if len(set(runs)) != len(runs):
        sys.exit(f"{a.runs}: a run is listed twice")
    n = len(slides)

    # ---- one summary per slide, and whether it can enter the counts
    frames, per_slide, problems = [], [], {}
    for s in slides:
        run = s["run"]
        pattern = (os.path.join(a.stage_root, run, "*_batch_effect_summary.csv") if a.stage_root
                   else os.path.join(a.root, run, "evaluation", "batch_effect", "*_batch_effect_summary.csv"))
        hits = sorted(glob.glob(pattern))
        row = dict(run=run, platform=s["platform"], source_file=hits[0] if len(hits) == 1 else "")
        if len(hits) != 1:
            problem = "no summary" if not hits else f"{len(hits)} summaries"
        else:
            d = pd.read_csv(hits[0])
            problem = summary_problem(d)
            if "layer" in d.columns and (d["layer"] == RAW_LAYER).sum() == 1:
                raw = d[d["layer"] == RAW_LAYER].iloc[0]
                row.update({c: raw[c] for c in KEEP if c in d.columns})
            if not problem:
                d.insert(0, "run", run)
                frames.append(d)
        if problem:
            problems[run] = problem
        row["problem"] = problem
        per_slide.append(row)
    S = pd.DataFrame(per_slide)
    family_ok = not problems
    if family_ok:
        S["drift_q_bh"] = bh_qvalues(S["drift_pearson_p"].to_numpy())
        S["trend_detected"] = S["drift_q_bh"] < ALPHA
    S.to_csv(os.path.join(a.out, "batch_effect_values_per_slide.csv"), index=False)

    allrows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["run"] + REQUIRED)
    versions = sorted(map(str, allrows["code_version"].dropna().unique())) if "code_version" in allrows else []
    origin = ("stage run " + a.stage_root) if a.stage_root else ("run folders of " + a.root)
    status = "complete" if family_ok else (
        f"not computable: {len(problems)} of {n} slides cannot enter the counts ("
        + "; ".join(f"{r}: {p}" for r, p in problems.items()) + ")")
    na = "not computable"

    rows = []

    def add(quantity, value, definition, row_status=None):
        rows.append(dict(quantity=quantity, value=value, definition=definition, status=row_status or status,
                         label=a.label, code_version=", ".join(versions)))

    # ---- raw counts: trend along the FOV index and FOV effect
    trend_def = (f"layer {RAW_LAYER}; Benjamini-Hochberg q < {ALPHA} across the {n} public slides on drift_pearson_p, the "
                 "two-sided p of the Pearson correlation between the per-FOV random intercept and the rank of the FOV index")
    if family_ok:
        add("slides with a trend along the FOV index", f"{int(S['trend_detected'].sum())} of {n}", trend_def)
        add("slides without a detected trend", "; ".join(S.loc[~S["trend_detected"], "run"]), "the complement of the count above")
        add("slides with an unadjusted trend p below the threshold", f"{int((S['drift_pearson_p'] < ALPHA).sum())} of {n}",
            f"layer {RAW_LAYER}; drift_pearson_p < {ALPHA}, not adjusted across slides")
        add("slides with a between-FOV component of library size after tissue", f"{int((S['lrt_pvalue'] < ALPHA).sum())} of {n}",
            f"layer {RAW_LAYER}; lrt_pvalue < {ALPHA}, the likelihood-ratio test of the FOV variance component")
    else:
        add("slides with a trend along the FOV index", na, trend_def)
        add("slides with a between-FOV component of library size after tissue", na,
            f"layer {RAW_LAYER}; lrt_pvalue < {ALPHA}, the likelihood-ratio test of the FOV variance component")

    # ---- the pairs: values of each slide, not adjusted and not compared with each other
    by_run = S.set_index("run")
    for label, pair in PAIRS.items():
        for run in pair:
            if run not in by_run.index:
                continue
            r = by_run.loc[run]
            if r["problem"]:
                add(f"{label}: {run}", na, "values of the slide", "not computable: " + r["problem"])
                continue
            share = f"{100 * r['icc_reml']:.1f} percent"
            if pd.notna(r.get("icc_ci_lower")) and pd.notna(r.get("icc_ci_upper")):
                share += f" (95 percent interval {100 * r['icc_ci_lower']:.1f} to {100 * r['icc_ci_upper']:.1f})"
            add(f"{label}: {run}: FOV variance share", share,
                f"layer {RAW_LAYER}; icc_reml = tau^2 / (tau^2 + sigma^2), REML estimates of the FOV and residual variances",
                "complete")
            n_fov = f" (n = {int(r['n_fov'])} FOVs)" if pd.notna(r.get("n_fov")) else ""
            add(f"{label}: {run}: trend along the FOV index",
                f"r = {r['drift_pearson_r']:.2f}, p = {r['drift_pearson_p']:.2g}{n_fov}",
                f"layer {RAW_LAYER}; drift_pearson_r and drift_pearson_p, the Pearson correlation between the per-FOV random "
                "intercept and the rank of the FOV index with the two-sided p of the slide, not adjusted across slides",
                "complete")

    # ---- the normalization layers, by response class and fit status
    per_layer = []
    for layer, g in allrows[allrows["layer"] != RAW_LAYER].groupby("layer"):
        fitted = g[g["fit_status"].astype(str) == "fitted"]
        per_layer.append(dict(
            layer=layer, slides=g["run"].nunique(), response_classes=counts_text(g["response_class"]),
            fit_statuses=counts_text(g["fit_status"]), slides_fitted=fitted["run"].nunique(),
            slides_fov_effect=int((fitted["lrt_pvalue"] < ALPHA).sum()),
            icc_min=fitted["icc_reml"].min(), icc_max=fitted["icc_reml"].max()))
    L = pd.DataFrame(per_layer, columns=["layer", "slides", "response_classes", "fit_statuses", "slides_fitted",
                                         "slides_fov_effect", "icc_min", "icc_max"])
    L.to_csv(os.path.join(a.out, "batch_effect_values_per_layer.csv"), index=False)
    if family_ok:
        add("normalization layers, raw counts excluded", f"{len(L)}", "distinct layers other than " + RAW_LAYER + ": "
            + ", ".join(L["layer"]))
        every = L[L["slides_fitted"] == n]
        some = L[(L["slides_fitted"] > 0) & (L["slides_fitted"] < n)]
        none = L[L["slides_fitted"] == 0]
        add("layers with the model fitted on every slide", f"{len(every)}: " + ", ".join(every["layer"]),
            f"fit_status = fitted on the {n} slides")
        add("layers with the model fitted on some slides", f"{len(some)}: " + ", ".join(
            f"{r.layer} ({r.slides_fitted} of {n})" for r in some.itertuples()), "fit_status = fitted on a part of the slides")
        add("layers with the model fitted on no slide", f"{len(none)}: " + ", ".join(none["layer"]),
            "fit_status other than fitted on every slide; see fit_statuses in batch_effect_values_per_layer.csv")
        for cls in sorted(allrows["response_class"].dropna().astype(str).unique()):
            g = allrows[(allrows["layer"] != RAW_LAYER) & (allrows["response_class"].astype(str) == cls)
                        & (allrows["fit_status"].astype(str) == "fitted")]
            if g.empty:
                continue
            k = int((g["lrt_pvalue"] < ALPHA).sum())
            add(f"FOV component under the layers of response class {cls}", f"detected on {k} of {len(g)} fitted slide-layer pairs",
                f"response_class = {cls} and fit_status = fitted, layers " + ", ".join(sorted(g["layer"].unique()))
                + f"; lrt_pvalue < {ALPHA} per slide and layer")
    else:
        add("normalization layers, raw counts excluded", na, "distinct layers other than " + RAW_LAYER)
    add("slides and platforms", f"{n} slides, {len({s['platform'] for s in slides})} platforms", a.runs, "complete")

    pd.DataFrame(rows).to_csv(os.path.join(a.out, "batch_effect_values.csv"), index=False)
    with open(os.path.join(a.out, "batch_effect_values_manifest.json"), "w") as fh:
        json.dump(dict(built=datetime.now(timezone.utc).isoformat(timespec="seconds"), origin=origin, runs_file=a.runs,
                       slides=n, slides_with_a_problem=problems, alpha=ALPHA, label=a.label, code_versions=versions,
                       random_seed="none: no random draw"), fh, indent=1)
    for r in rows:
        print(f"{r['quantity']}: {r['value']}")
    print("status:", status, "| label:", a.label, "| origin:", origin)
    return 0 if family_ok else 1


if __name__ == "__main__":
    sys.exit(main())
