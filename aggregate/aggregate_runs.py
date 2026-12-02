#!/usr/bin/env python
"""Aggregate BISTRO runs into the cross-dataset tables of the benchmark.

BISTRO runs end to end on one dataset and writes its results into one folder
per run (evaluation/, annotation/, hvg/, pathway/, norm/). This script reads
the run folders of the benchmark slides and writes one table per quantity
across runs. The figure notebooks of figures/ read these tables, and they are
the Source Data of the manuscript figures.

Most tables are concatenations of files the pipeline writes, with a run
column in front. Five tables are derived (fov_drift, hvg_selection_patterns,
pc1_mean_correlation, binned_cv and pc1_loading_similarity) and
annotation_agreement_mean is the mean of the per-run matrices;
pc1_mean_correlation and binned_cv repeat the notebooks' recipes for
quantities the pipeline also writes (pc1_correlation.csv, identical;
transformation_summary.csv binned_cv, within 0.006 in the tables of the
manuscript; genes with equal means keep the order of numpy's default sort,
which can differ between processors, so a rerun elsewhere can move a value by
up to about 0.015). The recipes are documented in README.md next to this
script.

Usage
-----
    python aggregate_runs.py --output-root "/path/to/nextflow_output" \
        --runs ../datasets.csv --out output/ [--tables all] [--hvg-threshold 0.75]

Only the runs listed in --runs are read: the folder of run <r> is
<output-root>/<r>, and nothing else under the root is touched. A run whose
folder or whose files are missing is reported in the manifest and skipped,
never guessed. --runs is either datasets.csv (column run, plus dataset_name,
platform and slide when present) or a plain text file with one run folder
name per line (# starts a comment).

--tables takes a comma separated list of table names, or the aliases
"all" (default) and "light" (everything except the five tables that read
the large per-gene and per-cell files: gene_mean_variance,
pc1_mean_correlation, binned_cv, pc1_loading_similarity, dataset_summary).

Every invocation also writes aggregation_manifest.json: the output root,
the runs requested, which files each run provided, the row count of every
table and the commit of this repository.
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

LIGHT_TABLES = [
    "batch_effect_summary", "random_intercepts", "fov_drift", "fov_summary", "tissue_ls",
    "drift_comparison", "transformation_summary", "pc1_correlation", "hvg_benchmark",
    "annotation_agreement", "annotation_agreement_mean", "pathway_overlap",
    "hvg_selection_patterns",
]
HEAVY_TABLES = [
    "gene_mean_variance", "pc1_mean_correlation", "binned_cv", "pc1_loading_similarity",
    "dataset_summary",
]
ALL_TABLES = LIGHT_TABLES + HEAVY_TABLES

# Layer name parsing of the figure notebooks (figure3.ipynb, Figure 3G and 3H).
COMPOUND_NORMS = {"spanorm-logpac", "spanorm-pearson"}

# Layers compared in the PC1 (first principal component) loading similarity
# (figure_supplementary.ipynb, last cell): scale factor methods at log(x+1),
# model based methods as such.
PC1_SIMILARITY_METHODS = {
    "CP100": "cp100-log(x+1)", "CP10K": "cp10k-log(x+1)", "CPM": "cpm-log(x+1)",
    "TMM": "tmm-log(x+1)", "DESeq2": "deseq2-log(x+1)", "scran": "scran-log(x+1)",
    "areaNorm": "areaNorm-log(x+1)", "none": "none-log(x+1)",
    "scTransform": "scTransform", "SpaNorm-logpac": "spanorm-logpac",
    "SpaNorm-pearson": "spanorm-pearson",
}

GENE_TABLE_LAYERS = ("none", "none-log(x+1)")

# Candidate per-cell metadata columns for the dataset summary, by platform convention.
TOTAL_COUNT_COLUMNS = ("total_counts", "nCount_RNA", "transcript_count")
GENES_PER_CELL_COLUMNS = ("n_genes_by_counts", "nFeature_RNA")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def log(msg):
    print(msg, flush=True)


def read_run_list(path):
    """Rows with keys run, slide, dataset_name, technology (missing ones are None)."""
    rows = []
    if path.lower().endswith(".csv"):
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            if "run" not in (reader.fieldnames or []):
                sys.exit(f"{path} has no 'run' column")
            for r in reader:
                run = (r.get("run") or "").strip()
                if not run:
                    continue
                rows.append({
                    "run": run,
                    "slide": (r.get("slide") or "").strip() or None,
                    "dataset_name": (r.get("dataset_name") or "").strip() or None,
                    "technology": (r.get("platform") or r.get("technology") or "").strip() or None,
                })
    else:
        with open(path) as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if line:
                    rows.append({"run": line, "slide": None, "dataset_name": None, "technology": None})
    seen = set()
    unique = []
    for r in rows:
        if r["run"] not in seen:
            seen.add(r["run"])
            unique.append(r)
    return unique


def find_files(run_folder, pattern):
    """Sorted matches of a pattern relative to the run folder (never descends into work/)."""
    return sorted(p for p in glob.glob(os.path.join(run_folder, pattern)) if "/work/" not in p)


def find_one(run_folder, pattern, missing):
    found = find_files(run_folder, pattern)
    if not found:
        missing.append(pattern)
        return None
    if len(found) > 1:
        log(f"    note: {len(found)} files match {pattern}, using {os.path.basename(found[0])}")
    return found[0]


def with_run(df, run_info, dataset_from=None):
    """Put run (and dataset/technology when the frame lacks them) in front."""
    df = df.copy()
    if "dataset" not in df.columns:
        df["dataset"] = dataset_from or run_info["dataset_name"] or run_info["run"]
    if "technology" not in df.columns:
        df["technology"] = run_info["technology"]
    df.insert(0, "run", run_info["run"])
    return df


def dataset_prefix(path, suffix):
    return os.path.basename(path)[: -len(suffix)] if path.endswith(suffix) else os.path.basename(path)


def parse_layer(layer):
    """(normalization, transformation) from a derived layer name, as the notebooks do.
    'none' -> ('none', 'raw'); 'cpm-log(x+1)' -> ('cpm', 'log(x+1)');
    'spanorm-logpac' -> ('spanorm.logpac', 'raw'); 'spanorm-logpac-sqrt' -> ('spanorm.logpac', 'sqrt')."""
    layer = str(layer)
    for cn in sorted(COMPOUND_NORMS, key=len, reverse=True):
        if layer == cn:
            return cn.replace("-", "."), "raw"
        if layer.startswith(cn + "-"):
            return cn.replace("-", "."), layer[len(cn) + 1:]
    if "-" not in layer:
        return layer, "raw"
    norm, trans = layer.split("-", 1)
    return norm, trans


def skip_layer(norm, trans):
    """The combinations the notebooks leave out: model based methods are only
    taken in their own (raw) output."""
    if norm == "spanorm" or ("spanorm" in norm and trans != "raw"):
        return True
    if norm == "scTransform" and trans != "raw":
        return True
    return False


def binned_cv(mean_vals, var_vals, n_bins=20):
    """CV (coefficient of variation) of the median per-gene variance across
    equal-count bins of mean expression."""
    order = np.argsort(mean_vals)
    var_sorted = var_vals[order]
    bin_medians = np.array([np.median(b) for b in np.array_split(var_sorted, n_bins) if len(b) > 0])
    bin_medians = bin_medians[bin_medians > 0]
    if len(bin_medians) < 3:
        return np.nan
    return float(np.std(bin_medians) / np.mean(bin_medians))


def linregress_or_nan(x, y):
    """Ordinary least squares over the finite pairs, as the pipeline's drift regression
    does; NaN when fewer than three remain or one of the two has no spread (a layer
    without intercepts, such as a constant-sum layer, gives NaN)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.std(y[m]) == 0 or np.std(x[m]) == 0:
        return dict(slope=np.nan, intercept=np.nan, r=np.nan, p=np.nan, se=np.nan)
    res = sp_stats.linregress(x[m], y[m])
    return dict(slope=res.slope, intercept=res.intercept, r=res.rvalue, p=res.pvalue, se=res.stderr)


# Columns of the pipeline's batch-effect summary copied into fov_drift.csv as pipeline_<column>.
# The columns of the second line belong to the stage with layer classes (response_class); a
# summary that lacks them is aggregated without them.
PIPELINE_COLUMNS = (
    "layer", "delta_bic", "lrt_pvalue", "var_random_intercept_reml", "drift_slope", "drift_slope_se",
    "drift_pearson_r", "drift_pearson_p", "drift_axis", "drift_response",
    "lrt_statistic", "icc_reml", "icc_ci_lower", "icc_ci_upper", "sigma2_reml", "shrinkage_factor",
    "response_class", "fit_status", "bias_shift_pct", "n_cells", "n_fov", "code_version",
    "model_structure",
)


def library_size_layers(summary, intercepts):
    """Layers whose random intercept is on the log scale of a library size, the only ones
    with an end-to-end shift: response_class 'library_size' in the summary; on a summary
    written before the layer classes, response_is_library_size (which does not recognise
    the constant-sum layers); without a summary, the layers with a relative bias."""
    if summary is not None and "response_class" in summary.columns:
        return set(summary.loc[summary["response_class"] == "library_size", "layer"])
    if summary is not None and "response_is_library_size" in summary.columns:
        flag = summary["response_is_library_size"].astype(str).str.lower() == "true"
        return set(summary.loc[flag, "layer"])
    has_bias = intercepts.groupby("layer")["relative_bias"].apply(lambda v: v.notna().any())
    return set(has_bias[has_bias].index)


# ----------------------------------------------------------------------------
# per run collectors (each returns a DataFrame or None)
# ----------------------------------------------------------------------------

def collect_csv(run_folder, run_info, pattern, missing, suffix):
    path = find_one(run_folder, pattern, missing)
    if path is None:
        return None
    df = pd.read_csv(path)
    return with_run(df, run_info, dataset_from=dataset_prefix(path, suffix))


def collect_fov_drift(summary, intercepts):
    """Per run and layer: drift of the per-FOV (field of view) random intercepts
    along the acquisition order (README). The quantity of the paper is the slope of the
    random intercept u_j on the FOV index and, on the library-size layers, the end-to-end
    shift 100 (exp((n - 1) |slope|) - 1); the two relative-bias regressions are written beside it."""
    if intercepts is None:
        return None
    ls_layers = library_size_layers(summary, intercepts)
    records = []
    for layer, sub in intercepts.groupby("layer", sort=True):
        n = len(sub)
        # the FOV index: the column fov_index where the stage wrote one, else the rank of the identifier
        if "fov_index" in sub.columns and sub["fov_index"].notna().all():
            sub = sub.sort_values("fov_index")
            idx = sub["fov_index"].astype(float).values
        else:
            sub = sub.sort_values("fov")
            idx = np.arange(n, dtype=float)
        u = sub["random_intercept"].astype(float).values
        b = sub["relative_bias"].astype(float).values
        fov = sub["fov"].astype(float).values
        rec = {
            "run": sub["run"].iloc[0], "dataset": sub["dataset"].iloc[0],
            "technology": sub["technology"].iloc[0], "layer": layer, "n_fovs": n,
        }
        fit = linregress_or_nan(idx, u)                       # the drift test and Figure 2K: u_j on the FOV index
        rec["slope_intercept_vs_index"] = fit["slope"]
        rec["se_intercept_vs_index"] = fit["se"]
        rec["r_intercept_vs_index"] = fit["r"]
        rec["p_intercept_vs_index"] = fit["p"]
        # the fitted difference between the last and the first FOV over the ranks 0 to n - 1,
        # on the library-size class only (the pipeline's bias_shift_pct)
        rec["bias_shift_pct"] = (100.0 * (np.exp(abs((n - 1) * fit["slope"])) - 1.0)
                                 if np.isfinite(fit["slope"]) and layer in ls_layers else np.nan)
        fit = linregress_or_nan(idx, b)                       # relative bias on the index (written beside the drift test)
        rec["slope_bias_vs_index"] = fit["slope"]
        rec["r_bias_vs_index"] = fit["r"]
        rec["p_bias_vs_index"] = fit["p"]
        rec["se_bias_vs_index"] = fit["se"]
        rec["total_degradation_index"] = fit["slope"] * (n - 1) if np.isfinite(fit["slope"]) else np.nan
        fit = linregress_or_nan(fov, b)                       # relative bias on the identifier (written beside the drift test)
        rec["slope_bias_vs_fov"] = fit["slope"]
        rec["r_bias_vs_fov"] = fit["r"]
        rec["p_bias_vs_fov"] = fit["p"]
        rec["total_drift_fov"] = (fit["slope"] * (fov.max() - fov.min())
                                  if np.isfinite(fit["slope"]) else np.nan)
        rec["sd_relative_bias"] = float(np.std(b)) if np.isfinite(b).all() else np.nan
        rec["fov_min"] = fov.min()
        rec["fov_max"] = fov.max()
        records.append(rec)
    out = pd.DataFrame(records)
    if summary is not None:
        keep = [c for c in PIPELINE_COLUMNS if c in summary.columns]
        pipe = summary[keep].rename(columns={c: f"pipeline_{c}" for c in keep if c != "layer"})
        # how="outer": a layer the stage refused or that failed has a summary row (fit_status)
        # and may have no intercepts; it is kept with its class and status
        out = out.merge(pipe, on="layer", how="outer")
        for col in ("run", "dataset", "technology"):
            if out[col].isna().any() and pd.notna(intercepts[col].iloc[0]):
                out[col] = out[col].fillna(intercepts[col].iloc[0])
    return out


def add_drift_q(drift, exclude_runs, alpha=0.05):
    """drift_q_bh: Benjamini-Hochberg q of the pipeline's drift p-value (raw counts, layer
    none) across the slides of the benchmark, one test per slide. A run is outside the
    family when it is listed in exclude_runs or when its model is nested (model_structure
    'fov_in_<column>': the in-house TMA, tissue microarray, which is never part of the
    benchmark). Written on the family rows and NaN elsewhere. Returns the table and the
    description of the family for the manifest."""
    drift = drift.copy()
    drift["drift_q_bh"] = np.nan
    if "pipeline_drift_pearson_p" not in drift.columns:
        return drift, {"n": 0, "note": "no pipeline_drift_pearson_p column: no summary was read"}
    fam = drift["layer"] == "none"
    fam &= ~drift["run"].isin(exclude_runs)
    if "pipeline_model_structure" in drift.columns:
        fam &= ~drift["pipeline_model_structure"].astype(str).str.startswith("fov_in_")
    fam &= drift["pipeline_drift_pearson_p"].notna()
    info = {"n": int(fam.sum()), "p_column": "pipeline_drift_pearson_p", "alpha": alpha,
            "excluded_runs": sorted(exclude_runs)}
    if fam.sum():
        drift.loc[fam, "drift_q_bh"] = sp_stats.false_discovery_control(
            drift.loc[fam, "pipeline_drift_pearson_p"].to_numpy(dtype=float), method="bh")
        info["runs"] = drift.loc[fam, "run"].tolist()
        info["n_q_below_alpha"] = int((drift.loc[fam, "drift_q_bh"] < alpha).sum())
        info["n_p_below_alpha"] = int((drift.loc[fam, "pipeline_drift_pearson_p"] < alpha).sum())
        if "pipeline_drift_response" in drift.columns:
            info["drift_response"] = sorted(drift.loc[fam, "pipeline_drift_response"].astype(str).unique())
        # the same count from the aggregate's own regression of u_j on the FOV index: equal
        # to the pipeline's when the stage regressed the random intercept
        own = drift.loc[fam, "p_intercept_vs_index"].to_numpy(dtype=float)
        if np.isfinite(own).all():
            info["n_q_below_alpha_u_on_index"] = int(
                (sp_stats.false_discovery_control(own, method="bh") < alpha).sum())
    return drift, info


def check_bias_shift(drift):
    """The aggregate's end-to-end shift against the pipeline's on the rows that carry both."""
    if "pipeline_bias_shift_pct" not in drift.columns:
        return {"n_compared": 0, "note": "the summaries carry no bias_shift_pct"}
    both = drift["bias_shift_pct"].notna() & drift["pipeline_bias_shift_pct"].notna()
    a = drift.loc[both, "bias_shift_pct"].to_numpy(dtype=float)
    b = drift.loc[both, "pipeline_bias_shift_pct"].to_numpy(dtype=float)
    rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
    return {"n_compared": int(both.sum()),
            "max_relative_difference": float(rel.max()) if len(rel) else None,
            "n_only_aggregate": int((drift["bias_shift_pct"].notna() & ~both).sum()),
            "n_only_pipeline": int((drift["pipeline_bias_shift_pct"].notna() & ~both).sum())}


def collect_hvg_benchmark(run_folder, run_info, missing):
    files = find_files(run_folder, "evaluation/hvg_benchmark/checkpoints/*.csv")
    if not files:
        missing.append("evaluation/hvg_benchmark/checkpoints/*.csv")
        return None
    frames = []
    for f in files:
        try:
            chunk = pd.read_csv(f)
        except Exception as exc:
            log(f"    skip {os.path.basename(f)}: {exc}")
            continue
        if len(chunk):
            frames.append(chunk)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["layer", "hvg_fraction"], keep="last")
    if "hvg_stability" in df.columns and "random_stability_mean" in df.columns:
        df["delta_ari"] = df["hvg_stability"] - df["random_stability_mean"]
    return with_run(df, run_info)


def collect_annotation_agreement(run_folder, run_info, missing, threshold):
    path = find_one(run_folder, f"evaluation/annotation_agreement/*_pairwise_ari_{threshold}.csv", missing)
    if path is None:
        return None
    mat = pd.read_csv(path, index_col=0)
    mat.index = mat.index.astype(str)
    mat.columns = mat.columns.astype(str)
    records = []
    for a in mat.index:
        for b in mat.columns:
            records.append({"hvg_threshold": threshold, "method_a": a, "method_b": b,
                            "ari": float(mat.loc[a, b])})
    df = pd.DataFrame(records)
    return with_run(df, run_info, dataset_from=dataset_prefix(path, f"_pairwise_ari_{threshold}.csv"))


def collect_pathway(run_folder, run_info, missing):
    files = find_files(run_folder, "pathway/pathway_analysis_top_*_HVG_*.csv")
    if not files:
        missing.append("pathway/pathway_analysis_top_*_HVG_*.csv")
        return None
    rx = re.compile(r"pathway_analysis_top_([0-9.]+)_HVG_([A-Za-z0-9]+)\.csv$")
    frames = []
    for f in files:
        m = rx.search(os.path.basename(f))
        if not m:
            continue
        df = pd.read_csv(f)
        df.insert(0, "collection", m.group(2))
        df.insert(0, "hvg_fraction", float(m.group(1)))
        frames.append(df)
    if not frames:
        return None
    return with_run(pd.concat(frames, ignore_index=True), run_info)


def collect_hvg_patterns(run_folder, run_info, missing):
    """Per HVG (highly variable gene) fraction: how many genes show each
    selection pattern across methods."""
    files = find_files(run_folder, "hvg/top_*_selected_hvg_per_method.csv")
    if not files:
        missing.append("hvg/top_*_selected_hvg_per_method.csv")
        return None
    rx = re.compile(r"top_([0-9.]+)_selected_hvg_per_method\.csv$")
    frames = []
    for f in files:
        m = rx.search(os.path.basename(f))
        if not m:
            continue
        df = pd.read_csv(f, index_col=0)
        df.columns = [str(c).strip() for c in df.columns]
        flags = df.apply(lambda c: c.astype(str).str.strip().str.lower().isin(["true", "1", "yes"]))
        counts = flags.groupby(list(flags.columns)).size().reset_index(name="n_genes")
        counts.insert(0, "n_genes_total", int(len(flags)))
        counts.insert(0, "hvg_fraction", float(m.group(1)))
        frames.append(counts)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    return with_run(out, run_info)


def collect_gene_tables(run_folder, run_info, missing, wanted):
    """Tables derived from <dataset>_mean_variance_stats.csv (per gene, per derived layer)."""
    path = find_one(run_folder, "evaluation/transformation/*_mean_variance_stats.csv", missing)
    if path is None:
        return {}
    usecols = ["geneID", "mean", "variance", "layer", "PC1"]
    header = pd.read_csv(path, nrows=0).columns.tolist()
    usecols = [c for c in usecols if c in header]
    for optional in ("dataset", "technology"):
        if optional in header:
            usecols.append(optional)
    df = pd.read_csv(path, usecols=usecols)
    dataset = str(df["dataset"].iloc[0]) if "dataset" in df.columns else (
        run_info["dataset_name"] or dataset_prefix(path, "_mean_variance_stats.csv"))
    technology = str(df["technology"].iloc[0]) if "technology" in df.columns else run_info["technology"]
    base = {"run": run_info["run"], "dataset": dataset, "technology": technology}
    out = {}

    if "gene_mean_variance" in wanted:
        sub = df[df["layer"].isin(GENE_TABLE_LAYERS)][["layer", "geneID", "mean", "variance"]].copy()
        for k, v in reversed(list(base.items())):
            sub.insert(0, k, v)
        out["gene_mean_variance"] = sub

    if "pc1_mean_correlation" in wanted or "binned_cv" in wanted:
        corr_rows, cv_rows = [], []
        for layer, grp in df.groupby("layer", sort=True):
            norm, trans = parse_layer(layer)
            if skip_layer(norm, trans):
                continue
            if "pc1_mean_correlation" in wanted and "PC1" in grp.columns:
                sub = grp[["mean", "PC1"]].dropna()
                sub = sub[np.isfinite(sub["mean"]) & np.isfinite(sub["PC1"])]
                if len(sub) >= 10:
                    r, _ = sp_stats.spearmanr(sub["mean"].values, np.abs(sub["PC1"].values))
                    corr_rows.append({**base, "layer": layer, "normalization": norm,
                                      "transformation": trans, "n_genes": int(len(sub)),
                                      "correlation": float(r)})
            if "binned_cv" in wanted:
                sub = grp[["mean", "variance"]].dropna()
                sub = sub[np.isfinite(sub["mean"]) & np.isfinite(sub["variance"])]
                sub = sub[(sub["mean"] > 0) & (sub["variance"] > 0)]
                if len(sub) >= 20:
                    cv = binned_cv(sub["mean"].values, sub["variance"].values, 20)
                    if np.isfinite(cv):
                        cv_rows.append({**base, "layer": layer, "normalization": norm,
                                        "transformation": trans, "n_genes": int(len(sub)),
                                        "binned_cv": cv, "cv_capped5": min(cv, 5.0)})
        if "pc1_mean_correlation" in wanted:
            out["pc1_mean_correlation"] = pd.DataFrame(corr_rows)
        if "binned_cv" in wanted:
            out["binned_cv"] = pd.DataFrame(cv_rows)

    if "pc1_loading_similarity" in wanted and "PC1" in df.columns:
        layer2lab = {v: k for k, v in PC1_SIMILARITY_METHODS.items() if v in set(df["layer"])}
        sub = df[df["layer"].isin(layer2lab)]
        piv = sub.pivot_table(index="geneID", columns="layer", values="PC1", aggfunc="mean")
        piv = piv.rename(columns=layer2lab).dropna()
        rows = []
        if piv.shape[0] >= 20 and piv.shape[1] >= 3:
            cmat = piv.corr(method="pearson").abs()
            for a in cmat.index:
                for b in cmat.columns:
                    rows.append({**base, "method_a": a, "method_b": b,
                                 "abs_pearson_r": float(cmat.loc[a, b]), "n_genes": int(piv.shape[0])})
        out["pc1_loading_similarity"] = pd.DataFrame(rows)
    return out


def collect_dataset_summary(run_folder, run_info, missing):
    rec = {"run": run_info["run"], "dataset": run_info["dataset_name"],
           "technology": run_info["technology"], "slide": run_info["slide"]}
    info_path = os.path.join(run_folder, "norm", "fov_info.json")
    if os.path.exists(info_path):
        with open(info_path) as fh:
            info = json.load(fh)
        rec["n_fovs"] = info.get("n_fovs")
        rec["fov_source"] = info.get("fov_source")
        if info.get("technology"):
            rec["technology"] = info["technology"]
    else:
        missing.append("norm/fov_info.json")
    counts = find_one(run_folder, "norm/*_counts.csv", missing)
    if counts is not None:
        with open(counts) as fh:
            rec["n_genes"] = len(fh.readline().rstrip("\n").split(",")) - 1
    meta = find_one(run_folder, "norm/*_metadata.csv", missing)
    if meta is not None:
        header = pd.read_csv(meta, nrows=0).columns.tolist()
        total_col = next((c for c in TOTAL_COUNT_COLUMNS if c in header), None)
        genes_col = next((c for c in GENES_PER_CELL_COLUMNS if c in header), None)
        usecols = [c for c in (total_col, genes_col) if c]
        if usecols:
            m = pd.read_csv(meta, usecols=usecols)
            rec["n_cells_after_qc"] = int(len(m))
            if total_col:
                rec["median_total_counts"] = float(np.nanmedian(m[total_col].astype(float)))
                rec["total_counts_column"] = total_col
            if genes_col:
                rec["median_genes_per_cell"] = float(np.nanmedian(m[genes_col].astype(float)))
                rec["genes_per_cell_column"] = genes_col
        else:
            n = 0
            with open(meta) as fh:
                next(fh)
                for _ in fh:
                    n += 1
            rec["n_cells_after_qc"] = n
    summ = find_files(run_folder, "evaluation/batch_effect/*_batch_effect_summary.csv")
    if summ:
        s = pd.read_csv(summ[0])
        if "dataset" in s.columns and len(s):
            rec["dataset"] = str(s["dataset"].iloc[0])
    return pd.DataFrame([rec])


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def git_commit(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("Usage")[0].strip(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-root", "--root", dest="output_root",
                   default=os.environ.get("BISTRO_OUTPUT_ROOT", ""),
                   help="BISTRO output root: one folder per run (default: BISTRO_OUTPUT_ROOT; required)")
    p.add_argument("--runs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets.csv"),
                   help="datasets.csv (column run) or a text file, one run per line (default: datasets.csv "
                        "of this repository)")
    p.add_argument("--out", required=True, help="directory for the aggregated tables")
    p.add_argument("--tables", default="all",
                   help="comma separated table names, or 'all' (default) or 'light'; names: "
                        + ", ".join(ALL_TABLES))
    p.add_argument("--hvg-threshold", default="0.75",
                   help="HVG (highly variable gene) fraction of the annotation agreement matrices "
                        "the pipeline wrote (default 0.75)")
    p.add_argument("--drift-family-exclude", action="append", default=None, metavar="RUN",
                   help="run left out of the family of drift_q_bh (repeatable); default: the run "
                        "named by BISTRO_TMA_RUN, when set. Runs with a nested model are always left out")
    return p.parse_args()


def main():
    args = parse_args()
    wanted = args.tables.strip()
    if wanted == "all":
        tables = list(ALL_TABLES)
    elif wanted == "light":
        tables = list(LIGHT_TABLES)
    else:
        tables = [t.strip() for t in wanted.split(",") if t.strip()]
        unknown = [t for t in tables if t not in ALL_TABLES]
        if unknown:
            sys.exit(f"unknown table(s): {unknown}; known: {ALL_TABLES}")
    if not args.output_root:
        sys.exit("--output-root (or BISTRO_OUTPUT_ROOT) is required")
    if not os.path.exists(args.runs):
        sys.exit(f"{args.runs} not found")
    runs = read_run_list(args.runs)
    if not runs:
        sys.exit(f"no run listed in {args.runs}")
    os.makedirs(args.out, exist_ok=True)
    log(f"{len(runs)} runs listed in {args.runs}; reading {args.output_root}")

    exclude_runs = set(args.drift_family_exclude or [])
    if args.drift_family_exclude is None and os.environ.get("BISTRO_TMA_RUN"):
        exclude_runs.add(os.path.basename(os.environ["BISTRO_TMA_RUN"].rstrip("/")))
    drift_family = bias_shift_check = None

    collected = {t: [] for t in tables}
    manifest_runs = {}
    for info in runs:
        run = info["run"]
        folder = os.path.join(args.output_root, run)
        entry = {"folder_present": os.path.isdir(folder), "missing": []}
        manifest_runs[run] = entry
        if not entry["folder_present"]:
            log(f"  {run}: folder missing, skipped")
            continue
        log(f"  {run}")
        missing = entry["missing"]

        summary = intercepts = None
        if "batch_effect_summary" in tables or "fov_drift" in tables:
            summary = collect_csv(folder, info, "evaluation/batch_effect/*_batch_effect_summary.csv",
                                  missing, "_batch_effect_summary.csv")
            if "batch_effect_summary" in tables and summary is not None:
                collected["batch_effect_summary"].append(summary)
        if "random_intercepts" in tables or "fov_drift" in tables:
            intercepts = collect_csv(folder, info, "evaluation/batch_effect/*_random_intercepts.csv",
                                     missing, "_random_intercepts.csv")
            if "random_intercepts" in tables and intercepts is not None:
                collected["random_intercepts"].append(intercepts)
        if "fov_drift" in tables:
            drift = collect_fov_drift(summary, intercepts)
            if drift is not None:
                collected["fov_drift"].append(drift)
        for name, pattern, suffix in (
            ("fov_summary", "evaluation/batch_effect/*_fov_summary.csv", "_fov_summary.csv"),
            ("tissue_ls", "evaluation/batch_effect/*_tissue_ls.csv", "_tissue_ls.csv"),
            ("transformation_summary", "evaluation/transformation/*_transformation_summary.csv",
             "_transformation_summary.csv"),
            ("pc1_correlation", "evaluation/transformation/*_pc1_correlation.csv", "_pc1_correlation.csv"),
        ):
            if name in tables:
                df = collect_csv(folder, info, pattern, missing, suffix)
                if df is not None:
                    collected[name].append(df)
        if "drift_comparison" in tables:
            optional_missing = []
            df = collect_csv(folder, info, "evaluation/batch_effect/*_drift_comparison.csv",
                             optional_missing, "_drift_comparison.csv")
            if df is not None:
                collected["drift_comparison"].append(df)
            else:
                entry["drift_comparison"] = "not written (native FOV platform)"
        if "hvg_benchmark" in tables:
            df = collect_hvg_benchmark(folder, info, missing)
            if df is not None:
                collected["hvg_benchmark"].append(df)
        if "annotation_agreement" in tables or "annotation_agreement_mean" in tables:
            df = collect_annotation_agreement(folder, info, missing, args.hvg_threshold)
            if df is not None:
                if "annotation_agreement" in tables:
                    collected["annotation_agreement"].append(df)
                if "annotation_agreement_mean" in tables:
                    collected["annotation_agreement_mean"].append(df)
        if "pathway_overlap" in tables:
            df = collect_pathway(folder, info, missing)
            if df is not None:
                collected["pathway_overlap"].append(df)
        if "hvg_selection_patterns" in tables:
            df = collect_hvg_patterns(folder, info, missing)
            if df is not None:
                collected["hvg_selection_patterns"].append(df)
        gene_wanted = [t for t in ("gene_mean_variance", "pc1_mean_correlation", "binned_cv",
                                   "pc1_loading_similarity") if t in tables]
        if gene_wanted:
            for name, df in collect_gene_tables(folder, info, missing, set(gene_wanted)).items():
                if df is not None and len(df):
                    collected[name].append(df)
        if "dataset_summary" in tables:
            collected["dataset_summary"].append(collect_dataset_summary(folder, info, missing))
        if missing:
            log(f"    missing: {', '.join(missing)}")

    written = {}
    for name in tables:
        frames = collected[name]
        if not frames:
            log(f"{name}: nothing to write")
            written[name] = 0
            continue
        if name == "hvg_selection_patterns":
            df = pd.concat(frames, ignore_index=True)
            method_cols = [c for c in df.columns
                           if c not in ("run", "dataset", "technology", "hvg_fraction", "n_genes_total", "n_genes")]
            df[method_cols] = df[method_cols].fillna(False).astype(bool)
            df = df[["run", "dataset", "technology", "hvg_fraction", "n_genes_total"] + sorted(method_cols) + ["n_genes"]]
        elif name == "annotation_agreement_mean":
            long = pd.concat(frames, ignore_index=True)
            per_run = {r: m.pivot(index="method_a", columns="method_b", values="ari")
                       for r, m in long.groupby("run")}
            common = None
            for m in per_run.values():
                common = set(m.index) if common is None else common & set(m.index)
            common = sorted(common or [])
            stack = np.stack([m.loc[common, common].values for m in per_run.values()]) if common else None
            df = pd.DataFrame(np.mean(stack, axis=0), index=common, columns=common) if stack is not None else pd.DataFrame()
            df.index.name = "method"
            df.to_csv(os.path.join(args.out, f"{name}.csv"))
            written[name] = int(len(df))
            log(f"{name}: {len(df)} methods common to {len(per_run)} runs (HVG threshold {args.hvg_threshold})")
            continue
        else:
            df = pd.concat(frames, ignore_index=True)
        if name == "fov_drift":
            df, drift_family = add_drift_q(df, exclude_runs)
            bias_shift_check = check_bias_shift(df)
            log(f"fov_drift: drift_q_bh over {drift_family['n']} slides, "
                f"{drift_family.get('n_q_below_alpha', 0)} below 0.05; bias shift check {bias_shift_check}")
        df.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        written[name] = int(len(df))
        log(f"{name}: {len(df)} rows from {len(frames)} runs")

    manifest = {
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "BISTRO-benchmark/aggregate/aggregate_runs.py",
        "benchmark_repo_commit": git_commit(os.path.dirname(os.path.abspath(__file__))),
        "output_root": os.path.abspath(args.output_root),
        "run_list": os.path.abspath(args.runs),
        "hvg_threshold": args.hvg_threshold,
        "runs_requested": [r["run"] for r in runs],
        "runs_found": [r for r, e in manifest_runs.items() if e["folder_present"]],
        "runs": manifest_runs,
        "tables": written,
        "drift_family": drift_family,
        "bias_shift_check": bias_shift_check,
    }
    with open(os.path.join(args.out, "aggregation_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    log(f"manifest written to {os.path.join(args.out, 'aggregation_manifest.json')}")


if __name__ == "__main__":
    main()
