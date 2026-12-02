#!/usr/bin/env python
"""
Counts of the public cohort, read from the input stores and from the run folders.

Per slide, from the SpatialData store named by its pipeline config (tables/table
before quality control, tables/filtered after):
  cells and features before and after quality control, control features per
  class and their name prefixes, total counts of the negative-control features,
  median transcripts and median detected genes per cell over the gene targets,
  and the per-cell signal-to-noise ratio of the cells kept (mean count per gene
  target over mean count per negative-control feature, log10(1 + ratio)),
  before and after the gene filter, with a paired Wilcoxon signed-rank test.
Per slide, from the run folder:
  cells in the metadata, distinct FOVs, gene columns of the count matrix and the
  FOV record of the run (fov_info.json).
Per slide, from the per-FOV table of the aggregate (optional): the FOV pitch
along x and y, the median step between neighbouring FOV centres.

Outputs under --out: slides.csv (one row per slide), totals.csv (sums and
summaries over the slides), fig1c_comparison.csv (when --fig1c is given: every
value of the bundled per-slide summary against the recount), manifest.json.

Usage:
  python cohort_recount.py --configs-dir <configs> --cohort-root <root> --out <folder>
         [--datasets <datasets.csv>] [--fov-summary <fov_summary.csv>]
         [--fig1c <figure1c_slide_metrics.csv>] [--workers N]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

CONTROL_FLAGS = ("control", "System", "Negative", "AntiSense", "Intergenic", "Blank",
                 "Deprecated", "Unassigned")
SNR_EXCLUDED = ("System", "AntiSense", "Blank")
CHUNK = 20_000_000


def read_vector(node):
    """A numeric or string vector, or the values of a categorical encoding."""
    if hasattr(node, "array_keys"):
        codes = np.asarray(node["codes"])
        cats = np.asarray(node["categories"])
        return cats[codes]
    return np.asarray(node)


def flag(var, key, n):
    if key not in var:
        return np.zeros(n, dtype=bool)
    v = read_vector(var[key])
    if v.dtype.kind in "bifu":
        return v.astype(bool)
    return np.isin(np.char.lower(v.astype(str)), ["true", "1"])


def feature_masks(table):
    var = table["var"]
    names = read_vector(var[var.attrs["_index"]]).astype(str)
    n = len(names)
    flags = {k: flag(var, k, n) for k in CONTROL_FLAGS}
    controls = np.zeros(n, dtype=bool)
    for k in CONTROL_FLAGS:
        controls |= flags[k]
    excluded = np.zeros(n, dtype=bool)
    for k in SNR_EXCLUDED:
        excluded |= flags[k]
    noise = flags["Negative"] & ~excluded
    signal = ~flags["Negative"] & ~excluded
    return names, flags, ~controls, signal, noise


def row_sums(matrix, masks):
    """Per-cell sum over the columns of each mask, and per-cell number of positive
    entries over the first mask. Dense, CSR and CSC matrices are read in blocks."""
    enc = matrix.attrs["encoding-type"]
    if enc == "array":
        n_cells, n_feat = matrix.shape
        sums = [np.zeros(n_cells) for _ in masks]
        detected = np.zeros(n_cells, dtype=np.int64)
        step = max(1, CHUNK // max(n_feat, 1))
        step = max(matrix.chunks[0], (step // matrix.chunks[0]) * matrix.chunks[0])
        for r in range(0, n_cells, step):
            block = np.asarray(matrix[r:r + step], dtype=np.float64)
            for i, m in enumerate(masks):
                sums[i][r:r + step] = block[:, m].sum(axis=1)
            detected[r:r + step] = (block[:, masks[0]] > 0).sum(axis=1)
        return sums, detected
    n_cells, n_feat = matrix.attrs["shape"]
    indptr = np.asarray(matrix["indptr"], dtype=np.int64)
    sums = [np.zeros(n_cells) for _ in masks]
    detected = np.zeros(n_cells, dtype=np.int64)
    major = n_cells if enc == "csr_matrix" else n_feat
    start = 0
    while start < major:
        stop = int(np.searchsorted(indptr, indptr[start] + CHUNK, side="right") - 1)
        stop = min(major, max(start + 1, stop))
        lo, hi = int(indptr[start]), int(indptr[stop])
        if hi > lo:
            values = np.asarray(matrix["data"][lo:hi], dtype=np.float64)
            minor = np.asarray(matrix["indices"][lo:hi], dtype=np.int64)
            lengths = np.diff(indptr[start:stop + 1])
            major_of = np.repeat(np.arange(start, stop), lengths)
            rows, cols = (major_of, minor) if enc == "csr_matrix" else (minor, major_of)
            for i, m in enumerate(masks):
                keep = m[cols]
                sums[i] += np.bincount(rows[keep], weights=values[keep], minlength=n_cells)
            pos = masks[0][cols] & (values > 0)
            detected += np.bincount(rows[pos], minlength=n_cells)
        start = stop
    return sums, detected


def prefix(name):
    return re.sub(r"[\d_\-]+$", "", name)


def one_slide(job):
    import zarr
    from scipy import stats
    run, store, cohort_root = job
    t0 = time.time()
    tables = zarr.open_group(store, mode="r")["tables"]
    rec = {"run": run, "store": store}
    before, after = tables["table"], tables["filtered"]

    names_b, flags_b, target_b, signal_b, noise_b = feature_masks(before)
    (tot_b, sig_b, neg_b), det_b = row_sums(before["X"], [target_b, signal_b, noise_b])
    names_a, flags_a, target_a, signal_a, noise_a = feature_masks(after)
    (tot_a, sig_a), det_a = row_sums(after["X"], [target_a, signal_a])

    rec.update({
        "cells_before_qc": len(tot_b), "cells_after_qc": len(tot_a),
        "features_before_qc": len(names_b), "features_after_qc": len(names_a),
        "gene_targets_before_qc": int(target_b.sum()), "genes_after_qc": int(target_a.sum()),
        "negative_control_features": int(flags_b["Negative"].sum()),
        "system_control_features": int(flags_b["System"].sum()),
        "negative_control_prefixes": ";".join(sorted({prefix(x) for x in names_b[flags_b["Negative"]]})),
        "system_control_prefixes": ";".join(sorted({prefix(x) for x in names_b[flags_b["System"]]})),
        "negative_control_total_counts": float(neg_b.sum()),
        "median_transcripts_before": float(np.median(tot_b)),
        "median_genes_before": float(np.median(det_b)),
        "median_transcripts_after": float(np.median(tot_a)),
        "median_genes_after": float(np.median(det_a)),
    })

    # Signal-to-noise ratio of the cells kept, paired by cell.
    obs_b, obs_a = before["obs"], after["obs"]
    ids_b = read_vector(obs_b[obs_b.attrs["_index"]]).astype(str)
    ids_a = read_vector(obs_a[obs_a.attrs["_index"]]).astype(str)
    pos = pd.Series(np.arange(len(ids_b)), index=ids_b)
    rec["cell_ids_duplicated_before"] = bool(pos.index.has_duplicates)
    where = np.full(len(ids_a), np.nan) if pos.index.has_duplicates else pos.reindex(ids_a).to_numpy()
    rec["cells_kept_absent_before"] = int(np.isnan(where).sum())
    if rec["cells_kept_absent_before"] == 0:
        where = where.astype(np.int64)
        n_noise, n_sig_b, n_sig_a = max(int(noise_b.sum()), 1), max(int(signal_b.sum()), 1), max(int(signal_a.sum()), 1)
        noise = neg_b[where] / n_noise
        snr_b = np.log10(1 + (sig_b[where] / n_sig_b) / (noise + 1e-6))
        snr_a = np.log10(1 + (sig_a / n_sig_a) / (noise + 1e-6))
        diff = snr_a - snr_b
        rec.update({"snr_median_before": float(np.median(snr_b)), "snr_median_after": float(np.median(snr_a)),
                    "snr_mean_before": float(snr_b.mean()), "snr_mean_after": float(snr_a.mean()),
                    "snr_median_paired_difference": float(np.median(diff)),
                    "snr_cells_increased": int((diff > 0).sum()), "snr_cells_decreased": int((diff < 0).sum()),
                    "snr_cells_unchanged": int((diff == 0).sum())})
        try:
            rec["snr_wilcoxon_p"] = float(stats.wilcoxon(snr_b, snr_a, alternative="two-sided",
                                                         zero_method="wilcox").pvalue)
        except ValueError:
            rec["snr_wilcoxon_p"] = float("nan")

    # The run folder.
    folder = os.path.join(cohort_root, run)
    meta = glob.glob(os.path.join(folder, "norm", "*_filtered_metadata.csv"))
    counts = [f for f in glob.glob(os.path.join(folder, "norm", "*_filtered_counts.csv"))]
    rec["run_metadata_files"], rec["run_count_files"] = len(meta), len(counts)
    if len(meta) == 1:
        fov = pd.read_csv(meta[0], usecols=["fov"])["fov"]
        rec["run_cells"], rec["run_fovs"] = len(fov), int(fov.nunique())
    if len(counts) == 1:
        with open(counts[0]) as fh:
            rec["run_count_columns"] = len(next(csv.reader(fh)))
    info = os.path.join(folder, "norm", "fov_info.json")
    if os.path.exists(info):
        d = json.load(open(info))
        rec["fov_info_n_fovs"], rec["fov_info_source"] = d.get("n_fovs"), d.get("fov_source")
    rec["seconds"] = round(time.time() - t0, 1)
    print(f"{run}: {rec['cells_before_qc']:,} -> {rec['cells_after_qc']:,} cells, "
          f"{rec['gene_targets_before_qc']:,} -> {rec['genes_after_qc']:,} genes, "
          f"{rec.get('run_fovs')} FOVs ({rec['seconds']} s)", flush=True)
    return rec


def pitch(table):
    """Median step between neighbouring FOV centres along x and along y."""
    from scipy.spatial import cKDTree
    xy = table[["fov_center_x_um", "fov_center_y_um"]].dropna().to_numpy(float)
    out = {"fov_pitch_x_um": float("nan"), "fov_pitch_y_um": float("nan")}
    if len(xy) < 3:
        return out
    rough = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
    for axis, name in ((0, "x"), (1, "y")):
        other = 1 - axis
        steps = []
        for p in xy:
            d_axis = xy[:, axis] - p[axis]
            near = d_axis[(np.abs(xy[:, other] - p[other]) < 0.25 * rough) & (d_axis > 0.25 * rough)]
            if len(near):
                steps.append(near.min())
        if steps:
            out[f"fov_pitch_{name}_um"] = float(np.median(steps))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs-dir", required=True)
    ap.add_argument("--cohort-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       os.pardir, os.pardir, "datasets.csv"))
    ap.add_argument("--fov-summary", default=None)
    ap.add_argument("--fig1c", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    public = pd.read_csv(args.datasets)
    jobs = []
    for cfg in sorted(glob.glob(os.path.join(args.configs_dir, "*.config"))):
        txt = open(cfg).read()
        store = re.search(r"^\s*zarrFile\s*=\s*'([^']+)'", txt, re.M).group(1)
        run = os.path.basename(re.search(r"^\s*output_folder_path\s*=\s*'([^']+)'", txt, re.M).group(1).rstrip("/"))
        if run in set(public["run"]):
            jobs.append((run, store, args.cohort_root))
    if len(jobs) != len(public):
        sys.exit(f"{len(jobs)} configs for {len(public)} public slides")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        recs = list(pool.map(one_slide, jobs))
    slides = public[["run", "dataset", "slide", "platform", "panel", "tissue"]].merge(pd.DataFrame(recs), on="run")

    if args.fov_summary:
        fs = pd.read_csv(args.fov_summary)
        rows = [{"run": run, "fovs_in_aggregate": len(g), **pitch(g)} for run, g in fs.groupby("run")]
        slides = slides.merge(pd.DataFrame(rows), on="run", how="left")
    slides["percent_cells_kept"] = 100 * slides["cells_after_qc"] / slides["cells_before_qc"]
    slides["percent_gene_targets_kept"] = 100 * slides["genes_after_qc"] / slides["gene_targets_before_qc"]
    slides["percent_features_kept"] = 100 * slides["features_after_qc"] / slides["features_before_qc"]
    slides.to_csv(os.path.join(args.out, "slides.csv"), index=False)

    tot = {"slides": len(slides), "datasets": slides["dataset"].nunique(), "platforms": slides["platform"].nunique(),
           "cells_before_qc": int(slides["cells_before_qc"].sum()), "cells_after_qc": int(slides["cells_after_qc"].sum()),
           "run_cells": int(slides["run_cells"].sum()), "run_fovs": int(slides["run_fovs"].sum()),
           "gene_targets_min": int(slides["gene_targets_before_qc"].min()),
           "gene_targets_max": int(slides["gene_targets_before_qc"].max()),
           "slides_run_cells_equal_store": int((slides["run_cells"] == slides["cells_after_qc"]).sum()),
           "slides_run_genes_equal_store": int((slides["run_count_columns"] - 1 == slides["genes_after_qc"]).sum()),
           "slides_run_fovs_equal_fov_info": int((slides["run_fovs"] == slides["fov_info_n_fovs"]).sum())}
    for col in ("percent_cells_kept", "percent_gene_targets_kept", "percent_features_kept"):
        tot[col + "_mean"] = float(slides[col].mean())
        tot[col + "_sd"] = float(slides[col].std(ddof=1))
    if "snr_median_after" in slides:
        tot["slides_snr_median_increased"] = int((slides["snr_median_after"] > slides["snr_median_before"]).sum())
        tot["slides_snr_median_not_increased"] = ";".join(
            slides.loc[~(slides["snr_median_after"] > slides["snr_median_before"]), "run"])
    for plat, g in slides.groupby("platform"):
        tot[f"slides_{plat}"] = len(g)
    pd.Series(tot).rename("value").rename_axis("key").to_csv(os.path.join(args.out, "totals.csv"))

    if args.fig1c:
        ref = pd.read_csv(args.fig1c).set_index("run")
        pairs = {"n_cells_before": "cells_before_qc", "n_genes_before": "gene_targets_before_qc",
                 "median_transcripts_before": "median_transcripts_before", "median_genes_before": "median_genes_before",
                 "n_cells_after": "cells_after_qc", "n_genes_after": "genes_after_qc",
                 "median_transcripts_after": "median_transcripts_after", "median_genes_after": "median_genes_after"}
        rows = []
        new = slides.set_index("run")
        for run in ref.index:
            for a, b in pairs.items():
                rows.append({"run": run, "quantity": a, "bundled": ref.loc[run, a], "recount": new.loc[run, b],
                             "equal": bool(float(ref.loc[run, a]) == float(new.loc[run, b])),
                             "bundled_store": ref.loc[run, "zarr_path"], "recount_store": new.loc[run, "store"]})
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "fig1c_comparison.csv"), index=False)

    json.dump({"command": " ".join(sys.argv), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
               "stores": {r: s for r, s, _ in jobs}, "random_seed": None},
              open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    print(pd.Series(tot).to_string())


if __name__ == "__main__":
    main()
