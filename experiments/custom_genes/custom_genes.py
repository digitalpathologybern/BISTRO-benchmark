#!/usr/bin/env python
"""
The custom add-on genes of the three Xenium Prime 5K slides under quality control (QC) and
highly variable gene (HVG) selection: tables and Source Data.

The three slides (breast, ovarian and cervical cancer, 10x Genomics) carry the same 100-target
custom add-on to the 5,000-plex panel: 85 human genes, four HPV16 and HPV18 probes and 11
single-nucleotide variant (SNV) allele probes. This script answers, from files that exist
after a BISTRO run and from the vendor files of each slide:

(a) QC fate. Which add-on targets the QC of the panel retained, and why the others were
    removed. The rule is reproduced from the vendor count matrix: a gene is retained when its
    total count over all cells is at least the mean plus two standard deviations of the totals
    of the negative control probes. The set below the threshold is compared with the genes
    missing from the run (the post-QC gene list is the row index of the per-layer HVG tables).
(b) Mean-variance position. The mean and variance of the raw counts (layer label "none" of the
    mean-variance table of the run) of every retained gene, with the add-on genes flagged, and
    two descriptives of where the add-on genes sit: their mean against the retained genes, and
    their variance against the trend of the predesigned genes of the same mean (a running median).
(c) Recovery. For every normalization layer l and selection fraction f, the number of retained
    add-on genes selected, n_sel(l, f), against the random expectation f x n_ret (the number of
    add-on genes that a random gene set of the same size contains on average; n_ret = add-on
    genes retained by QC), and the ratio R(l, f) = n_sel / (f x n_ret). Three selections are
    reported under the column "ranking": "masks" (the masks the run wrote, whatever rule that
    run applied), and two recomputed here from the per-layer HVG tables with the selection of
    hvg_upset_plot.py of BISTRO, "normalized_dispersion" (the bin-normalized dispersion where
    the table has one, that is for the nine Seurat-flavour layers; scTransform and
    SpaNorm-pearson are ranked by the variance of their residuals, which is all they have) and
    "raw_dispersion" (the raw dispersion column for every layer). mask_reproduction.csv says
    which of the two the masks of each run follow, and the manifest names the selection to
    report ("selection_reported"): the masks when they follow the normalized dispersion, the
    ranking the Methods of the paper state; otherwise the recomputed "normalized_dispersion",
    what a run with that ranking selects. recovery_by_type.csv gives the same counts
    and ratios per target type (the 85 human genes; the HPV probes; the SNV allele probes).
(d) Marker readout, ovarian slide only. The cell-type marker table that 10x Genomics ships with
    the ovarian dataset assigns add-on genes to the cell group they mark; for every fraction,
    layer and ranking, per cell group, the add-on markers listed and those selected. An extra
    table repeats the readout on every marker of the table, add-on or predesigned.

Guards. The script exits with an error, after writing the tables, when the QC rule does not
reproduce the genes of a run (exit code 4) or when --expect-masks names a ranking that the
masks of a run do not follow (exit code 3).

Two biology columns of the supplementary table come from the gene sets of the pathway analysis
of BISTRO (MSigDB Hallmark and 3CA metaprograms), exported once by export_msigdb_sets.R.

Nothing here draws a random number: every output is a deterministic function of the inputs
(the manifest records "seed": null).

Usage:

    python custom_genes.py --root <cohort output root> --out <output folder>
        [--expect-masks normalized_dispersion|raw_dispersion]
        [--selection-reported auto|masks|normalized_dispersion|raw_dispersion]
        [--data-root <folder that holds the vendor folders>] [--msigdb-sets <csv>]

--root defaults to the environment variable BISTRO_OUTPUT_ROOT (with a warning) and --data-root
to BISTRO_DATA_ROOT (env.example.sh at the repository root); the script stops when neither the
option nor the variable names a folder.

Outputs, all in --out (see README.md for the columns):
    supp_table_custom_genes.csv, qc_thresholds.csv, qc_fate_all_genes.csv, recovery.csv,
    recovery_by_type.csv, addon_selection_long.csv, addon_selection_by_target.csv,
    mask_reproduction.csv, mean_variance_raw.csv, mean_variance_summary.csv, marker_readout.csv,
    marker_readout_summary.csv, marker_readout_by_group.csv, marker_readout_all_markers.csv,
    marker_groups.csv, pathway_membership.csv, vendor_metrics.csv, output_status.csv,
    source_data_custom_genes.xlsx, manifest_custom_genes.json
"""

import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

# Roots when --root and --data-root are not given: the environment variables of env.example.sh.
DEFAULT_ROOT = os.environ.get("BISTRO_OUTPUT_ROOT") or None
DEFAULT_DATA_ROOT = os.environ.get("BISTRO_DATA_ROOT") or None

FRACTIONS = [0.1, 0.25, 0.5, 0.75]
LAYERS = ["none", "cpm", "cp10k", "cp100", "tmm", "scran", "deseq2", "areaNorm", "scTransform",
          "spanorm-logpac", "spanorm-pearson"]
RANKINGS = ["masks", "normalized_dispersion", "raw_dispersion"]
# Names of the normalizations in the cells of the supplementary table.
LAYER_LABEL = {"none": "raw counts", "cpm": "CPM", "cp10k": "CP10K", "cp100": "CP100", "tmm": "TMM",
               "scran": "scran", "deseq2": "DESeq2", "areaNorm": "area", "scTransform": "scTransform",
               "spanorm-logpac": "SpaNorm-logpac", "spanorm-pearson": "SpaNorm-pearson"}
SUPP_FRACTIONS = [0.5, 0.75]   # the thresholds whose selection the supplementary table lists per target

# run = the run folder under --root; vendor = the vendor output folder under --data-root.
SLIDES = [
    {"slide": "breast", "run": "Xenium-BreastCancer-5K",
     "vendor": "Xenium-BreastCancer-5K/outs"},
    {"slide": "ovarian", "run": "Xenium-OvarianCancer-5K",
     "vendor": "Xenium-OvarianCancer-5K/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_outs",
     "gene_groups": "Xenium-OvarianCancer-5K/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_gene_groups.csv"},
    {"slide": "cervical", "run": "Xenium-CervicalCancer-5K",
     "vendor": "Xenium-CervicalCancer-5K/Xenium_Prime_Cervical_Cancer_FFPE_outs"},
]

TYPE_GENE = "human gene"
TYPE_HPV = "HPV16 or HPV18 probe"
TYPE_SNV = "SNV allele probe"
EXPECTED_TYPES = {TYPE_GENE: 85, TYPE_HPV: 4, TYPE_SNV: 11}
NEGATIVE_PROBE = "Negative Control Probe"
GENE_FEATURE = "Gene Expression"


def mask_name(gene):
    """The form in which hvg_upset_plot.py of BISTRO writes gene names into the masks (its lines
    19 to 23): '-', '/', ' ', ':' and '_' become '.'. Applied to every table it gives one key
    (the scTransform table writes '_' as '-', which maps to the same key)."""
    for ch in "-/ :_":
        gene = gene.replace(ch, ".")
    return gene


def target_type(name):
    if name.startswith("HPV16-") or name.startswith("HPV18-"):
        return TYPE_HPV
    if name.startswith("Human_") and ("_ALT:" in name or "_WT:" in name):
        return TYPE_SNV
    return TYPE_GENE


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one file for {pattern!r}, found {len(hits)}")
    return hits[0]


class Inputs:
    """Every file read, for the manifest."""

    def __init__(self):
        self.files = {}

    def add(self, path, role):
        path = os.path.abspath(path)
        if path not in self.files:
            st = os.stat(path)
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 24), b""):
                    h.update(block)
            self.files[path] = {
                "role": role, "bytes": st.st_size,
                "modified": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "sha256": h.hexdigest()}
        return path


INPUTS = Inputs()


# ----------------------------------------------------------------------------------------
# The add-on targets
# ----------------------------------------------------------------------------------------

def addon_targets(gene_panel_json):
    """The add-on targets of a panel file: source.category 'current' and type.descriptor 'gene'
    (deprecated codewords also carry 'current' and are excluded by the type condition)."""
    with open(INPUTS.add(gene_panel_json, "panel file")) as fh:
        panel = json.load(fh)
    rows = []
    n_gene_targets = 0
    for t in panel["payload"]["targets"]:
        if t["type"]["descriptor"] != "gene":
            continue
        n_gene_targets += 1
        if t["source"]["category"] != "current":
            continue
        name = t["type"]["data"]["name"]
        ident = t["type"]["data"].get("id", "")
        rows.append({"target": name, "type": target_type(name),
                     "ensembl_id": ident if ident.startswith("ENSG") else "",
                     "codewords": t.get("info", {}).get("gene_coverage", len(t.get("codewords", [])))})
    df = pd.DataFrame(rows).sort_values("target", key=lambda s: s.str.upper()).reset_index(drop=True)
    return df, n_gene_targets


# ----------------------------------------------------------------------------------------
# (a) QC fate
# ----------------------------------------------------------------------------------------

def feature_totals(cell_feature_matrix_h5, chunk=20_000_000):
    """Total count and number of cells with a count for every feature of a vendor matrix
    (10x HDF5: column-compressed, one column per cell, 'indices' are feature rows)."""
    import h5py
    with h5py.File(INPUTS.add(cell_feature_matrix_h5, "vendor count matrix"), "r") as f:
        m = f["matrix"]
        n_features, n_cells = (int(x) for x in m["shape"][:])
        names = [x.decode() for x in m["features/name"][:]]
        ftype = [x.decode() for x in m["features/feature_type"][:]]
        total = np.zeros(n_features, dtype=np.int64)
        ncell = np.zeros(n_features, dtype=np.int64)
        nnz = m["data"].shape[0]
        for start in range(0, nnz, chunk):
            idx = m["indices"][start:start + chunk]
            val = m["data"][start:start + chunk].astype(np.int64)
            total += np.bincount(idx, weights=val, minlength=n_features).astype(np.int64)
            ncell += np.bincount(idx[val > 0], minlength=n_features)
    df = pd.DataFrame({"feature": names, "feature_type": ftype, "total": total, "cells_with_count": ncell})
    return df, n_cells


def qc_fate(totals, post_qc_genes, addon_names):
    """Reproduce the gene filter of the QC and compare it with the genes the run holds."""
    neg = totals.loc[totals["feature_type"] == NEGATIVE_PROBE, "total"].to_numpy(dtype=float)
    genes = totals[totals["feature_type"] == GENE_FEATURE].copy()
    mean = float(neg.mean())
    sd_pop = float(neg.std(ddof=0))
    sd_sample = float(neg.std(ddof=1))
    thr = mean + 2 * sd_pop
    thr_sample = mean + 2 * sd_sample
    genes["addon"] = genes["feature"].isin(addon_names)
    genes["retained_by_run"] = genes["feature"].isin(post_qc_genes)
    genes["at_or_above_threshold"] = genes["total"] >= thr
    genes["at_or_above_threshold_sample_sd"] = genes["total"] >= thr_sample
    below = set(genes.loc[~genes["at_or_above_threshold"], "feature"])
    missing = set(genes.loc[~genes["retained_by_run"], "feature"])
    extra = set(post_qc_genes) - set(genes["feature"])
    info = {
        "negative_probes": int(len(neg)), "negative_total_mean": mean, "negative_total_sd_population": sd_pop,
        "negative_total_sd_sample": sd_sample, "negative_total_max": float(neg.max()),
        "threshold": thr, "threshold_sample_sd": thr_sample,
        "gene_features": int(len(genes)), "genes_below_threshold": int(len(below)),
        "genes_in_run": int(len(post_qc_genes)), "genes_missing_from_run": int(len(missing)),
        "rule_reproduces_run": bool(below == missing and not extra),
        "rule_reproduces_run_sample_sd": bool(
            set(genes.loc[~genes["at_or_above_threshold_sample_sd"], "feature"]) == missing and not extra),
        "genes_in_run_not_in_matrix": int(len(extra)),
        "addon_retained": int((genes["addon"] & genes["retained_by_run"]).sum()),
        "addon_removed": int((genes["addon"] & ~genes["retained_by_run"]).sum()),
        "base_removed": int((~genes["addon"] & ~genes["retained_by_run"]).sum()),
        "removed_addon_targets": "; ".join(
            f"{r.feature} ({r.total})" for r in genes[genes["addon"] & ~genes["retained_by_run"]]
            .sort_values(["total", "feature"]).itertuples()),
        "removed_base_genes": "; ".join(
            f"{r.feature} ({r.total})" for r in genes[~genes["addon"] & ~genes["retained_by_run"]]
            .sort_values(["total", "feature"]).itertuples()),
    }
    return genes, info


# ----------------------------------------------------------------------------------------
# The HVG tables and masks of a run
# ----------------------------------------------------------------------------------------

def read_hvg_table(run_dir, layer):
    path = one(os.path.join(run_dir, "hvg", f"*_filtered_counts_{layer}_hvg.csv"))
    df = pd.read_csv(INPUTS.add(path, f"HVG table, layer {layer}"), index_col=0)
    df.index = df.index.astype(str)
    return df


def read_masks(run_dir):
    """{fraction: DataFrame indexed by the mask form of the gene name, one boolean column per layer}."""
    masks = {}
    for f in FRACTIONS:
        path = os.path.join(run_dir, "hvg", f"top_{f}_selected_hvg_per_method.csv")
        df = pd.read_csv(INPUTS.add(path, f"HVG mask, fraction {f}"), index_col=0)
        df.index = [mask_name(g) for g in df.index.astype(str)]   # no-op on masks already in that form
        missing = [l for l in LAYERS if l not in df.columns]
        if missing:
            raise ValueError(f"{path}: no column for layer(s) {missing}")
        masks[f] = df[LAYERS].astype(bool)
    return masks


def rank_select(table, column, fraction):
    """The selection of hvg_upset_plot.py: sort by the column in decreasing order and take the
    first int(G x fraction) genes. Returns the mask-form names selected."""
    ordered = table.sort_values(by=column, ascending=False)
    k = int(table.shape[0] * fraction)
    return set(mask_name(g) for g in ordered.index[:k])


def normalized_column(table):
    """The column the normalized ranking sorts: dispersions_norm where the table has values in
    it, otherwise dispersions (scTransform and SpaNorm-pearson: variance of the residuals)."""
    has_norm = "dispersions_norm" in table.columns and table["dispersions_norm"].notna().any()
    return "dispersions_norm" if has_norm else "dispersions"


# ----------------------------------------------------------------------------------------
# (c) Recovery
# ----------------------------------------------------------------------------------------

def recovery(slide, masks, hvg_tables, addon_keys, n_genes):
    """n_sel, the random expectation and their ratio for every layer, fraction and ranking; the
    per-gene selection flags; and how well the masks are reproduced from the HVG tables."""
    from scipy.stats import hypergeom
    n_ret = len(addon_keys)
    rows, long_rows, repro, sel_sets = [], [], [], {}
    for f in FRACTIONS:
        k = int(n_genes * f)
        for layer in LAYERS:
            table = hvg_tables[layer]
            mask_sel = set(masks[f].index[masks[f][layer].to_numpy()])
            raw_sel = rank_select(table, "dispersions", f)
            norm_sel = rank_select(table, normalized_column(table), f)
            repro.append({"slide": slide, "layer": layer, "fraction": f,
                          "normalized_ranking_column": normalized_column(table),
                          "genes_in_mask": len(mask_sel),
                          "genes_differing_from_raw_dispersion": len(mask_sel ^ raw_sel),
                          "genes_differing_from_normalized_dispersion": len(mask_sel ^ norm_sel)})
            selections = {"masks": mask_sel, "normalized_dispersion": norm_sel, "raw_dispersion": raw_sel}
            for ranking, sel in selections.items():
                sel_sets[(f, layer, ranking)] = sel
                n_sel = len(sel & set(addon_keys))
                expectation = f * n_ret
                rv = hypergeom(n_genes, n_ret, len(sel))
                rows.append({
                    "slide": slide, "layer": layer, "fraction": f, "ranking": ranking,
                    "n_genes": n_genes, "n_genes_selected": len(sel), "n_ret": n_ret, "n_sel": n_sel,
                    "random_expectation": expectation, "ratio": n_sel / expectation,
                    "fraction_of_addon_selected": n_sel / n_ret,
                    # extras: the exact mean and standard deviation of the number of add-on
                    # genes in a random set of the same size (hypergeometric), and its two tail
                    # probabilities, not adjusted for multiplicity
                    "hypergeom_mean": float(rv.mean()), "hypergeom_sd": float(rv.std()),
                    "hypergeom_p_at_least": float(rv.sf(n_sel - 1)),
                    "hypergeom_p_at_most": float(rv.cdf(n_sel))})
                for key in addon_keys:
                    long_rows.append({"slide": slide, "target": addon_keys[key], "layer": layer,
                                      "fraction": f, "ranking": ranking, "selected": key in sel})
    return pd.DataFrame(rows), pd.DataFrame(long_rows), pd.DataFrame(repro), sel_sets


# ----------------------------------------------------------------------------------------
# (b) Mean-variance position of the raw counts
# ----------------------------------------------------------------------------------------

def mean_variance(run_dir, post_qc_genes, addon_types):
    path = one(os.path.join(run_dir, "evaluation", "transformation", "*_mean_variance_stats.csv"))
    mv = pd.read_csv(INPUTS.add(path, "mean-variance table"), usecols=["geneID", "mean", "variance", "layer"])
    mv = mv[mv["layer"] == "none"].drop(columns="layer").rename(columns={"geneID": "gene"})
    mv["gene"] = mv["gene"].astype(str)
    if set(mv["gene"]) != set(post_qc_genes) or mv["gene"].duplicated().any():
        raise ValueError(f"{path}: the genes of layer 'none' are not the post-QC genes of the run")
    mv["addon"] = mv["gene"].isin(addon_types)
    mv["type"] = mv["gene"].map(addon_types).fillna("predesigned gene")
    return mv.sort_values("gene", key=lambda s: s.str.upper()).reset_index(drop=True)


TREND_WINDOW = 201  # genes, centred, of the predesigned genes ranked by mean


def mean_variance_position(mv, window=TREND_WINDOW):
    """Where the add-on genes sit: their mean against the retained genes, and their variance
    against the trend of the predesigned genes at the same mean. The trend is computed on the
    variance-to-mean ratio, which changes slowly with the mean: the running median of
    log10(variance / mean) over the predesigned genes ranked by mean (centred window of 201
    genes, shorter at the two ends), interpolated in log10 mean and added back to log10 mean.
    By construction about half of the predesigned genes lie above it. The residual
    (log10 variance minus the trend) is in log10 units."""
    mv = mv.copy()
    lx, ly = np.log10(mv["mean"].to_numpy()), np.log10(mv["variance"].to_numpy())
    base = ~mv["addon"].to_numpy()
    order = np.argsort(lx[base], kind="stable")
    bx, by = lx[base][order], ly[base][order]
    med = pd.Series(by - bx).rolling(window, center=True, min_periods=window // 4).median().to_numpy()
    fx, idx = np.unique(bx, return_index=True)
    trend = lx + np.interp(lx, fx, med[idx])
    mv["trend_variance"] = 10 ** trend
    mv["log10_variance_minus_trend"] = ly - trend
    mv["variance_to_mean"] = mv["variance"] / mv["mean"]
    mv["mean_percentile"] = mv["mean"].rank(pct=True) * 100
    return mv


def mean_variance_summary(slide, mv):
    add, base = mv[mv["addon"]], mv[~mv["addon"]]
    genes_only = add[add["type"] == TYPE_GENE]
    probes = add[add["type"] != TYPE_GENE]

    def block(df, label):
        return {
            f"n_{label}": int(len(df)),
            f"median_mean_{label}": float(df["mean"].median()),
            f"median_variance_{label}": float(df["variance"].median()),
            f"median_variance_to_mean_{label}": float(df["variance_to_mean"].median())}
    row = {"slide": slide}
    row.update(block(mv, "all_retained"))
    row.update(block(base, "predesigned"))
    row.update(block(add, "addon"))
    row.update(block(genes_only, "addon_human_genes"))
    row.update({
        "ratio_median_mean_addon_to_all_retained": float(add["mean"].median() / mv["mean"].median()),
        "ratio_median_mean_addon_to_predesigned": float(add["mean"].median() / base["mean"].median()),
        "addon_above_median_mean_of_all_retained": int((add["mean"] > mv["mean"].median()).sum()),
        "addon_in_top_quarter_by_mean": int((add["mean_percentile"] > 75).sum()),
        "addon_in_top_tenth_by_mean": int((add["mean_percentile"] > 90).sum()),
        "addon_in_bottom_quarter_by_mean": int((add["mean_percentile"] <= 25).sum()),
        "median_log10_variance_minus_trend_addon": float(add["log10_variance_minus_trend"].median()),
        "q25_log10_variance_minus_trend_addon": float(add["log10_variance_minus_trend"].quantile(0.25)),
        "q75_log10_variance_minus_trend_addon": float(add["log10_variance_minus_trend"].quantile(0.75)),
        "addon_above_trend": int((add["log10_variance_minus_trend"] > 0).sum()),
        "predesigned_above_trend": int((base["log10_variance_minus_trend"] > 0).sum()),
        "median_variance_fold_over_trend_addon": float(10 ** add["log10_variance_minus_trend"].median()),
        "addon_variance_at_least_twice_trend": int((add["log10_variance_minus_trend"] >= np.log10(2)).sum()),
        # the 85 human genes apart from the HPV and SNV probes
        "ratio_median_mean_addon_human_genes_to_predesigned": float(
            genes_only["mean"].median() / base["mean"].median()),
        "addon_human_genes_above_trend": int((genes_only["log10_variance_minus_trend"] > 0).sum()),
        "median_variance_fold_over_trend_addon_human_genes": float(
            10 ** genes_only["log10_variance_minus_trend"].median()),
        "n_addon_probes": int(len(probes)),
        "median_mean_addon_probes": float(probes["mean"].median()),
        "addon_probes_above_trend": int((probes["log10_variance_minus_trend"] > 0).sum()),
        "predesigned_variance_at_least_twice_trend": int((base["log10_variance_minus_trend"] >= np.log10(2)).sum()),
    })
    return row


# ----------------------------------------------------------------------------------------
# (d) Marker readout (ovarian slide)
# ----------------------------------------------------------------------------------------

def marker_groups(gene_groups_csv, addon, retained_names):
    gg = pd.read_csv(INPUTS.add(gene_groups_csv, "cell-type marker table (10x Genomics, ovarian dataset)"))
    gg.columns = [c.strip().lower() for c in gg.columns]
    gg["gene"] = gg["gene"].astype(str).str.strip()
    gg["group"] = gg["group"].astype(str).str.strip()
    gg["addon"] = gg["gene"].isin(set(addon["target"]))
    gg["retained"] = gg["gene"].isin(retained_names)
    info = {"entries": int(len(gg)), "genes": int(gg["gene"].nunique()), "groups": int(gg["group"].nunique()),
            "addon_entries": int(gg["addon"].sum()), "addon_genes": int(gg.loc[gg["addon"], "gene"].nunique()),
            "groups_with_addon_marker": int(gg.loc[gg["addon"], "group"].nunique()),
            "addon_genes_in_two_groups": "; ".join(sorted(
                g for g, n in gg.loc[gg["addon"], "gene"].value_counts().items() if n > 1))}
    return gg, info


def marker_readout(gg, selection_long):
    """Per fraction, layer, ranking and cell group: the add-on markers the table lists for the
    group (and QC retained) and those selected."""
    listed = gg[gg["addon"] & gg["retained"]]
    sel = selection_long.set_index(["layer", "fraction", "ranking", "target"])["selected"]
    rows = []
    for (layer, f, ranking), _ in selection_long.groupby(["layer", "fraction", "ranking"], sort=False):
        for group, sub in listed.groupby("group", sort=True):
            markers = sorted(sub["gene"], key=str.upper)
            got = [g for g in markers if bool(sel[(layer, f, ranking, g)])]
            missed = [g for g in markers if g not in got]
            rows.append({"fraction": f, "layer": layer, "ranking": ranking, "cell_group": group,
                         "n_listed": len(markers), "n_selected": len(got),
                         "status": "all" if not missed else ("none" if not got else "some"),
                         "markers_selected": "; ".join(got), "markers_missed": "; ".join(missed)})
    return pd.DataFrame(rows)


def marker_readout_all(gg, sel_sets, key_of):
    """Extra, beyond the design of the add-on readout: the same readout on every marker the table
    lists for a cell group and QC retained, add-on or predesigned."""
    listed = gg[gg["retained"]]
    rows = []
    for (f, layer, ranking), sel in sel_sets.items():
        for group, sub in listed.groupby("group", sort=True):
            markers = sorted(sub["gene"], key=str.upper)
            addon = set(sub.loc[sub["addon"], "gene"])
            got = [g for g in markers if key_of[g] in sel]
            missed = [g for g in markers if g not in got]
            rows.append({"fraction": f, "layer": layer, "ranking": ranking, "cell_group": group,
                         "n_listed": len(markers), "n_selected": len(got),
                         "n_addon_listed": len(addon), "n_addon_selected": len([g for g in got if g in addon]),
                         "status": "all" if not missed else ("none" if not got else "some"),
                         "markers_selected": "; ".join(got), "markers_missed": "; ".join(missed)})
    return pd.DataFrame(rows)


def marker_readout_summary(readout, gg, selection_long):
    """Two summaries: per fraction, layer and ranking (how many groups keep all, some or none of
    their add-on markers; how many of the add-on markers and of the other add-on genes are
    selected); and per fraction, ranking and cell group (in how many layers the group keeps all
    its add-on markers)."""
    markers = set(gg.loc[gg["addon"] & gg["retained"], "gene"])
    rows = []
    for (f, layer, ranking), sub in readout.groupby(["fraction", "layer", "ranking"], sort=False):
        s = selection_long[(selection_long["layer"] == layer) & (selection_long["fraction"] == f)
                           & (selection_long["ranking"] == ranking)]
        is_marker = s["target"].isin(markers)
        rows.append({"fraction": f, "layer": layer, "ranking": ranking,
                     "groups": int(len(sub)),
                     "groups_all_markers_selected": int((sub["status"] == "all").sum()),
                     "groups_some_markers_selected": int((sub["status"] == "some").sum()),
                     "groups_no_marker_selected": int((sub["status"] == "none").sum()),
                     "groups_without_any": "; ".join(sub.loc[sub["status"] == "none", "cell_group"]),
                     "addon_markers": int(is_marker.sum()),
                     "addon_markers_selected": int(s.loc[is_marker, "selected"].sum()),
                     "other_addon_targets": int((~is_marker).sum()),
                     "other_addon_targets_selected": int(s.loc[~is_marker, "selected"].sum())})
    by_layer = pd.DataFrame(rows)
    rows = []
    for (f, ranking, group), sub in readout.groupby(["fraction", "ranking", "cell_group"], sort=False):
        rows.append({"fraction": f, "ranking": ranking, "cell_group": group,
                     "n_listed": int(sub["n_listed"].iloc[0]), "layers": int(len(sub)),
                     "layers_all_markers_selected": int((sub["status"] == "all").sum()),
                     "layers_some_markers_selected": int((sub["status"] == "some").sum()),
                     "layers_no_marker_selected": int((sub["status"] == "none").sum()),
                     "layers_with_all": "; ".join(sub.loc[sub["status"] == "all", "layer"]),
                     "layers_with_none": "; ".join(sub.loc[sub["status"] == "none", "layer"])})
    by_group = pd.DataFrame(rows).sort_values(["ranking", "fraction", "cell_group"]).reset_index(drop=True)
    return by_layer, by_group


# ----------------------------------------------------------------------------------------
# Pathway membership
# ----------------------------------------------------------------------------------------

def pathway_membership(addon, msigdb_csv):
    """Hallmark and 3CA gene sets that contain each add-on gene. Matched by gene symbol, as the
    pathway analysis of BISTRO matches, and by Ensembl identifier (the panel file gives one for
    the 85 human genes), which also finds the genes that MSigDB lists under another symbol than the panel."""
    sets = pd.read_csv(INPUTS.add(msigdb_csv, "MSigDB gene sets exported by export_msigdb_sets.R"), dtype=str)
    rows = []
    for t in addon.itertuples():
        row = {"target": t.target, "type": t.type, "ensembl_id": t.ensembl_id}
        for coll, label in (("H", "hallmark"), ("C4:3CA", "cca3")):
            sub = sets[sets["collection"] == coll]
            by_symbol = set(sub.loc[sub["gene_symbol"] == t.target, "gs_name"])
            by_ensembl = set(sub.loc[sub["ensembl_gene"] == t.ensembl_id, "gs_name"]) if t.ensembl_id else set()
            both = sorted(by_symbol | by_ensembl)
            row[f"{label}_sets"] = "; ".join(both)
            row[f"n_{label}_sets"] = len(both)
            row[f"n_{label}_sets_by_symbol"] = len(by_symbol)
            row[f"n_{label}_sets_by_ensembl"] = len(by_ensembl)
        msig_symbols = sorted(set(sets.loc[sets["ensembl_gene"] == t.ensembl_id, "gene_symbol"])) if t.ensembl_id else []
        row["msigdb_symbol"] = "; ".join(msig_symbols)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["msigdbr_version"] = sets["msigdbr_version"].iloc[0]
    out["msigdb_release"] = sets["msigdb_release"].iloc[0]
    return out


# ----------------------------------------------------------------------------------------
# Vendor metrics
# ----------------------------------------------------------------------------------------

VENDOR_METRICS = ["num_cells_detected", "median_predesigned_genes_per_cell", "median_custom_genes_per_cell",
                  "median_predesigned_transcripts_per_cell", "median_custom_transcripts_per_cell",
                  "fraction_predesigned_transcripts_decoded_q20", "fraction_custom_transcripts_decoded_q20",
                  "negative_control_probe_counts_per_control_per_cell"]


def vendor_metrics(slide, metrics_csv):
    with open(INPUTS.add(metrics_csv, "vendor metrics summary"), newline="") as fh:
        rows = list(csv.reader(fh))
    values = dict(zip(rows[0], rows[1]))
    out = {"slide": slide}
    for k in VENDOR_METRICS:
        out[k] = values.get(k, "")
    return out


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------

def git_commit(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def git_dirty(path):
    """True when the folder of this script has uncommitted changes (None when git cannot tell)."""
    try:
        out = subprocess.run(["git", "-C", path, "status", "--porcelain", "--", "."], capture_output=True,
                             text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return None


def versions(msigdb_csv):
    """Versions of what computed the tables; R and msigdbr as export_msigdb_sets.R recorded them."""
    import h5py
    import openpyxl
    import scipy
    out = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
           "scipy": scipy.__version__, "h5py": h5py.__version__, "hdf5": h5py.version.hdf5_version,
           "openpyxl": openpyxl.__version__}
    head = pd.read_csv(msigdb_csv, nrows=1, dtype=str)
    for column, label in (("r_version", "R"), ("msigdbr_version", "msigdbr"), ("msigdb_release", "MSigDB")):
        out[label] = head[column].iloc[0] if column in head.columns else "not recorded in the gene-set table"
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="cohort output root: one folder per BISTRO run (default: BISTRO_OUTPUT_ROOT, "
                         "with a warning)")
    ap.add_argument("--expect-masks", default=None, choices=["normalized_dispersion", "raw_dispersion"],
                    help="the ranking the masks of the three runs must follow; when a run does not, the "
                         "tables are still written and the script exits with code 3")
    ap.add_argument("--selection-reported", default="auto", choices=["auto"] + RANKINGS,
                    help="the selection the figure and the per-target columns of the supplementary table "
                         "report: auto (default) takes the masks when they follow the normalized dispersion "
                         "and the recomputed normalized_dispersion otherwise; or name one")
    ap.add_argument("--out", default=os.path.join(here, "output"), help="output folder")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                    help="folder that holds the vendor folders of the three slides (panel file, count "
                         "matrix, metrics summary, the ovarian marker table; default: BISTRO_DATA_ROOT)")
    ap.add_argument("--msigdb-sets", default=None,
                    help="table written by export_msigdb_sets.R (default: the msigdb_sets_msigdbr-*.csv in --out)")
    args = ap.parse_args()
    root_given = args.root is not None
    if not root_given:
        if DEFAULT_ROOT is None:
            sys.exit("give --root or set BISTRO_OUTPUT_ROOT (the cohort output root)")
        args.root = DEFAULT_ROOT
        print(f"WARNING: --root not given, reading the runs at {DEFAULT_ROOT}", file=sys.stderr)
    if args.data_root is None:
        sys.exit("give --data-root or set BISTRO_DATA_ROOT (the folder of the vendor folders)")
    os.makedirs(args.out, exist_ok=True)

    msigdb_csv = args.msigdb_sets or one(os.path.join(args.out, "msigdb_sets_msigdbr-*.csv"))

    # The add-on targets: the same 100 in the three panel files.
    addon = None
    for s in SLIDES:
        df, n_gene_targets = addon_targets(os.path.join(args.data_root, s["vendor"], "gene_panel.json"))
        counts = df["type"].value_counts().to_dict()
        if len(df) != 100 or counts != EXPECTED_TYPES:
            raise ValueError(f"{s['slide']}: expected 100 add-on targets {EXPECTED_TYPES}, found {len(df)} {counts}")
        if addon is None:
            addon = df
        elif not df.equals(addon):
            raise ValueError(f"{s['slide']}: the add-on targets differ from those of {SLIDES[0]['slide']}")
        s["n_gene_targets"] = n_gene_targets
    addon_types = dict(zip(addon["target"], addon["type"]))
    print(f"add-on targets: {len(addon)} ({EXPECTED_TYPES}); identical in the three panel files")

    supp = addon[["target", "type", "ensembl_id", "codewords"]].copy()
    qc_rows, fate_rows, rec_rows, long_rows, repro_rows = [], [], [], [], []
    mv_rows, mv_summary, vend_rows = [], [], []
    readout = readout_by_layer = readout_by_group = readout_all = groups_table = None
    groups_info = {}

    for s in SLIDES:
        slide, run_dir = s["slide"], os.path.join(args.root, s["run"])
        vendor = os.path.join(args.data_root, s["vendor"])
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"no run folder {run_dir}")

        # The post-QC genes of the run, and one key per gene shared by every table.
        hvg_tables = {layer: read_hvg_table(run_dir, layer) for layer in LAYERS}
        post_qc = list(hvg_tables["none"].index)
        key_of = {g: mask_name(g) for g in post_qc}
        if len(set(key_of.values())) != len(post_qc):
            raise ValueError(f"{slide}: two post-QC genes share one mask-form name")
        keys = set(key_of.values())
        for layer in LAYERS:
            t = hvg_tables[layer]
            if set(mask_name(g) for g in t.index) != keys or t.shape[0] != len(post_qc):
                raise ValueError(f"{slide}: the genes of the HVG table of layer {layer} differ from those of 'none'")
        masks = read_masks(run_dir)
        for f in FRACTIONS:
            if set(masks[f].index) != keys:
                raise ValueError(f"{slide}: the genes of the mask of fraction {f} differ from the HVG tables")

        # (a) QC fate
        totals, n_cells = feature_totals(os.path.join(vendor, "cell_feature_matrix.h5"))
        genes, info = qc_fate(totals, post_qc, set(addon["target"]))
        info = {"slide": slide, "run": s["run"], "cells_in_vendor_matrix": n_cells,
                "gene_targets_in_panel_file": s["n_gene_targets"], **info}
        qc_rows.append(info)
        g = genes.rename(columns={"feature": "gene"}).drop(columns="feature_type")
        g.insert(0, "slide", slide)
        g["type"] = g["gene"].map(addon_types).fillna("predesigned gene")
        g["threshold"] = info["threshold"]
        fate_rows.append(g)
        a = g[g["addon"]].set_index("gene").reindex(addon["target"])
        supp[f"total_{slide}"] = a["total"].to_numpy()
        supp[f"cells_with_count_{slide}"] = a["cells_with_count"].to_numpy()
        supp[f"threshold_{slide}"] = info["threshold"]
        supp[f"retained_{slide}"] = a["retained_by_run"].to_numpy()
        supp[f"reason_{slide}"] = [
            "retained (total count at or above the threshold)" if r else
            "removed (total count below the threshold)" for r in a["retained_by_run"]]
        retained_names = [t for t in addon["target"] if t in set(post_qc)]
        addon_keys = {key_of[t]: t for t in retained_names}
        print(f"{slide}: threshold {info['threshold']:.2f} (negative probes: mean {info['negative_total_mean']:.2f}, "
              f"SD {info['negative_total_sd_population']:.2f}); genes below it {info['genes_below_threshold']}, "
              f"missing from the run {info['genes_missing_from_run']}, rule reproduces the run: "
              f"{info['rule_reproduces_run']}; add-on retained {len(retained_names)}, removed "
              f"{info['addon_removed']}: {info['removed_addon_targets']}")

        # (c) Recovery
        rec, long, repro, sel_sets = recovery(slide, masks, hvg_tables, addon_keys, len(post_qc))
        rec_rows.append(rec)
        long.insert(2, "type", long["target"].map(addon_types))
        long_rows.append(long)
        repro_rows.append(repro)

        # (b) Mean-variance position of the raw counts
        mv = mean_variance_position(mean_variance(run_dir, post_qc, addon_types))
        mv.insert(0, "slide", slide)
        mv_rows.append(mv)
        mv_summary.append(mean_variance_summary(slide, mv))

        vend_rows.append(vendor_metrics(slide, os.path.join(vendor, "metrics_summary.csv")))

        # (d) Marker readout
        if "gene_groups" in s:
            gg, groups_info = marker_groups(os.path.join(args.data_root, s["gene_groups"]), addon, set(post_qc))
            groups_info["slide"] = slide
            readout = marker_readout(gg, long)
            readout_by_layer, readout_by_group = marker_readout_summary(readout, gg, long)
            readout_all = marker_readout_all(gg, sel_sets, key_of)
            groups_table = gg
            cell_group = gg[gg["addon"]].groupby("gene")["group"].apply(lambda x: "; ".join(x))
            supp[f"{slide}_cell_group"] = supp["target"].map(cell_group).fillna("")
            print(f"{slide}: marker table {groups_info}")

    # Pathway membership
    pm = pathway_membership(addon, msigdb_csv)
    supp["hallmark_sets"] = pm["hallmark_sets"].to_numpy()
    supp["cca3_sets"] = pm["cca3_sets"].to_numpy()
    # The pathway analysis of BISTRO matches by symbol only: a gene whose panel symbol MSigDB no
    # longer uses is found here through its Ensembl identifier and is not counted there.
    n_all = (pm["n_hallmark_sets"] + pm["n_cca3_sets"]).to_numpy()
    n_symbol = (pm["n_hallmark_sets_by_symbol"] + pm["n_cca3_sets_by_symbol"]).to_numpy()
    supp["gene_sets_matched_by"] = [
        "" if a == 0 else "symbol" if b == a else
        f"Ensembl identifier (MSigDB symbol {m}); the symbol matches {b} of the {a} sets"
        for a, b, m in zip(n_all, n_symbol, pm["msigdb_symbol"])]

    qc = pd.DataFrame(qc_rows)
    fate = pd.concat(fate_rows, ignore_index=True)
    rec = pd.concat(rec_rows, ignore_index=True)
    long = pd.concat(long_rows, ignore_index=True)
    repro = pd.concat(repro_rows, ignore_index=True)
    mv = pd.concat(mv_rows, ignore_index=True)
    # Recovery by target type, and per target the number of layers that select it.
    by_type = (long.groupby(["slide", "layer", "fraction", "ranking", "type"], sort=False)["selected"]
               .agg(n_ret_type="size", n_sel_type="sum").reset_index())
    by_type["n_sel_type"] = by_type["n_sel_type"].astype(int)
    by_type["random_expectation_type"] = by_type["fraction"] * by_type["n_ret_type"]
    by_type["ratio_type"] = by_type["n_sel_type"] / by_type["random_expectation_type"]
    by_type["fraction_of_type_selected"] = by_type["n_sel_type"] / by_type["n_ret_type"]
    by_target = (long.groupby(["slide", "target", "type", "ranking", "fraction"], sort=False)["selected"]
                 .agg(layers="size", layers_selecting="sum").reset_index())
    by_target["layers_selecting"] = by_target["layers_selecting"].astype(int)
    not_sel = (long[~long["selected"]].groupby(["slide", "target", "ranking", "fraction"], sort=False)["layer"]
               .apply(lambda x: "; ".join(x)).rename("layers_not_selecting").reset_index())
    by_target = by_target.merge(not_sel, on=["slide", "target", "ranking", "fraction"], how="left")
    by_target["layers_not_selecting"] = by_target["layers_not_selecting"].fillna("")
    mvs = pd.DataFrame(mv_summary)
    vend = pd.DataFrame(vend_rows)

    # Which rule the masks of each run follow (zero genes differing in every layer and fraction).
    masks_follow = {}
    for slide, sub in repro.groupby("slide", sort=False):
        raw_ok = int(sub["genes_differing_from_raw_dispersion"].max()) == 0
        norm_ok = int(sub["genes_differing_from_normalized_dispersion"].max()) == 0
        masks_follow[slide] = ("both" if raw_ok and norm_ok else "raw_dispersion" if raw_ok
                               else "normalized_dispersion" if norm_ok else "neither")
    # The selection to report. The Methods of the paper rank by the normalized dispersion: when
    # the masks of the three runs follow it, the masks are what the pipeline selected and are
    # reported. Otherwise the recomputed normalized_dispersion rows are reported: what a run
    # with that ranking selects.
    masks_as_run = all(v in ("normalized_dispersion", "both") for v in masks_follow.values())
    selection_reported = "masks" if masks_as_run else "normalized_dispersion"
    followed = "; ".join(f"{slide}: {rule.replace('_', ' ')}" for slide, rule in masks_follow.items())
    selection_note = (
        "the masks of the three runs follow the normalized dispersion: the rows of ranking 'masks' are the "
        "selection the pipeline made" if masks_as_run else
        f"recomputed: the masks of the runs do not follow the normalized dispersion ({followed}); the rows of "
        "ranking 'normalized_dispersion' are recomputed from the HVG tables and say what a run that ranks by "
        "the normalized dispersion selects")
    if args.selection_reported != "auto":
        selection_reported = args.selection_reported
        selection_note = (f"selection '{selection_reported}' named on the command line; the masks of the runs "
                          f"follow: {followed}")

    # Per target and slide, the normalizations that do not select it at the 50 and 75 percent
    # thresholds (the selection reported), so that the supplementary table carries the readout.
    for s in SLIDES:
        sub = long[(long["slide"] == s["slide"]) & (long["ranking"] == selection_reported)]
        for f in SUPP_FRACTIONS:
            cell = {}
            for target, g in sub[sub["fraction"] == f].groupby("target", sort=False):
                out_layers = set(g.loc[~g["selected"], "layer"])
                missing = [LAYER_LABEL[l] for l in LAYERS if l in out_layers]
                cell[target] = "; ".join(missing) if missing else f"selected by all {len(LAYERS)}"
            supp[f"not_selected_at_{int(round(f * 100))}pct_{s['slide']}"] = (
                supp["target"].map(cell).fillna("removed by QC"))
    supp["selection_of_the_not_selected_columns"] = selection_reported

    tables = {
        "supp_table_custom_genes.csv": supp, "qc_thresholds.csv": qc, "qc_fate_all_genes.csv": fate,
        "recovery.csv": rec, "recovery_by_type.csv": by_type, "addon_selection_long.csv": long,
        "addon_selection_by_target.csv": by_target, "mask_reproduction.csv": repro,
        "mean_variance_raw.csv": mv, "mean_variance_summary.csv": mvs,
        "marker_readout.csv": readout, "marker_readout_summary.csv": readout_by_layer,
        "marker_readout_by_group.csv": readout_by_group, "marker_readout_all_markers.csv": readout_all,
        "marker_groups.csv": groups_table, "pathway_membership.csv": pm, "vendor_metrics.csv": vend}

    # What each output rests on, so that a file can be read without the report next to it.
    hvg_tables_out = {"recovery.csv", "recovery_by_type.csv", "addon_selection_long.csv",
                      "addon_selection_by_target.csv", "mask_reproduction.csv", "marker_readout.csv",
                      "marker_readout_summary.csv", "marker_readout_by_group.csv",
                      "marker_readout_all_markers.csv"}
    partly = {"supp_table_custom_genes.csv": "the columns not_selected_at_* depend on HVG selection; the others do not",
              "source_data_custom_genes.xlsx": "the sheets on recovery and on the marker readout, and the columns "
                                               "not_selected_at_* of the supplementary table, depend on HVG "
                                               "selection; the others do not"}
    status_rows = []
    for name in sorted(tables) + ["source_data_custom_genes.xlsx"]:
        if name in hvg_tables_out:
            row = {"output": name, "depends_on_hvg_selection": "yes", "note": selection_note}
        elif name in partly:
            row = {"output": name, "depends_on_hvg_selection": "partly", "note": f"{partly[name]}; {selection_note}"}
        else:
            row = {"output": name, "depends_on_hvg_selection": "no",
                   "note": "computed from the vendor files, the post-QC gene list and the raw counts of the run"}
        status_rows.append(row)
    tables["output_status.csv"] = pd.DataFrame(status_rows)

    for name, df in tables.items():
        df.to_csv(os.path.join(args.out, name), index=False)

    # Source Data: one sheet per panel of the figure, plus the tables the text cites.
    panel_a = fate.loc[fate["addon"], ["slide", "gene", "type", "total", "cells_with_count", "threshold",
                                       "retained_by_run", "at_or_above_threshold"]].rename(columns={"gene": "target"})
    panel_b = mv[["slide", "gene", "type", "addon", "mean", "variance", "trend_variance",
                  "log10_variance_minus_trend"]]
    panel_c = rec[["slide", "layer", "fraction", "ranking", "n_ret", "n_sel", "random_expectation", "ratio"]]
    with pd.ExcelWriter(os.path.join(args.out, "source_data_custom_genes.xlsx"), engine="openpyxl") as xl:
        panel_a.to_excel(xl, sheet_name="Panel A QC fate", index=False)
        panel_b.to_excel(xl, sheet_name="Panel B mean-variance", index=False)
        panel_c.to_excel(xl, sheet_name="Panel C recovery", index=False)
        by_type.to_excel(xl, sheet_name="Panel C by target type", index=False)
        supp.to_excel(xl, sheet_name="Supplementary table", index=False)
        qc.to_excel(xl, sheet_name="QC thresholds", index=False)
        readout.to_excel(xl, sheet_name="Marker readout (ovarian)", index=False)
        readout_all.to_excel(xl, sheet_name="Marker readout, all markers", index=False)
        pm.to_excel(xl, sheet_name="Pathway membership", index=False)

    manifest = {
        "script": os.path.abspath(__file__), "repository_commit": git_commit(here),
        "uncommitted_changes_in_this_folder": git_dirty(here),
        "written": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "root": os.path.abspath(args.root), "root_given_on_the_command_line": root_given,
        "data_root": os.path.abspath(args.data_root),
        "out": os.path.abspath(args.out), "seed": None,
        "seed_note": "no random number is drawn: every output is a deterministic function of the inputs",
        "fractions": FRACTIONS, "layers": LAYERS, "rankings": RANKINGS,
        "trend_window_genes": TREND_WINDOW,
        "layers_ranked_by_dispersions_norm": sorted(
            set(repro.loc[repro["normalized_ranking_column"] == "dispersions_norm", "layer"])),
        "masks_follow": masks_follow,
        "expect_masks": args.expect_masks,
        "expect_masks_met": (None if args.expect_masks is None else
                             all(v in (args.expect_masks, "both") for v in masks_follow.values())),
        "selection_reported": selection_reported, "selection_reported_argument": args.selection_reported,
        "selection_note": selection_note,
        "qc_rule_reproduces_every_run": bool(qc["rule_reproduces_run"].all()),
        "slides": [{k: v for k, v in s.items()} for s in SLIDES],
        "marker_table": groups_info,
        "versions": versions(msigdb_csv),
        "inputs": INPUTS.files, "outputs": sorted(tables) + ["source_data_custom_genes.xlsx"]}
    with open(os.path.join(args.out, "manifest_custom_genes.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"the masks of the runs follow: {masks_follow}")
    print(f"selection reported: {selection_reported} ({selection_note})")
    print(f"written: {len(tables) + 2} files in {os.path.abspath(args.out)}")

    # Guards: the tables are on disk for inspection, but a run that breaks a premise stops here.
    if not manifest["qc_rule_reproduces_every_run"]:
        bad = list(qc.loc[~qc["rule_reproduces_run"], "slide"])
        print(f"ERROR: the QC rule does not reproduce the genes of the run for {bad}; the reasons of "
              "supp_table_custom_genes.csv are not established (see qc_thresholds.csv)", file=sys.stderr)
        sys.exit(4)
    if manifest["expect_masks_met"] is False:
        print(f"ERROR: --expect-masks {args.expect_masks}, but the masks of the runs follow: {followed} "
              "(see mask_reproduction.csv)", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
