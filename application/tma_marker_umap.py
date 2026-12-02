#!/usr/bin/env python
"""Supplementary Figure 17A: UMAP of the epithelial cells of the in-house CRC TMA, coloured by
the mean expression of AGR2 and AREG.

The cells are the epithelial cells (InSituType label of the annotation layer, --layer, at the
given HVG fraction) of the cores of the laterality analysis: primary tumours and liver
metastases, without the normal cores and without the patients who received pre-operative
chemotherapy. The expression values come from the expression layer (--expression-layer, by
default the annotation layer). The embedding: PCA (30 components) on the expression layer,
scanpy neighbours with its defaults and UMAP, with the random state fixed.

This script reads the whole normalized layer (about 1.7 GB as CSV): run it as a cluster job
(4 CPUs, 12 GB, under 30 minutes).

Example
  export BISTRO_TMA_RUN=...   # the run folder name, never recorded here
  python application/tma_marker_umap.py --root /path/to/nextflow_output --out /path/to/output
"""

import argparse
import os

import numpy as np
import pandas as pd

import tma_common as tc

MARKER_GENES = ["AGR2", "AREG"]
EPITHELIAL = "Epithelial/Tumor cells"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_arguments(parser)
    parser.add_argument("--layer", default="spanorm.pearson", help="layer token of the annotation files")
    parser.add_argument("--expression-layer", default=None,
                        help="layer token of the expression values and of the embedding (default: --layer)")
    parser.add_argument("--fraction", default="0.75")
    parser.add_argument("--n-comps", type=int, default=30)
    parser.add_argument("--random-state", type=int, default=0)
    args = parser.parse_args()

    import anndata as ad
    import scanpy as sc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    expression_layer = args.expression_layer or args.layer
    scale = {"spanorm.pearson": "SpaNorm Pearson residuals", "spanorm.logpac": "SpaNorm-logpac"}.get(
        expression_layer, expression_layer)
    run_dir, run_name = tc.resolve_run_dir(args.root, args.run)
    out = os.path.join(args.out, f"hvg_{args.fraction}")
    os.makedirs(out, exist_ok=True)
    log = tc.Log(run_name)
    log(f"run folder: {run_dir}")
    meta, meta_path = tc.load_metadata(run_dir)
    cores = tc.assign_groups(tc.fov_table(meta))
    patient_ids = tc.pseudonyms(meta["patient"], "P", 2, args.seed)
    cores["patient_id"] = cores["patient"].map(tc.norm_value).map(patient_ids)
    lat = cores[cores["in_laterality"]]
    labels, ann_path = tc.load_annotation(run_dir, args.fraction, args.layer)
    if set(labels.index) != set(meta.index):
        raise ValueError("the cell index of the annotation file differs from cell_id of the metadata")
    keep = meta.index[meta["fov"].isin(lat.index) & (labels.reindex(meta.index) == EPITHELIAL)]
    log(f"epithelial cells of the laterality cores: {len(keep)} ({len(lat)} cores, {lat['patient_id'].nunique()} patients)")

    path = tc.find_one(run_dir, "norm", f"*_filtered_filtered_counts_{expression_layer.replace('.', '-')}.csv")
    header = list(pd.read_csv(path, nrows=0).columns)
    dtypes = {c: np.float32 for c in header[1:]}
    dtypes[header[0]] = str
    expr = pd.read_csv(path, index_col=0, dtype=dtypes)
    expr.index = expr.index.astype(str)
    log(f"normalized layer: {expr.shape[0]} cells x {expr.shape[1]} genes")
    expr = expr.loc[keep]
    adata = ad.AnnData(X=expr.to_numpy(dtype=np.float32))
    adata.obs_names = list(keep)
    adata.var_names = list(expr.columns)
    score = expr[MARKER_GENES].mean(axis=1).to_numpy()
    del expr

    sc.pp.pca(adata, n_comps=args.n_comps, random_state=args.random_state)
    sc.pp.neighbors(adata, random_state=args.random_state)
    sc.tl.umap(adata, random_state=args.random_state)
    um = adata.obsm["X_umap"]

    fov = meta.loc[keep, "fov"]
    src = pd.DataFrame({"umap1": um[:, 0], "umap2": um[:, 1], "mean_AGR2_AREG": score,
                        "group": fov.map(lat["group"]).to_numpy(), "patient": fov.map(lat["patient_id"]).to_numpy()})
    src.sample(frac=1.0, random_state=args.seed).to_csv(os.path.join(out, "supp_fig17A_source_data.csv"), index=False)

    order = np.argsort(score)
    vmin, vmax = np.percentile(score, [1, 99])
    with plt.rc_context(tc.NATURE_RC):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        sca = ax.scatter(um[order, 0], um[order, 1], c=score[order], cmap="Reds", s=1.2, linewidths=0,
                         vmin=vmin, vmax=vmax, rasterized=True)
        cb = fig.colorbar(sca, ax=ax, pad=0.02, fraction=0.05)
        cb.set_label(f"Mean AGR2 and AREG expression\n({scale})", fontsize=6)
        cb.outline.set_linewidth(0.5)
        cb.ax.tick_params(labelsize=5.5, width=0.5, length=2)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        tc.save_figure(fig, out, "supp_fig17A", log)
        plt.close(fig)

    tc.write_json(os.path.join(out, "supp_fig17A_run_info.json"), {
        "seed_pseudonyms": args.seed, "random_state": args.random_state, "n_comps": args.n_comps,
        "fraction": args.fraction, "layer": args.layer, "expression_layer": expression_layer,
        "n_cells": int(len(keep)), "root": args.root, "run": tc.RUN_TOKEN,
        "colour_range_percentiles_1_99": [float(vmin), float(vmax)],
        "inputs": {"metadata": tc.file_stamp(meta_path, run_name), "annotation": tc.file_stamp(ann_path, run_name),
                   "normalized_layer": tc.file_stamp(path, run_name)},
        "versions": tc.versions()})
    log.write(os.path.join(out, "tma_marker_umap.log"))


if __name__ == "__main__":
    main()
