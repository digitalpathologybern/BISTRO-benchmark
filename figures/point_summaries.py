"""Point plot of the cell proximity in the in-house TMA (tissue microarray) and the two matrices of Supplementary
Figure 22.

The keys of --panels and the file names carry the letters of the script, which are not the panel letters of the
manuscript; the panel of the manuscript is given in brackets.

  5G    figure5/proposal/figure5g_proximity_pointplot   [the plot of Figure 5i]
      fraction of the 20 nearest spatial neighbours of one cell type that belong to another, averaged per
      core and then per patient; one point per patient, grouped by tissue site and tumour origin, with the
      group median (three cell-type pairs; all pairs in the Source Data)
  5i    <--page-out>/figure5i   [Figure 5i]
      the plot of key 5G at its size on the page (85 by 48 mm), under its letter in the manuscript
  MAT   supp-figure-matrices/proposal/supp_fig_matrices_3g_4d   [Supplementary Figure 22]
      A  median across slides of the Spearman correlation between per-gene mean and |PC1 loading| (loading on
         the first principal component), per normalization and transformation, with the scRNA-seq row (values
         printed): the medians of Figure 3g
      B  mean pairwise ARI (adjusted Rand index) of the cell type annotations at 75 percent HVGs (highly
         variable genes), hierarchically clustered

Inputs: the per-patient proximity table of the TMA composition analysis (--proximity, with group_sizes.csv
in its parent folder), the aggregated tables (BISTRO_TABLES_DIR) and the scRNA-seq statistics
(BISTRO_SCRNASEQ_STATS_DIR). Every figure is written as SVG (editable Arial text), PDF and PNG (300 dpi),
with its plotted values as CSV and its legend as a caption file.

Usage: python figures/point_summaries.py [--proximity CSV] [--panels 5G MAT] [--panels 5i --page-out DIR]
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage

import figure3_cohort as f3
from figure4 import agreement_tables
from display_names import slide_name
from hvg_common import MM, METHODS, METHOD_LABELS, apply_style, load_table, out_dir, save_all

# Tissue site and tumour origin of the TMA cores (colours and symbols of the TMA figures).
GROUP_ORDER = ["Right colon", "Left / Rectum", "Metastasis-R", "Metastasis-L"]
GROUP_COLORS = {"Right colon": "#0072B2", "Left / Rectum": "#D55E00", "Metastasis-R": "#56B4E9",
                "Metastasis-L": "#E69F00"}
GROUP_MARKERS = {"Right colon": "o", "Left / Rectum": "s", "Metastasis-R": "o", "Metastasis-L": "s"}
TUMOUR, TNK = "Epithelial/Tumor cells", "T/NK cells"
# (cell type of the centre cell, neighbouring cell type, facet label "centre → neighbour")
PAIRS = [(TUMOUR, TNK, "Epithelial/tumour → T/NK"),
         (TNK, TUMOUR, "T/NK → epithelial/tumour"),
         (TNK, TNK, "T/NK → T/NK")]
SEED = 20261110
# Settings of the plot drawn at its size on the page: Arial also in mathtext, nothing behind the figure or the axes.
PAGE_RC = {"font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial",
           "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "axes.labelpad": 2, "xtick.major.pad": 2,
           "ytick.major.pad": 2, "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
           "savefig.transparent": True}
# The page: width and height, then left edge, width, bottom edge and height of the three axes (mm).
PAGE_5I = {"size": (85.0, 48.0), "left": (14.0, 39.7, 65.4), "width": 18.1, "bottom": 11.0, "height": 30.0}

CAPTION_5G = (
    "g. Cell proximity in the CRC TMA by tissue site and tumour origin. For each pair of cell types shown (panels), "
    "the fraction of the k = 20 spatial neighbours of cells of the first type that belong to the second type, "
    "averaged per core and then per patient: one point per patient, grouped by tumour origin, Right colon "
    "({rc} patients, {rc_c} cores), Left/Rectum ({lr} patients, {lr_c} cores), Metastasis-R (liver metastasis from a "
    "right-sided primary; {mr} patients, {mr_c} cores) and Metastasis-L (liver metastasis from a left-sided or rectal "
    "primary; {ml} patients, {ml_c} cores), with the group median (black bar); descriptive, no test. The pairs shown "
    "(panel labels, first type → second type) are epithelial/tumour cells to T/NK cells, T/NK to "
    "epithelial/tumour cells and T/NK to T/NK cells; all pairs are provided as Source Data.")

CAPTION_MATRICES = (
    "a. Spearman correlation between per-gene mean expression and absolute value first-component loading for each "
    "normalization-transformation combination: the median across the {n_pc1} benchmark slides. Rows are raw counts "
    "and the normalization methods, columns are transformations, and grey cells are combinations not computed. The "
    "outlined cells of each column are the median closest to zero and any median within 0.01 of it. The bottom row "
    "is the median across the {n_sc} human scRNA-seq datasets. b. Mean pairwise adjusted Rand index (ARI) between the InSituType annotations of each pair "
    "of normalization methods at the 75% HVG threshold, averaged across the {n_ari} slides with a curated tissue "
    "annotation. The matrix is hierarchically clustered (average linkage, Euclidean distance between rows). Values "
    "are printed in both matrices. The per-slide values behind both matrices are provided as Source Data.")


def _label(cell_type):
    return "Epithelial/tumour cells" if cell_type == TUMOUR else cell_type


# ---------------------------------------------------------------------------
# Key 5G and 5i: proximity, one point per patient
# ---------------------------------------------------------------------------
def figure5g(folder, proximity_csv, page=False):
    """Point plot of the proximity of three cell-type pairs, one point per patient.

    With page, the plot is drawn as panel i of Figure 5: 85 by 48 mm, the axes at fixed places, facet and
    axis labels on two lines, and the files named figure5i.
    """
    apply_style()
    plt.rcParams.update({"axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    if page:
        plt.rcParams.update(PAGE_RC)
    prox = pd.read_csv(proximity_csv)
    sizes = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(proximity_csv)), "group_sizes.csv"))
    sizes = sizes.set_index("group")
    neighbour_types = [c for c in prox.columns if c not in
                       ("patient", "site", "group", "centre_type", "n_cores", "n_cells")]
    for g in GROUP_ORDER:
        n = prox.loc[prox["group"] == g, "patient"].nunique()
        if n != int(sizes.loc[g, "patients"]):
            raise ValueError(f"{g}: {n} patients in the proximity table, {sizes.loc[g, 'patients']} in group_sizes")
    rng = np.random.default_rng(SEED)
    spread = 0.26 if page else 0.17   # half-width of the horizontal spread of the points of a group
    if page:
        width, height = PAGE_5I["size"]
        fig = plt.figure(figsize=(width * MM, height * MM))
        axes = [fig.add_axes([left / width, PAGE_5I["bottom"] / height, PAGE_5I["width"] / width,
                              PAGE_5I["height"] / height]) for left in PAGE_5I["left"]]
    else:
        fig, axes = plt.subplots(1, len(PAIRS), figsize=(122 * MM, 58 * MM))
    shown, summary = [], []
    for ax, (centre, neighbour, title) in zip(axes, PAIRS):
        top = 0.0
        for k, g in enumerate(GROUP_ORDER):
            v = np.sort(prox.loc[(prox["group"] == g) & (prox["centre_type"] == centre), neighbour].to_numpy(float))
            top = max(top, v.max())
            jitter = np.linspace(-spread, spread, len(v))[rng.permutation(len(v))] if len(v) > 1 else np.zeros(1)
            ax.scatter(k + jitter, v, s=11, marker=GROUP_MARKERS[g], color=GROUP_COLORS[g], edgecolor="white",
                       linewidth=0.3, zorder=4)
            ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color="#222222", linewidth=1.0, zorder=3,
                    solid_capstyle="butt")
        ax.set_xlim(-0.6, len(GROUP_ORDER) - 0.4)
        ax.set_ylim(0, top * 1.12)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, min_n_ticks=3))
        ax.set_xticks(range(len(GROUP_ORDER)))
        ax.set_xticklabels(["Right colon", "Left / Rectum", "Metastasis-R", "Metastasis-L"], rotation=40,
                           ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0, pad=2 if page else 3)
        if page:
            ax.set_title(title.replace(" \u2192 ", "\n\u2192 "), fontsize=7, pad=3, linespacing=1.1)
        else:
            ax.set_title(title, fontsize=6.5, pad=3)
    if page:
        axes[0].set_ylabel("Fraction of the 20\nnearest neighbours", linespacing=1.1)
    else:
        axes[0].set_ylabel("Fraction of the 20 nearest neighbours")
        fig.tight_layout(w_pad=1.2)
    for centre in sorted(prox["centre_type"].unique()):
        for neighbour in neighbour_types:
            for g in GROUP_ORDER:
                v = np.sort(prox.loc[(prox["group"] == g) & (prox["centre_type"] == centre), neighbour]
                            .dropna().to_numpy(float))
                if len(v) == 0:
                    continue
                rows = {"group": g, "centre_type": _label(centre), "neighbour_type": _label(neighbour)}
                shown.extend({**rows, "fraction": x} for x in v)
                summary.append({**rows, "n_patients": len(v), "median": float(np.median(v)),
                                "shown_in_panel": (centre, neighbour) in {(a, b) for a, b, _ in PAIRS}})
    shown, summary = pd.DataFrame(shown), pd.DataFrame(summary)
    caption = CAPTION_5G.format(**{key: int(sizes.loc[g, col]) for key, g, col in [
        ("rc", "Right colon", "patients"), ("rc_c", "Right colon", "cores"),
        ("lr", "Left / Rectum", "patients"), ("lr_c", "Left / Rectum", "cores"),
        ("mr", "Metastasis-R", "patients"), ("mr_c", "Metastasis-R", "cores"),
        ("ml", "Metastasis-L", "patients"), ("ml_c", "Metastasis-L", "cores")]})
    keys = {(_label(a), _label(b)) for a, b, _ in PAIRS}
    in_panel = shown[[(a, b) in keys for a, b in zip(shown["centre_type"], shown["neighbour_type"])]]
    if page:
        caption = "i" + caption[1:]
    base = save_all(fig, folder, "figure5i" if page else "figure5g_proximity_pointplot", in_panel, caption=caption,
                    tight=not page)
    shown.to_csv(base + "_source_data_all_pairs.csv", index=False)
    summary.to_csv(base + "_source_data_summary.csv", index=False)


# ---------------------------------------------------------------------------
# Key MAT: the two matrices of Supplementary Figure 22
# ---------------------------------------------------------------------------
def _cell_text(ax, x, y, value, rgba, fontsize=5):
    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    ax.text(x, y, f3.two_decimals(value), ha="center", va="center", fontsize=fontsize,
            color="white" if lum < 0.5 else "#222222")


def pc1_medians():
    corr = load_table("pc1_mean_correlation.csv")
    sc = pd.concat([
        f3.compute_scrnaseq_correlations(f3.SCRNASEQ_STATS_DIR, file_suffix="counts_stats", pc_col="pc1"),
        f3.compute_scrnaseq_correlations(f3.SCRNASEQ_STATS_DIR, file_suffix="logcounts_stats", pc_col="pc1"),
    ], ignore_index=True)
    g = corr.groupby(["normalization", "transformation"])["correlation"]
    long = g.median().rename("median").to_frame().join(g.count().rename("n")).reset_index()
    gs = sc.groupby("transformation")["correlation"]
    sc_long = gs.median().rename("median").to_frame().join(gs.count().rename("n")).reset_index()
    sc_long.insert(0, "normalization", "scRNAseq")
    long = pd.concat([long, sc_long], ignore_index=True)
    rows = f3.NORM_ORDER + ["scRNAseq"]
    cols = f3.DOT_TRANSFORMS
    mat = long.pivot(index="normalization", columns="transformation", values="median").reindex(index=rows,
                                                                                                 columns=cols)
    return mat, long, corr, sc


def matrices(folder):
    mat, long, corr, sc = pc1_medians()
    apply_style()
    ari, mean = agreement_tables(curated_only=True)
    n_ari = ari["run"].nunique()
    fig = plt.figure(figsize=(183 * MM, 96 * MM))
    gs = fig.add_gridspec(1, 5, width_ratios=[9, 0.35, 2.6, 1.3, 11], wspace=0.05, left=0.10,
                          right=0.86, top=0.78, bottom=0.12)
    ax_a, cax_a = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax_d, ax_b = fig.add_subplot(gs[3]), fig.add_subplot(gs[4])

    # A: medians of the PC1 correlation
    cmap, cnorm = plt.cm.RdBu_r, Normalize(-1, 1)
    rows, cols = list(mat.index), list(mat.columns)
    sc_row = rows.index("scRNAseq")
    ys = [i + (0.4 if i >= sc_row else 0.0) for i in range(len(rows))]
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = mat.loc[r, c]
            if np.isnan(v):
                ax_a.add_patch(plt.Rectangle((j, ys[i]), 1, 1, facecolor="#F2F2F2", edgecolor="white", linewidth=0.5))
                continue
            rgba = cmap(cnorm(v))
            ax_a.add_patch(plt.Rectangle((j, ys[i]), 1, 1, facecolor=rgba, edgecolor="white", linewidth=0.5))
            _cell_text(ax_a, j + 0.5, ys[i] + 0.5, v, rgba)
    for j, c in enumerate(cols):
        for i in f3.closest_to_zero(mat[c].iloc[:sc_row].values):
            ax_a.add_patch(plt.Rectangle((j, ys[i]), 1, 1, facecolor="none", edgecolor="#111111", linewidth=1.0,
                                         zorder=5))
    ax_a.set_xlim(0, len(cols))
    ax_a.set_ylim(ys[-1] + 1, 0)
    ax_a.set_yticks([y + 0.5 for y in ys])
    ax_a.set_yticklabels([f3.DOT_LABELS[r] for r in rows])
    ax_a.set_xticks([j + 0.5 for j in range(len(cols))])
    ax_a.set_xticklabels([c.replace("pearson_residuals", "Pearson residuals").replace("sqrt", "square root")
                          for c in cols], rotation=40, ha="left", rotation_mode="anchor")
    ax_a.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False, length=0, pad=2)
    ax_a.tick_params(axis="y", length=0)
    for s in ax_a.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=cnorm, cmap=cmap), cax=cax_a, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["\u22121", "\u22120.5", "0", "0.5", "1"])
    cb.set_label("Spearman ρ (median)", fontsize=6, labelpad=2)
    cb.ax.tick_params(labelsize=5, width=0.3, length=1.5)
    cb.outline.set_linewidth(0.3)
    pos = cax_a.get_position()
    cax_a.set_position([pos.x0, pos.y0 + pos.height * 0.2, pos.width, pos.height * 0.6])
    ax_a.text(-0.24, 1.20, "a", transform=ax_a.transAxes, fontsize=8, fontweight="bold", va="bottom")

    # B: mean pairwise ARI, clustered
    Z = linkage(mean.values, method="average", metric="euclidean")
    order = [METHODS[i] for i in leaves_list(Z)]
    dendrogram(Z, orientation="left", ax=ax_d, color_threshold=0, above_threshold_color="#888888", no_labels=True)
    for coll in ax_d.collections:
        coll.set_linewidth(0.6)
    ax_d.invert_yaxis()
    ax_d.set_axis_off()
    m = mean.loc[order, order]
    ncmap, nnorm = plt.cm.RdBu_r, TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1)
    ax_b.imshow(m.values, cmap=ncmap, norm=nnorm, aspect="auto", interpolation="nearest")
    for i in range(len(order)):
        for j in range(len(order)):
            _cell_text(ax_b, j, i, m.values[i, j], ncmap(nnorm(m.values[i, j])), fontsize=5)
    ax_b.set_xticks(range(len(order)))
    ax_b.set_xticklabels([METHOD_LABELS[o] for o in order], rotation=40, ha="left", rotation_mode="anchor")
    ax_b.set_yticks(range(len(order)))
    ax_b.set_yticklabels([METHOD_LABELS[o] for o in order])
    ax_b.yaxis.tick_right()
    ax_b.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False, length=0, pad=2)
    ax_b.tick_params(axis="y", length=0, pad=2)
    for s in ax_b.spines.values():
        s.set_visible(False)
    ax_d.set_ylim(len(order) * 10, 0)
    ax_b.text(-0.14, 1.20, "b", transform=ax_b.transAxes, fontsize=8, fontweight="bold", va="bottom")
    cax_b = fig.add_axes([ax_b.get_position().x0 + ax_b.get_position().width * 0.3, 0.05,
                          ax_b.get_position().width * 0.4, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=nnorm, cmap=ncmap), cax=cax_b, orientation="horizontal",
                      ticks=[0, 0.5, 1])
    cb.set_label("ARI (mean)", fontsize=6, labelpad=1)
    cb.ax.tick_params(labelsize=5, width=0.3, length=1.5)
    cb.outline.set_linewidth(0.3)

    n_pc1 = int(long.loc[long["normalization"] != "scRNAseq", "n"].max())
    n_sc = int(long.loc[long["normalization"] == "scRNAseq", "n"].max())
    caption = CAPTION_MATRICES.format(n_pc1=n_pc1, n_sc=n_sc, n_ari=n_ari)
    src_a = long.rename(columns={"n": "n_units"})
    src_a.insert(0, "panel", "a")
    src_a.insert(2, "method_name", src_a["normalization"].map(f3.DOT_LABELS))
    src_b = mean.stack().rename("mean_ari").reset_index()
    src_b.columns = ["method_a", "method_b", "mean_ari"]
    src_b.insert(0, "panel", "b")
    src_b.insert(2, "method_a_name", src_b["method_a"].map(METHOD_LABELS))
    src_b.insert(4, "method_b_name", src_b["method_b"].map(METHOD_LABELS))
    src_b["n_units"] = n_ari
    base = save_all(fig, folder, "supp_fig_matrices_3g_4d", pd.concat([src_a, src_b], ignore_index=True),
                    caption=caption)
    corr = corr.copy()
    corr.insert(1, "slide_name", corr["run"].map(slide_name))
    corr.insert(corr.columns.get_loc("normalization") + 1, "method_name", corr["normalization"].map(f3.DOT_LABELS))
    corr.to_csv(base + "_source_data_A_per_slide.csv", index=False)
    sc.assign(method_name=f3.DOT_LABELS["scRNAseq"]).to_csv(base + "_source_data_A_scrnaseq.csv", index=False)
    ari = ari.copy()
    ari.insert(1, "slide_name", ari["run"].map(slide_name))
    ari.insert(ari.columns.get_loc("method_a") + 1, "method_a_name", ari["method_a"].map(METHOD_LABELS))
    ari.insert(ari.columns.get_loc("method_b") + 1, "method_b_name", ari["method_b"].map(METHOD_LABELS))
    ari.to_csv(base + "_source_data_B_per_slide.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proximity", default=os.environ.get("BISTRO_PROXIMITY_CSV", ""),
                    help="per-patient proximity table (proximity_per_patient.csv)")
    ap.add_argument("--panels", nargs="*", default=["5G", "MAT"],
                    help="5G, MAT, and 5i (the plot of 5G at its size on the page, written to --page-out)")
    ap.add_argument("--page-out", default="", help="folder of the panel drawn at its size on the page (5i)")
    args = ap.parse_args()
    if "5G" in args.panels and args.proximity:
        figure5g(out_dir("figure5", "proposal"), args.proximity)
    if "5i" in args.panels:
        if not (args.proximity and args.page_out):
            ap.error("--panels 5i needs --proximity and --page-out")
        os.makedirs(args.page_out, exist_ok=True)
        figure5g(args.page_out, args.proximity, page=True)
    if "MAT" in args.panels:
        matrices(out_dir("supp-figure-matrices", "proposal"))


if __name__ == "__main__":
    main()
