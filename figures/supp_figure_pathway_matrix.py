"""Supplementary figure: representation of each Hallmark gene set in the HVG sets of each normalization method.

For one gene set, method and HVG threshold, the value is the number of genes of the set in the HVG sets divided
by the number expected in random gene sets of the same size, with observed and expected genes summed over the
slides on which the set has at least ten genes in the panel after quality control. One panel per threshold
(25, 50 and 75 percent); the gene sets are grouped by the process categories of the Hallmark collection.

Usage: python figures/supp_figure_pathway_matrix.py --pathway-ratio DIR
Reads pathway_ratio_sets.csv (experiments/pathway_random) from DIR and writes
<FIGURES_DIR>/supp-figure-pathway-matrix/supp_figure_pathway_matrix.{svg,pdf,png} with its Source Data.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from hvg_common import MM, METHODS, METHOD_LABELS, apply_style, out_dir, save_all

FRACTIONS = [0.25, 0.50, 0.75]

# Process categories of the Hallmark collection (Liberzon et al., Cell Systems 2015).
CATEGORIES = [
    ("Proliferation", ["E2F_TARGETS", "G2M_CHECKPOINT", "MITOTIC_SPINDLE", "MYC_TARGETS_V1", "MYC_TARGETS_V2",
                       "P53_PATHWAY"]),
    ("Metabolic", ["BILE_ACID_METABOLISM", "CHOLESTEROL_HOMEOSTASIS", "FATTY_ACID_METABOLISM", "GLYCOLYSIS",
                   "HEME_METABOLISM", "OXIDATIVE_PHOSPHORYLATION", "XENOBIOTIC_METABOLISM"]),
    ("Pathway", ["APOPTOSIS", "HYPOXIA", "PROTEIN_SECRETION", "REACTIVE_OXYGEN_SPECIES_PATHWAY",
                 "UNFOLDED_PROTEIN_RESPONSE"]),
    ("Signaling", ["ANDROGEN_RESPONSE", "ESTROGEN_RESPONSE_EARLY", "ESTROGEN_RESPONSE_LATE", "HEDGEHOG_SIGNALING",
                    "IL2_STAT5_SIGNALING", "KRAS_SIGNALING_DN", "KRAS_SIGNALING_UP", "MTORC1_SIGNALING",
                    "NOTCH_SIGNALING", "PI3K_AKT_MTOR_SIGNALING", "TGF_BETA_SIGNALING", "TNFA_SIGNALING_VIA_NFKB",
                    "WNT_BETA_CATENIN_SIGNALING"]),
    ("Immune", ["ALLOGRAFT_REJECTION", "COAGULATION", "COMPLEMENT", "IL6_JAK_STAT3_SIGNALING",
                "INFLAMMATORY_RESPONSE", "INTERFERON_ALPHA_RESPONSE", "INTERFERON_GAMMA_RESPONSE"]),
    ("Development", ["ADIPOGENESIS", "ANGIOGENESIS", "EPITHELIAL_MESENCHYMAL_TRANSITION", "MYOGENESIS",
                     "PANCREAS_BETA_CELLS", "SPERMATOGENESIS"]),
    ("DNA damage", ["DNA_REPAIR", "UV_RESPONSE_DN", "UV_RESPONSE_UP"]),
    ("Cellular component", ["APICAL_JUNCTION", "APICAL_SURFACE", "PEROXISOME"]),
]
UPPER = {"E2F", "G2M", "MYC", "P53", "UV", "IL6", "JAK", "STAT3", "IL2", "STAT5", "TNFA", "NFKB", "KRAS", "PI3K",
         "AKT", "MTOR", "MTORC1", "TGF", "WNT", "DNA", "V1", "V2", "UP", "DN"}


def set_label(name):
    words = name.split("_")
    out = []
    for i, w in enumerate(words):
        if w in UPPER:
            out.append(w)
        else:
            out.append(w.capitalize() if i == 0 else w.lower())
    return " ".join(out)


def pooled_ratios(path):
    cols = ["collection", "gs_name", "method", "fraction", "observed", "expected", "in_summary", "run"]
    sets = pd.read_csv(os.path.join(path, "pathway_ratio_sets.csv"), usecols=cols)
    sets = sets[(sets["collection"] == "Hallmarks") & (sets["in_summary"].astype(str) == "True")]
    sets = sets[sets["fraction"].round(2).isin(FRACTIONS)].copy()
    sets["fraction"] = sets["fraction"].round(2)
    sets["gs"] = sets["gs_name"].str.replace("HALLMARK_", "", regex=False)
    agg = (sets.groupby(["fraction", "method", "gs"])
           .agg(observed=("observed", "sum"), expected=("expected", "sum"), n_slides=("run", "nunique"))
           .reset_index())
    agg["ratio"] = agg["observed"] / agg["expected"]
    return agg


def draw(agg, folder):
    order = [(cat, gs) for cat, members in CATEGORIES for gs in members]
    known = {gs for _, gs in order}
    missing = sorted(set(agg["gs"]) - known)
    if missing:
        raise SystemExit(f"gene sets without a category: {missing}")
    rows = [gs for _, gs in order]
    n_rows, n_cols = len(rows), len(METHODS)
    cmap = LinearSegmentedColormap.from_list(
        "ratio", ["#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#EF8A62", "#B2182B"])
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)

    width_mm, height_mm = 180.0, 172.0
    left_mm, top_mm, cell_w_mm, cell_h_mm, gap_mm = 67.0, 6.0, 3.0, 2.6, 4.0
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    left, cell_w, gap = left_mm / width_mm, cell_w_mm / width_mm, gap_mm / width_mm
    heat_h = n_rows * cell_h_mm / height_mm
    bottom = 1 - (top_mm + n_rows * cell_h_mm) / height_mm
    axes = []
    for k, frac in enumerate(FRACTIONS):
        x0 = left + k * (n_cols * cell_w + gap)
        ax = fig.add_axes([x0, bottom, n_cols * cell_w, heat_h])
        sub = agg[agg["fraction"] == frac].pivot(index="gs", columns="method", values="ratio")
        mat = np.log2(sub.reindex(index=rows, columns=METHODS).to_numpy(dtype=float))
        ax.imshow(np.clip(mat, -2, 2), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], rotation=90, fontsize=6)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([set_label(g) for g in rows] if k == 0 else [], fontsize=6)
        ax.tick_params(length=0, pad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.35)
        ax.tick_params(which="minor", length=0)
        start = 0
        for _, members in CATEGORIES[:-1]:
            start += len(members)
            ax.axhline(start - 0.5, color="white", linewidth=1.6)
        ax.text(-0.02, 1.006, "abc"[k], transform=ax.transAxes, fontsize=8, fontweight="bold",
                ha="left", va="bottom")
        ax.text(0.5, 1.006, f"{int(round(frac * 100))}% HVG", transform=ax.transAxes, fontsize=6.5,
                ha="center", va="bottom")
        axes.append(ax)

    # number of slides on which each gene set enters (the same at every threshold)
    n_sl = agg[agg["fraction"] == FRACTIONS[0]].drop_duplicates("gs").set_index("gs")["n_slides"]
    x_n = left + len(FRACTIONS) * (n_cols * cell_w + gap) - gap + 0.006
    ax_n = fig.add_axes([x_n, bottom, 0.022, heat_h])
    ax_n.set_xlim(0, 1)
    ax_n.set_ylim(n_rows - 0.5, -0.5)
    for i, g in enumerate(rows):
        ax_n.text(0.5, i, f"{int(n_sl.get(g, 0))}", ha="center", va="center", fontsize=5.5, color="#555555")
    ax_n.set_xticks([0.5])
    ax_n.set_xticklabels(["Slides"], rotation=90, fontsize=6)
    ax_n.set_yticks([])
    ax_n.tick_params(length=0, pad=1.5)
    for spine in ax_n.spines.values():
        spine.set_visible(False)

    # category labels with a bracket, left of the gene set names
    ax_c = fig.add_axes([0.003, bottom, 21.0 / width_mm, heat_h])
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(n_rows - 0.5, -0.5)
    ax_c.axis("off")
    start = 0
    for cat, members in CATEGORIES:
        end = start + len(members) - 1
        ax_c.plot([0.97, 0.97], [start - 0.35, end + 0.35], color="#555555", linewidth=0.6)
        label = cat.replace(" component", "\ncomponent")
        ax_c.text(0.90, (start + end) / 2, label, ha="right", va="center", fontsize=6, color="#333333",
                  linespacing=1.0)
        start = end + 1

    # colour key, below the method names
    key_y = 1 - (top_mm + n_rows * cell_h_mm + 24.0) / height_mm
    ax_k = fig.add_axes([left, key_y, 54.0 / width_mm, 2.2 / height_mm])
    grad = np.linspace(-2, 2, 256)[None, :]
    ax_k.imshow(grad, cmap=cmap, norm=norm, aspect="auto", extent=[-2, 2, 0, 1])
    ax_k.set_yticks([])
    ax_k.set_xticks([-2, -1, 0, 1, 2])
    ax_k.set_xticklabels(["0.25", "0.5", "1", "2", "4"], fontsize=6)
    ax_k.tick_params(length=2, width=0.5, pad=1)
    for spine in ax_k.spines.values():
        spine.set_linewidth(0.4)
    ax_k.set_xlabel("Ratio of selected to expected genes", fontsize=6.5, labelpad=2)

    source = agg.copy()
    cat_of = {gs: cat for cat, members in CATEGORIES for gs in members}
    source["category"] = source["gs"].map(cat_of)
    source["gene_set"] = "HALLMARK_" + source["gs"]
    source["gene_set_label"] = source["gs"].map(set_label)
    source["method_name"] = source["method"].map(METHOD_LABELS)
    source["log2_ratio"] = np.log2(source["ratio"])
    source = source[["fraction", "category", "gene_set", "gene_set_label", "method", "method_name", "n_slides",
                     "observed", "expected", "ratio", "log2_ratio"]]
    source = source.sort_values(["fraction", "category", "gene_set", "method"])
    save_all(fig, folder, "supp_figure_pathway_matrix", source=source, tight=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pathway-ratio", required=True, help="folder with pathway_ratio_sets.csv")
    args = parser.parse_args()
    apply_style()
    agg = pooled_ratios(args.pathway_ratio)
    draw(agg, out_dir("supp-figure-pathway-matrix"))


if __name__ == "__main__":
    main()
