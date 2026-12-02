"""Supplementary figures of HVG (highly variable gene) selection and PC1 (first principal component) loadings.

The figure of the manuscript that a key of --panels draws is given in brackets; the other keys draw displays
of the same tables that the manuscript does not show. ARI: adjusted Rand index. AUROC: area under the receiver
operating characteristic curve.

  S11   supp-figure11/supp_fig11_metaprogram_radar
      3CA (Curated Cancer Cell Atlas) metaprogram genes retained by the HVG sets (radar per threshold)
  S12   supp-figure12/supp_fig12_hvg_advantage_per_layer   [Supplementary Fig. 12]
      delta-ARI (median ARI of the HVG set minus mean ARI of the random sets) per normalization layer,
      grouped by platform (upper row of each panel) and by panel size (lower row)
  S13   supp-figure13/supp_fig13_coherence_auroc
      spatial coherence (A) and marker AUROC (B) per method and threshold as matrices, shared row order
  PC1   supp-figure-pc1-similarity/pc1_loading_similarity
      |Pearson r| between the per-gene PC1 loadings of the eleven layers, mean over slides

Alternative displays (drawn beside the figures, in <folder>/proposal/):
  PS11  supp_fig11_metaprogram_ratio_dotplot   3CA representation relative to random gene sets
                                               [Supplementary Fig. 11b]
  PS13  supp_fig13_coherence_auroc_dotplot     median across slides with a 95 percent bootstrap interval
                                               [Supplementary Fig. 13]

Usage: python figures/supp_hvg.py [--pathway-ratio DIR] [--panels S11 S12 S13 PC1 PS11 PS13]
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

from hvg_common import (MM, METHODS, METHOD_LABELS, PLATFORMS, PLATFORM_COLORS, PLATFORM_HATCH,
                        PLATFORM_MARKERS, FRACTIONS, apply_style, norm_key, out_dir, save_all,
                        bootstrap_median, load_table, panel_letter)
from display_names import slide_name
from figure4 import agreement_tables, collection_size, draw_radars, ratio_dotplot, ratio_elements

AXES_3CA = [
    ("GAVISH_3CA_MALIGNANT_METAPROGRAM_12_EMT_1", "EMT-1\n(MP12)"),
    ("GAVISH_3CA_MALIGNANT_METAPROGRAM_METAPROGRAM_6_HYPOXIA", "Hypoxia\n(MP6)"),
    ("GAVISH_3CA_MALIGNANT_METAPROGRAM_20_MYC", "MYC\n(MP20)"),
    ("GAVISH_3CA_METAPROGRAM_CD8_T_CELLS_DYSFUNCTION", "CD8 T cell\ndysfunction"),
    ("GAVISH_3CA_METAPROGRAM_CD8_T_CELLS_CYTOTOXIC", "CD8 T cell\ncytotoxic"),
    ("GAVISH_3CA_METAPROGRAM_FIBROBLASTS_MYOFIBROBLASTS", "Myofibro-\nblasts"),
    ("GAVISH_3CA_METAPROGRAM_MACROPHAGES_LIPID_ASSOCIATED", "Lipid-\nassociated\nmacrophages"),
]

# Panel of each slide, grouped by number of targets.
PANEL_GROUPS = ["280 to 325-plex", "500-plex", "1,000-plex", "5,000-plex", "6,000-plex",
                "whole transcriptome"]
PANEL_OF_RUN = {
    "Xenium-BreastCancer-300-S1R1": "280 to 325-plex", "Xenium-BreastCancer-300-S1R2": "280 to 325-plex",
    "Xenium-BreastCancer-300-S2": "280 to 325-plex", "Xenium-Colon-300": "280 to 325-plex",
    "MERFISH-ColonCancer-500-P1": "500-plex", "MERFISH-LiverCancer-500-P1": "500-plex",
    "MERFISH-LungCancer-500-P1": "500-plex",
    "CosMx-LiverCancer-1k": "1,000-plex", "CosMx-LiverNormal-1k": "1,000-plex", "MERFISH-Brain-1K": "1,000-plex",
    "Xenium-BreastCancer-5K": "5,000-plex", "Xenium-OvarianCancer-5K": "5,000-plex",
    "Xenium-CervicalCancer-5K": "5,000-plex",
    "CosMx-PrefrontalCortex-6k": "6,000-plex",
    "CosMx-NormalPancreas-18k": "whole transcriptome", "CosMx-Colon-18k-11": "whole transcriptome",
    "CosMx-Colon-18k-12": "whole transcriptome", "CosMx-Colon-18k-21": "whole transcriptome",
    "CosMx-Colon-18k-22": "whole transcriptome", "CosMx-Colon-18k-23": "whole transcriptome",
    "CosMx-Colon-18k-24": "whole transcriptome",
}
PANEL_COLORS = dict(zip(PANEL_GROUPS, ["#FDB863", "#E08214", "#B35806", "#8073AC", "#542788", "#2D004B"]))


def load_benchmark():
    hb = load_table("hvg_benchmark.csv")
    hb["method"] = hb["layer"].map(norm_key)
    hb["delta"] = hb["hvg_stability"] - hb["random_stability_mean"]
    hb["panel_group"] = hb["run"].map(PANEL_OF_RUN)
    missing = sorted(set(hb.loc[hb["panel_group"].isna(), "run"]))
    if missing:
        raise ValueError(f"runs without a panel group: {missing}")
    return hb


# ---------------------------------------------------------------------------
# Key S11: 3CA metaprograms retained by the HVG sets (radar)
# ---------------------------------------------------------------------------
CAPTION_S11_RADAR = (
    "Radar (spider) plots showing the representation of Curated Cancer Cell Atlas (3CA) metaprograms "
    "[gavish_hallmarks_2023] by the HVG-selected gene sets, computed as for the Hallmark gene sets but for the 3CA "
    "metaprogram collection. Each radar plot represents an HVG threshold. Each axis corresponds to a metaprogram and "
    "each coloured "
    "line to a normalization method. The seven axes are a selection from the 148 metaprograms of the collection: "
    "three of malignant cells (EMT-1, hypoxia and MYC) and four of non-malignant cell types (CD8 T-cell dysfunction, "
    "cytotoxic CD8 T cells, myofibroblasts and lipid-associated macrophages). The radial scale indicates the "
    "fraction of metaprogram genes retained after HVG filtering (percentage overlap), averaged across the 21 public "
    "benchmark slides, 20 for the hypoxia metaprogram. "
    "The slide is the unit, with one value per slide and metaprogram; the spread across slides is given in the Source "
    "Data. No test is made. As for the Hallmarks of Cancer, the metaprograms show systematic, "
    "method-dependent representation: individual normalizations over- or under-represent specific metaprograms "
    "relative to the cross-method average, confirming that the normalization-driven pathway bias observed for the "
    "Hallmark collection generalizes to the 3CA metaprograms.")


def supp11(folder):
    draw_radars(folder, "supp_fig11_metaprogram_radar", "CellAtlas", AXES_3CA, height_mm=66,
                caption=CAPTION_S11_RADAR, label_pad=3, rlabels_inside=True, wspace=0.85, align_upper_labels=True)


# ---------------------------------------------------------------------------
# Key S12, Supplementary Fig. 12: HVG advantage over random gene sets per layer
# ---------------------------------------------------------------------------
def _bars(ax, sub, key, groups, colors, hatches=None):
    """Grouped bars of the mean delta-ARI per threshold, with the standard error of the mean across
    slides as error bar; a group of one slide has no error bar."""
    fr = [f for f in FRACTIONS]
    present = [g for g in groups if g in set(sub[key])]
    width = 0.8 / max(len(present), 1)
    rows = []
    for i, g in enumerate(present):
        vals, errs = [], []
        for f in fr:
            v = sub[(sub[key] == g) & np.isclose(sub["hvg_fraction"], f)]["delta"].dropna()
            m = v.mean() if len(v) else np.nan
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            vals.append(m)
            errs.append(se)
            rows.append({key: g, "hvg_fraction": f, "mean_delta_ari": m, "sem": se, "n_slides": len(v)})
        pos = np.arange(len(fr)) + (i - len(present) / 2 + 0.5) * width
        ax.bar(pos, vals, width, color=colors[g], edgecolor="white", linewidth=0.3,
               hatch=(hatches or {}).get(g, ""), zorder=3)
        has_err = np.isfinite(errs)
        if has_err.any():
            ax.errorbar(pos[has_err], np.asarray(vals)[has_err], yerr=np.asarray(errs)[has_err], fmt="none",
                        ecolor="black", elinewidth=0.5, capsize=1.0, capthick=0.4, zorder=4)
    ax.axhline(0, color="#555555", linewidth=0.5, linestyle="--", zorder=2)
    ax.set_xticks(np.arange(len(fr)))
    ax.yaxis.grid(True, linewidth=0.25, alpha=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    return rows


def supp12(folder):
    apply_style()
    plt.rcParams["hatch.linewidth"] = 0.4
    plt.rcParams["hatch.color"] = "white"
    hb = load_benchmark()
    hb = hb[hb["hvg_fraction"] < 1.0]
    layers = METHODS + ["all"]
    ncols, nrows = 3, 4
    fig = plt.figure(figsize=(183 * MM, 172 * MM))
    outer = fig.add_gridspec(nrows, ncols, hspace=0.36, wspace=0.32, left=0.085, right=0.99, top=0.975,
                             bottom=0.105)
    src = []
    for k, layer in enumerate(layers):
        r, c = divmod(k, ncols)
        inner = outer[r, c].subgridspec(2, 1, hspace=0.12)
        ax_p, ax_g = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        if layer == "all":
            # one value per slide and threshold (mean over the layers), so the slide is the unit
            sub = hb.groupby(["run", "technology", "panel_group", "hvg_fraction"], as_index=False)["delta"].mean()
        else:
            sub = hb[hb["method"] == layer]
        title = "All layers" if layer == "all" else METHOD_LABELS[layer]
        for row in _bars(ax_p, sub, "technology", PLATFORMS, PLATFORM_COLORS, PLATFORM_HATCH):
            src.append({"layer": layer, "grouping": "platform", "group": row.pop("technology"), **row})
        for row in _bars(ax_g, sub, "panel_group", PANEL_GROUPS, PANEL_COLORS):
            src.append({"layer": layer, "grouping": "panel", "group": row.pop("panel_group"), **row})
        ax_p.set_title(title, fontsize=7, pad=3)
        ax_p.set_xticklabels([])
        ax_g.set_xticklabels([f"{int(f * 100)}%" for f in FRACTIONS])
        if c == 0:
            ax_p.set_ylabel("ΔARI,\nplatform", fontsize=6)
            ax_g.set_ylabel("ΔARI,\ngene panel", fontsize=6)
        if r == nrows - 1:
            ax_g.set_xlabel("HVG threshold (top %)")
        for ax in (ax_p, ax_g):
            ax.tick_params(labelsize=5.5)
    h1 = [Patch(facecolor=PLATFORM_COLORS[p], hatch=PLATFORM_HATCH[p], edgecolor="white", linewidth=0.3, label=p)
          for p in PLATFORMS]
    h2 = [Patch(facecolor=PANEL_COLORS[g], label=g) for g in PANEL_GROUPS]
    # the two keys side by side in one row below the panels, centred together
    kw = dict(loc="lower left", handlelength=1.4, columnspacing=1.0, handletextpad=0.4, title_fontsize=6,
              borderaxespad=0.0)
    leg1 = fig.legend(handles=h1, ncol=3, title="Platform", bbox_to_anchor=(0.0, 0.0), **kw)
    leg2 = fig.legend(handles=h2, ncol=6, title="Gene panel", bbox_to_anchor=(0.5, 0.0), **kw)
    fig.canvas.draw()
    fig_w = fig.bbox.width
    w1, w2 = leg1.get_window_extent().width / fig_w, leg2.get_window_extent().width / fig_w
    gap = 0.03
    x0 = (0.085 + 0.99) / 2 - (w1 + gap + w2) / 2
    leg1.set_bbox_to_anchor((x0, 0.0), transform=fig.transFigure)
    leg2.set_bbox_to_anchor((x0 + w1 + gap, 0.0), transform=fig.transFigure)
    src = pd.DataFrame(src)
    src.insert(1, "method_name", src["layer"].map(lambda m: "All layers" if m == "all" else METHOD_LABELS[m]))
    save_all(fig, folder, "supp_fig12_hvg_advantage_per_layer", src, caption=CAPTION_S12)
    per_slide_names(hb[["run", "technology", "panel_group", "method", "hvg_fraction", "hvg_stability",
                        "random_stability_mean", "delta"]]).to_csv(
        os.path.join(folder, "supp_fig12_hvg_advantage_per_layer_source_data_per_slide.csv"), index=False)


# ---------------------------------------------------------------------------
# Key S13: spatial coherence and marker AUROC (matrices)
# ---------------------------------------------------------------------------
def shared_order(hb):
    """Ward clustering of the methods on their mean coherence and AUROC per threshold."""
    sc = hb.groupby(["method", "hvg_fraction"])["spatial_coherence"].mean().unstack()
    au = hb.groupby(["method", "hvg_fraction"])["marker_auroc_mean"].mean().unstack()
    comb = pd.concat([sc, au], axis=1).reindex(METHODS)
    vals = comb.values.copy()
    for i in range(vals.shape[0]):
        vals[i] = np.where(np.isnan(vals[i]), np.nanmean(vals[i]), vals[i])
    Z = linkage(pdist(vals, metric="euclidean"), method="ward")
    return [METHODS[i] for i in leaves_list(Z)], Z


def _heat(ax, mean, n, order, cmap, cnorm, n_full, fmt=".3f"):
    data = mean.reindex(index=order).values
    im = ax.imshow(data, aspect="auto", cmap=cmap, norm=cnorm, interpolation="nearest")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "-", ha="center", va="center", fontsize=5, color="#999999")
                continue
            rgba = im.cmap(cnorm(v))
            tc = "white" if 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.55 else "#333333"
            mark = "†" if n.reindex(index=order).values[i, j] < n_full else ""
            ax.text(j, i, f"{v:{fmt}}{mark}", ha="center", va="center", fontsize=5, color=tc)
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels([f"{int(f * 100)}%" for f in mean.columns])
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False, length=0)
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def supp13(folder):
    apply_style()
    hb = load_benchmark()
    order, Z = shared_order(hb)
    fig = plt.figure(figsize=(170 * MM, 74 * MM))
    gs = fig.add_gridspec(1, 7, width_ratios=[0.17, 0.36, 1, 0.04, 0.24, 1, 0.04], wspace=0.0, left=0.01,
                          right=0.925, top=0.80, bottom=0.10)
    ax_d = fig.add_subplot(gs[0])
    ax_a, cax_a = fig.add_subplot(gs[2]), fig.add_subplot(gs[3])
    ax_b, cax_b = fig.add_subplot(gs[5]), fig.add_subplot(gs[6])
    # merge heights on a logarithmic scale, so that close merges stay apart; the order is unchanged
    z_draw = Z.copy()
    z_draw[:, 2] = np.log1p(Z[:, 2] / (Z[:, 2].min() / 2))
    tree = dendrogram(z_draw, orientation="left", ax=ax_d, color_threshold=0, above_threshold_color="#888888",
                      no_labels=True)
    if [METHODS[i] for i in tree["leaves"]] != order:
        raise ValueError("dendrogram leaves and heat-map rows are in different orders")
    ax_d.invert_yaxis()
    ax_d.set_axis_off()
    src = []
    for ax, cax, col, cmap, label, panel in [
            (ax_a, cax_a, "spatial_coherence", plt.cm.RdYlBu_r, "Spatial coherence", "A"),
            (ax_b, cax_b, "marker_auroc_mean", plt.cm.YlGn, "Mean marker AUROC", "B")]:
        g = hb.groupby(["method", "hvg_fraction"])[col]
        mean, n = g.mean().unstack(), g.count().unstack()
        n_full = hb.dropna(subset=[col])["run"].nunique()
        vals = mean.values[np.isfinite(mean.values)]
        if col == "spatial_coherence":
            cnorm = TwoSlopeNorm(vmin=vals.min(), vcenter=float(np.median(vals)), vmax=vals.max())
        else:
            per = hb[col].dropna().values
            cnorm = Normalize(vmin=np.percentile(per, 2), vmax=np.percentile(per, 98))
        im = _heat(ax, mean, n, order, cmap, cnorm, n_full)
        ax.set_yticks(range(len(order)))
        if panel == "A":
            ax.set_yticklabels([METHOD_LABELS[m] for m in order])
        else:
            ax.set_yticklabels([])
        panel_letter(ax, panel, x=-0.62 if panel == "A" else -0.03, y=1.075)
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(label, fontsize=6, labelpad=2)
        cb.ax.tick_params(labelsize=5, width=0.3, length=1.5)
        cb.outline.set_linewidth(0.3)
        pos = cax.get_position()
        cax.set_position([pos.x0 + pos.width * 0.25, 0.25, pos.width * 0.5, 0.45])
        ax.set_xlabel("HVG threshold (top %)", labelpad=3)
        long = mean.stack().rename("mean").reset_index().merge(
            n.stack().rename("n_slides").reset_index(), on=["method", "hvg_fraction"])
        long.insert(0, "panel", panel.lower())
        long.insert(1, "metric", col)
        src.append(long)
    src = pd.concat(src, ignore_index=True)
    src.insert(3, "method_name", src["method"].map(METHOD_LABELS))
    save_all(fig, folder, "supp_fig13_coherence_auroc", src, caption=CAPTION_S13_HEATMAP)
    per_slide_names(hb[["run", "technology", "method", "hvg_fraction", "spatial_coherence", "marker_auroc_mean",
                        "n_clusters"]]).to_csv(
        os.path.join(folder, "supp_fig13_coherence_auroc_source_data_per_slide.csv"), index=False)


def per_slide_names(df):
    """Per-slide table with the slide name after the run and the method name after the method."""
    df = df.copy()
    df.insert(df.columns.get_loc("run") + 1, "slide_name", df["run"].map(slide_name))
    df.insert(df.columns.get_loc("method") + 1, "method_name", df["method"].map(METHOD_LABELS))
    return df


# ---------------------------------------------------------------------------
# PC1 loading similarity across normalizations
# ---------------------------------------------------------------------------
PC1_LABELS = ["CP100", "CP10K", "CPM", "TMM", "DESeq2", "scran", "areaNorm", "none", "scTransform",
              "SpaNorm-logpac", "SpaNorm-pearson"]
MODEL_BASED = {"scTransform", "SpaNorm-logpac", "SpaNorm-pearson"}


def pc1_similarity(folder):
    import seaborn as sns
    apply_style()
    sim = load_table("pc1_loading_similarity.csv")
    mats = {d: s.pivot(index="method_a", columns="method_b", values="abs_pearson_r").reindex(
        index=PC1_LABELS, columns=PC1_LABELS) for d, s in sim.groupby("dataset", sort=True)}
    stack = np.stack([m.values for m in mats.values()])
    mean_sim = pd.DataFrame(np.nanmean(stack, axis=0), index=PC1_LABELS, columns=PC1_LABELS)
    dist = 1.0 - mean_sim.values
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
    M = mean_sim.iloc[order, order]
    fig, ax = plt.subplots(figsize=(117 * MM, 99 * MM))
    sns.heatmap(M, cmap="mako", vmin=0, vmax=1, square=True, annot=True, fmt=".2f", annot_kws={"fontsize": 5.5},
                linewidths=0.4, linecolor="white",
                cbar_kws={"label": "|Pearson r| of PC1 loadings", "shrink": 0.7}, ax=ax)
    for tl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tl.set_color("#C0392B" if tl.get_text() in MODEL_BASED else "black")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title(f"PC1 loading concordance across normalizations ({len(mats)} slides)")
    fig.tight_layout()
    src = mean_sim.stack().rename("mean_abs_pearson_r").reset_index().rename(
        columns={"level_0": "method_a", "level_1": "method_b"})
    base = save_all(fig, folder, "pc1_loading_similarity", src)
    sim.to_csv(base + "_source_data_per_slide.csv", index=False)


# ---------------------------------------------------------------------------
# Alternative displays: keys PS11 (Supplementary Fig. 11b) and PS13 (Supplementary Fig. 13)
# ---------------------------------------------------------------------------
CAPTION_S11 = (
    "Representation of the Curated Cancer Cell Atlas (3CA) metaprograms [gavish_hallmarks_2023] in the HVG set of "
    "each normalization method relative to a random gene set of the same size (Methods). "
    "The 3CA collection holds {total} metaprograms, {malignant} of malignant cells and {other} of non-malignant cell "
    "types. {{entry}} For one metaprogram, the ratio is the number of its genes in the HVG set divided by the number "
    "expected in a random gene set of the same size. Each panel is an HVG threshold (top 10%, 25%, 50% and 75%), and "
    "the rows are raw counts and the ten normalization methods. " + ratio_elements("metaprograms") +
    " Raw counts and every normalization method except SpaNorm-pearson selected 3CA metaprogram genes above the "
    "random rate at every threshold (median ratio 1.11 to 2.37). SpaNorm-pearson stayed at or below it (0.77 to "
    "1.01), as for the Hallmark gene sets.")


def proposal_s11(folder, ratio_dir):
    total, malignant = collection_size(ratio_dir, "CellAtlas")
    caption = CAPTION_S11.format(total=total, malignant=malignant, other=total - malignant)
    ratio_dotplot(folder, "supp_fig11_metaprogram_ratio_dotplot", ratio_dir, "CellAtlas",
                  xlim=(0.11, 5.0), xticks=(0.25, 0.5, 1, 2, 4), caption=caption)


def proposal_s13(folder):
    """Median across slides with its 95 percent bootstrap interval, one marker per threshold; rows in
    the order of the agreement point plot of figure4.py (key PD)."""
    apply_style()
    hb = load_benchmark()
    ari, _ = agreement_tables(curated_only=True)
    off = ari[ari["method_a"] != ari["method_b"]]
    per = off.groupby(["run", "method_a"])["ari"].mean().reset_index()
    order = per.groupby("method_a")["ari"].median().sort_values(ascending=False).index.tolist()
    fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
    shades = dict(zip(fracs, ["#8DB8DA", "#5B9BCB", "#2F7BB6", "#145A9A", "#08306B"]))
    markers = dict(zip(fracs, ["v", "s", "o", "D", "^"]))
    fig, axes = plt.subplots(1, 2, figsize=(175 * MM, 82 * MM), sharey=True)
    src = []
    for ax, col, label, letter in [(axes[0], "spatial_coherence", "Spatial coherence", "a"),
                                   (axes[1], "marker_auroc_mean", "Mean marker AUROC", "b")]:
        n_full = hb.dropna(subset=[col])["run"].nunique()
        for i, m in enumerate(order):
            for k, f in enumerate(fracs):
                v = hb[(hb["method"] == m) & np.isclose(hb["hvg_fraction"], f)][col].dropna().values
                med, lo, hi = bootstrap_median(v)
                y = i + (k - 2) * 0.15
                # a median over fewer slides than the panel holds is drawn as an open symbol
                fewer = len(v) < n_full
                ax.plot([lo, hi], [y, y], color=shades[f], linewidth=0.9, zorder=2, solid_capstyle="butt")
                ax.plot(med, y, marker=markers[f], markerfacecolor="white" if fewer else shades[f],
                        markersize=3.2, markeredgecolor="#222222", markeredgewidth=0.5 if fewer else 0.3,
                        linestyle="none", zorder=3.5 if fewer else 3)
                src.append({"panel": letter, "metric": col, "method": m, "method_name": METHOD_LABELS[m],
                            "hvg_fraction": f, "n_slides": len(v), "median": med, "ci_lo": lo, "ci_hi": hi,
                            "n_boot": 1000, "seed": 20261105, "open_symbol": fewer})
        ax.set_xlabel(label)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, linewidth=0.25, color="#dddddd")
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in order])
    axes[0].set_ylim(len(order) - 0.4, -0.6)
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.92))
    for ax, letter, x in [(axes[0], "a", -0.33), (axes[1], "b", -0.03)]:
        panel_letter(ax, letter, x=x, y=1.01)
    # one key for both panels, centred above them: the thresholds, and beside them the open symbol
    handles = [mlines.Line2D([], [], color=shades[f], marker=markers[f], markersize=3.2, markeredgecolor="#222222",
                             markeredgewidth=0.3, linewidth=0.9, label=f"{int(f * 100)}%") for f in fracs]
    left, right = axes[0].get_position(), axes[1].get_position()
    kw = dict(loc="lower left", borderaxespad=0.0, title_fontsize=6)
    leg1 = fig.legend(handles=handles, ncol=len(fracs), title="Top HVGs", handlelength=1.8, columnspacing=1.4,
                      bbox_to_anchor=(0.0, right.y1 + 0.035), **kw)
    open_handle = mlines.Line2D([], [], linestyle="none", marker="o", markersize=3.2, markerfacecolor="white",
                                markeredgecolor="#222222", markeredgewidth=0.5, label="median over fewer slides")
    leg2 = fig.legend(handles=[open_handle], title=" ", handlelength=1.0, bbox_to_anchor=(0.5, right.y1 + 0.035),
                      **kw)
    fig.canvas.draw()
    w1 = leg1.get_window_extent().width / fig.bbox.width
    w2 = leg2.get_window_extent().width / fig.bbox.width
    gap = 0.03
    x0 = (left.x0 + right.x1) / 2 - (w1 + gap + w2) / 2
    leg1.set_bbox_to_anchor((x0, right.y1 + 0.035), transform=fig.transFigure)
    leg2.set_bbox_to_anchor((x0 + w1 + gap, right.y1 + 0.035), transform=fig.transFigure)
    per = per_slide_names(hb[["run", "technology", "method", "hvg_fraction", "spatial_coherence",
                              "marker_auroc_mean"]])
    base = save_all(fig, folder, "supp_fig13_coherence_auroc_dotplot", pd.DataFrame(src), caption=CAPTION_S13)
    per.to_csv(base + "_source_data_per_slide.csv", index=False)


CAPTION_S13 = (
    "a. Spatial coherence (fraction of each cell's k spatial nearest neighbours sharing its Leiden cluster label) for "
    "each normalization method and HVG threshold. Rows are the methods, ordered by the median across slides of their "
    "mean pairwise ARI with the other methods (cell type annotations at the 75% HVG threshold). Each threshold (top "
    "10%, 25%, 50%, 75% and 100%) has its own symbol and shade. Each symbol is the median across the 21 benchmark "
    "slides, with its 95% bootstrap interval over slides (1,000 resamples). SpaNorm-pearson achieves the highest "
    "coherence, and SpaNorm-logpac the next highest from the 25% threshold on. Coherence rises with the HVG threshold "
    "for most methods. b. Mean one-versus-rest marker-gene AUROC for the same methods (shared row order) and "
    "thresholds. Each symbol is the median across the 16 of 21 benchmark slides on which the metric was computed, with "
    "its 95% bootstrap interval over slides. Open symbols are medians over fewer slides: 12 and 14 for SpaNorm-pearson "
    "at 10% and 25%. scTransform and SpaNorm-pearson attain the highest discriminability. The HVG "
    "threshold has little effect on marker AUROC. The per-slide values are provided as Source Data.")

CAPTION_S13_HEATMAP = (
    "a. Spatial coherence (fraction of each cell's k spatial nearest neighbours sharing its Leiden cluster label) for "
    "each normalization method (rows) across HVG thresholds (columns), averaged across the 21 public benchmark slides; "
    "values are printed in the cells. Rows are hierarchically clustered (Ward linkage on the mean coherence and AUROC "
    "per threshold; dendrogram at left, with merge heights on a logarithmic scale). The slide is the unit, with one "
    "value per slide, method and threshold; the per-slide values are given in the Source Data. SpaNorm-pearson "
    "achieves the highest coherence, and SpaNorm-logpac the next highest from the 25% threshold on. Coherence rises "
    "with the HVG threshold for most methods. b. Mean one-versus-rest marker-gene AUROC for the same methods (shared "
    "row order) and thresholds, averaged across the 16 of 21 benchmark slides on which the metric was computed. Cells "
    "marked with a dagger average fewer slides: 12 and 14 for SpaNorm-pearson at 10% and 25%. scTransform and "
    "SpaNorm-pearson attain the highest discriminability. The HVG threshold has little effect on marker AUROC. "
    "Together the panels show that both metrics vary more between normalization methods than between HVG thresholds. "
    "No test is made.")

CAPTION_S12 = (
    "Difference in clustering stability between HVG-selected and equally sized random gene sets (\u0394ARI = median "
    "ARI of the HVG set minus mean ARI of the random gene sets), shown per normalization layer (one panel per layer, "
    "plus a global panel pooling all layers). Within each panel, grouped bars give the mean \u0394ARI at each HVG "
    "threshold (top 10%, 25%, 50%, 75%), coloured by platform (CosMx, Xenium, MERSCOPE) in the upper row and by gene "
    "panel (280- to 325-plex, 500-plex, 1,000-plex, 5,000-plex, 6,000-plex, whole transcriptome) in the lower row. "
    "Xenium bars are hatched and MERSCOPE bars dotted, so that the platforms differ in more than colour. Error bars "
    "are the standard error of the mean across slides (10 CosMx, 7 Xenium and 4 MERSCOPE slides; 4, 3, 3, 3, 1 and "
    "7 slides per gene panel), and the dashed line marks \u0394ARI = 0. The slides of each gene panel are listed in "
    "Supplementary Tables 2 to 4; one slide carries the 6,000-plex panel, so its bars have no error bar. With CPM, "
    "the ARI is 1 for the HVG sets and for the random gene sets on every slide at the 25% to 75% thresholds, so the "
    "difference is 0 and no bar is drawn. In the panel pooling all layers, each slide contributes the mean over the "
    "layers. No test is made. Positive values would indicate that HVG selection outperforms random gene sets.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway-ratio", default=os.environ.get("BISTRO_PATHWAY_RATIO_DIR", ""))
    ap.add_argument("--panels", nargs="*", default=["S11", "S12", "S13", "PC1", "PS11", "PS13"])
    args = ap.parse_args()
    if "S11" in args.panels:
        supp11(out_dir("supp-figure11"))
    if "S12" in args.panels:
        supp12(out_dir("supp-figure12"))
    if "S13" in args.panels:
        supp13(out_dir("supp-figure13"))
    if "PC1" in args.panels:
        pc1_similarity(out_dir("supp-figure-pc1-similarity"))
    if "PS11" in args.panels and args.pathway_ratio:
        proposal_s11(out_dir("supp-figure11", "proposal"), args.pathway_ratio)
    if "PS13" in args.panels:
        proposal_s13(out_dir("supp-figure13", "proposal"))


if __name__ == "__main__":
    main()
