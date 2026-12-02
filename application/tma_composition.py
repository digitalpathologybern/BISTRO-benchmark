#!/usr/bin/env python
"""Cell-type composition, laterality and proximity of the in-house CRC TMA (colorectal cancer
tissue microarray), at patient level.

Draws the composition of every core, the proximity between cell types and Supplementary
Figures 16 and 17b of the manuscript from the pipeline the text names (SpaNorm-pearson,
InSituType annotation), with the patient as the statistical unit, and writes the Source
Data of every panel. The file names carry the panel letters of the script, which are not
those of the manuscript: figure5F is the composition of the cores (Figure 5g of the
manuscript) and figure5G the proximity between every pair of cell types (Figure 5i shows
three pairs, one point per patient); the per-patient proportions of Figure 5h are a subset
of supp_fig16A.

Design
  Cores      Cells whose origin is missing or a metastatic organ other than the liver are
             dropped, so that metastasis means liver metastasis. The composition panel
             (figure5F) shows every remaining core. The laterality analyses drop the
             normal cores and the patients who received pre-operative chemotherapy.
  Groups     Right colon, Left / Rectum (primary tumours; rectal tumours are grouped with
             the left-sided ones), Metastasis-R and Metastasis-L (liver metastases by the
             side of the patient's primary tumour).
  Summaries  Per core, p[c, t] = n[c, t] / n[c]. Per patient and tissue site,
             P[p, s, t] = sum of n[c, t] over the patient's cores at the site divided by the
             sum of n[c] (one value per patient; the mean of the per-core proportions is
             written beside it as a sensitivity column).
  Tests      Right colon against Left / Rectum: two-sided exact Mann-Whitney U on the
             per-patient values. Primary tumour against liver metastasis: exact Wilcoxon
             signed-rank test, paired within the patients with both sites. Benjamini-Hochberg
             across the cell types of the family, within each comparison. The smallest
             attainable p of each test (from its enumerated null distribution) is written
             beside every adjusted p. Metastasis-R against Metastasis-L: three against four
             patients, described without a test.
  Family     One rule decides which cell types are tested (--family, default
             presence_no_organ): a cell type enters a comparison when at least one of its
             cells is found in at least half of the cores of each of the two groups compared
             (--min-presence; the rule of the hierarchical sensitivity model,
             application/tma_glmm.R), and in the comparison of liver metastases with primary
             tumours hepatocytes and cholangiocytes are described as organ content and not
             tested. The adjusted p values of the other families (the same rule with the
             organ content counted, and every label of the analysed cells) are written beside
             the primary one, each with its family size.
  Proximity  squidpy spatial neighbours per FOV (20 nearest cells); per-cell neighbour
             fractions averaged per cell type within each core, then per patient and site,
             then per group; z-scored for display; no test.
  Markers    Mean of AGR2 and AREG per epithelial cell on the SpaNorm-pearson layer,
             averaged per patient over the primary-tumour cores; no test.
  Thresholds Everything at the HVG fractions of --fractions (the first one is the primary
             setting); the agreement between the annotations is written to
             threshold_agreement.csv.

Every table uses pseudonyms for patients and cores; no identifier of the TMA is written.

Example
  export BISTRO_TMA_RUN=...        # the run folder name, never recorded here
  export BISTRO_TMA_CLINICAL=...   # the per-core clinical table (cross-check of the join)
  python application/tma_composition.py --root /path/to/nextflow_output --out /path/to/output
"""

import argparse
import math
import os

import numpy as np
import pandas as pd

import tma_common as tc

EXPECTED_GROUPS = {  # patients, cores after quality control and the exclusion
    "Right colon": (7, 32),
    "Left / Rectum": (5, 36),
    "Metastasis-R": (3, 8),
    "Metastasis-L": (4, 12),
}
EXPECTED_PAIRED_PATIENTS = 7
N_NEIGHBOURS = 20
MIN_CELLS_PROXIMITY = 10      # group x cell type columns with fewer cells are not displayed
MARKER_GENES = ["AGR2", "AREG"]
SIGNATURE_GENES = ["RBP4", "NTS", "TFF2", "REG4", "TFF1", "SPINK4", "GPRC5A", "AGR2", "AREG", "TFF3", "AGR3", "MUC5AC"]
EPITHELIAL = "Epithelial/Tumor cells"
ORGAN_CONTENT = {"Hepatocytes", "Cholangiocytes"}   # liver parenchyma: content of the punch, not a tumour trait
FAMILY_RULES = {
    "presence_no_organ": "cell types found in at least {q:.0%} of the cores of each group compared; hepatocytes and "
                         "cholangiocytes (organ content) outside the family of the site comparison",
    "presence": "cell types found in at least {q:.0%} of the cores of each group compared",
    "all_labels": "every label of the analysed cells",
}


class DesignError(SystemExit):
    """The data do not hold the design the texts state (group sizes, pairs)."""


# ── Proportions ───────────────────────────────────────────────────────────────
def core_counts(cells, cores, celltypes):
    counts = pd.crosstab(cells["fov"], cells["label"]).reindex(index=cores.index, columns=celltypes, fill_value=0)
    if not (counts.sum(axis=1) == cores["n_cells"]).all():
        raise ValueError("per-core label counts do not add up to the cells of the core")
    return counts


def patient_site_table(counts, cores, celltypes):
    """Long table: one row per patient, site and cell type (laterality cores only)."""
    lat = cores[cores["in_laterality"]]
    rows = []
    for (patient, site, group), sub in lat.groupby(["patient_id", "site", "group"], sort=True):
        c = counts.loc[sub.index]
        total = c.sum(axis=1)
        pooled = c.sum(axis=0) / total.sum()
        mean_cores = c.div(total, axis=0).mean(axis=0)
        for t in celltypes:
            rows.append({
                "patient": patient, "site": site, "group": group,
                "primary_side": sub["primary_side"].iloc[0],
                "rectal_primary": bool(sub["primary_origin"].iloc[0] == "Rectum"),
                "cell_type": t, "n_cores": len(sub), "n_cells": int(total.sum()),
                "n_cells_type": int(c[t].sum()),
                "proportion_pooled": float(pooled[t]),
                "proportion_mean_of_cores": float(mean_cores[t]),
            })
    return pd.DataFrame(rows)


# ── Tests ─────────────────────────────────────────────────────────────────────
def direction(diff, higher, lower):
    if diff > 0:
        return f"higher in {higher}"
    if diff < 0:
        return f"higher in {lower}"
    return "no difference of medians"


def core_presence(counts, cores):
    """Per group of cores, the fraction of the cores with at least one cell of each type
    (laterality cores only). Groups: the four laterality groups, and the two sites."""
    lat = cores[cores["in_laterality"]]
    pres = {g: (counts.loc[lat.index[lat["group"] == g]] > 0).mean(axis=0) for g in tc.GROUP_ORDER}
    for site in ("Primary tumour", "Liver metastasis"):
        pres[site] = (counts.loc[lat.index[lat["site"] == site]] > 0).mean(axis=0)
    return pres


def _families(block, family, organ_content_applies):
    """Benjamini-Hochberg within each candidate family; the family of --family fills p_adjusted_bh."""
    tested = block["p_exact"].notna()
    organ = block["organ_content"] if organ_content_applies else pd.Series(False, index=block.index)
    masks = {"all_labels": tested, "presence_rule": tested & block["meets_presence_rule"]}
    if organ_content_applies:
        masks["all_labels_without_organ_content"] = tested & ~organ
        masks["presence_rule_without_organ_content"] = tested & block["meets_presence_rule"] & ~organ
    primary = {"all_labels": masks["all_labels"], "presence": masks["presence_rule"],
               "presence_no_organ": masks.get("presence_rule_without_organ_content", masks["presence_rule"])}[family]
    block["in_family"] = primary
    block["p_adjusted_bh"] = tc.bh_adjust(block["p_exact"].where(primary))
    block["n_cell_types_in_family"] = int(primary.sum())
    for name, mask in masks.items():
        block[f"p_adjusted_bh_{name}"] = tc.bh_adjust(block["p_exact"].where(mask))
        block[f"n_cell_types_{name}"] = int(mask.sum())
    return block


def laterality_table(pp, test_types, value, pres, family, min_presence):
    """Right colon against Left / Rectum (tested) and Metastasis-R against Metastasis-L (described)."""
    from scipy.stats import mannwhitneyu
    rows = []
    for comparison, a, b, tested in (
            ("Primary tumours: Right colon vs Left / Rectum", "Right colon", "Left / Rectum", True),
            ("Liver metastases: Metastasis-R vs Metastasis-L", "Metastasis-R", "Metastasis-L", False)):
        block = []
        for t in test_types:
            sub = pp[pp["cell_type"] == t]
            x = sub.loc[sub["group"] == a, value].to_numpy()
            y = sub.loc[sub["group"] == b, value].to_numpy()
            y_alt = sub.loc[(sub["group"] == b) & (~sub["rectal_primary"]), value].to_numpy()
            diff = float(np.median(x) - np.median(y))
            res = tc.rank_sum_exact(x, y)
            row = {"comparison": comparison, "summary": value, "cell_type": t,
                   "group_a": a, "group_b": b, "n_a": len(x), "n_b": len(y),
                   "median_a": float(np.median(x)), "median_b": float(np.median(y)),
                   "difference_of_medians": diff, "direction": direction(diff, a, b),
                   "min_a": float(x.min()), "max_a": float(x.max()),
                   "min_b": float(y.min()), "max_b": float(y.max()),
                   "tested": tested, "test": "two-sided exact Mann-Whitney U" if tested else "none (description only)",
                   "U": np.nan, "p_exact": np.nan, "p_scipy_exact": np.nan, "ties": res["ties"],
                   "min_attainable_p": res["floor"], "min_attainable_p_without_ties": res["floor_no_ties"],
                   "presence_a": float(pres[a][t]), "presence_b": float(pres[b][t]),
                   "meets_presence_rule": bool(pres[a][t] >= min_presence and pres[b][t] >= min_presence),
                   "organ_content": False,
                   "n_b_rectum_apart": len(y_alt),
                   "median_b_rectum_apart": float(np.median(y_alt)),
                   "difference_of_medians_rectum_apart": float(np.median(x) - np.median(y_alt)),
                   "p_exact_rectum_apart": np.nan,
                   "min_attainable_p_rectum_apart": tc.rank_sum_exact(x, y_alt)["floor"]}
            if tested:
                row.update(U=res["U"], p_exact=res["p"])
                row["p_scipy_exact"] = float(mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue)
                if not res["ties"] and not np.isclose(res["p"], row["p_scipy_exact"]):
                    raise RuntimeError(f"exact rank-sum p differs from scipy for {t}")
                row["p_exact_rectum_apart"] = tc.rank_sum_exact(x, y_alt)["p"]
            block.append(row)
        block = _families(pd.DataFrame(block), family, organ_content_applies=False)
        block["p_adjusted_bh_rectum_apart"] = tc.bh_adjust(block["p_exact_rectum_apart"].where(block["in_family"]))
        block["family_rule"] = FAMILY_RULES[family].format(q=min_presence) if tested else "none (no test)"
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def site_table(pp, test_types, value, pres, family, min_presence):
    """Primary tumour against liver metastasis, paired within the patients with both sites."""
    from scipy.stats import wilcoxon
    wide = pp.pivot_table(index=["patient", "cell_type"], columns="site", values=value).reset_index()
    wide = wide.dropna(subset=["Primary tumour", "Liver metastasis"])
    rows = []
    for t in test_types:
        sub = wide[wide["cell_type"] == t]
        prim = sub["Primary tumour"].to_numpy()
        met = sub["Liver metastasis"].to_numpy()
        d = met - prim
        res = tc.signed_rank_exact(d)
        p_scipy = np.nan
        if res["n_nonzero"] == len(d) and not res["ties"] and len(d) > 0:
            p_scipy = float(wilcoxon(met, prim, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
            if not np.isclose(res["p"], p_scipy):
                raise RuntimeError(f"exact signed-rank p differs from scipy for {t}")
        med = float(np.median(d))
        diff_medians = float(np.median(met) - np.median(prim))
        rows.append({"comparison": "Liver metastasis vs primary tumour (paired within patients)",
                     "summary": value, "cell_type": t, "n_pairs": res["n_pairs"], "n_nonzero_differences": res["n_nonzero"],
                     "median_primary": float(np.median(prim)), "median_metastasis": float(np.median(met)),
                     "median_paired_difference": med,
                     # the direction of the paired test: the sign of the median within-patient difference
                     "direction": direction(med, "liver metastases", "primary tumours"),
                     "difference_of_medians": diff_medians,
                     "direction_of_difference_of_medians": direction(diff_medians, "liver metastases", "primary tumours"),
                     "directions_agree": bool(np.sign(med) == np.sign(diff_medians)),
                     "n_patients_higher_in_metastasis": int((d > 0).sum()),
                     "n_patients_higher_in_primary": int((d < 0).sum()),
                     "test": "two-sided exact Wilcoxon signed-rank", "W_plus": res["W_plus"],
                     "p_exact": res["p"], "p_scipy_exact": p_scipy, "ties": res["ties"],
                     "min_attainable_p": res["floor"], "min_attainable_p_without_zeros": res["floor_no_zeros"],
                     "presence_primary": float(pres["Primary tumour"][t]),
                     "presence_metastasis": float(pres["Liver metastasis"][t]),
                     "meets_presence_rule": bool(pres["Primary tumour"][t] >= min_presence
                                                 and pres["Liver metastasis"][t] >= min_presence),
                     "organ_content": t in ORGAN_CONTENT,
                     "note": "organ content of the liver punch" if t in ORGAN_CONTENT else ""})
    out = _families(pd.DataFrame(rows), family, organ_content_applies=True)
    out["family_rule"] = FAMILY_RULES[family].format(q=min_presence)
    return out


# ── Proximity ─────────────────────────────────────────────────────────────────
def neighbour_fractions(cells, celltypes):
    """Per cell, the fraction of its 20 spatial neighbours of each type (graph built per FOV)."""
    import anndata as ad
    import squidpy as sq
    out = np.zeros((len(cells), len(celltypes)), dtype=np.float32)
    pos = {f: np.flatnonzero(cells["fov"].to_numpy() == f) for f in sorted(cells["fov"].unique())}
    onehot = pd.get_dummies(cells["label"]).reindex(columns=celltypes, fill_value=0).to_numpy(dtype=np.float32)
    for f, idx in pos.items():
        if len(idx) <= N_NEIGHBOURS:
            raise ValueError("a core has too few cells for the neighbour graph")
        a = ad.AnnData(X=np.zeros((len(idx), 1), dtype=np.float32))
        a.obsm["spatial"] = cells.iloc[idx][["x_global_um", "y_global_um"]].to_numpy(dtype=float)
        sq.gr.spatial_neighbors(a, coord_type="generic", spatial_key="spatial", n_neighs=N_NEIGHBOURS)
        conn = a.obsp["spatial_connectivities"]
        counts = conn.dot(onehot[idx])
        tot = counts.sum(axis=1, keepdims=True)
        tot[tot == 0] = 1
        out[idx] = counts / tot
    return pd.DataFrame(out, index=cells.index, columns=celltypes)


def proximity_tables(cells, cores, celltypes):
    """Neighbour fractions averaged per centre cell type within each core, then per patient and
    site, then per group (laterality cores only)."""
    lat = cores[cores["in_laterality"]]
    sub = cells[cells["fov"].isin(lat.index)]
    frac = neighbour_fractions(sub, celltypes)
    frac["centre_type"] = sub["label"].to_numpy()
    frac["fov"] = sub["fov"].to_numpy()
    per_core = frac.groupby(["fov", "centre_type"])[celltypes].mean()
    per_core["n_cells"] = frac.groupby(["fov", "centre_type"]).size()
    per_core = per_core.reset_index()
    for c in ("core_id", "patient_id", "site", "group"):
        per_core[c] = per_core["fov"].map(lat[c])
    per_patient = per_core.groupby(["patient_id", "site", "group", "centre_type"])[celltypes].mean()
    agg = per_core.groupby(["patient_id", "site", "group", "centre_type"]).agg(n_cores=("fov", "size"), n_cells=("n_cells", "sum"))
    per_patient = per_patient.join(agg).reset_index()
    per_group = per_patient.groupby(["group", "centre_type"])[celltypes].mean()
    agg = per_patient.groupby(["group", "centre_type"]).agg(n_patients=("patient_id", "size"), n_cores=("n_cores", "sum"), n_cells=("n_cells", "sum"))
    per_group = per_group.join(agg).reset_index()
    return per_core, per_patient, per_group


def proximity_zscores(per_group, celltypes):
    """Rows: neighbour type; columns: group x centre type; z-scored along each row, clipped to [-3, 3]."""
    keep = per_group[per_group["n_cells"] >= MIN_CELLS_PROXIMITY].copy()
    keep["group"] = pd.Categorical(keep["group"], categories=tc.GROUP_ORDER, ordered=True)
    keep = keep.sort_values(["group", "centre_type"])
    mat = keep.set_index(["group", "centre_type"])[celltypes].T
    z = mat.apply(lambda row: (row - row.mean()) / row.std(), axis=1).fillna(0).clip(-3, 3)
    return mat, z


# ── Markers ───────────────────────────────────────────────────────────────────
def load_markers(run_dir, counts_layer, log):
    path = tc.find_one(run_dir, "norm", f"*_filtered_filtered_counts_{counts_layer}.csv")
    header = list(pd.read_csv(path, nrows=0).columns)
    present = [g for g in SIGNATURE_GENES if g in header]
    log(f"signature genes present in the {counts_layer} layer: {present} of {len(SIGNATURE_GENES)}")
    missing = [g for g in MARKER_GENES if g not in header]
    if missing:
        raise ValueError(f"marker genes missing from the layer: {missing}")
    expr = pd.read_csv(path, usecols=[header[0]] + MARKER_GENES, index_col=0)
    expr.index = expr.index.astype(str)
    return expr, path, present


def marker_table(cells, cores, expr, extra, total_counts):
    """Per patient, the mean over the epithelial cells of the primary-tumour cores of the
    two-gene mean. expr is the layer the text names; extra holds other layers (sensitivity
    columns); the raw counts also give a pseudobulk value per 10,000 transcripts."""
    lat = cores[cores["in_laterality"] & (cores["site"] == "Primary tumour")]
    sub = cells[(cells["fov"].isin(lat.index)) & (cells["label"] == EPITHELIAL)].copy()
    sub = sub.join(expr[MARKER_GENES], how="left")
    if sub[MARKER_GENES].isna().any().any():
        raise ValueError("cells without expression values in the normalized layer")
    sub["score"] = sub[MARKER_GENES].mean(axis=1)
    sub["patient_id"] = sub["fov"].map(lat["patient_id"])
    sub["group"] = sub["fov"].map(lat["group"])
    per_core = sub.groupby(["patient_id", "group", "fov"])["score"].mean().reset_index()
    out = sub.groupby(["patient_id", "group"]).agg(
        n_epithelial_cells=("score", "size"), n_cores=("fov", "nunique"),
        score_mean=("score", "mean"), score_median=("score", "median"),
        **{f"{g}_mean": (g, "mean") for g in MARKER_GENES}).reset_index()
    out = out.merge(per_core.groupby("patient_id")["score"].mean().rename("score_mean_of_core_means"), on="patient_id")
    for layer, table in extra.items():
        val = table.loc[sub.index, MARKER_GENES]
        out = out.merge(val.mean(axis=1).groupby(sub["patient_id"]).mean().rename(f"score_mean_{layer}"), on="patient_id")
        if layer == "none":
            total = total_counts.loc[sub.index].groupby(sub["patient_id"]).sum()
            pb = 1e4 * val.sum(axis=1).groupby(sub["patient_id"]).sum() / total
            out = out.merge(pb.rename("pseudobulk_AGR2_AREG_per_10k_transcripts"), on="patient_id")
    return out.rename(columns={"patient_id": "patient"})


# ── Figures ───────────────────────────────────────────────────────────────────
def figure_5f(counts, cores, celltypes, out_dir, log):
    """Per-core stacked composition with the cell count on top and the annotation tracks below."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
    order = {"Metastasis": 0, "Normal": 1, "Primary tumor": 2}
    meta = cores.assign(_loc=cores["location"].map(order)).sort_values(["_loc", "patient_id", "core_id"])
    frac = counts.loc[meta.index].div(counts.loc[meta.index].sum(axis=1), axis=0)
    n = len(meta)
    x = np.arange(n)

    # Location and Origin use disjoint hues of the Okabe-Ito set (a colour means one category in the panel)
    location_palette = {"Primary tumor": "#CC79A7", "Metastasis": "#009E73", "Normal": "#000000"}
    location_names = {"Primary tumor": "Primary tumour"}
    origin_palette = {"Right": "#0072B2", "Left (Descending)": "#D55E00", "Rectum": "#F0E442", "Liver": "#999999"}
    base = ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677",
            "#882255", "#AA4499", "#DDDDDD", "#000000", "#E69F00", "#56B4E9"]
    patients = sorted(meta["patient_id"].unique())
    patient_palette = {p: base[i % len(base)] for i, p in enumerate(patients)}
    tracks = [("location", "Location", location_palette), ("patient_id", "Patient", patient_palette),
              ("origin", "Origin", origin_palette)]

    with plt.rc_context(tc.NATURE_RC):
        fig = plt.figure(figsize=(7.08, 3.6))
        gs = GridSpec(2 + len(tracks), 1, height_ratios=[0.7, 4] + [0.22] * len(tracks), hspace=0.06, figure=fig)
        ax_n = fig.add_subplot(gs[0])
        ax_n.bar(x, meta["n_cells"].to_numpy(), width=0.9, color="#333333", edgecolor="none")
        ax_n.set_xlim(-0.5, n - 0.5)
        ax_n.set_ylabel("n (cells)")
        ax_n.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax_n.spines[s].set_visible(False)

        ax = fig.add_subplot(gs[1])
        bottom = np.zeros(n)
        for t in celltypes:
            vals = frac[t].to_numpy()
            ax.bar(x, vals, bottom=bottom, width=0.9, color=tc.CELLTYPE_COLORS.get(t, "#EEEEEE"), edgecolor="none", linewidth=0)
            bottom += vals
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Cell type fraction")
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        locs = meta["location"].to_numpy()
        breaks = [i - 0.5 for i in range(1, n) if locs[i] != locs[i - 1]]
        for b in breaks:
            ax.axvline(b, color="black", linewidth=1.0, zorder=5)
            ax_n.axvline(b, color="black", linewidth=1.0, zorder=5)

        for k, (col, label, palette) in enumerate(tracks):
            axt = fig.add_subplot(gs[2 + k])
            for i, v in enumerate(meta[col].to_numpy()):
                axt.add_patch(plt.Rectangle((i - 0.45, 0), 0.9, 1, color=palette.get(v, "#cccccc"), lw=0))
            axt.set_xlim(-0.5, n - 0.5)
            axt.set_ylim(0, 1)
            axt.set_xticks([])
            axt.set_yticks([0.5])
            axt.set_yticklabels([label], fontsize=6)
            axt.tick_params(left=False, bottom=False)
            for s in axt.spines.values():
                s.set_visible(False)
            for b in breaks:
                axt.axvline(b, color="black", linewidth=1.0, zorder=5)

        handles = [mpatches.Patch(color=tc.CELLTYPE_COLORS.get(t, "#EEEEEE"), label=t) for t in celltypes]
        ax_n.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.05), ncol=6, frameon=False,
                    fontsize=6, handlelength=1.0, columnspacing=1.0)
        y0 = 0.92
        for col, label, palette in tracks:
            keys = [k for k in palette if k in set(meta[col])]
            hs = [mpatches.Patch(color=palette[k], label=location_names.get(k, str(k))) for k in keys]
            ncol = 2 if len(hs) > 6 else 1
            leg = fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.915, y0), frameon=False, fontsize=5.5,
                             title=label, title_fontsize=6, ncol=ncol, handlelength=0.9, columnspacing=0.6,
                             labelspacing=0.25, alignment="left")
            fig.add_artist(leg)
            y0 -= 0.07 + 0.033 * math.ceil(len(hs) / ncol)
        tc.save_figure(fig, out_dir, "figure5F", log)
        plt.close(fig)

    src = meta[["core_id", "patient_id", "location", "origin", "group", "in_laterality", "n_cells"]].rename(
        columns={"core_id": "core", "patient_id": "patient"}).reset_index(drop=True)
    src.insert(0, "position", np.arange(1, n + 1))
    for t in celltypes:
        src[f"fraction {t}"] = frac[t].to_numpy()
    return src


def figure_5g(z, out_dir, log):
    """Heatmap of z-scored proximity, groups along the columns."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
    col_group = [g for g, _ in z.columns]
    col_type = [t for _, t in z.columns]
    rows = list(z.index)
    n_rows, n_cols = len(rows), len(col_group)
    groups = [g for g in tc.GROUP_ORDER if g in set(col_group)]
    with plt.rc_context(tc.NATURE_RC):
        fig = plt.figure(figsize=(5.2, 2.9))
        gs = GridSpec(3, 2, width_ratios=[0.02 * n_cols, n_cols], height_ratios=[0.5, 0.5, n_rows],
                      wspace=0.01, hspace=0.03, figure=fig)
        breaks = [j - 0.5 for j in range(1, n_cols) if col_group[j] != col_group[j - 1]]

        def bar(ax, values, palette, label):
            for j, v in enumerate(values):
                ax.add_patch(plt.Rectangle((j - 0.45, 0), 0.9, 1, color=palette.get(v, "#cccccc"), lw=0))
            for b in breaks:
                ax.axvline(b, color="black", linewidth=0.8, zorder=5)
            ax.set_xlim(-0.5, n_cols - 0.5)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([0.5])
            ax.set_yticklabels([label], fontsize=6)
            ax.tick_params(left=False, bottom=False)
            for s in ax.spines.values():
                s.set_visible(False)

        bar(fig.add_subplot(gs[0, 1]), col_group, tc.GROUP_COLORS, "Origin")
        bar(fig.add_subplot(gs[1, 1]), col_type, tc.CELLTYPE_COLORS, "Cell type")
        ax_left = fig.add_subplot(gs[2, 0])
        for i, t in enumerate(rows):
            ax_left.add_patch(plt.Rectangle((0, i - 0.45), 1, 0.9, color=tc.CELLTYPE_COLORS.get(t, "#cccccc"), lw=0))
        ax_left.set_ylim(n_rows - 0.5, -0.5)
        ax_left.set_xlim(0, 1)
        ax_left.set_xticks([])
        ax_left.set_yticks(range(n_rows))
        ax_left.set_yticklabels(rows, fontsize=6)
        ax_left.tick_params(left=False, bottom=False, pad=1)
        for s in ax_left.spines.values():
            s.set_visible(False)
        ax = fig.add_subplot(gs[2, 1])
        im = ax.imshow(z.to_numpy(), cmap="RdBu_r", aspect="auto", interpolation="none", vmin=-3, vmax=3)
        for b in breaks:
            ax.axvline(b, color="black", linewidth=0.8, zorder=5)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        # group names under the heatmap
        for g in groups:
            js = [j for j, v in enumerate(col_group) if v == g]
            ax.text(np.mean(js), n_rows - 0.5 + 0.35, g, ha="center", va="top", fontsize=6)
        cax = fig.add_axes([0.925, 0.28, 0.012, 0.32])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Proximity (z-score)", fontsize=6)
        cb.outline.set_linewidth(0.5)
        cb.ax.tick_params(labelsize=5.5, width=0.5, length=2)
        shown = [t for t in tc.CELLTYPE_COLORS if t in set(rows) | set(col_type)]
        fig.legend(handles=[mpatches.Patch(color=tc.CELLTYPE_COLORS[t], label=t) for t in shown], loc="upper center",
                   bbox_to_anchor=(0.5, 0.06), frameon=False, fontsize=5.5, ncol=4, handlelength=0.9,
                   columnspacing=0.8, title="Cell type (rows: neighbouring type; columns: type of the cell)",
                   title_fontsize=6)
        tc.save_figure(fig, out_dir, "figure5G", log)
        plt.close(fig)


def _points(ax, pos, values, color, rng, size, alpha, zorder, edge=None, width=0.16):
    jitter = rng.uniform(-width, width, len(values))
    ax.scatter(pos + jitter, values, s=size, color=color, alpha=alpha, zorder=zorder,
               edgecolors=edge if edge else "none", linewidths=0.4 if edge else 0)


def _group_marks(ax, pos, values, color):
    """A box for five or more patients, a median bar otherwise."""
    if len(values) >= 5:
        bp = ax.boxplot([values], positions=[pos], widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", linewidth=0.9), whiskerprops=dict(linewidth=0.6),
                        capprops=dict(linewidth=0.6), boxprops=dict(linewidth=0.6))
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
    elif len(values):
        ax.plot([pos - 0.3, pos + 0.3], [np.median(values)] * 2, color="black", linewidth=0.9, zorder=4)


def _fmt_p(p):
    if np.isnan(p):
        return "n/a"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def _bracket_label(row):
    """Adjusted p with the smallest attainable p of the row, or why the cell type is not tested."""
    if bool(row["in_family"]):
        return f"{_fmt_p(row['p_adjusted_bh'])} ({row['min_attainable_p']:.4f})"
    if bool(row["organ_content"]):
        return "organ content"
    return "not tested (rare)"


def figure_16(pp, core_long, lat, site, celltypes, sizes, seed, out_dir, log, value="proportion_pooled"):
    """Panel A: primary tumours by laterality and liver metastases. Panel B: liver metastases
    by the laterality of the primary tumour. One point per patient; cores as small points."""
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines
    types = [t for t in celltypes if t != "undefined"]
    lat_p = lat[(lat["summary"] == value) & (lat["tested"])].set_index("cell_type")
    site_p = site[site["summary"] == value].set_index("cell_type")
    n_pairs = int(site_p["n_pairs"].iloc[0])
    met_patients = sizes["Metastasis-R"][0] + sizes["Metastasis-L"][0]
    met_cores = sizes["Metastasis-R"][1] + sizes["Metastasis-L"][1]
    panels = {
        "A": {"groups": [("Right colon", ["Right colon"], "Right colon"),
                         ("Left / Rectum", ["Left / Rectum"], "Left / Rectum"),
                         ("Liver metastasis", ["Metastasis-R", "Metastasis-L"], "Metastasis")],
              "labels": [f"Right colon ({sizes['Right colon'][0]} patients, {sizes['Right colon'][1]} cores)",
                         f"Left / Rectum ({sizes['Left / Rectum'][0]} patients, {sizes['Left / Rectum'][1]} cores)",
                         f"Liver metastasis ({met_patients} patients, {met_cores} cores)"]},
        "B": {"groups": [("Metastasis-R", ["Metastasis-R"], "Metastasis-R"),
                         ("Metastasis-L", ["Metastasis-L"], "Metastasis-L")],
              "labels": [f"Metastasis-R ({sizes['Metastasis-R'][0]} patients, {sizes['Metastasis-R'][1]} cores)",
                         f"Metastasis-L ({sizes['Metastasis-L'][0]} patients, {sizes['Metastasis-L'][1]} cores)"]},
        # Extra panel: the four groups side by side.
        "B_four_groups": {"groups": [(g, [g], g) for g in tc.GROUP_ORDER],
                          "labels": [f"{g} ({sizes[g][0]} patients, {sizes[g][1]} cores)" for g in tc.GROUP_ORDER]},
    }
    ncol = 4
    nrow = math.ceil((len(types) + 1) / ncol)
    for name, spec in panels.items():
        rng = np.random.default_rng(seed)
        with plt.rc_context(tc.NATURE_RC):
            fig, axes = plt.subplots(nrow, ncol, figsize=(7.08, 1.75 * nrow + 0.2), squeeze=False)
            flat = axes.ravel()
            for k, t in enumerate(types):
                ax = flat[k]
                ymax = 0.0
                for i, (label, members, colour_key) in enumerate(spec["groups"]):
                    colour = tc.GROUP_COLORS[colour_key]
                    cv = 100 * core_long.loc[(core_long["cell_type"] == t) & (core_long["group"].isin(members)), "proportion"].to_numpy()
                    pv = 100 * pp.loc[(pp["cell_type"] == t) & (pp["group"].isin(members)), value].to_numpy()
                    _points(ax, i, cv, colour, rng, size=4, alpha=0.55, zorder=1, width=0.26)
                    _group_marks(ax, i, pv, colour)
                    _points(ax, i, pv, colour, rng, size=16, alpha=1.0, zorder=5, edge="black", width=0.12)
                    ymax = max([ymax] + list(cv) + list(pv))
                ymax = ymax if ymax > 0 else 1.0
                if name == "A":
                    y1, y2 = ymax * 1.08, ymax * 1.30
                    ax.plot([0, 0, 1, 1], [y1 - ymax * 0.02, y1, y1, y1 - ymax * 0.02], color="black", linewidth=0.5)
                    ax.text(0.5, y1 + ymax * 0.01, _bracket_label(lat_p.loc[t]), ha="center", va="bottom", fontsize=5)
                    ax.plot([0.5, 0.5, 2, 2], [y2 - ymax * 0.02, y2, y2, y2 - ymax * 0.02], color="black", linewidth=0.5, linestyle=(0, (3, 1.5)))
                    ax.text(1.25, y2 + ymax * 0.01, _bracket_label(site_p.loc[t]), ha="center", va="bottom", fontsize=5)
                    ax.set_ylim(-0.03 * ymax, ymax * 1.50)
                else:
                    ax.set_ylim(-0.03 * ymax, ymax * 1.10)
                ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= min(100.0, ymax * 1.05)])
                ax.set_xlim(-0.6, len(spec["groups"]) - 0.4)
                ax.set_xticks(range(len(spec["groups"])))
                ax.set_xticklabels([g[0] for g in spec["groups"]], rotation=30, ha="right", fontsize=6)
                ax.set_title(t, fontsize=7, fontweight="bold", pad=3)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                if k % ncol == 0:
                    ax.set_ylabel("Cells (%)")
            for ax in flat[len(types):]:
                ax.axis("off")
            key = flat[len(types)]
            handles = [mlines.Line2D([], [], marker="o", linestyle="none", markersize=4.5, markerfacecolor=tc.GROUP_COLORS[g[2]],
                                     markeredgecolor="black", markeredgewidth=0.4, label=lab)
                       for g, lab in zip(spec["groups"], spec["labels"])]
            handles.append(mlines.Line2D([], [], marker="o", linestyle="none", markersize=2, markerfacecolor="#777777",
                                         markeredgecolor="none", alpha=0.5, label="single core"))
            note = ("Large points: one per patient (pooled over the patient's cores).\n"
                    "Boxes: median and quartiles of the patients.")
            if name == "A":
                note += ("\nSolid bracket: Right colon vs Left / Rectum,\nexact Mann-Whitney U."
                         f"\nDashed bracket: primary tumour vs liver metastasis,\nexact Wilcoxon signed-rank, {n_pairs} paired patients."
                         "\nLabels: BH-adjusted p (smallest attainable p);"
                         f"\nfamilies of {int(lat_p['n_cell_types_in_family'].iloc[0])} (solid) and "
                         f"{int(site_p['n_cell_types_in_family'].iloc[0])} (dashed) cell types.")
            else:
                f = 2.0 / math.comb(sizes["Metastasis-R"][0] + sizes["Metastasis-L"][0], sizes["Metastasis-R"][0])
                note = ("Large points: one per patient (pooled over the patient's cores).\n"
                        + ("Bars: median of the patients.\n" if name == "B" else "Boxes (five or more patients) or bars: median of the patients.\n")
                        + f"Metastasis-R vs Metastasis-L: no test, {sizes['Metastasis-R'][0]} against {sizes['Metastasis-L'][0]} patients\n(smallest attainable p {f:.4f}).")
            key.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.05, 1.0), frameon=False, fontsize=6,
                       handletextpad=0.4, labelspacing=0.5)
            key.text(-0.02, {"A": 0.38, "B": 0.45}.get(name, 0.24), note, transform=key.transAxes, fontsize=5.5, va="top", ha="left", linespacing=1.35)
            fig.subplots_adjust(hspace=0.75, wspace=0.42)
            tc.save_figure(fig, out_dir, f"supp_fig16{name}", log)
            plt.close(fig)
        # Source Data: every point of the panel (one row per patient or core, group and cell type)
        src = []
        for label, members, _ in spec["groups"]:
            pat = pp.loc[pp["group"].isin(members) & pp["cell_type"].isin(types), ["patient", "group", "cell_type", "n_cores", "n_cells", value]]
            src.append(pat.rename(columns={value: "proportion"}).assign(panel_group=label, point="patient", core=""))
            cor = core_long.loc[core_long["group"].isin(members) & core_long["cell_type"].isin(types),
                                ["core", "patient", "group", "cell_type", "n_cells", "proportion"]]
            src.append(cor.assign(panel_group=label, point="core", n_cores=1))
        src = pd.concat(src, ignore_index=True)
        src["percent"] = 100 * src["proportion"]
        src[["panel_group", "point", "patient", "core", "group", "cell_type", "n_cores", "n_cells", "proportion", "percent"]].sort_values(
            ["cell_type", "panel_group", "point", "patient", "core"]).to_csv(
            os.path.join(out_dir, f"supp_fig16{name}_source_data.csv"), index=False)


def figure_17b(markers, seed, out_dir, log):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    order = ["Right colon", "Left / Rectum"]
    with plt.rc_context(tc.NATURE_RC):
        fig, ax = plt.subplots(figsize=(2.4, 2.6))
        labels = []
        for i, g in enumerate(order):
            v = markers.loc[markers["group"] == g, "score_mean"].to_numpy()
            _group_marks(ax, i, v, tc.GROUP_COLORS[g])
            _points(ax, i, v, tc.GROUP_COLORS[g], rng, size=18, alpha=1.0, zorder=5, edge="black", width=0.12)
            labels.append(f"{g}\n({len(v)} patients)")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel("Mean AGR2 and AREG expression\n(SpaNorm Pearson residuals)")
        ax.set_xlabel("Primary tumour laterality")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        tc.save_figure(fig, out_dir, "supp_fig17B", log)
        plt.close(fig)


# ── One threshold ─────────────────────────────────────────────────────────────
def analyse(fraction, args, run_dir, run_name, meta, cores, expr, extra, log):
    out = os.path.join(args.out, f"hvg_{fraction}")
    os.makedirs(out, exist_ok=True)
    labels, ann_path = tc.load_annotation(run_dir, fraction, args.layer)
    if set(labels.index) != set(meta.index):
        raise ValueError("the cell index of the annotation file differs from cell_id of the metadata")
    log(f"[{fraction}] annotation: {len(labels)} cells, index identical to cell_id of the metadata; "
        f"labels: {labels.value_counts().to_dict()}")
    cells = meta.loc[meta["fov"].isin(cores.index), ["fov", "x_global_um", "y_global_um"]].copy()
    cells["label"] = labels.reindex(cells.index)
    # the labels of the analysed cores (a label found only in cores that are dropped is not a category here)
    celltypes = sorted(cells["label"].unique())
    in_lat = cells["fov"].isin(cores.index[cores["in_laterality"]])
    test_types = [t for t in sorted(cells.loc[in_lat, "label"].unique()) if t != "undefined"]
    log(f"[{fraction}] labels of the analysed cores: {len(celltypes)}; candidate cell types of the tests: {len(test_types)}")

    counts = core_counts(cells, cores, celltypes)
    wide = cores[["core_id", "patient_id", "location", "site", "group", "primary_side", "in_laterality", "n_cells"]].rename(
        columns={"core_id": "core", "patient_id": "patient"}).join(counts.add_prefix("n ")).reset_index(drop=True)
    wide["rectal_primary"] = (cores["primary_origin"] == "Rectum").to_numpy()
    wide.sort_values(["patient", "core"]).to_csv(os.path.join(out, "per_core_counts.csv"), index=False)
    core_long = counts.stack().rename("n_cells_type").reset_index().rename(columns={"label": "cell_type", "level_1": "cell_type"})
    for c in ("core_id", "patient_id", "location", "site", "group", "in_laterality", "n_cells"):
        core_long[c] = core_long["fov"].map(cores[c])
    core_long["proportion"] = core_long["n_cells_type"] / core_long["n_cells"]
    core_long = core_long.drop(columns="fov").rename(columns={"core_id": "core", "patient_id": "patient"})
    core_long = core_long[["core", "patient", "location", "site", "group", "in_laterality", "cell_type", "n_cells", "n_cells_type", "proportion"]]
    core_long.sort_values(["patient", "core", "cell_type"]).to_csv(os.path.join(out, "per_core_proportions.csv"), index=False)

    pp = patient_site_table(counts, cores, celltypes)
    pp.to_csv(os.path.join(out, "per_patient_proportions.csv"), index=False)
    pres = core_presence(counts, cores)
    summaries = ("proportion_pooled", "proportion_mean_of_cores")
    lat = pd.concat([laterality_table(pp, test_types, v, pres, args.family, args.min_presence) for v in summaries], ignore_index=True)
    lat.to_csv(os.path.join(out, "laterality_tests.csv"), index=False)
    site = pd.concat([site_table(pp, test_types, v, pres, args.family, args.min_presence) for v in summaries], ignore_index=True)
    site.to_csv(os.path.join(out, "site_tests.csv"), index=False)
    main_lat = lat[(lat["summary"] == "proportion_pooled") & lat["tested"]]
    main_site = site[site["summary"] == "proportion_pooled"]
    for name, tab, n in (("laterality (primary tumours", main_lat, f"{int(main_lat['n_a'].iloc[0])} vs {int(main_lat['n_b'].iloc[0])} patients"),
                         ("site (paired", main_site, f"{int(main_site['n_pairs'].iloc[0])} patients")):
        fam = tab[tab["in_family"]]
        log(f"[{fraction}] {name}, {n}): family of {len(fam)} cell types ({args.family}); outside it: "
            f"{tab.loc[~tab['in_family'], 'cell_type'].tolist()}; smallest adjusted p {fam['p_adjusted_bh'].min():.4f}; "
            f"cell types with adjusted p < 0.05: {fam.loc[fam['p_adjusted_bh'] < 0.05, 'cell_type'].tolist()}; "
            f"smallest adjusted p in the other families: all labels {tab['p_adjusted_bh_all_labels'].min():.4f} "
            f"({int(tab['n_cell_types_all_labels'].iloc[0])} types), presence rule {tab['p_adjusted_bh_presence_rule'].min():.4f} "
            f"({int(tab['n_cell_types_presence_rule'].iloc[0])} types)")

    sizes = {g: (int(cores.loc[cores["in_laterality"] & (cores["group"] == g), "patient_id"].nunique()),
                 int((cores["in_laterality"] & (cores["group"] == g)).sum())) for g in tc.GROUP_ORDER}
    lat_long = core_long[core_long["in_laterality"]]
    figure_16(pp, lat_long, lat, site, test_types, sizes, args.seed, out, log)
    src5f = figure_5f(counts, cores, celltypes, out, log)
    src5f.to_csv(os.path.join(out, "figure5F_source_data.csv"), index=False)

    if not args.skip_proximity:
        per_core, per_patient, per_group = proximity_tables(cells, cores, celltypes)
        per_core.drop(columns="fov").rename(columns={"core_id": "core", "patient_id": "patient"}).to_csv(
            os.path.join(out, "proximity_per_core.csv"), index=False)
        per_patient.rename(columns={"patient_id": "patient"}).to_csv(os.path.join(out, "proximity_per_patient.csv"), index=False)
        mat, z = proximity_zscores(per_group, celltypes)
        long = mat.T.stack().rename("mean_neighbour_fraction").reset_index().rename(columns={"level_2": "neighbour_type"})
        long.columns = ["group", "centre_type", "neighbour_type", "mean_neighbour_fraction"]
        zl = z.T.stack().rename("zscore").reset_index()
        zl.columns = ["group", "centre_type", "neighbour_type", "zscore"]
        long = long.merge(zl, on=["group", "centre_type", "neighbour_type"]).merge(
            per_group[["group", "centre_type", "n_patients", "n_cores", "n_cells"]], on=["group", "centre_type"])
        long.to_csv(os.path.join(out, "figure5G_source_data.csv"), index=False)
        figure_5g(z, out, log)
        log(f"[{fraction}] proximity: {z.shape[1]} group x cell type columns displayed, "
            f"{int((per_group['n_cells'] < MIN_CELLS_PROXIMITY).sum())} dropped for fewer than {MIN_CELLS_PROXIMITY} cells")

    markers = None
    if expr is not None:
        markers = marker_table(cells, cores, expr, extra, meta["total_counts"])
        markers.to_csv(os.path.join(out, "agr2_areg_per_patient.csv"), index=False)
        figure_17b(markers, args.seed, out, log)
        markers[["patient", "group", "n_cores", "n_epithelial_cells", "score_mean"]].rename(
            columns={"score_mean": "mean_AGR2_AREG_spanorm_pearson_residual"}).to_csv(
            os.path.join(out, "supp_fig17B_source_data.csv"), index=False)
        value_cols = [c for c in markers.columns if c.startswith("score_mean") or c.startswith("pseudobulk")]
        summary = markers.groupby("group")[value_cols].agg(["median", "min", "max"]).T
        summary.to_csv(os.path.join(out, "agr2_areg_group_summary.csv"))
        log(f"[{fraction}] AGR2 and AREG per patient ({markers.groupby('group').size().to_dict()}):\n{summary.to_string()}")

    return {"fraction": fraction, "annotation": tc.file_stamp(ann_path, run_name), "cells": cells, "celltypes": celltypes,
            "labels_all": labels.reindex(meta.index),
            "pp": pp, "lat": lat, "site": site, "markers": markers, "sizes": sizes}


# ── Thresholds side by side ───────────────────────────────────────────────────
def threshold_tables(results, cores, meta, out, log):
    a, b = results[0], results[1]
    fa, fb = a["fraction"], b["fraction"]
    la, lb = a["cells"]["label"], b["cells"]["label"]
    same = (la == lb)
    lat_cores = cores[cores["in_laterality"]]
    in_lat = a["cells"]["fov"].isin(lat_cores.index)
    same_all = (a["labels_all"] == b["labels_all"])
    rows = [{"scope": "all cells after quality control", "level": "all", "n_cells": int(len(same_all)),
             "n_same_label": int(same_all.sum()), "fraction_same_label": float(same_all.mean())},
            {"scope": "cores of the composition panel (all remaining cores)", "level": "all", "n_cells": int(len(same)),
             "n_same_label": int(same.sum()), "fraction_same_label": float(same.mean())},
            {"scope": "laterality analysis", "level": "all", "n_cells": int(in_lat.sum()),
             "n_same_label": int(same[in_lat].sum()), "fraction_same_label": float(same[in_lat].mean())}]
    grp = a["cells"]["fov"].map(lat_cores["group"])
    for g in tc.GROUP_ORDER:
        m = (grp == g).to_numpy()
        rows.append({"scope": "laterality analysis, by group", "level": g, "n_cells": int(m.sum()),
                     "n_same_label": int(same[m].sum()), "fraction_same_label": float(same[m].mean())})
    for t in a["celltypes"]:
        m = (la == t).to_numpy() & in_lat.to_numpy()
        if m.sum():
            rows.append({"scope": f"laterality analysis, by label at {fa}", "level": t, "n_cells": int(m.sum()),
                         "n_same_label": int(same[m].sum()), "fraction_same_label": float(same[m].mean())})
    agree = pd.DataFrame(rows)
    agree.insert(0, "thresholds", f"{fa} vs {fb}")
    agree.to_csv(os.path.join(out, "threshold_agreement.csv"), index=False)
    log(f"threshold agreement {fa} vs {fb}: {rows[2]['n_same_label']} of {rows[2]['n_cells']} cells of the laterality analysis "
        f"keep their label ({100 * rows[2]['fraction_same_label']:.1f} percent); cores of the composition panel "
        f"{rows[1]['n_same_label']} of {rows[1]['n_cells']} ({100 * rows[1]['fraction_same_label']:.1f} percent); all cells "
        f"{rows[0]['n_same_label']} of {rows[0]['n_cells']} ({100 * rows[0]['fraction_same_label']:.1f} percent)")

    # per-group proportions and tests side by side
    def group_table(res):
        pp = res["pp"]
        g = pp.groupby(["group", "cell_type"]).agg(n_patients=("patient", "size"), n_cells=("n_cells", "sum"),
                                                    n_cells_type=("n_cells_type", "sum"),
                                                    median_patient_proportion=("proportion_pooled", "median")).reset_index()
        g["pooled_group_proportion"] = g["n_cells_type"] / g["n_cells"]
        return g

    ga, gb = group_table(a), group_table(b)
    side = ga.merge(gb, on=["group", "cell_type"], how="outer", suffixes=(f"_{fa}", f"_{fb}"))
    side["group"] = pd.Categorical(side["group"], categories=tc.GROUP_ORDER, ordered=True)
    side.sort_values(["group", "cell_type"]).to_csv(os.path.join(out, "threshold_group_proportions.csv"), index=False)

    def tests(res, f):
        lat = res["lat"]
        cols = ["direction", "p_exact", "in_family", "p_adjusted_bh", "n_cell_types_in_family", "min_attainable_p"]
        lat = lat[(lat["summary"] == "proportion_pooled")][["comparison", "cell_type", "difference_of_medians"] + cols]
        lat = lat.rename(columns={"difference_of_medians": "difference"})
        site = res["site"]
        site = site[site["summary"] == "proportion_pooled"][["comparison", "cell_type", "median_paired_difference"] + cols]
        site = site.rename(columns={"median_paired_difference": "difference"})
        t = pd.concat([lat, site], ignore_index=True)
        return t.rename(columns={c: f"{c}_{f}" for c in t.columns if c not in ("comparison", "cell_type")})

    tests(a, fa).merge(tests(b, fb), on=["comparison", "cell_type"], how="outer").to_csv(
        os.path.join(out, "threshold_tests_side_by_side.csv"), index=False)
    return agree


def _pct(x):
    return round(100 * float(x), 2)


def key_results(res):
    """The numbers the Results and the legends quote, from the pooled per-patient summary.
    Proportions are in percent, differences in percentage points."""
    lat = res["lat"][res["lat"]["summary"] == "proportion_pooled"]
    prim = lat[lat["tested"]].set_index("cell_type")
    mets = lat[~lat["tested"]].set_index("cell_type")
    site = res["site"][res["site"]["summary"] == "proportion_pooled"].set_index("cell_type")
    sens_lat = res["lat"][(res["lat"]["summary"] == "proportion_mean_of_cores") & res["lat"]["tested"]].set_index("cell_type")
    sens_site = res["site"][res["site"]["summary"] == "proportion_mean_of_cores"].set_index("cell_type")
    fam_p, fam_s = prim[prim["in_family"]], site[site["in_family"]]

    def lat_row(t):
        r = prim.loc[t]
        return {"cell_type": t, "median_right_percent": _pct(r["median_a"]), "median_left_or_rectal_percent": _pct(r["median_b"]),
                "difference_of_medians_points": _pct(r["difference_of_medians"]), "direction": r["direction"],
                "p_exact": float(r["p_exact"]), "p_adjusted_bh": float(r["p_adjusted_bh"])}

    def site_row(t):
        r, m = site.loc[t], sens_site.loc[t]
        return {"cell_type": t, "median_primary_percent": _pct(r["median_primary"]), "median_metastasis_percent": _pct(r["median_metastasis"]),
                "median_paired_difference_points": _pct(r["median_paired_difference"]),
                "difference_of_medians_points": _pct(r["difference_of_medians"]),
                "direction_of_paired_difference": r["direction"], "directions_agree": bool(r["directions_agree"]),
                "n_patients_higher_in_metastasis": int(r["n_patients_higher_in_metastasis"]),
                "n_patients_higher_in_primary": int(r["n_patients_higher_in_primary"]),
                "p_exact": float(r["p_exact"]), "min_attainable_p": float(r["min_attainable_p"]),
                "in_family": bool(r["in_family"]), "p_adjusted_bh": float(r["p_adjusted_bh"]),
                "mean_of_cores": {"n_patients_higher_in_metastasis": int(m["n_patients_higher_in_metastasis"]),
                                  "n_patients_higher_in_primary": int(m["n_patients_higher_in_primary"]),
                                  "p_exact": float(m["p_exact"]), "p_adjusted_bh": float(m["p_adjusted_bh"])}}

    at_floor = [t for t in site.index if np.isclose(site.loc[t, "p_exact"], site.loc[t, "min_attainable_p"])]
    out = {
        "family_rule": {"primary_laterality": prim["family_rule"].iloc[0], "site_paired": site["family_rule"].iloc[0]},
        "primary_laterality": {
            "n": [int(prim["n_a"].iloc[0]), int(prim["n_b"].iloc[0])],
            "floor_without_ties": float(prim["min_attainable_p_without_ties"].iloc[0]),
            "n_cell_types_in_family": int(len(fam_p)), "cell_types_outside_family": prim.index[~prim["in_family"]].tolist(),
            "cell_types_adjusted_p_below_0.05": fam_p.index[fam_p["p_adjusted_bh"] < 0.05].tolist(),
            "smallest_adjusted_p": float(fam_p["p_adjusted_bh"].min()),
            "smallest_p": lat_row(fam_p["p_exact"].idxmin()),
            "largest_difference_of_medians": lat_row(fam_p["difference_of_medians"].abs().idxmax()),
            "smallest_adjusted_p_other_families": {
                "all_labels": [float(prim["p_adjusted_bh_all_labels"].min()), int(prim["n_cell_types_all_labels"].iloc[0])],
                "presence_rule": [float(prim["p_adjusted_bh_presence_rule"].min()), int(prim["n_cell_types_presence_rule"].iloc[0])]},
            "smallest_adjusted_p_mean_of_cores": float(sens_lat.loc[sens_lat["in_family"], "p_adjusted_bh"].min()),
            "smallest_adjusted_p_rectum_apart": float(fam_p["p_adjusted_bh_rectum_apart"].min())},
        "site_paired": {
            "n_pairs": int(site["n_pairs"].iloc[0]),
            "floor_without_zero_differences": float(site["min_attainable_p_without_zeros"].iloc[0]),
            "n_cell_types_in_family": int(len(fam_s)), "cell_types_outside_family": site.index[~site["in_family"]].tolist(),
            "organ_content": [site_row(t) for t in site.index[site["organ_content"]]],
            "cell_types_adjusted_p_below_0.05": fam_s.index[fam_s["p_adjusted_bh"] < 0.05].tolist(),
            "smallest_adjusted_p": float(fam_s["p_adjusted_bh"].min()),
            "cell_types_at_floor": [site_row(t) for t in at_floor],
            "smallest_adjusted_p_other_families": {
                name: [float(site[f"p_adjusted_bh_{name}"].min()), int(site[f"n_cell_types_{name}"].iloc[0])]
                for name in ("all_labels", "all_labels_without_organ_content", "presence_rule", "presence_rule_without_organ_content")},
            "smallest_adjusted_p_mean_of_cores": float(sens_site.loc[sens_site["in_family"], "p_adjusted_bh"].min())},
        "metastasis_laterality_described": {
            "n": [int(mets["n_a"].iloc[0]), int(mets["n_b"].iloc[0])],
            "floor_without_ties": float(mets["min_attainable_p_without_ties"].iloc[0]),
            "difference_of_medians_percentage_points": {t: _pct(mets.loc[t, "difference_of_medians"]) for t in mets.index}},
    }
    if "Plasma cells" in site.index:
        out["site_paired"]["plasma"] = site_row("Plasma cells")
    if "Stromal cells" in site.index:
        out["site_paired"]["stromal"] = site_row("Stromal cells")
    if res["markers"] is not None:
        m = res["markers"].groupby("group")
        out["agr2_areg"] = {"scale": "SpaNorm Pearson residuals, mean of the two genes per epithelial cell, mean per patient",
                            "median": m["score_mean"].median().round(4).to_dict(), "min": m["score_mean"].min().round(4).to_dict(),
                            "max": m["score_mean"].max().round(4).to_dict(),
                            "median_mean_of_core_means": m["score_mean_of_core_means"].median().round(4).to_dict(),
                            "n_patients_all_negative": bool((res["markers"]["score_mean"] < 0).all())}
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_arguments(parser)
    parser.add_argument("--clinical", default=os.environ.get("BISTRO_TMA_CLINICAL", ""),
                        help="per-core clinical table, used only to cross-check the clinical columns of the "
                             "metadata by FOV (default: BISTRO_TMA_CLINICAL)")
    parser.add_argument("--layer", default="spanorm.pearson", help="layer token of the annotation files")
    parser.add_argument("--fractions", nargs="+", default=["0.75", "0.5"],
                        help="HVG fractions; the first is the primary setting")
    parser.add_argument("--marker-sensitivity-layers", nargs="*", default=["spanorm-logpac", "none"],
                        help="other layers on which the AGR2 and AREG summary is written as sensitivity columns "
                             "(none is the raw counts)")
    parser.add_argument("--skip-proximity", action="store_true")
    parser.add_argument("--skip-markers", action="store_true")
    parser.add_argument("--no-assert-groups", action="store_true",
                        help="do not stop when the group sizes differ from the expected ones")
    parser.add_argument("--family", default="presence_no_organ", choices=sorted(FAMILY_RULES),
                        help="the cell types of the multiple-testing family (the other families are written beside it)")
    parser.add_argument("--min-presence", type=float, default=0.5,
                        help="presence rule: smallest fraction of the cores of each group with at least one cell of the type")
    args = parser.parse_args()

    run_dir, run_name = tc.resolve_run_dir(args.root, args.run)
    os.makedirs(args.out, exist_ok=True)
    log = tc.Log(run_name)
    log(f"run folder: {run_dir}")
    meta, meta_path = tc.load_metadata(run_dir, extra_columns=["total_counts"])
    log(f"metadata: {len(meta)} cells, {meta['fov'].nunique()} FOVs after quality control")
    fov_summary = tc.check_fov_summary(run_dir, meta, log)
    fov = tc.fov_table(meta)
    status = args.status
    log(f"status: {status}; code commit: {tc.code_commit()}")
    info = {"status": status, "code_commit": tc.code_commit(),
            "seed": args.seed, "root": args.root, "run": tc.RUN_TOKEN, "layer": args.layer, "fractions": args.fractions,
            "family": args.family, "family_rule": FAMILY_RULES[args.family].format(q=args.min_presence),
            "min_presence": args.min_presence, "organ_content_cell_types": sorted(ORGAN_CONTENT),
            "fov_summary_check": "ran: identical to the metadata" if fov_summary else "not run: no fov_summary.csv in the run",
            "inputs": {"metadata": tc.file_stamp(meta_path, run_name)}}
    if fov_summary:
        info["inputs"]["fov_summary"] = tc.file_stamp(fov_summary, run_name)
    if args.clinical:
        info["clinical_cross_check"] = tc.cross_check_clinical(fov, args.clinical, log)
        info["inputs"]["clinical_table"] = tc.external_stamp(args.clinical)
    else:
        log("no clinical table given: the cross-check of the join by FOV is skipped")

    cores = tc.assign_groups(fov)
    patient_ids = tc.pseudonyms(fov["patient"], "P", 2, args.seed)
    core_ids = tc.pseudonyms(cores.index, "C", 3, args.seed + 1)
    cores["patient_id"] = cores["patient"].map(tc.norm_value).map(patient_ids)
    cores["core_id"] = [core_ids[tc.norm_value(f)] for f in cores.index]

    lat = cores[cores["in_laterality"]]
    sizes = lat.groupby("group").agg(patients=("patient_id", "nunique"), cores=("core_id", "size"), cells=("n_cells", "sum"))
    both = set(lat.loc[lat["site"] == "Primary tumour", "patient_id"]) & set(lat.loc[lat["site"] == "Liver metastasis", "patient_id"])
    apart = lat[lat["primary_origin"] != "Rectum"].groupby("group").agg(patients=("patient_id", "nunique"), cores=("core_id", "size"))
    table = sizes.join(apart.add_suffix("_rectum_apart")).reindex(tc.GROUP_ORDER).reset_index()
    table.loc[len(table)] = ["Patients with a primary tumour and a liver metastasis (paired)", len(both), np.nan,
                             np.nan, len(both - set(lat.loc[lat["primary_origin"] == "Rectum", "patient_id"])), np.nan]
    table.loc[len(table)] = ["All laterality groups", lat["patient_id"].nunique(), len(lat), int(lat["n_cells"].sum()),
                             lat.loc[lat["primary_origin"] != "Rectum", "patient_id"].nunique(),
                             int((lat["primary_origin"] != "Rectum").sum())]
    table.loc[len(table)] = ["Cores of the composition panel (primary tumour, liver metastasis, normal; every patient)",
                             cores["patient_id"].nunique(), len(cores), int(cores["n_cells"].sum()), np.nan, np.nan]
    table.to_csv(os.path.join(args.out, "group_sizes.csv"), index=False)
    log("group sizes after quality control and the exclusion:\n" + table.to_string(index=False))
    observed = {g: (int(sizes.loc[g, "patients"]), int(sizes.loc[g, "cores"])) for g in tc.GROUP_ORDER}
    if not args.no_assert_groups:
        # the texts state these sizes, and the liver-metastasis groups (3 against 4 patients) are the
        # reason no test is run between them: stop, whatever the interpreter flags, if the data differ
        if observed != EXPECTED_GROUPS:
            raise DesignError(f"group sizes (patients, cores) differ from the ones the texts state: {observed}; expected {EXPECTED_GROUPS}")
        if len(both) != EXPECTED_PAIRED_PATIENTS:
            raise DesignError(f"patients with both sites: {len(both)}; expected {EXPECTED_PAIRED_PATIENTS}")
    info["group_sizes"] = observed
    liver = fov[(fov["location"].map(tc.norm_value) == "Metastasis") & (fov["origin"].map(tc.norm_value) == "Liver")]
    in_lat = lat[lat["site"] == "Liver metastasis"]
    info["liver_metastasis_cores"] = {
        "after_quality_control": {"cores": int(len(liver)), "patients": int(liver["patient"].map(tc.norm_value).nunique())},
        "in_the_laterality_analysis": {"cores": int(len(in_lat)), "patients": int(in_lat["patient_id"].nunique())}}
    info["paired_patients"] = len(both)
    info["excluded_patients_preoperative_chemotherapy"] = int(cores.loc[cores["preop_chemotherapy"], "patient_id"].nunique())

    expr, extra = None, {}
    if not args.skip_markers:
        counts_layer = args.layer.replace(".", "-")
        expr, expr_path, present = load_markers(run_dir, counts_layer, log)
        info["inputs"]["normalized_layer"] = tc.file_stamp(expr_path, run_name)
        info["signature_genes_present"] = present
        for layer in args.marker_sensitivity_layers:
            extra[layer], extra_path, _ = load_markers(run_dir, layer, log)
            info["inputs"][f"layer_{layer}"] = tc.file_stamp(extra_path, run_name)

    results = []
    for fraction in args.fractions:
        res = analyse(fraction, args, run_dir, run_name, meta, cores, expr, extra, log)
        info["inputs"][f"annotation_{fraction}"] = res["annotation"]
        results.append(res)
    if len(results) >= 2:
        agree = threshold_tables(results, cores, meta, args.out, log)
        info["threshold_agreement_laterality_cells"] = float(agree.loc[2, "fraction_same_label"])

    info["key_results"] = {res["fraction"]: key_results(res) for res in results}

    import scipy, statsmodels, matplotlib  # noqa: E401,F401  (for the version record)
    info["versions"] = tc.versions()
    tc.write_json(os.path.join(args.out, "run_info.json"), info)
    log.write(os.path.join(args.out, "tma_composition.log"))


if __name__ == "__main__":
    main()
