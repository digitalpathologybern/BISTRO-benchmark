#!/usr/bin/env python
"""Agreement of the cell-type proportions derived from iST (image-based spatial transcriptomics) and
from H&E (hematoxylin and eosin) images on the in-house CRC TMA (colorectal cancer tissue microarray).

Lin's concordance correlation coefficient (CCC) per cell-type class (Immune, Epithelial,
Stromal) and normalization method at one HVG (highly variable gene) threshold, with the
percentile interval of the cluster bootstrap (the patient as the clustering unit). The panel
is written as figure5D, the letter of the script; in the manuscript it is Figure 5e.

Unit       The donor block. The H&E table holds one row per annotated region of a donor
           block and no key to the individual cores, so the regions of a block are pooled
           on the H&E side (cells summed) and the cores of the block on the iST side. The
           blocks with one core and one region (a core-to-region comparison) are also
           analysed alone and written to one_core_one_region.csv.
Classes    iST: proportions among the seven InSituType labels of the three classes (the
           liver labels and the erythroid label are outside the denominator). H&E: the seven
           HoVer-NeXt classes, which all map to a class and sum to one.
Interval   Percentile interval over resamples of the patients drawn with replacement, all
           blocks of a drawn patient kept. Up to --exact-max-patients patients the
           bootstrap distribution is enumerated (every multiset of patients with its
           multinomial probability; 352,716 for eleven patients), so the interval has no
           seed and no resampling error; with more patients it comes from --n-boot
           resamples. The intervals of two seeds of --n-boot resamples are written beside
           it in bootstrap_stability.csv.
Winners    Per class the method with the highest CCC, the runner-up, and the paired
           bootstrap difference between them (the same resamples for both methods) and
           between SpaNorm-pearson and scTransform.

Example
  export BISTRO_TMA_RUN=...        # the run folder name, never recorded here
  export BISTRO_TMA_HE_PROPS=...   # the H&E-derived proportion table
  python application/tma_morphology_ccc.py --root /path/to/nextflow_output --out /path/to/output
"""

import argparse
import hashlib
import itertools
import math
import os
import re

import numpy as np
import pandas as pd

import tma_common as tc

PARENT_ORDER = ["Immune", "Epithelial", "Stromal"]
PARENT_COLORS = {"Immune": "#1B9E77", "Epithelial": "#3670A0", "Stromal": "#E59517"}
PARENT_MAP = {
    "Epithelial": {"he": ["prop_epithelial-cell", "prop_mitosis"],
                   "ist": ["Epithelial/Tumor cells"]},
    "Stromal": {"he": ["prop_connective-tissue-cell"],
                "ist": ["Stromal cells", "Endothelial cells"]},
    "Immune": {"he": ["prop_lymphocyte", "prop_plasma-cell", "prop_neutrophil", "prop_eosinophil"],
               "ist": ["T/NK cells", "B cells", "Plasma cells", "Myeloid cells"]},
}
METHOD_LABELS = {
    "spanorm.pearson": "SpaNorm-pearson", "spanorm.logpac": "SpaNorm-logpac", "scTransform": "scTransform",
    "none": "None (raw)", "tmm": "TMM", "cpm": "CPM", "cp10k": "CP10k", "cp100": "CP100",
    "scran": "scran", "deseq2": "DESeq2", "areaNorm": "Area norm.",
}
# The method the Results name for each class.
TEXT_WINNERS = {"Immune": "spanorm.pearson", "Epithelial": "spanorm.pearson", "Stromal": "scTransform"}


def lin_ccc(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return np.nan
    mx, my = x.mean(), y.mean()
    denom = x.var(ddof=0) + y.var(ddof=0) + (mx - my) ** 2
    if denom == 0:
        return np.nan
    return float(2.0 * np.mean((x - mx) * (y - my)) / denom)


def draw_resamples(n_clusters, n_boot, seed):
    """Counts of each cluster in n_boot resamples of the clusters drawn with replacement
    (n_boot x n_clusters). One draw of n_clusters indices per resample, so that the first
    resamples of a seed do not depend on n_boot."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, n_clusters), dtype=np.int16)
    for b in range(n_boot):
        np.add.at(counts[b], rng.choice(n_clusters, size=n_clusters, replace=True), 1)
    return counts


def enumerate_resamples(n_clusters):
    """Every multiset of n_clusters draws among n_clusters clusters (stars and bars), with its
    multinomial probability: the exact distribution the resampling approximates."""
    n = n_clusters
    bars = np.array(list(itertools.combinations(range(2 * n - 1), n - 1)), dtype=np.int16)
    edges = np.concatenate([np.full((len(bars), 1), -1, dtype=np.int16), bars,
                            np.full((len(bars), 1), 2 * n - 1, dtype=np.int16)], axis=1)
    counts = (np.diff(edges, axis=1) - 1).astype(np.int16)
    lgamma = np.vectorize(math.lgamma)
    logp = math.lgamma(n + 1) - lgamma(counts + 1.0).sum(axis=1) - n * math.log(n)
    prob = np.exp(logp)
    if not np.isclose(prob.sum(), 1.0):
        raise RuntimeError("the probabilities of the enumerated resamples do not add up to one")
    return counts, prob


def weighted_ccc(weights, x, y, chunk=50000):
    """CCC of each weighted sample (rows of weights: how many times each unit enters). Equal to
    lin_ccc on the units repeated by their weights."""
    out = np.empty(len(weights))
    for i in range(0, len(weights), chunk):
        w = weights[i:i + chunk].astype(float)
        n = w.sum(axis=1)
        mx, my = (w @ x) / n, (w @ y) / n
        vx, vy = (w @ (x * x)) / n - mx ** 2, (w @ (y * y)) / n - my ** 2
        cov = (w @ (x * y)) / n - mx * my
        denom = vx + vy + (mx - my) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            out[i:i + chunk] = np.where(denom > 1e-15, 2.0 * cov / denom, np.nan)
    return out


def weighted_quantiles(values, prob, qs):
    """Quantiles of a discrete distribution (inverse of its distribution function); entries
    that are not a number leave the distribution."""
    ok = ~np.isnan(values)
    v, p = values[ok], prob[ok] / prob[ok].sum()
    order = np.argsort(v, kind="stable")
    cum = np.cumsum(p[order])
    return [float(v[order][min(np.searchsorted(cum, q - 1e-12), len(v) - 1)]) for q in qs]


def parents(df, key):
    out = {}
    for parent, mapping in PARENT_MAP.items():
        cols = [c for c in mapping[key] if c in df.columns]
        out[parent] = df[cols].sum(axis=1) if cols else 0.0
    return pd.DataFrame(out, index=df.index)


def load_he(path):
    """H&E-derived proportions pooled per donor block (cells summed over the block's regions)."""
    he = pd.read_csv(path)
    he = he[he["total_cells"] > 0].copy()
    prop_cols = [c for c in he.columns if c.startswith("prop_")]
    he[prop_cols] = he[prop_cols].mul(he["total_cells"], axis=0)
    agg = he.groupby("donor_block_id")[prop_cols + ["total_cells"]].sum()
    return agg[prop_cols].div(agg["total_cells"].replace(0, np.nan), axis=0).fillna(0)


def ist_parents(labels, meta):
    """iST-derived proportions per donor block among the labels of the three classes."""
    df = pd.DataFrame({"label": labels, "donor_block_id": meta["donor_block_id"].reindex(labels.index)}).dropna()
    counts = df.groupby(["donor_block_id", "label"]).size().unstack(fill_value=0)
    all_ist = sorted({c for v in PARENT_MAP.values() for c in v["ist"]})
    counts = counts.reindex(columns=all_ist, fill_value=0)
    props = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return parents(props, "ist")


def plot(stats, fraction, ci_level, out_dir, log):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    # ascending mean CCC; equal means (layers with the same annotation) keep one fixed order
    mean = stats.dropna(subset=["ccc"]).groupby("layer")["ccc"].mean()
    order = sorted(mean.index, key=lambda m: (round(float(mean[m]), 12), METHOD_LABELS.get(m, m)), reverse=False)
    rc = dict(tc.NATURE_RC)
    rc.update({"ytick.major.size": 0})
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(4.6, 2.6), sharey=False)
        for j, parent in enumerate(PARENT_ORDER):
            ax = axes[j]
            colour = PARENT_COLORS[parent]
            sub = stats[stats["class"] == parent].set_index("layer").reindex(order).reset_index()
            best = stats.loc[(stats["class"] == parent) & stats["highest_in_class"], "layer"].iloc[0]
            for i, row in sub.iterrows():
                if pd.isna(row["ccc"]):
                    continue
                is_best = row["layer"] == best
                ax.plot([row["ci_lower"], row["ci_upper"]], [i, i], color=colour if is_best else "#AAAAAA",
                        lw=1.6 if is_best else 0.9, solid_capstyle="round", zorder=3 if is_best else 2)
                ax.scatter(row["ccc"], i, s=22 if is_best else 12, color=colour if is_best else "#666666",
                           edgecolors="white" if is_best else "none", linewidths=0.5 if is_best else 0,
                           zorder=5 if is_best else 4)
            ax.set_yticks(np.arange(len(order)))
            if j == 0:
                ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in order])
            else:
                ax.tick_params(axis="y", labelleft=False)
            ax.set_xlabel(f"Lin's CCC ({int(round(float(fraction) * 100))}% HVG)", labelpad=3)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
            ax.set_title(parent, fontsize=7, fontweight="bold", color=colour, pad=5)
            ax.axvline(0, color="#BBBBBB", lw=0.5, ls=":", zorder=0)
            ax.xaxis.grid(True, lw=0.25, color="#E0E0E0", zorder=0)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.margins(y=0.06)
        fig.subplots_adjust(left=0.2, right=0.99, wspace=0.14, top=0.9, bottom=0.17)
        tc.save_figure(fig, out_dir, "figure5D", log)
        plt.close(fig)
    return order


def interval(values, lo, hi):
    v = values[~np.isnan(values)]
    return (float(np.quantile(v, lo)), float(np.quantile(v, hi))) if len(v) >= 10 else (np.nan, np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_arguments(parser)
    parser.add_argument("--he-props", default=os.environ.get("BISTRO_TMA_HE_PROPS", ""),
                        help="H&E-derived proportion table (default: BISTRO_TMA_HE_PROPS)")
    parser.add_argument("--fraction", default="0.75", help="HVG fraction of the annotation files")
    parser.add_argument("--n-boot", type=int, default=100000, help="resamples of the patients per seed")
    parser.add_argument("--boot-seed", type=int, default=42,
                        help="seed of the resamples; the second seed of the stability table is this one plus one")
    parser.add_argument("--ci-level", type=float, default=0.95)
    parser.add_argument("--exact-max-patients", type=int, default=12,
                        help="enumerate the bootstrap distribution exactly up to this number of patients (0: never)")
    args = parser.parse_args()
    if not args.he_props:
        parser.error("pass --he-props or export BISTRO_TMA_HE_PROPS")

    run_dir, run_name = tc.resolve_run_dir(args.root, args.run)
    out = os.path.join(args.out, f"hvg_{args.fraction}")
    os.makedirs(out, exist_ok=True)
    log = tc.Log(run_name)
    status = args.status
    log(f"run folder: {run_dir}")
    log(f"status: {status}; code commit: {tc.code_commit()}")
    meta, meta_path = tc.load_metadata(run_dir)
    block_patient = meta.dropna(subset=["donor_block_id", "patient"]).groupby("donor_block_id")["patient"].agg(
        lambda s: sorted({tc.norm_value(v) for v in s}))
    if int(block_patient.map(len).max()) != 1:
        raise ValueError("a donor block belongs to two patients")
    block_patient = block_patient.map(lambda v: v[0])
    cores_per_block = meta.groupby("donor_block_id")["fov"].nunique()
    he_raw = pd.read_csv(args.he_props)
    he = parents(load_he(args.he_props), "he")
    if not np.allclose(he.sum(axis=1), 1.0):
        raise ValueError("the H&E classes do not add up to one in every block")
    log(f"H&E table: {int((he_raw['total_cells'] > 0).sum())} regions with cells in {len(he)} donor blocks")

    pattern = re.compile(rf"^{re.escape(args.fraction)}_HVG_(.+)_annotation\.csv$")
    files = sorted(f for f in os.listdir(os.path.join(run_dir, "annotation")) if pattern.match(f))
    if not files:
        raise FileNotFoundError(f"no annotation file at the fraction {args.fraction}")
    layers = [pattern.match(f).group(1) for f in files]
    log(f"{len(layers)} layers at {args.fraction}: {layers}")

    # the annotations, and which layers hold the same one
    ist, digest = {}, {}
    for layer in layers:
        labels, _ = tc.load_annotation(run_dir, args.fraction, layer)
        if set(labels.index) != set(meta.index):
            raise ValueError(f"{layer}: the cell index of the annotation file differs from cell_id of the metadata")
        ist[layer] = ist_parents(labels, meta)
        digest[layer] = hashlib.sha256("\n".join(labels.reindex(meta.index)).encode()).hexdigest()
    same = {}
    for layer in layers:
        same.setdefault(digest[layer], []).append(layer)
    identical = {layer: sorted(group, key=lambda m: METHOD_LABELS.get(m, m)) for group in same.values() for layer in group}
    for group in same.values():
        if len(group) > 1:
            log(f"identical annotation for every cell in {len(group)} layers: {sorted(group)} (their rows of the panel are equal)")

    common = [b for b in he.index.intersection(ist[layers[0]].index) if b in block_patient.index]
    for layer in layers:
        if [b for b in he.index.intersection(ist[layer].index) if b in block_patient.index] != common:
            raise ValueError(f"{layer}: the donor blocks differ from those of the other layers")
    patients = block_patient.loc[common].to_numpy()
    unique = np.unique(patients)
    block_cluster = np.searchsorted(unique, patients)
    n_blocks, n_cores, n_patients = len(common), int(cores_per_block.loc[common].sum()), len(unique)
    if n_blocks < 5:
        raise ValueError("fewer than five donor blocks are shared by the run and the H&E table")
    regions_per_block = he_raw[he_raw["total_cells"] > 0].groupby("donor_block_id").size().reindex(common)
    one_to_one = int(((cores_per_block.loc[common] == 1) & (regions_per_block == 1)).sum())
    fov_block = meta.groupby("fov")[["donor_block_id", "location", "origin"]].first()
    fov_block = fov_block[fov_block["donor_block_id"].isin(common)]
    site = np.where(fov_block["location"] == "Metastasis",
                    np.where(fov_block["origin"] == "Liver", "liver metastasis", "metastasis in another organ"),
                    fov_block["location"].astype(str))
    cores_by_site = pd.Series(site).value_counts().to_dict()
    log(f"unit: {n_blocks} donor blocks ({n_cores} cores after quality control) of {n_patients} patients; "
        f"{one_to_one} blocks with one core and one H&E region; cores by site: {cores_by_site}")

    seeds = [args.boot_seed, args.boot_seed + 1]
    w_mc = [draw_resamples(n_patients, args.n_boot, seed)[:, block_cluster] for seed in seeds]
    exact = 0 < n_patients <= args.exact_max_patients
    if exact:
        counts_ex, prob_ex = enumerate_resamples(n_patients)
        w_ex = counts_ex[:, block_cluster]
        log(f"exact bootstrap distribution: {len(counts_ex)} multisets of {n_patients} patients")

    alpha = 1.0 - args.ci_level
    ci_method = (f"cluster bootstrap enumerated over the {len(counts_ex)} multisets of {n_patients} patients" if exact
                 else f"cluster bootstrap, {args.n_boot} resamples of the patients, seed {seeds[0]}")
    rows, boot_mc, boot_ex = [], {}, {}
    for layer in layers:
        for parent in PARENT_ORDER:
            x = ist[layer].loc[common, parent].to_numpy(dtype=float)
            y = he.loc[common, parent].to_numpy(dtype=float)
            row = {"layer": layer, "method": METHOD_LABELS.get(layer, layer), "class": parent,
                   "ccc": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "ci_level": args.ci_level,
                   "ci_method": ci_method, "ci90_lower": np.nan, "ci90_upper": np.nan,
                   "ci_lower_resampled_1": np.nan, "ci_upper_resampled_1": np.nan,
                   "ci_lower_resampled_2": np.nan, "ci_upper_resampled_2": np.nan,
                   "unit": "donor block (cores and H&E regions of a block pooled)",
                   "n_blocks": n_blocks, "n_cores": n_cores, "n_patients": n_patients, "hvg_threshold": args.fraction,
                   "n_boot": args.n_boot, "n_boot_valid": 0, "seed_1": seeds[0], "seed_2": seeds[1],
                   "layers_with_identical_annotation": " = ".join(identical[layer]) if len(identical[layer]) > 1 else ""}
            if x.std() > 0 and y.std() > 0:
                row["ccc"] = lin_ccc(x, y)
                b = [weighted_ccc(w, x, y) for w in w_mc]
                boot_mc[(layer, parent)] = b[0]
                row["n_boot_valid"] = int((~np.isnan(b[0])).sum())
                row["ci_lower_resampled_1"], row["ci_upper_resampled_1"] = interval(b[0], alpha / 2, 1 - alpha / 2)
                row["ci_lower_resampled_2"], row["ci_upper_resampled_2"] = interval(b[1], alpha / 2, 1 - alpha / 2)
                if exact:
                    e = weighted_ccc(w_ex, x, y)
                    boot_ex[(layer, parent)] = e
                    row["ci_lower"], row["ci_upper"] = weighted_quantiles(e, prob_ex, [alpha / 2, 1 - alpha / 2])
                    row["ci90_lower"], row["ci90_upper"] = weighted_quantiles(e, prob_ex, [0.05, 0.95])
                else:
                    row["ci_lower"], row["ci_upper"] = row["ci_lower_resampled_1"], row["ci_upper_resampled_1"]
                    row["ci90_lower"], row["ci90_upper"] = interval(b[0], 0.05, 0.95)
            rows.append(row)
    stats = pd.DataFrame(rows)
    # one winner per class: the highest CCC, the method name deciding between equal values
    stats["highest_in_class"] = False
    ranked = {}
    for parent in PARENT_ORDER:
        sub = stats[(stats["class"] == parent) & stats["ccc"].notna()]
        ranked[parent] = sub.assign(_neg=-sub["ccc"].round(12)).sort_values(["_neg", "method"]).drop(columns="_neg")
        stats.loc[ranked[parent].index[0], "highest_in_class"] = True
    order = plot(stats, args.fraction, args.ci_level, out, log)
    stats["mean_ccc_across_classes"] = stats["layer"].map(stats.groupby("layer")["ccc"].mean())
    stats["rank_by_mean_ccc"] = stats["layer"].map({m: len(order) - i for i, m in enumerate(order)})
    stats.sort_values(["rank_by_mean_ccc", "class"]).to_csv(os.path.join(out, "figure5D_source_data.csv"), index=False)
    # the interval ends of the two seeds, beside the enumerated ones
    stab = []
    for _, r in stats.dropna(subset=["ccc"]).iterrows():
        for end in ("lower", "upper"):
            a, b = r[f"ci_{end}_resampled_1"], r[f"ci_{end}_resampled_2"]
            stab.append({"layer": r["layer"], "class": r["class"], "interval_end": end, "ci_level": args.ci_level,
                         "enumerated": r[f"ci_{end}"] if exact else np.nan, "seed_1": a, "seed_2": b,
                         "abs_difference_between_seeds": abs(a - b),
                         "largest_abs_difference_from_enumerated": max(abs(a - r[f"ci_{end}"]), abs(b - r[f"ci_{end}"])) if exact else np.nan,
                         "seeds_equal_at_two_decimals": bool(round(a, 2) == round(b, 2)),
                         "n_boot": args.n_boot, "seed_value_1": seeds[0], "seed_value_2": seeds[1]})
    stab = pd.DataFrame(stab)
    stab.to_csv(os.path.join(out, "bootstrap_stability.csv"), index=False)
    stability = {"n_boot_per_seed": args.n_boot, "seeds": seeds, "n_interval_ends": int(len(stab)),
                 "largest_abs_difference_between_seeds": float(stab["abs_difference_between_seeds"].max()),
                 "interval_ends_equal_at_two_decimals_between_seeds": int(stab["seeds_equal_at_two_decimals"].sum()),
                 "largest_abs_difference_from_enumerated": float(stab["largest_abs_difference_from_enumerated"].max()) if exact else None}
    log(f"interval: {ci_method}; stability of the resampled interval ends: {stability}")

    # the blocks with one core and one H&E region, analysed alone
    single = [b for b in common if cores_per_block[b] == 1 and regions_per_block[b] == 1]
    sub_rows = []
    if len(single) >= 5:
        sub_patients = block_patient.loc[single].to_numpy()
        sub_unique = np.unique(sub_patients)
        sub_cluster = np.searchsorted(sub_unique, sub_patients)
        sub_exact = len(sub_unique) <= args.exact_max_patients
        if sub_exact:
            sub_counts, sub_prob = enumerate_resamples(len(sub_unique))
            sub_w = sub_counts[:, sub_cluster]
        else:
            sub_w = draw_resamples(len(sub_unique), args.n_boot, seeds[0])[:, sub_cluster]
        for layer in layers:
            for parent in PARENT_ORDER:
                x = ist[layer].loc[single, parent].to_numpy(dtype=float)
                y = he.loc[single, parent].to_numpy(dtype=float)
                value = lo = hi = np.nan
                if x.std() > 0 and y.std() > 0:
                    value = lin_ccc(x, y)
                    b = weighted_ccc(sub_w, x, y)
                    lo, hi = (weighted_quantiles(b, sub_prob, [alpha / 2, 1 - alpha / 2]) if sub_exact
                              else interval(b, alpha / 2, 1 - alpha / 2))
                sub_rows.append({"layer": layer, "method": METHOD_LABELS.get(layer, layer), "class": parent,
                                 "ccc": value, "ci_lower": lo, "ci_upper": hi, "ci_level": args.ci_level,
                                 "unit": "donor blocks with one core after quality control and one H&E region",
                                 "n_blocks": len(single), "n_patients": len(sub_unique), "hvg_threshold": args.fraction})
        sub = pd.DataFrame(sub_rows)
        whole = stats.set_index(["layer", "class"])["ccc"]
        sub["ccc_all_blocks"] = [whole[(l, c)] for l, c in zip(sub["layer"], sub["class"])]
        sub["highest_in_class"] = sub.groupby("class")["ccc"].transform(lambda v: v == v.max())
        sub.to_csv(os.path.join(out, "one_core_one_region.csv"), index=False)
        log(f"blocks with one core and one H&E region: {len(single)} of {len(sub_unique)} patients; highest CCC per class: "
            f"{sub[sub['highest_in_class']].groupby('class')['method'].agg(list).to_dict()}")

    def paired(first, second, parent, pair):
        """Difference of the CCC of two methods over the same resamples."""
        d = boot_mc[(first, parent)] - boot_mc[(second, parent)]
        obs = float(stats.loc[(stats["layer"] == first) & (stats["class"] == parent), "ccc"].iloc[0]
                    - stats.loc[(stats["layer"] == second) & (stats["class"] == parent), "ccc"].iloc[0])
        lo, hi = interval(d, alpha / 2, 1 - alpha / 2)
        row = {"class": parent, "hvg_threshold": args.fraction, "pair": pair, "first": first, "second": second,
               "difference_of_ccc": obs, "ci_lower": lo, "ci_upper": hi, "ci_level": args.ci_level, "ci_method": ci_method,
               "ci_lower_resampled_1": lo, "ci_upper_resampled_1": hi,
               "fraction_of_resamples_first_higher": float(np.nanmean(d > 0)),
               "n_boot": args.n_boot, "seed_1": seeds[0]}
        if exact:
            row["ci_lower"], row["ci_upper"] = weighted_quantiles(
                boot_ex[(first, parent)] - boot_ex[(second, parent)], prob_ex, [alpha / 2, 1 - alpha / 2])
        row["interval_excludes_zero"] = bool(row["ci_lower"] > 0 or row["ci_upper"] < 0)
        return row

    winners, pairs = [], []
    for parent in PARENT_ORDER:
        sub = ranked[parent].reset_index(drop=True)
        named = sub[sub["layer"] == TEXT_WINNERS[parent]].iloc[0]
        # the runner-up is the best method with another annotation than the winner's
        others = sub[~sub["layer"].isin(identical[sub.loc[0, "layer"]])].reset_index(drop=True)
        top = paired(sub.loc[0, "layer"], others.loc[0, "layer"], parent, "winner minus runner-up")
        pairs.append(top)
        pairs.append(paired("spanorm.pearson", "scTransform", parent, "SpaNorm-pearson minus scTransform"))
        winners.append({"class": parent, "hvg_threshold": args.fraction,
                        "winner": sub.loc[0, "layer"], "winner_ccc": sub.loc[0, "ccc"],
                        "winner_ci_lower": sub.loc[0, "ci_lower"], "winner_ci_upper": sub.loc[0, "ci_upper"],
                        "runner_up": others.loc[0, "layer"], "runner_up_ccc": others.loc[0, "ccc"],
                        "margin": sub.loc[0, "ccc"] - others.loc[0, "ccc"],
                        "margin_ci_lower": top["ci_lower"], "margin_ci_upper": top["ci_upper"],
                        "margin_interval_excludes_zero": top["interval_excludes_zero"],
                        "winner_named_in_text": TEXT_WINNERS[parent],
                        "named_ccc": named["ccc"], "named_rank": int(sub.index[sub["layer"] == TEXT_WINNERS[parent]][0]) + 1,
                        "text_holds": bool(sub.loc[0, "layer"] == TEXT_WINNERS[parent])})
    winners = pd.DataFrame(winners)
    winners.to_csv(os.path.join(out, "class_winners.csv"), index=False)
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(os.path.join(out, "paired_differences.csv"), index=False)
    log("class winners:\n" + winners.to_string(index=False))
    log("paired bootstrap differences:\n" + pairs.to_string(index=False))
    log("CCC per layer and class:\n" + stats.pivot(index="layer", columns="class", values="ccc").reindex(order[::-1])[PARENT_ORDER].round(3).to_string())

    import scipy, matplotlib  # noqa: E401,F401
    tc.write_json(os.path.join(out, "run_info.json"), {
        "status": status, "code_commit": tc.code_commit(),
        "ci_level": args.ci_level, "fraction": args.fraction, "interval": ci_method,
        "enumerated_resamples": int(len(counts_ex)) if exact else 0, "bootstrap_stability": stability,
        "one_core_one_region": {"n_blocks": len(single), "n_patients": int(block_patient.loc[single].nunique())},
        "root": args.root, "run": tc.RUN_TOKEN, "layers": layers,
        "unit": {"what": "donor block: the H&E regions of a block pooled (cells summed) and the cores of the block pooled",
                 "n_blocks": n_blocks, "n_cores": n_cores, "n_patients": n_patients,
                 "n_blocks_with_one_core_and_one_region": one_to_one, "cores_by_site": cores_by_site,
                 "he_regions_with_cells": int(regions_per_block.sum())},
        "denominators": {"ist": "cells with one of the seven labels of the three classes: " + ", ".join(
                             sorted({c for v in PARENT_MAP.values() for c in v["ist"]})),
                         "he": "all cells of the seven HoVer-NeXt classes (they add up to one)"},
        "identical_annotations": [sorted(g) for g in same.values() if len(g) > 1],
        "inputs": {"metadata": tc.file_stamp(meta_path, run_name),
                   "annotation_files": [tc.file_stamp(os.path.join(run_dir, "annotation", f), run_name) for f in files],
                   "he_props": tc.external_stamp(args.he_props)},
        "versions": tc.versions()})
    log.write(os.path.join(out, "tma_morphology_ccc.log"))


if __name__ == "__main__":
    main()
