#!/usr/bin/env python
"""Pathway representation of the HVG sets relative to random gene selection.

For every slide of the run list, gene-set collection (Hallmarks, 3CA metaprograms), gene set,
normalization method and HVG fraction, the script compares the number of genes of the set that
the HVG selection kept with the number a random gene set of the same size would contain:

    G         genes after quality control (rows of the HVG mask table of the run)
    n         genes selected by the method at the fraction (column sum of the mask)
    K         genes of the set present in the post-QC panel (the overlap at fraction 1.0)
    observed  genes of the set selected at the fraction (no selected gene = 0)
    expected  n / G * K
    ratio     observed / expected

K and observed are counted from the masks and the gene-set membership (--gene-sets) with the
gene names in the form of the mask tables: these are written with '-', '/', ' ', ':' and '_'
replaced by '.' (HLA-DRA is HLA.DRA there), so the same replacement is applied to the MSigDB
symbols. The pathway tables of the run are compared with these counts (--pathway-tables check):
a run whose tables hold other counts stops the script (--tables-check report to go on).
--pathway-tables skip reads the masks and the membership only; --pathway-tables only writes the
comparison and nothing else.

It records, per set, the central 95 percent interval of `observed` under random selection
(hypergeometric: population G, K successes, n draws), summarizes the sets with K >= --min-k per
slide (median ratio and quartiles) and summarizes the slides (median of the per-slide medians
with a percentile bootstrap interval over slides).

Random reference. The mean ratio of a random gene set is 1, but the per-slide median over sets
is not: with few expected genes per set it lies below 1. The script therefore draws --n-random
random gene sets of the same size per slide (nested across fractions, as the HVG sets are) and
records the distribution of the same statistics: the per-slide median, the median across slides
and the spread across as many random gene sets as there are distinct HVG selections on the slide.
No test and no p-value is computed.

Inputs, per run folder <root>/<RUN>/:
    hvg/top_<fraction>_selected_hvg_per_method.csv         genes by methods, boolean
    pathway/pathway_analysis_top_<fraction>_HVG_<collection>.csv
                                                           gs_name, total_n_genes,
                                                           total_genes_overlap, method
                                                           (not read with --pathway-tables skip)

Every row carries --status (preview or final). See README.md.
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASETS = os.path.normpath(os.path.join(HERE, "..", "..", "datasets.csv"))
METHODS = ["none", "cpm", "cp10k", "cp100", "tmm", "scran", "deseq2", "areaNorm", "scTransform",
           "spanorm-logpac", "spanorm-pearson"]
FRACTIONS = ["0.1", "0.25", "0.5", "0.75", "1.0"]
COLLECTIONS = ["Hallmarks", "CellAtlas"]      # CellAtlas = the 3CA metaprograms (MSigDB C4, 3CA)
SEED = 20261105                               # bootstrap over slides
SEED_RANDOM = 20261110                        # random gene sets of the reference
TOL = 1e-9                                    # two medians within TOL count as equal
SPREAD_PAIRS = [("0.25", "0.1"), ("0.5", "0.1"), ("0.5", "0.25"), ("0.75", "0.1"), ("0.75", "0.25"),
                ("0.75", "0.5")]
# hvg_upset_plot.py of the pipeline writes the gene names of the mask tables with these characters replaced by "."
NAME_TABLE = str.maketrans({c: "." for c in "-/ :_"})


class InputError(RuntimeError):
    """An input file does not have the structure the calculation relies on."""


def match_name(name):
    """Gene name as the mask tables spell it: '-', '/', ' ', ':' and '_' become '.'."""
    return str(name).translate(NAME_TABLE)


def r_make_names(name):
    """Column name as R's read.csv writes it (the pathway step reads the mask with check.names)."""
    return "".join(c if (c.isalnum() or c in "._") else "." for c in name)


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_record(run, path):
    st = os.stat(path)
    return {"run": run, "file": path, "bytes": st.st_size,
            "modified": datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).isoformat(timespec="seconds"),
            "md5": md5sum(path)}


def read_mask(path, methods):
    """Mask table of one fraction, the gene names as the file spells them."""
    m = pd.read_csv(path, index_col=0, keep_default_na=False)
    missing = [c for c in methods if c not in m.columns]
    extra = [c for c in m.columns if c not in methods]
    if missing or extra:
        raise InputError(f"{path}: method columns differ from the expected 11 (missing {missing}, unexpected {extra})")
    m = m[methods]
    if not all(str(t) == "bool" for t in m.dtypes):
        txt = m.astype(str).apply(lambda s: s.str.strip().str.lower())
        if not txt.isin(["true", "false"]).all().all():
            raise InputError(f"{path}: mask values are not boolean")
        m = txt == "true"
    m.index = m.index.astype(str)
    if m.index.has_duplicates:
        raise InputError(f"{path}: duplicated gene names")
    return m


def read_pathway(path, methods):
    t = pd.read_csv(path)
    need = ["gs_name", "total_n_genes", "total_genes_overlap", "method"]
    if any(c not in t.columns for c in need):
        raise InputError(f"{path}: columns {need} expected, found {list(t.columns)}")
    back = {r_make_names(m): m for m in methods}
    unknown = sorted(set(t["method"]) - set(back))
    if unknown:
        raise InputError(f"{path}: unknown method names {unknown}")
    t = t[need].copy()
    t["method"] = t["method"].map(back)
    if t.duplicated(["gs_name", "method"]).any():
        raise InputError(f"{path}: duplicated (gs_name, method) rows")
    return t


def read_membership(path, collections=COLLECTIONS):
    """Gene-set membership (export_gene_sets.R) with the matched gene name of every symbol.

    Returns (membership, universe): the membership holds one row per collection, set and symbol,
    the universe one row per collection and set (total_n_genes = rows of the set in the MSigDB
    table, n_symbols = distinct symbols).
    """
    mem = pd.read_csv(path, dtype={"gene_symbol": str}, keep_default_na=False)
    need = ["collection", "gs_name", "gene_symbol", "total_n_genes"]
    if any(c not in mem.columns for c in need):
        raise InputError(f"{path}: columns {need} expected, found {list(mem.columns)}")
    absent = [c for c in collections if c not in set(mem["collection"])]
    if absent:
        raise InputError(f"{path}: no gene set of the collections {absent}")
    mem = mem[mem["collection"].isin(collections)].drop_duplicates(["collection", "gs_name", "gene_symbol"]).copy()
    mem["total_n_genes"] = mem["total_n_genes"].astype(int)
    mem["name"] = mem["gene_symbol"].map(match_name)
    universe = {}
    for c in collections:
        d = mem[mem["collection"] == c]
        u = d.groupby("gs_name").agg(total_n_genes=("total_n_genes", "first"), n_symbols=("gene_symbol", "nunique"),
                                     n_tot=("total_n_genes", "nunique")).reset_index()
        if (u["n_tot"] != 1).any():
            raise InputError(f"{path}: total_n_genes differs within a set of {c}")
        universe[c] = u.drop(columns="n_tot").sort_values("gs_name").reset_index(drop=True)
    return mem, universe


def load_run(root, run, with_tables=True, fractions=FRACTIONS, collections=COLLECTIONS, methods=METHODS):
    """Read the masks and, with_tables, the pathway tables of one run. Returns (masks, tables, file records).

    The masks keep the gene names of the files, in one order for every fraction. Without the
    pathway tables, tables is None.
    """
    folder = os.path.join(root, run)
    masks, tables, files = {}, {}, []
    for f in fractions:
        p = os.path.join(folder, "hvg", f"top_{f}_selected_hvg_per_method.csv")
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        masks[f] = read_mask(p, methods)
        files.append(file_record(run, p))
        for c in collections if with_tables else []:
            p = os.path.join(folder, "pathway", f"pathway_analysis_top_{f}_HVG_{c}.csv")
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            tables[(f, c)] = read_pathway(p, methods)
            files.append(file_record(run, p))
    genes = masks[fractions[0]].index
    for f in fractions[1:]:
        if not masks[f].index.equals(genes):
            if set(masks[f].index) != set(genes):
                raise InputError(f"{run}: the mask tables of fractions {fractions[0]} and {f} list different genes")
            masks[f] = masks[f].loc[genes]
    if "1.0" in masks and not masks["1.0"].values.all():
        raise InputError(f"{run}: the fraction 1.0 mask does not select every gene")
    if pd.Index(genes.map(match_name)).has_duplicates:
        raise InputError(f"{run}: two genes of the mask have the same name once '-', '/', ' ', ':' and '_' are replaced by '.'")
    return masks, (tables if with_tables else None), files


def indicator(pairs_set, pairs_gene, set_pos, gene_pos, n_sets, n_genes):
    """Sets by genes matrix (0 or 1) from the (set, gene) pairs whose gene is in the panel."""
    M = np.zeros((n_sets, n_genes), dtype=np.int32)
    keep = [g in gene_pos for g in pairs_gene]
    rows = [set_pos[s] for s, k in zip(pairs_set, keep) if k]
    cols = [gene_pos[g] for g, k in zip(pairs_gene, keep) if k]
    M[rows, cols] = 1
    return M


def run_sets_table(run, masks, tables, membership, universe, fractions=FRACTIONS, collections=COLLECTIONS,
                   methods=METHODS):
    """One row per collection, gene set, method and fraction for one run.

    K and observed come from the masks and the membership with the gene names matched. When the
    pathway tables are given, their counts are kept beside them and compared with them and with
    the counts of the symbols as MSigDB spells them. Returns (table, check rows, indicator
    matrices {collection: (set names, sets x genes)}, the genes of the mask matched to an MSigDB
    symbol only after the replacement).
    """
    if "1.0" not in fractions:
        raise InputError("fraction 1.0 is required: it gives K, the genes of each set in the panel")
    raw = masks[fractions[0]].index
    G = len(raw)
    pos_raw = {g: i for i, g in enumerate(raw)}
    pos_matched = {match_name(g): i for i, g in enumerate(raw)}
    out, checks, matrices = [], [], {}
    only_after = np.zeros(G, dtype=bool)
    for c in collections:
        uni = universe[c]
        sets = uni["gs_name"].tolist()
        set_pos = {s: i for i, s in enumerate(sets)}
        mem = membership[membership["collection"] == c]
        mm = mem.drop_duplicates(["gs_name", "name"])            # one (set, matched name) pair
        M = indicator(mm["gs_name"].values, mm["name"].values, set_pos, pos_matched, len(sets), G)
        M_exact = indicator(mem["gs_name"].values, mem["gene_symbol"].values, set_pos, pos_raw, len(sets), G)
        K, K_exact = M.sum(axis=1), M_exact.sum(axis=1)
        matrices[c] = (sets, M)
        only_after |= M.any(axis=0) & ~M_exact.any(axis=0)

        K_table = None
        if tables is not None:
            full = tables[("1.0", c)]
            k_stat = full.groupby("gs_name")["total_genes_overlap"].agg(["nunique", "count", "first"])
            if (k_stat["nunique"] != 1).any() or (k_stat["count"] != len(methods)).any():
                bad = k_stat[(k_stat["nunique"] != 1) | (k_stat["count"] != len(methods))].index.tolist()[:5]
                raise InputError(f"{run}, {c}: the overlap at fraction 1.0 of the pathway table is not identical across the "
                                 f"{len(methods)} methods, e.g. {bad}")
            unknown = sorted(set(full["gs_name"]) - set(sets))
            if unknown:
                raise InputError(f"{run}, {c}: sets of the pathway table absent from --gene-sets: {unknown[:5]}")
            K_table = k_stat["first"].reindex(sets).fillna(0).astype(int).values
            tn = full.drop_duplicates("gs_name").set_index("gs_name")["total_n_genes"]
            u = uni.set_index("gs_name").reindex(tn.index)
            tn_rows, tn_symbols = bool(tn.eq(u["total_n_genes"]).all()), bool(tn.eq(u["n_symbols"]).all())
            denominator = ("both" if tn_rows and tn_symbols else "msigdb_rows" if tn_rows
                           else "distinct_symbols" if tn_symbols else "other")
        for f in fractions:
            sel = masks[f][methods].values.astype(np.int32)                 # genes x methods
            obs, obs_exact = M @ sel, M_exact @ sel                        # sets x methods
            n_sel = sel.sum(axis=0)
            if tables is not None:
                t = tables[(f, c)]
                stray = sorted(set(t["gs_name"]) - set(sets))
                if stray:
                    raise InputError(f"{run}, {c}, fraction {f}: sets of the pathway table absent from --gene-sets: {stray[:5]}")
                tab = t.pivot(index="gs_name", columns="method", values="total_genes_overlap").reindex(index=sets, columns=methods)
                present = tab.notna().values
                tab = tab.fillna(0).astype(int).values                     # no row = zero overlap
                eq_m, eq_e = tab == obs, tab == obs_exact
                checks.append({"run": run, "collection": c, "fraction": float(f), "counts": int(tab.size),
                               "equal_to_names_matched": int(eq_m.sum()), "equal_to_exact_names": int(eq_e.sum()),
                               "equal_to_neither": int((~eq_m & ~eq_e).sum()),
                               "counts_changed_by_name_matching": int((obs != obs_exact).sum()),
                               "sets_K_changed_by_name_matching": int((K != K_exact).sum()),
                               "sets_K_differ_from_table": int((K != K_table).sum()),
                               "genes_matched_only_after_replacement": 0,  # of the run, filled below
                               "total_n_genes_of_table": denominator})
            for j, m in enumerate(methods):
                cols = {"run": run, "collection": c, "gs_name": sets, "method": m, "fraction": float(f),
                        "G": G, "n_selected": int(n_sel[j]), "K": K, "observed": obs[:, j],
                        "total_n_genes": uni["total_n_genes"].values, "n_symbols": uni["n_symbols"].values}
                if tables is not None:
                    cols.update({"K_table": K_table, "observed_table": tab[:, j], "row_in_table": present[:, j]})
                out.append(pd.DataFrame(cols))
    for row in checks:
        row["genes_matched_only_after_replacement"] = int(only_after.sum())
    symbols = membership.groupby("name")["gene_symbol"].agg(lambda x: ";".join(sorted(set(x))))
    names = pd.DataFrame({"run": run, "mask_name": raw[only_after],
                          "msigdb_symbol": [symbols[match_name(g)] for g in raw[only_after]]})
    s = pd.concat(out, ignore_index=True)
    if (s["observed"] > s["K"]).any() or (s["observed"] > s["n_selected"]).any():
        raise InputError(f"{run}: an overlap exceeds K or the number of selected genes")
    s["fraction_actual"] = s["n_selected"] / s["G"]
    s["expected"] = s["fraction_actual"] * s["K"]
    ok = s["expected"] > 0
    s["ratio"] = np.where(ok, s["observed"] / s["expected"].where(ok), np.nan)
    # central 95 percent interval of the overlap of a random gene set of the same size
    # (hypergeometric: population G, K genes of the set, n_selected draws), on the distinct (K, n) pairs
    u = s.loc[ok, ["G", "K", "n_selected"]].drop_duplicates()
    u["hyper_lo"] = stats.hypergeom.ppf(0.025, u["G"].values, u["K"].values, u["n_selected"].values)
    u["hyper_hi"] = stats.hypergeom.ppf(0.975, u["G"].values, u["K"].values, u["n_selected"].values)
    s = s.merge(u, on=["G", "K", "n_selected"], how="left")
    ok = s["expected"] > 0
    s["ratio_hyper_lo"] = s["hyper_lo"] / s["expected"].where(ok)
    s["ratio_hyper_hi"] = s["hyper_hi"] / s["expected"].where(ok)
    return s, checks, matrices, names


def table_convention(checks):
    """Per run: which counts the pathway tables hold (names_matched, exact_names, both or neither)."""
    rows = []
    for run, g in pd.DataFrame(checks).groupby("run", sort=False):
        n, a, b = g["counts"].sum(), g["equal_to_names_matched"].sum(), g["equal_to_exact_names"].sum()
        conv = "both" if (a == n and b == n) else "names_matched" if a == n else "exact_names" if b == n else "neither"
        rows.append({"run": run, "counts": int(n), "equal_to_names_matched": int(a), "equal_to_exact_names": int(b),
                     "equal_to_neither": int(g["equal_to_neither"].sum()), "pathway_tables_hold": conv,
                     "counts_changed_by_name_matching": int(g["counts_changed_by_name_matching"].sum()),
                     "genes_matched_only_after_replacement": int(g["genes_matched_only_after_replacement"].max()),
                     "total_n_genes_of_table": ";".join(sorted(set(g["total_n_genes_of_table"])))})
    return pd.DataFrame(rows)


def summarise_slides(sets, min_k):
    """Median ratio and quartiles over the sets with K >= min_k, per run, collection, method, fraction."""
    e = sets[sets["K"] >= min_k].copy()
    e["zero"] = e["observed"] == 0
    e["below"] = e["observed"] < e["hyper_lo"]
    e["above"] = e["observed"] > e["hyper_hi"]
    keys = ["run", "collection", "method", "fraction"]
    g = e.groupby(keys, sort=False)
    res = g.agg(G=("G", "first"), n_selected=("n_selected", "first"), fraction_actual=("fraction_actual", "first"),
                n_sets=("ratio", "size"), n_sets_zero_overlap=("zero", "sum"),
                ratio_median=("ratio", "median"),
                ratio_q1=("ratio", lambda x: np.quantile(x, 0.25)),
                ratio_q3=("ratio", lambda x: np.quantile(x, 0.75)),
                ratio_min=("ratio", "min"), ratio_max=("ratio", "max"),
                n_sets_below_random_interval=("below", "sum"),
                n_sets_above_random_interval=("above", "sum")).reset_index()
    res["ratio_iqr"] = res["ratio_q3"] - res["ratio_q1"]
    res["min_k"] = min_k
    return res


def random_slide_medians(run, G, matrices, n_by_fraction, min_k, n_random, seed_random, chunk=500):
    """Per-slide median ratio of random gene sets of the same size.

    Each draw is a random order of the G genes; its first n genes are the random gene set of size
    n, so the sets of one draw nest across fractions as the HVG sets do. Returns
    {(collection, fraction, n): array of n_random medians over the sets with K >= min_k}; the
    same position in every array is the same draw.
    """
    rng = np.random.default_rng([seed_random, zlib.crc32(run.encode())])
    kept = {}
    for c, (_, M) in matrices.items():
        M = M[M.sum(axis=1) >= min_k]
        rows, cols = np.nonzero(M)                                  # the (set, gene) pairs, set by set
        starts = np.concatenate([[0], np.cumsum(M.sum(axis=1))[:-1]])
        kept[c] = (cols, starts, M.sum(axis=1).astype(float))
    keys = [(c, f, n) for c in kept for f, ns in n_by_fraction.items() for n in ns]
    res = {k: np.ones(n_random) for k in keys}                      # n = G: every ratio is 1
    base = np.arange(G, dtype=np.int32)
    for start in range(0, n_random, chunk):
        size = min(chunk, n_random - start)
        rank = rng.permuted(np.tile(base, (size, 1)), axis=1)       # rank[d, g]: position of gene g in draw d
        for c, (cols, starts, K) in kept.items():
            member_rank = rank[:, cols]                             # draws x (set, gene) pairs
            for f, ns in n_by_fraction.items():
                for n in ns:
                    if n == G:
                        continue
                    obs = np.add.reduceat(member_rank < n, starts, axis=1, dtype=np.int32)   # draws x sets
                    res[(c, f, n)][start:start + size] = np.median(obs / (n / G * K), axis=1)
    return res


def distinct_selections(masks, fractions, methods):
    """Methods whose masks are identical at every fraction below 1 form one selection."""
    sig = {}
    for m in methods:
        h = hashlib.md5()
        for f in fractions:
            if float(f) < 1:
                h.update(np.packbits(masks[f][m].values).tobytes())
        sig.setdefault(h.hexdigest(), []).append(m)
    groups = list(sig.values())
    return len(groups), ";".join("=".join(g) for g in groups if len(g) > 1)


def boot_median(values, idx):
    """Median and percentile interval of the median over the resamples idx (n_boot x n)."""
    v = np.asarray(values, float)
    b = np.median(v[idx], axis=1)
    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_indices(n, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def pct(v):
    """Median and central 95 percent range of an array of draws."""
    return float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def slide_sets(slides, leave_out):
    """The sets of slides summarized: all, and all without the left-out runs (when any is given)."""
    runs = list(dict.fromkeys(slides["run"]))
    res = [("all", runs)]
    kept = [r for r in runs if r not in leave_out]
    if leave_out and len(kept) < len(runs):
        res.append(("without_left_out_runs", kept))
    return res


def random_slide_table(null, n_sets):
    """Per run, collection, fraction and n: the per-slide median under random selection."""
    rows = []
    for (run, c, f, n), v in null.items():
        med, lo, hi = pct(v)
        rows.append({"run": run, "collection": c, "fraction": float(f), "n_selected": n, "n_sets": n_sets[(run, c)],
                     "n_random": len(v), "random_mean": float(v.mean()), "random_median": med, "random_lo": lo,
                     "random_hi": hi, "p_random_above_1": float((v > 1 + TOL).mean()),
                     "p_random_below_1": float((v < 1 - TOL).mean()), "p_random_equal_1": float((np.abs(v - 1) <= TOL).mean())})
    return pd.DataFrame(rows)


def summarise_across(slides, null, n_boot, seed, leave_out=()):
    """Median across slides of the per-slide median: bootstrap over slides and the random reference."""
    rows = []
    for c, sc in slides.groupby("collection", sort=False):
        wide = sc.pivot(index="run", columns=["method", "fraction"], values="ratio_median")
        nsel = sc.pivot(index="run", columns=["method", "fraction"], values="n_selected")
        pos = sc.pivot(index="run", columns=["method", "fraction"], values="vs_random")
        for label, runs in slide_sets(sc, set(leave_out)):
            w = wide.loc[runs]
            idx = boot_indices(len(w), n_boot, seed)
            cache = {}
            for (m, f) in w.columns:
                v = w[(m, f)].values
                med, lo, hi = boot_median(v, idx)
                key = tuple((r, c, f, int(nsel.loc[r, (m, f)])) for r in runs)
                if key not in cache:
                    A = np.vstack([null[k] for k in key])               # slides x draws, independent between slides
                    cache[key] = (pct(np.median(A, axis=0)), pct((A > 1 + TOL).sum(axis=0)), pct((A < 1 - TOL).sum(axis=0)))
                (rmed, rlo, rhi), above, below = cache[key]
                p = pos.loc[runs, (m, f)]
                rows.append({"collection": c, "slide_set": label, "method": m, "fraction": f, "n_slides": len(v),
                             "median_of_slide_medians": med, "boot_lo": lo, "boot_hi": hi,
                             "min_slide_median": float(v.min()), "max_slide_median": float(v.max()),
                             "random_median_of_slide_medians": rmed, "random_lo": rlo, "random_hi": rhi,
                             "median_vs_random_range": "above" if med > rhi + TOL else "below" if med < rlo - TOL else "within",
                             "n_slides_above_random_range": int((p == "above").sum()),
                             "n_slides_within_random_range": int((p == "within").sum()),
                             "n_slides_below_random_range": int((p == "below").sum()),
                             "n_slides_above_1": int((v > 1 + TOL).sum()), "n_slides_below_1": int((v < 1 - TOL).sum()),
                             "n_slides_equal_1": int((np.abs(v - 1) <= TOL).sum()),
                             "random_n_slides_above_1": above[0], "random_n_slides_above_1_lo": above[1],
                             "random_n_slides_above_1_hi": above[2], "random_n_slides_below_1": below[0],
                             "random_n_slides_below_1_lo": below[1], "random_n_slides_below_1_hi": below[2],
                             "n_boot": n_boot, "seed": seed})
    return pd.DataFrame(rows)


def spread_tables(slides, null, selections, n_boot, seed, leave_out=()):
    """Spread across methods of the per-slide median, against the spread across random gene sets.

    The spread is the range (maximum minus minimum) of the per-slide median over the methods. Its
    random reference on a slide is the range over d random gene sets of the same size, d being the
    number of distinct HVG selections of the slide: the draws are taken d at a time, the same
    groups at every fraction. Returns (per slide, across slides, between pairs of fractions).
    """
    per_slide, groups = [], {}
    for (run, c, f), g in slides.groupby(["run", "collection", "fraction"], sort=False):
        d, same = selections[run]
        v = g.set_index("method")["ratio_median"]
        lo, hi = float(v.min()), float(v.max())
        n_ref = int(g["n_selected"].mode().iloc[0])                 # the methods select the same number of genes
        draws = null[(run, c, f, n_ref)]
        k = len(draws) // d
        grp = draws[:k * d].reshape(k, d)
        rr = grp.max(axis=1) - grp.min(axis=1)                      # range over d random gene sets, k groups
        groups[(run, c, f)] = rr
        rmed, rlo, rhi = pct(rr)
        per_slide.append({"run": run, "collection": c, "fraction": f, "n_methods": len(v), "n_distinct_selections": d,
                          "identical_selections": same, "min_method_median": lo, "max_method_median": hi,
                          "range": hi - lo, "fold": hi / lo if lo > 0 else np.nan,
                          "methods_at_min": ";".join(v.index[np.abs(v.values - lo) <= TOL]),
                          "methods_at_max": ";".join(v.index[np.abs(v.values - hi) <= TOL]),
                          "n_random_groups": k, "random_range_median": rmed, "random_range_lo": rlo, "random_range_hi": rhi,
                          "range_over_random": (hi - lo) / rmed if rmed > 0 else np.nan,
                          "range_vs_random": "above" if hi - lo > rhi + TOL else "below" if hi - lo < rlo - TOL else "within"})
    per_slide = pd.DataFrame(per_slide)
    summ, pairs = [], []
    for c, g in per_slide.groupby("collection", sort=False):
        order = list(dict.fromkeys(g["run"]))
        wide = g.pivot(index="run", columns="fraction", values="range")
        rel = g.pivot(index="run", columns="fraction", values="range_over_random")
        rnd = g.pivot(index="run", columns="fraction", values="random_range_median")
        pos = g.pivot(index="run", columns="fraction", values="range_vs_random")
        for slabel, runs in slide_sets(g, set(leave_out)):
            runs = [r for r in order if r in runs]
            w, wr, wn, wp = wide.loc[runs], rel.loc[runs], rnd.loc[runs], pos.loc[runs]
            idx = boot_indices(len(w), n_boot, seed)
            for f in w.columns:
                med, lo, hi = boot_median(w[f].values, idx)
                rmed, rlo, rhi = boot_median(wr[f].values, idx)
                summ.append({"collection": c, "slide_set": slabel, "fraction": f, "n_slides": len(w),
                             "median_range": med, "boot_lo": lo, "boot_hi": hi, "min_range": float(w[f].min()),
                             "max_range": float(w[f].max()), "median_random_range": float(np.median(wn[f].values)),
                             "median_range_over_random": rmed, "range_over_random_boot_lo": rlo,
                             "range_over_random_boot_hi": rhi,
                             "n_slides_range_above_random_range": int((wp[f] == "above").sum()),
                             "n_slides_range_within_random_range": int((wp[f] == "within").sum()),
                             "n_slides_range_below_random_range": int((wp[f] == "below").sum()),
                             "n_boot": n_boot, "seed": seed})
            for fa, fb in SPREAD_PAIRS:
                fa, fb = float(fa), float(fb)
                if fa not in w.columns or fb not in w.columns:
                    continue
                diff = (w[fa] - w[fb]).values
                med, lo, hi = boot_median(diff, idx)
                rdiff = (wr[fa] - wr[fb]).values
                rmed, rlo, rhi = boot_median(rdiff, idx)
                k = min(len(groups[(r, c, fa)]) for r in runs)      # random groups available on every slide
                narrower = np.vstack([groups[(r, c, fa)][:k] < groups[(r, c, fb)][:k] - TOL for r in runs]).sum(axis=0)
                nmed, nlo, nhi = pct(narrower)
                pairs.append({"collection": c, "slide_set": slabel, "fraction_a": fa, "fraction_b": fb, "n_slides": len(w),
                              "n_slides_a_narrower": int((diff < -TOL).sum()), "n_slides_equal": int((np.abs(diff) <= TOL).sum()),
                              "n_slides_a_wider": int((diff > TOL).sum()), "median_difference_a_minus_b": med,
                              "boot_lo": lo, "boot_hi": hi,
                              "random_n_slides_a_narrower": nmed, "random_n_slides_a_narrower_lo": nlo,
                              "random_n_slides_a_narrower_hi": nhi,
                              "n_slides_a_lower_over_random": int((rdiff < -TOL).sum()),
                              "n_slides_a_higher_over_random": int((rdiff > TOL).sum()),
                              "median_difference_over_random_a_minus_b": rmed, "over_random_boot_lo": rlo,
                              "over_random_boot_hi": rhi, "n_boot": n_boot, "seed": seed})
    return per_slide, pd.DataFrame(summ), pd.DataFrame(pairs)


def sort_table(df, runs):
    """Rows in a fixed order: collection, slide set, run list order, set, method, fraction."""
    rank = {"collection": {c: i for i, c in enumerate(COLLECTIONS)}, "run": {r: i for i, r in enumerate(runs)},
            "method": {m: i for i, m in enumerate(METHODS)}}
    keys = [k for k in ["collection", "slide_set", "run", "gs_name", "method", "fraction", "fraction_a", "fraction_b"]
            if k in df.columns]
    tmp = pd.DataFrame({k: df[k].map(rank[k]) if k in rank else df[k] for k in keys}, index=df.index)
    return df.loc[tmp.sort_values(keys, kind="stable").index].reset_index(drop=True)


def git_state(path):
    try:
        head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--", path], capture_output=True, text=True,
                               check=True).stdout.strip()
        return {"commit": head, "uncommitted_changes_in_folder": bool(dirty)}
    except Exception as exc:                       # not a git checkout: recorded, not fatal
        return {"commit": None, "error": str(exc)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="cohort output root, one folder per run")
    ap.add_argument("--out", required=True, help="output folder (created; never a run folder)")
    ap.add_argument("--status", required=True, choices=["preview", "final"],
                    help="stamp of every row and of the manifest. final needs every run of the run list")
    ap.add_argument("--note", default="", help="one sentence recorded with the status")
    ap.add_argument("--gene-sets", required=True, help="gene-set membership written by export_gene_sets.R")
    ap.add_argument("--datasets", default=DEFAULT_DATASETS, help="run list (columns run, slide, platform, panel, ...)")
    ap.add_argument("--min-k", type=int, default=10, help="sets with at least this many panel genes enter the summaries")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples over slides")
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the bootstrap")
    ap.add_argument("--n-random", type=int, default=100000, help="random gene sets per slide of the random reference")
    ap.add_argument("--seed-random", type=int, default=SEED_RANDOM, help="seed of the random gene sets")
    ap.add_argument("--leave-out-runs", default="", help="comma-separated runs: the across-slide tables are also given without them")
    ap.add_argument("--pathway-tables", default="check", choices=["check", "skip", "only"],
                    help="check: compare the pathway tables of the runs with the counts of the masks; skip: read the masks "
                         "and the gene sets only; only: write the comparison and nothing else")
    ap.add_argument("--tables-check", default="stop", choices=["stop", "report"],
                    help="what to do when the pathway tables of a run differ from the counts of the masks")
    ap.add_argument("--allow-missing", action="store_true", help="continue with the runs present under --root")
    args = ap.parse_args(argv)

    root = args.root
    with_tables, tables_only = args.pathway_tables != "skip", args.pathway_tables == "only"
    leave_out = [x for x in args.leave_out_runs.split(",") if x]
    ds = pd.read_csv(args.datasets)
    runs = ds["run"].tolist()
    unknown = [r for r in leave_out if r not in runs]
    if unknown:
        ap.error(f"--leave-out-runs not in the run list: {unknown}")
    missing = [r for r in runs if not os.path.isdir(os.path.join(root, r))]
    if missing and not args.allow_missing:
        sys.exit(f"runs of the run list without a folder under {root}: {missing} (use --allow-missing to continue)")
    if missing and args.status == "final":
        sys.exit(f"--status final needs every run of the run list; missing under {root}: {missing}")
    runs = [r for r in runs if r not in missing]
    if os.path.realpath(args.out).startswith(os.path.realpath(root) + os.sep):
        sys.exit("--out must not be inside the cohort root")
    os.makedirs(args.out, exist_ok=True)
    print(f"status: {args.status.upper()}" + (f" ({args.note})" if args.note else ""))
    print(f"root: {root}")

    membership, universe = read_membership(args.gene_sets)
    parts, checks, names, null, n_sets, selections, files, n_differs = [], [], [], {}, {}, {}, [], []
    for r in runs:
        masks, tables, recs = load_run(root, r, with_tables)
        files += recs
        s, chk, matrices, nm = run_sets_table(r, masks, tables, membership, universe)
        checks += chk
        if tables_only:
            continue
        parts.append(s)
        names.append(nm)
        G = len(masks[FRACTIONS[0]])
        n_by_fraction = {f: sorted(set(int(x) for x in masks[f].sum(axis=0))) for f in FRACTIONS}
        if any(len(v) > 1 for v in n_by_fraction.values()):
            n_differs.append(r)
        for c, (_, M) in matrices.items():
            n_sets[(r, c)] = int((M.sum(axis=1) >= args.min_k).sum())
        empty = [c for c in COLLECTIONS if n_sets[(r, c)] == 0]
        if empty:
            sys.exit(f"{r}: no set with K >= {args.min_k} in {empty}")
        for (c, f, n), v in random_slide_medians(r, G, matrices, n_by_fraction, args.min_k, args.n_random,
                                                 args.seed_random).items():
            null[(r, c, float(f), n)] = v
        selections[r] = distinct_selections(masks, FRACTIONS, METHODS)

    holds, differ, compared, changed = {}, [], 0, None
    if with_tables:
        check = pd.DataFrame(checks)
        check["status"] = args.status
        check.to_csv(os.path.join(args.out, "pathway_table_check.csv"), index=False)
        conv = table_convention(checks)
        conv["status"] = args.status
        conv.to_csv(os.path.join(args.out, "pathway_table_check_runs.csv"), index=False)
        holds = conv["pathway_tables_hold"].value_counts().to_dict()
        differ = conv[conv["equal_to_names_matched"] != conv["counts"]]["run"].tolist()
        compared, changed = int(conv["counts"].sum()), int(conv["counts_changed_by_name_matching"].sum())
        print(f"pathway tables against the masks, runs by what their tables hold: {holds}")
        print(f"  counts compared {compared}; equal to the counts of the masks with the gene names matched "
              f"{int(conv['equal_to_names_matched'].sum())}; runs that differ: {differ}")
        if differ and args.tables_check == "stop":
            sys.exit(f"the pathway tables of {differ} differ from the counts of the masks with the gene names matched "
                     f"(see {os.path.join(args.out, 'pathway_table_check.csv')}): stop. "
                     f"--tables-check report continues with the counts of the masks")
        if tables_only:
            print(f"runs: {len(runs)} (missing: {missing}); comparison written to {args.out}")
            return
    names = pd.concat(names, ignore_index=True)
    names.assign(status=args.status).to_csv(os.path.join(args.out, "pathway_names_matched_after_replacement.csv"), index=False)

    sets = pd.concat(parts, ignore_index=True)
    meta = ds.set_index("run")[["slide", "platform", "panel", "tissue"]]
    sets = sets.join(meta, on="run")
    sets["in_summary"] = sets["K"] >= args.min_k

    random_slides = random_slide_table(null, n_sets)
    slides = summarise_slides(sets, args.min_k).join(meta, on="run")
    slides = slides.merge(random_slides[["run", "collection", "fraction", "n_selected", "random_median", "random_lo",
                                         "random_hi"]], on=["run", "collection", "fraction", "n_selected"], how="left")
    if slides["random_median"].isna().any():
        raise InputError("a per-slide summary has no random reference")
    slides["vs_random"] = np.where(slides["ratio_median"] > slides["random_hi"] + TOL, "above",
                                   np.where(slides["ratio_median"] < slides["random_lo"] - TOL, "below", "within"))
    summary = summarise_across(slides, null, args.n_boot, args.seed, leave_out)
    spread, spread_summary, spread_pairs = spread_tables(slides, null, selections, args.n_boot, args.seed, leave_out)
    random_slides = random_slides.join(meta, on="run")
    random_slides["seed_random"] = args.seed_random

    set_cols = ["run", "slide", "platform", "panel", "tissue", "collection", "gs_name", "method", "fraction",
                "fraction_actual", "G", "n_selected", "K", "observed", "expected", "ratio", "hyper_lo", "hyper_hi",
                "ratio_hyper_lo", "ratio_hyper_hi", "in_summary"] + \
               (["K_table", "observed_table", "row_in_table"] if with_tables else []) + ["total_n_genes", "n_symbols"]
    slide_cols = ["run", "slide", "platform", "panel", "tissue", "collection", "method", "fraction", "fraction_actual",
                  "G", "n_selected", "min_k", "n_sets", "n_sets_zero_overlap", "ratio_median", "ratio_q1", "ratio_q3",
                  "ratio_iqr", "ratio_min", "ratio_max", "n_sets_below_random_interval",
                  "n_sets_above_random_interval", "random_median", "random_lo", "random_hi", "vs_random"]
    rnd_cols = ["run", "slide", "platform", "panel", "tissue", "collection", "fraction", "n_selected", "n_sets",
                "n_random", "seed_random", "random_mean", "random_median", "random_lo", "random_hi", "p_random_above_1",
                "p_random_below_1", "p_random_equal_1"]
    outputs = {"pathway_ratio_sets.csv": sets[set_cols], "pathway_ratio_slides.csv": slides[slide_cols],
               "pathway_ratio_summary.csv": summary, "pathway_ratio_random_slides.csv": random_slides[rnd_cols],
               "pathway_ratio_spread_slides.csv": spread, "pathway_ratio_spread_summary.csv": spread_summary,
               "pathway_ratio_spread_pairs.csv": spread_pairs}
    outputs = {name: sort_table(df, runs).assign(status=args.status) for name, df in outputs.items()}
    for name, df in outputs.items():
        df.to_csv(os.path.join(args.out, name), index=False)
    np.savez_compressed(os.path.join(args.out, "pathway_ratio_random_draws.npz"),
                        **{f"{r}|{c}|{f:g}|{n}": v.astype(np.float32) for (r, c, f, n), v in null.items()})

    import scipy
    manifest = {
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": args.status, "note": args.note, "root": os.path.abspath(root),
        "script": os.path.abspath(__file__), "code": git_state(HERE), "command": [sys.executable] + sys.argv,
        "out": os.path.abspath(args.out), "datasets": os.path.abspath(args.datasets), "datasets_md5": md5sum(args.datasets),
        "runs": runs, "runs_missing": missing, "leave_out_runs": leave_out, "methods": METHODS,
        "fractions": [float(f) for f in FRACTIONS], "collections": COLLECTIONS, "min_k": args.min_k,
        "n_boot": args.n_boot, "seed": args.seed, "n_random": args.n_random, "seed_random": args.seed_random,
        "counts": "K and observed are counted from the masks and --gene-sets with the gene names matched "
                  "('-', '/', ' ', ':' and '_' replaced by '.')",
        "zero_overlap_rule": "a gene set without a selected gene at a fraction has an observed count of zero",
        "selected_fraction": "n_selected / G from the mask, not the nominal fraction",
        "random_reference": "per slide, n_random random orders of the G genes; the first n genes of an order are the "
                            "random gene set at each fraction (nested); statistics as for the HVG sets",
        "gene_sets": os.path.abspath(args.gene_sets), "gene_sets_md5": md5sum(args.gene_sets),
        "pathway_tables": args.pathway_tables, "pathway_tables_hold": holds, "pathway_tables_differ": differ,
        "tables_check": args.tables_check, "counts_compared_with_pathway_tables": compared,
        "counts_changed_by_name_matching": changed,
        "runs_with_genes_matched_only_after_replacement": int(names["run"].nunique()),
        "runs_whose_methods_select_different_numbers_of_genes": n_differs,
        "sets_per_collection": {c: int(len(universe[c])) for c in COLLECTIONS},
        "rows": {k: int(len(v)) for k, v in outputs.items()},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "inputs": files,
    }
    with open(os.path.join(args.out, "pathway_ratio_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)

    print(f"runs: {len(runs)} (missing: {missing})")
    print(f"runs with gene names matched only after the replacement: "
          f"{manifest['runs_with_genes_matched_only_after_replacement']}")
    if n_differs:
        print(f"WARNING: the methods select different numbers of genes at a fraction on {n_differs}; the random "
              f"reference of the spread uses the most frequent number")
    for k, v in outputs.items():
        print(f"{k}: {len(v)} rows")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
