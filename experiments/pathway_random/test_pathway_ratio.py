"""Tests of compute_pathway_ratio.py on a small synthetic cohort (in process, no network).

Run: python -m pytest -p no:cacheprovider experiments/pathway_random/test_pathway_ratio.py

The panel holds three hyphenated symbols (HLA-A, HLA-B, HLA-DRA). As in the pipeline, the mask
tables spell them with a dot. The pathway tables are written with the names matched (the
default) or with the symbols as MSigDB spells them (tables="exact": the hyphenated symbols
overlap no set), which the comparison with the masks must report.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import compute_pathway_ratio as cpr

G = 40
GENES = ["HLA-A", "HLA-B", "HLA-DRA"] + [f"g{i}" for i in range(3, G)]      # the symbols as MSigDB writes them
MASK_NAMES = [cpr.match_name(g) for g in GENES]                             # the names of the mask tables
SETS = {"Hallmarks": {"S_FIRST": GENES[0:12], "S_LATE": GENES[20:32], "S_SMALL": GENES[0:5],
                      "S_ABSENT": ["x1", "x2", "x3"]},
        "CellAtlas": {"MP_A": GENES[5:15]}}


def write_run(root, run, order_of, tables="matched", corrupt=None, k_break=None):
    """Masks select the first floor(f * G) genes of a method-specific order; pathway tables as the pipeline writes them."""
    os.makedirs(os.path.join(root, run, "hvg"))
    os.makedirs(os.path.join(root, run, "pathway"))
    for f in cpr.FRACTIONS:
        n = int(np.floor(float(f) * G))
        mask = pd.DataFrame({m: [g in set(order_of(m)[:n]) for g in GENES] for m in cpr.METHODS}, index=MASK_NAMES)
        mask.to_csv(os.path.join(root, run, "hvg", f"top_{f}_selected_hvg_per_method.csv"))
        for c, sets in SETS.items():
            rows = []
            for m in cpr.METHODS:
                sel = set(mask.index[mask[m]])
                for name, genes in sets.items():
                    symbols = genes if tables == "exact" else [cpr.match_name(g) for g in genes]
                    k = len(sel & set(symbols))
                    if k:                                   # the pipeline writes no row for a zero overlap
                        rows.append({"gs_name": name, "total_n_genes": len(genes) + 3, "total_genes_overlap": k,
                                     "percentage_overlap": 100 * k / (len(genes) + 3), "method": cpr.r_make_names(m)})
            t = pd.DataFrame(rows, columns=["gs_name", "total_n_genes", "total_genes_overlap", "percentage_overlap", "method"])
            if corrupt == (f, c):
                t.loc[t.index[0], "total_genes_overlap"] += 5
            if k_break == (f, c):
                t.loc[(t["gs_name"] == t["gs_name"].iloc[0]) & (t["method"] == "tmm"), "total_genes_overlap"] -= 1
            t.to_csv(os.path.join(root, run, "pathway", f"pathway_analysis_top_{f}_HVG_{c}.csv"), index=False)


def forward(method):
    return GENES if method == "none" else GENES[::-1]


def add_run(cohort, run, **kwargs):
    write_run(str(cohort / "root"), run, forward, **kwargs)
    ds = pd.read_csv(cohort / "datasets.csv")
    ds.loc[len(ds)] = [run, run.lower(), "CosMx", "p", "t"]
    ds.to_csv(cohort / "datasets.csv", index=False)


@pytest.fixture()
def cohort(tmp_path):
    root = tmp_path / "root"
    for run in ["RUN-A", "RUN-B", "RUN-C"]:
        write_run(str(root), run, forward)
    ds = pd.DataFrame({"run": ["RUN-A", "RUN-B", "RUN-C"], "slide": ["a", "b", "c"], "platform": ["CosMx", "Xenium", "MERSCOPE"],
                       "panel": ["p"] * 3, "tissue": ["t"] * 3})
    ds.to_csv(tmp_path / "datasets.csv", index=False)
    mem = pd.DataFrame([{"collection": c, "gs_name": s, "gene_symbol": g, "total_n_genes": len(genes) + 3}
                        for c, sets in SETS.items() for s, genes in sets.items() for g in genes])
    mem.to_csv(tmp_path / "gene_sets.csv", index=False)
    return tmp_path


def run_main(cohort, *extra, status="preview", out="out"):
    out = cohort / out
    argv = ["--root", str(cohort / "root"), "--out", str(out), "--datasets", str(cohort / "datasets.csv"),
            "--gene-sets", str(cohort / "gene_sets.csv"), "--status", status, "--n-boot", "200", "--n-random", "400", *extra]
    cpr.main(argv)
    return out


def test_hyphenated_symbols_are_counted_and_agree_with_the_pathway_tables(cohort):
    out = run_main(cohort)
    s = pd.read_csv(out / "pathway_ratio_sets.csv")
    a = s[(s.run == "RUN-A") & (s.method == "none") & (s.fraction == 0.25) & (s.collection == "Hallmarks")].set_index("gs_name")
    # n = 10 of 40 genes selected (the first ten): 10 of the 12 genes of S_FIRST, three of them hyphenated
    assert a.loc["S_FIRST", ["G", "n_selected", "K", "observed"]].tolist() == [40, 10, 12, 10]
    assert a.loc["S_FIRST", ["K_table", "observed_table"]].tolist() == [12, 10]
    assert a.loc["S_SMALL", "K"] == 5
    conv = pd.read_csv(out / "pathway_table_check_runs.csv").set_index("run")
    assert set(conv["pathway_tables_hold"]) == {"names_matched"} and (conv["equal_to_names_matched"] == conv["counts"]).all()
    assert (conv["genes_matched_only_after_replacement"] == 3).all()
    assert (pd.read_csv(out / "pathway_table_check.csv")["sets_K_differ_from_table"] == 0).all()
    names = pd.read_csv(out / "pathway_names_matched_after_replacement.csv")
    assert names[names.run == "RUN-A"][["mask_name", "msigdb_symbol"]].values.tolist() == [
        ["HLA.A", "HLA-A"], ["HLA.B", "HLA-B"], ["HLA.DRA", "HLA-DRA"]]
    man = json.load(open(out / "pathway_ratio_manifest.json"))
    assert man["pathway_tables_hold"] == {"names_matched": 3} and man["pathway_tables_differ"] == []
    assert man["runs_with_genes_matched_only_after_replacement"] == 3


def test_pathway_tables_without_the_names_matched_are_reported(cohort):
    add_run(cohort, "RUN-X", tables="exact")
    with pytest.raises(SystemExit, match="RUN-X.*differ from the counts of the masks"):
        run_main(cohort)
    conv = pd.read_csv(cohort / "out" / "pathway_table_check_runs.csv").set_index("run")
    assert conv.loc["RUN-X", "pathway_tables_hold"] == "exact_names"
    assert conv.loc["RUN-X", "equal_to_names_matched"] < conv.loc["RUN-X", "counts"]
    chk = pd.read_csv(cohort / "out" / "pathway_table_check.csv")
    assert chk[(chk.run == "RUN-X") & (chk.collection == "Hallmarks")]["sets_K_differ_from_table"].min() == 2
    out = run_main(cohort, "--tables-check", "report")
    s = pd.read_csv(out / "pathway_ratio_sets.csv")
    a = s[(s.run == "RUN-X") & (s.method == "none") & (s.fraction == 0.25) & (s.gs_name == "S_FIRST")].iloc[0]
    assert [a["K"], a["observed"], a["K_table"], a["observed_table"]] == [12, 10, 9, 7]
    assert json.load(open(out / "pathway_ratio_manifest.json"))["pathway_tables_differ"] == ["RUN-X"]


def test_masks_alone_give_the_same_tables(cohort):
    with_tables = run_main(cohort)
    ref = {n: pd.read_csv(with_tables / n) for n in ["pathway_ratio_sets.csv", "pathway_ratio_slides.csv",
                                                     "pathway_ratio_summary.csv", "pathway_ratio_spread_summary.csv"]}
    for run in ["RUN-A", "RUN-B", "RUN-C"]:
        os.rename(cohort / "root" / run / "pathway", cohort / "root" / run / "pathway_elsewhere")
    with pytest.raises(FileNotFoundError):
        run_main(cohort, out="out_check")
    out = run_main(cohort, "--pathway-tables", "skip", out="out_skip")
    assert not (out / "pathway_table_check_runs.csv").exists() and (out / "pathway_names_matched_after_replacement.csv").exists()
    for n, t in ref.items():
        pd.testing.assert_frame_equal(t.drop(columns=["K_table", "observed_table", "row_in_table"], errors="ignore"),
                                      pd.read_csv(out / n))
    man = json.load(open(out / "pathway_ratio_manifest.json"))
    assert man["pathway_tables"] == "skip" and man["counts_compared_with_pathway_tables"] == 0
    assert all("/pathway/" not in f["file"] for f in man["inputs"])


def test_comparison_alone(cohort):
    out = run_main(cohort, "--pathway-tables", "only", out="out_only")
    assert sorted(os.listdir(out)) == ["pathway_table_check.csv", "pathway_table_check_runs.csv"]
    assert set(pd.read_csv(out / "pathway_table_check_runs.csv")["pathway_tables_hold"]) == {"names_matched"}
    add_run(cohort, "RUN-X", tables="exact")
    with pytest.raises(SystemExit, match="RUN-X.*differ from the counts of the masks"):
        run_main(cohort, "--pathway-tables", "only", out="out_only")


def test_ratio_zero_rule_and_interval(cohort):
    out = run_main(cohort)
    s = pd.read_csv(out / "pathway_ratio_sets.csv")
    a = s[(s.run == "RUN-A") & (s.method == "none") & (s.fraction == 0.25) & (s.collection == "Hallmarks")].set_index("gs_name")
    assert a.loc["S_FIRST", "expected"] == pytest.approx(10 / 40 * 12)
    assert a.loc["S_FIRST", "ratio"] == pytest.approx(10 / 3)
    assert a.loc["S_LATE", "observed"] == 0 and not a.loc["S_LATE", "row_in_table"]
    assert a.loc["S_LATE", "ratio"] == 0
    assert a.loc["S_FIRST", "hyper_lo"] == stats.hypergeom.ppf(0.025, 40, 12, 10)
    assert a.loc["S_FIRST", "hyper_hi"] == stats.hypergeom.ppf(0.975, 40, 12, 10)
    assert a.loc["S_FIRST", "ratio_hyper_hi"] == pytest.approx(stats.hypergeom.ppf(0.975, 40, 12, 10) / 3)
    # a set without any gene in the panel keeps its counts and has no ratio and no interval
    assert a.loc["S_ABSENT", "K"] == 0 and np.isnan(a.loc["S_ABSENT", "ratio"]) and np.isnan(a.loc["S_ABSENT", "hyper_lo"])
    assert not a.loc["S_SMALL", "in_summary"] and a.loc["S_FIRST", "in_summary"]
    # no selection: every set with panel genes is at the random rate
    full = s[(s.fraction == 1.0) & (s.K > 0)]
    assert np.allclose(full["ratio"], 1.0)


def test_slide_and_across_slide_summaries(cohort):
    out = run_main(cohort)
    sl = pd.read_csv(out / "pathway_ratio_slides.csv")
    r = sl[(sl.run == "RUN-A") & (sl.method == "none") & (sl.fraction == 0.25) & (sl.collection == "Hallmarks")].iloc[0]
    # sets with K >= 10: S_FIRST (ratio 10/3) and S_LATE (ratio 0, kept)
    assert r["n_sets"] == 2 and r["n_sets_zero_overlap"] == 1
    assert r["ratio_median"] == pytest.approx(10 / 6)
    assert r["ratio_q1"] == pytest.approx(10 / 12) and r["ratio_q3"] == pytest.approx(30 / 12)
    su = pd.read_csv(out / "pathway_ratio_summary.csv")
    row = su[(su.collection == "Hallmarks") & (su.method == "none") & (su.fraction == 0.25)].iloc[0]
    assert row["n_slides"] == 3 and row["median_of_slide_medians"] == pytest.approx(10 / 6)
    assert row["n_slides_above_1"] == 3 and row["seed"] == cpr.SEED
    v = sl[(sl.collection == "Hallmarks") & (sl.method == "none") & (sl.fraction == 0.25)]["ratio_median"].values
    idx = np.random.default_rng(cpr.SEED).integers(0, 3, size=(200, 3))
    assert row["boot_lo"] == pytest.approx(np.percentile(np.median(v[idx], axis=1), 2.5))
    sp = pd.read_csv(out / "pathway_ratio_spread_slides.csv")
    one = sp[(sp.run == "RUN-A") & (sp.collection == "Hallmarks") & (sp.fraction == 0.25)].iloc[0]
    # the other ten methods select the last ten genes: S_FIRST 0, S_LATE 2 of 12 (ratio 2/3), median 1/3
    assert one["range"] == pytest.approx(10 / 6 - 1 / 3) and one["methods_at_max"] == "none"
    # ten methods share one mask: two distinct selections, so the random spread is taken over two random gene sets
    assert one["n_distinct_selections"] == 2 and one["n_random_groups"] == 200
    assert one["identical_selections"].split("=")[0] == "cpm" and len(one["identical_selections"].split("=")) == 10
    assert one["range_over_random"] == pytest.approx(one["range"] / one["random_range_median"])


def test_random_reference(cohort):
    out = run_main(cohort, "--n-random", "4000")
    rnd = pd.read_csv(out / "pathway_ratio_random_slides.csv")
    assert set(rnd["n_random"]) == {4000} and set(rnd["seed_random"]) == {cpr.SEED_RANDOM}
    # no selection: a random gene set of all genes has ratio 1
    full = rnd[rnd.fraction == 1.0]
    assert (full[["random_mean", "random_median", "random_lo", "random_hi"]] == 1).all().all()
    # one set in the collection: the per-slide median is the ratio of that set, a hypergeometric count over its expectation
    one = rnd[(rnd.run == "RUN-A") & (rnd.collection == "CellAtlas") & (rnd.fraction == 0.25)].iloc[0]
    assert one["n_sets"] == 1 and one["n_selected"] == 10
    assert one["random_mean"] == pytest.approx(1.0, abs=0.03)
    draws = np.load(out / "pathway_ratio_random_draws.npz")["RUN-A|CellAtlas|0.25|10"]
    counts = np.rint(draws * (10 / 40 * 10)).astype(int)
    assert np.allclose(counts, draws * 2.5, atol=1e-5)
    expected = stats.hypergeom.pmf(np.arange(11), 40, 10, 10)
    assert np.abs(np.bincount(counts, minlength=11) / 4000 - expected).max() < 0.03
    # the draws nest across fractions: the count of a draw never decreases with the fraction
    half = np.load(out / "pathway_ratio_random_draws.npz")["RUN-A|CellAtlas|0.5|20"]
    assert (np.rint(half * (20 / 40 * 10)) >= counts).all()
    # two sets with K >= 10 in Hallmarks: the median of two ratios has mean 1 as well, and the per-slide rows carry it
    sl = pd.read_csv(out / "pathway_ratio_slides.csv")
    r = sl[(sl.run == "RUN-A") & (sl.method == "none") & (sl.fraction == 0.25) & (sl.collection == "Hallmarks")].iloc[0]
    ref = rnd[(rnd.run == "RUN-A") & (rnd.collection == "Hallmarks") & (rnd.fraction == 0.25)].iloc[0]
    assert r["random_lo"] == ref["random_lo"] and r["random_hi"] == ref["random_hi"]
    assert r["vs_random"] == ("above" if r["ratio_median"] > r["random_hi"] else "within")
    su = pd.read_csv(out / "pathway_ratio_summary.csv")
    row = su[(su.collection == "Hallmarks") & (su.method == "none") & (su.fraction == 0.25)].iloc[0]
    assert row["n_slides_above_random_range"] + row["n_slides_within_random_range"] + row["n_slides_below_random_range"] == 3
    assert row["random_lo"] <= row["random_median_of_slide_medians"] <= row["random_hi"]


def test_same_seeds_same_tables(cohort):
    a = run_main(cohort)
    ta = {n: pd.read_csv(a / n) for n in ["pathway_ratio_summary.csv", "pathway_ratio_random_slides.csv",
                                           "pathway_ratio_spread_pairs.csv"]}
    b = run_main(cohort)
    for n, t in ta.items():
        pd.testing.assert_frame_equal(t, pd.read_csv(b / n))
    c = run_main(cohort, "--seed-random", "1")
    assert not ta["pathway_ratio_random_slides.csv"].equals(pd.read_csv(c / "pathway_ratio_random_slides.csv"))


def test_status_stamp(cohort):
    out = run_main(cohort, "--leave-out-runs", "RUN-C", "--note", "synthetic")
    for name in ["pathway_ratio_sets.csv", "pathway_ratio_slides.csv", "pathway_ratio_summary.csv",
                 "pathway_ratio_random_slides.csv", "pathway_ratio_spread_slides.csv", "pathway_ratio_spread_summary.csv",
                 "pathway_ratio_spread_pairs.csv", "pathway_table_check.csv", "pathway_table_check_runs.csv"]:
        assert set(pd.read_csv(out / name)["status"]) == {"preview"}, name
    man = json.load(open(out / "pathway_ratio_manifest.json"))
    assert man["status"] == "preview" and man["note"] == "synthetic" and man["root"] == str(cohort / "root")
    su = pd.read_csv(out / "pathway_ratio_summary.csv")
    assert set(su[su.slide_set == "without_left_out_runs"]["n_slides"]) == {2} and set(su[su.slide_set == "all"]["n_slides"]) == {3}
    out = run_main(cohort, status="final")
    assert set(pd.read_csv(out / "pathway_ratio_summary.csv")["status"]) == {"final"}


def test_final_needs_every_run(cohort):
    ds = pd.read_csv(cohort / "datasets.csv")
    ds.loc[len(ds)] = ["RUN-Z", "z", "CosMx", "p", "t"]
    ds.to_csv(cohort / "datasets.csv", index=False)
    with pytest.raises(SystemExit, match="without a folder"):
        run_main(cohort)
    with pytest.raises(SystemExit, match="final needs every run"):
        run_main(cohort, "--allow-missing", status="final")
    out = run_main(cohort, "--allow-missing")
    assert json.load(open(out / "pathway_ratio_manifest.json"))["runs_missing"] == ["RUN-Z"]


def test_table_with_one_other_count_stops(cohort):
    add_run(cohort, "RUN-D", corrupt=("0.5", "Hallmarks"))
    with pytest.raises(SystemExit, match="RUN-D.*differ from the counts of the masks"):
        run_main(cohort)
    conv = pd.read_csv(cohort / "out" / "pathway_table_check_runs.csv").set_index("run")
    assert conv.loc["RUN-D", "pathway_tables_hold"] == "neither" and conv.loc["RUN-D", "equal_to_neither"] == 1
    out = run_main(cohort, "--tables-check", "report")
    s = pd.read_csv(out / "pathway_ratio_sets.csv")
    k = s[(s.run == "RUN-D") & (s.gs_name == "S_FIRST")]["K"]
    assert (k == 12).all() and json.load(open(out / "pathway_ratio_manifest.json"))["pathway_tables_differ"] == ["RUN-D"]


def test_table_overlap_at_full_selection_must_agree_across_methods(cohort):
    add_run(cohort, "RUN-E", k_break=("1.0", "Hallmarks"))
    with pytest.raises(cpr.InputError, match="not identical across"):
        run_main(cohort)


def test_names_that_collide_after_the_replacement_stop(cohort):
    root = str(cohort / "root")
    for f in cpr.FRACTIONS:
        p = os.path.join(root, "RUN-A", "hvg", f"top_{f}_selected_hvg_per_method.csv")
        m = pd.read_csv(p, index_col=0)
        m.index = ["HLA-A" if g == "g5" else g for g in m.index]          # HLA-A beside HLA.A
        m.to_csv(p)
    with pytest.raises(cpr.InputError, match="same name once"):
        run_main(cohort)
