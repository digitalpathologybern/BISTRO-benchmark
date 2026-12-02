#!/usr/bin/env python
"""Counts and ranges of the per-FOV signal analysis, recomputed from the final tables.

    python compute_signals.py --final <output folder of run_cohort.sh> --fov-order <folder> --out <json>

Reads fits/signal_drift_summary.csv, fits/signal_intercepts.csv, obs/<run>_per_fov.csv and
obs/<run>_obs_signals.parquet. Recomputes the drift and association statistics from the intercept series and
the per-FOV tables, compares them with the summary table, and writes every count used in the texts.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
MAIN = ["negative", "system", "dapi", "area", "density", "assignment"]
PLATFORMS = ["CosMx", "Xenium", "MERSCOPE"]


def bh(p):
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m:
        order = np.argsort(p[ok])
        ranked = p[ok][order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        adj = np.empty(m)
        adj[order] = np.minimum(ranked, 1.0)
        out[ok] = adj
    return out


def resid(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def recompute(final, order_dir, summ):
    """Drift and association of every main-fit row, from the intercept series and the per-FOV tables."""
    import statsmodels.api as sm
    rows = []
    for run in summ["run"].unique():
        ser = pd.read_csv(os.path.join(final, "fits", f"{run}_signal_intercepts.csv"))
        ser = ser[ser["sensitivity"] == "none"]
        ls = ser[ser["signal"] == "library_size"].set_index("fov")
        for sig, d in ser.groupby("signal"):
            if sig in ("library_size_refit", "density", "assignment"):
                continue
            d = d.set_index("fov")
            r, p = stats.pearsonr(d["fov_rank"], d["value"])
            row = dict(run=run, signal=sig, drift_r=r, drift_p=p)
            if sig != "library_size":
                j = d[["value"]].join(ls[["value"]], rsuffix="_ls", how="inner").dropna()
                row["cross_r"], row["cross_p"] = stats.pearsonr(j["value"], j["value_ls"])
                row["cross_n"] = len(j)
            rows.append(row)
        tab = pd.read_csv(os.path.join(final, "obs", f"{run}_per_fov.csv"))
        of = os.path.join(order_dir, f"{run}_fov_order.csv")
        key = tab["fov"].astype(float)
        if os.path.exists(of):
            o = pd.read_csv(of).set_index("fov")["order"]
            key = tab["fov"].map(o).astype(float)
        tc_all = [c for c in tab.columns if c.startswith("tissue_frac__")]
        for sig, z in (("density", np.log(tab["n_cells"].astype(float))),
                       ("assignment", np.log(tab["assigned_fraction"] / (1 - tab["assigned_fraction"])))):
            d = tab[["fov"] + tc_all].copy()
            d["z"], d["key"] = z.replace([np.inf, -np.inf], np.nan), key
            d = d.dropna(subset=["z"])
            d = d[d[tc_all].notna().all(axis=1)] if tc_all else d
            if len(d) == 0:
                continue
            tc = [c for c in tc_all if d[c].abs().sum() > 0]
            d = d.sort_values("fov")
            ref = max(tc, key=lambda c: d[c].sum())
            cov = [c for c in tc if c != ref]
            rank = d["key"].rank(method="first").to_numpy() - 1
            C = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in cov])
            X = np.column_stack([C[:, :1], rank, C[:, 1:]])
            res = sm.OLS(d["z"].to_numpy(float), X).fit()
            zr, rr = resid(d["z"].to_numpy(float), C), resid(rank, C)
            row = dict(run=run, signal=sig, drift_r=float(np.corrcoef(zr, rr)[0, 1]), drift_p=float(res.pvalues[1]))
            lsv = ls["value"].reindex(d["fov"].to_numpy()).to_numpy(float)
            m = np.isfinite(lsv)
            a, b = resid(d["z"].to_numpy(float)[m], C[m]), resid(lsv[m], C[m])
            r = float(np.corrcoef(a, b)[0, 1])
            dfree = int(m.sum()) - C.shape[1] - 1
            t = r * np.sqrt(dfree / (1 - r * r))
            row.update(cross_r=r, cross_p=float(2 * stats.t.sf(abs(t), dfree)), cross_n=int(m.sum()))
            rows.append(row)
    rec = pd.DataFrame(rows)
    fam = rec["signal"] != "library_size"
    rec["drift_p_bh"], rec["cross_p_bh"] = np.nan, np.nan
    for run, idx in rec[fam].groupby("run").groups.items():
        rec.loc[idx, "drift_p_bh"] = bh(rec.loc[idx, "drift_p"])
        rec.loc[idx, "cross_p_bh"] = bh(rec.loc[idx, "cross_p"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--fov-order", required=True)
    ap.add_argument("--drift-table", required=True, help="fov_drift.csv of the cohort aggregate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    summ = pd.read_csv(os.path.join(a.final, "fits", "signal_drift_summary.csv"))
    main_rows = summ[summ["sensitivity"] == "none"].copy()

    # 1. the summary table against an independent recomputation
    rec = recompute(a.final, a.fov_order, summ)
    cmp = rec.merge(main_rows[["run", "signal", "drift_r_rank", "drift_p_rank", "drift_p_rank_bh", "cross_r",
                               "cross_p", "cross_p_bh", "status"]], on=["run", "signal"], how="outer",
                    indicator=True)
    fitted = cmp[cmp["status"].isin(["fitted", "published"]) & (cmp["signal"] != "library_size_refit")]
    out["recomputation"] = {
        "rows_compared": int(len(fitted)),
        "rows_only_in_one_table": int((fitted["_merge"] != "both").sum()),
        "max_abs_diff_drift_r": float((fitted["drift_r"] - fitted["drift_r_rank"]).abs().max()),
    }
    c = fitted.rename(columns={"cross_r_x": "cr_rec", "cross_r_y": "cr_tab", "cross_p_x": "cp_rec",
                               "cross_p_y": "cp_tab", "cross_p_bh_x": "cpb_rec", "cross_p_bh_y": "cpb_tab"})
    out["recomputation"]["max_abs_diff_cross_r"] = float((c["cr_rec"] - c["cr_tab"]).abs().max())
    fam = c[c["signal"] != "library_size"]
    out["recomputation"]["calls_drift_differ"] = int(((fam["drift_p_bh"] < ALPHA) != (fam["drift_p_rank_bh"] < ALPHA)).sum())
    out["recomputation"]["calls_association_differ"] = int(((fam["cpb_rec"] < ALPHA) != (fam["cpb_tab"] < ALPHA)).sum())
    out["recomputation"]["max_rel_diff_drift_p_bh"] = float(
        ((fam["drift_p_bh"] - fam["drift_p_rank_bh"]).abs() / fam["drift_p_rank_bh"].clip(lower=1e-300)).max())

    # 2. counts, from the recomputed table
    rec = rec.merge(main_rows[["run", "platform"]].drop_duplicates(), on="run")
    rec["drift"] = rec["drift_p_bh"] < ALPHA
    rec["share"] = rec["cross_p_bh"] < ALPHA
    lsd = pd.read_csv(a.drift_table)
    lsd = lsd[lsd["layer"] == "none"].set_index("run")
    ls_r = rec[rec["signal"] == "library_size"].set_index("run")["drift_r"]
    out["library_size"] = {
        "max_abs_diff_r_against_cohort_table": float((ls_r - lsd["r_intercept_vs_index"]).abs().max()),
        "n_slides_drift_q_below_0.05": int((lsd["drift_q_bh"] < ALPHA).sum()),
        "slides_without_drift": sorted(lsd.index[~(lsd["drift_q_bh"] < ALPHA)]),
        "drift_r": {k: float(v) for k, v in lsd["r_intercept_vs_index"].items()},
    }
    ls_drifts = lsd["drift_q_bh"] < ALPHA
    ls_sign = np.sign(lsd["r_intercept_vs_index"])
    runs = list(main_rows["run"].unique())
    plat = main_rows.drop_duplicates("run").set_index("run")["platform"]
    out["cohort"] = {"n_slides": len(runs), "per_platform": {p: int((plat == p).sum()) for p in PLATFORMS},
                     "n_fov_total": int(rec[rec["signal"] == "library_size"].merge(
                         summ[summ["signal"] == "library_size"][["run", "n_fov"]], on="run")["n_fov"].sum())}

    def block(d, label):
        res = {"n_slides_with_signal": int(d["run"].nunique())}
        by = d.groupby("run")
        res["n_tests"] = int(len(d))
        res["n_slides_drift"] = int(by["drift"].any().sum())
        res["n_slides_share"] = int(by["share"].any().sum())
        if d["run"].is_unique:
            s = d[d["share"]]
            res["n_share_positive"] = int((s["cross_r"] > 0).sum())
            res["n_share_negative"] = int((s["cross_r"] < 0).sum())
            res["n_share_abs_r_ge_0.3"] = int((s["cross_r"].abs() >= 0.3).sum())
            res["n_share_abs_r_ge_0.5"] = int((s["cross_r"].abs() >= 0.5).sum())
            res["cross_r_min"], res["cross_r_median"], res["cross_r_max"] = (
                float(d["cross_r"].min()), float(d["cross_r"].median()), float(d["cross_r"].max()))
            res["cross_r_positive_all"] = int((d["cross_r"] > 0).sum())
            res["drift_r_min"], res["drift_r_max"] = float(d["drift_r"].min()), float(d["drift_r"].max())
            res["median_abs_drift_r"] = float(d["drift_r"].abs().median())
            dd = d.set_index("run")
            both = dd.index[dd["drift"] & ls_drifts.reindex(dd.index).to_numpy()]
            res["n_slides_where_library_size_drifts"] = int(ls_drifts.reindex(dd.index).sum())
            res["n_drift_where_library_size_drifts"] = int(len(both))
            res["n_drift_same_direction_as_library_size"] = int(
                (np.sign(dd.loc[both, "drift_r"]) == ls_sign.reindex(both)).sum())
            res["slides_drift"] = sorted(dd.index[dd["drift"]])
            res["slides_share"] = sorted(dd.index[dd["share"]])
            res["slides_share_negative"] = sorted(dd.index[dd["share"] & (dd["cross_r"] < 0)])
        else:
            s = d[d["share"]]
            res["n_tests_share_positive"] = int((s["cross_r"] > 0).sum())
            res["n_tests_share_negative"] = int((s["cross_r"] < 0).sum())
            res["n_tests_drift"] = int(d["drift"].sum())
        return res

    sig = {}
    for key in MAIN + ["other_channels"]:
        d = rec[rec["signal"].str.startswith("if_")] if key == "other_channels" else rec[rec["signal"] == key]
        sig[key] = {"all": block(d, key)}
        for p in PLATFORMS:
            dp = d[d["platform"] == p]
            if len(dp):
                sig[key][p] = block(dp, key)
    out["by_signal"] = sig

    # 3. per slide
    fam = rec[rec["signal"] != "library_size"].copy()
    fam["family"] = fam["signal"].map(lambda s: "control" if s in ("negative", "system") else
                                      "fluorescence" if s == "dapi" or s.startswith("if_") else
                                      "area_density" if s in ("area", "density") else "assignment")
    per = {}
    for run, d in fam.groupby("run"):
        m = d[d["signal"].isin(MAIN)]
        per[run] = {
            "platform": plat[run],
            "signals_available": [s for s in MAIN if s in set(m["signal"])],
            "signals_drift": [s for s in MAIN if s in set(m.loc[m["drift"], "signal"])],
            "signals_share": [s for s in MAIN if s in set(m.loc[m["share"], "signal"])],
            "share_control": bool(d.loc[d["family"] == "control", "share"].any()),
            "share_control_positive": bool((d.loc[(d["family"] == "control") & d["share"], "cross_r"] > 0).any()),
            "share_dapi": bool(d.loc[d["signal"] == "dapi", "share"].any()),
            "share_fluorescence_any": bool(d.loc[d["family"] == "fluorescence", "share"].any()),
            "share_area_density": bool(d.loc[d["family"] == "area_density", "share"].any()),
            "share_assignment": bool(d.loc[d["family"] == "assignment", "share"].any()),
            "share_any_main": bool(m["share"].any()),
            "share_any": bool(d["share"].any()),
            "strongest_main_signal": m.loc[m["cross_r"].abs().idxmax(), "signal"],
            "strongest_main_abs_r": float(m["cross_r"].abs().max()),
            "strongest_is_significant": bool(m.loc[m["cross_r"].abs().idxmax(), "share"]),
        }
    out["per_slide"] = per
    P = pd.DataFrame(per).T
    cnt = {}
    for col in ("share_control", "share_control_positive", "share_dapi", "share_fluorescence_any",
                "share_area_density", "share_assignment", "share_any_main", "share_any"):
        cnt[col] = {"all": int(P[col].sum()), **{p: int(P.loc[P["platform"] == p, col].sum()) for p in PLATFORMS}}
    cnt["slides_share_none_main"] = sorted(P.index[~P["share_any_main"].astype(bool)])
    cnt["slides_share_none_any"] = sorted(P.index[~P["share_any"].astype(bool)])
    cnt["n_slides_all_six_components"] = int((P["signals_available"].map(len) == 6).sum())
    cnt["slides_all_six_components_platforms"] = {p: int(((P["signals_available"].map(len) == 6) & (P["platform"] == p)).sum()) for p in PLATFORMS}
    st = P[P["strongest_is_significant"].astype(bool)]
    cnt["strongest_signal_counts"] = {p: st.loc[st["platform"] == p, "strongest_main_signal"].value_counts().to_dict()
                                      for p in PLATFORMS}
    cnt["control_and_area_density"] = int((P["share_control"] & P["share_area_density"]).sum())
    cnt["control_only_not_area_density"] = int((P["share_control"] & ~P["share_area_density"].astype(bool)).sum())
    cnt["area_density_only_not_control"] = sorted(P.index[(~P["share_control"].astype(bool)) & P["share_area_density"].astype(bool)])
    out["per_slide_counts"] = cnt

    # 4. negative probes: the two additional fits (raw p, outside the adjustment)
    neg = summ[(summ["signal"] == "negative") & (summ["status"] == "fitted")]
    w = neg.pivot(index="run", columns="sensitivity", values=["cross_r", "cross_p", "drift_r_rank", "drift_p_rank",
                                                              "n_cells"])
    sens = {"n_slides": int(len(w))}
    for s in ("pre_qc", "area_offset"):
        a0 = (w["cross_p"]["none"] < ALPHA)
        a1 = (w["cross_p"][s] < ALPHA)
        s0, s1 = np.sign(w["cross_r"]["none"]), np.sign(w["cross_r"][s])
        d0, d1 = (w["drift_p_rank"]["none"] < ALPHA), (w["drift_p_rank"][s] < ALPHA)
        ds0, ds1 = np.sign(w["drift_r_rank"]["none"]), np.sign(w["drift_r_rank"][s])
        sens[s] = {
            "n_identical_cells": int((w["n_cells"]["none"] == w["n_cells"][s]).sum()),
            "slides_identical_cells": sorted(w.index[w["n_cells"]["none"] == w["n_cells"][s]]),
            "association_main_p_below_0.05": int(a0.sum()),
            "association_main_positive": int((a0 & (s0 > 0)).sum()),
            "association_sens_p_below_0.05": int(a1.sum()),
            "association_sens_positive": int((a1 & (s1 > 0)).sum()),
            "association_sens_negative": int((a1 & (s1 < 0)).sum()),
            "association_same_call_and_sign": int(((a0 == a1) & ((s0 == s1) | ~a0)).sum()),
            "association_kept_of_main": int((a0 & a1 & (s0 == s1)).sum()),
            "association_changed": sorted(w.index[~((a0 == a1) & ((s0 == s1) | ~a0))]),
            "max_abs_diff_cross_r": float((w["cross_r"]["none"] - w["cross_r"][s]).abs().max()),
            "drift_main_p_below_0.05": int(d0.sum()),
            "drift_sens_p_below_0.05": int(d1.sum()),
            "drift_kept_of_main": int((d0 & d1 & (ds0 == ds1)).sum()),
            "drift_changed": sorted(w.index[~((d0 == d1) & ((ds0 == ds1) | ~d0))]),
            "by_platform_positive": {p: int((a1 & (s1 > 0) & (plat.reindex(w.index) == p)).sum()) for p in PLATFORMS},
            "by_platform_negative": {p: int((a1 & (s1 < 0) & (plat.reindex(w.index) == p)).sum()) for p in PLATFORMS},
            "cross_r": {k: float(v) for k, v in w["cross_r"][s].items()},
        }
    sens["cross_r_main"] = {k: float(v) for k, v in w["cross_r"]["none"].items()}
    out["negative_additional_fits"] = sens

    # 5. sparsity of the control probes and variance of their FOV effect
    sp = {}
    for run in runs:
        o = pd.read_parquet(os.path.join(a.final, "obs", f"{run}_obs_signals.parquet"),
                            columns=["fov", "negative", "system"])
        e = {"n_cells": int(len(o)), "n_fov": int(o["fov"].nunique())}
        for k in ("negative", "system"):
            v = o[k].to_numpy(float)
            if np.nansum(v) == 0:
                e[k] = None
                continue
            per_fov = o.groupby("fov")[k].sum()
            e[k] = {"total": float(np.nansum(v)), "frac_cells_nonzero": float(np.nanmean(v > 0)),
                    "mean_per_cell": float(np.nanmean(v)), "median_count_per_fov": float(per_fov.median()),
                    "frac_fov_zero": float((per_fov == 0).mean())}
            r = main_rows[(main_rows["run"] == run) & (main_rows["signal"] == k)].iloc[0]
            e[k].update(tau2_reml=float(r["tau2_reml"]), lrt_p=float(r["lrt_p"]))
        sp[run] = e
    out["control_probe_sparsity"] = sp
    out["cohort"]["n_cells_total"] = int(sum(v["n_cells"] for v in sp.values()))
    out["cohort"]["n_cells_modelled"] = int(main_rows[main_rows["signal"] == "library_size_refit"]["n_cells"].sum())

    # 6. fit diagnostics
    fits = summ[summ["status"] == "fitted"]
    pc = fits[fits["signal_kind"] == "per_cell"]
    out["fits"] = {"n_mixed_model_fits": int(len(pc)), "all_converged": bool(pc["converged_ml"].all() and pc["converged_reml"].all()),
                   "code_commit": sorted(summ["code_commit"].astype(str).unique()),
                   "intercept_sources": sorted({os.path.dirname(os.path.dirname(p)) for p in summ["library_size_intercepts"].unique()}),
                   "refit_cross_r_min": float(summ.loc[summ["signal"] == "library_size_refit", "cross_r"].min())}
    rec.to_csv(os.path.join(os.path.dirname(a.out), "recomputed_main_fits.csv"), index=False)
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("recomputation", "cohort", "library_size", "fits")}, indent=1, default=str))


if __name__ == "__main__":
    main()
