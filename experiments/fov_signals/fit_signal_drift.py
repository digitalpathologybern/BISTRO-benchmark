#!/usr/bin/env python
"""Drift of each per-FOV quality-control signal and its co-occurrence with the FOV effect of library size.

    python fit_signal_drift.py --run <run> --configs <sample_configs> --obs_dir <folder of per_fov_signals.py>
                               --out <folder> [--root <cohort root>] [--intercepts-root <folder>]
    python fit_signal_drift.py --collect --configs <sample_configs> --out <folder>

Per-cell signals (negative probes, system probes, DAPI intensity, the vendor's other channels, cell area):
the mixed-effects model of the pipeline (bin/evaluation/batch_effect.py: tissue region fixed effect, FOV
random intercept, statsmodels MixedLM, Powell optimizer, ML and REML fits) with the signal as the response,
y = log(1 + c) for the probe counts, log(1 + I) for an intensity, log a for the area. The drift is the
ordinary least squares regression of the REML random intercepts on the FOV rank (Pearson r, p, slope,
standard error; the FOV-identifier axis beside it). The cross-signal readout is the Pearson correlation
across FOVs between those intercepts and the library-size intercepts of the raw-count layer (layer "none"
of <intercepts-root>/<run>/**/*_random_intercepts.csv; by default the file published in the run folder).

Per-FOV signals (cell density, z = log n_f; assignment fraction, z = logit E_f): ordinary least squares of
z on the FOV rank with the tissue composition fractions as covariates, one tissue level (the most frequent)
left out as the reference; K + 1 coefficients for K tissue levels, reported only with at least K + 3 FOVs,
otherwise not estimable. The drift is the rank coefficient with its standard error and the partial Pearson
correlation of z with the rank given the composition; the cross-signal readout is the partial correlation
of z with the library-size intercepts given the composition; the per-FOV series are the residuals of z on
the composition alone.

Two Benjamini-Hochberg adjustments are written. Per run: across the signals within the run, on the
rank-axis drift p and on the cross-signal p (columns drift_p_rank_bh, cross_p_bh; family in_bh_family, the
vendor's other channels included). At --collect: one family per question across all runs and the six
reported signals (negative, system, dapi, area, density, assignment; main fits only), on the drift p and on
the cross-signal p (columns drift_p_rank_bh_across_slides, cross_p_bh_across_slides; family
in_bh_family_across_slides). A row without a p value is outside the family. Sensitivities of the negative probes, as extra rows:
pre_qc (the same model on the cells before quality control) and area_offset (log area as an offset, that
is, the response log(1 + c) - log a). The library-size model is refitted on the same cells as a control of
the frame (signal library_size_refit, outside the Benjamini-Hochberg family), with the total_counts of
the metadata as the library size; the pipeline sums the raw-count layer, which leaves out the control
features, so the two sets of intercepts agree closely (cross_r of that row) without being identical.

Writes <out>/<run>_signal_drift.csv and <out>/<run>_signal_intercepts.csv; --collect concatenates them
(read from --tables, by default --out) into <out>/signal_drift_summary.csv and <out>/signal_intercepts.csv.
"""
import argparse
import glob
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

TISSUE = "tissue_annotations"
# the signals of the across-slide families (the vendor's other channels are not among them)
ACROSS_SLIDES_SIGNALS = ("negative", "system", "dapi", "area", "density", "assignment")


def bh(p):
    """Benjamini-Hochberg adjusted p values; NaN stays NaN and is outside the family."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out


def library_intercepts(run, intercepts_root):
    if intercepts_root:
        hits = sorted(glob.glob(os.path.join(glob.escape(intercepts_root), run.run, "*_random_intercepts.csv")))
        if len(hits) != 1:
            raise SystemExit(f"expected one *_random_intercepts.csv under {intercepts_root}/{run.run}, "
                             f"found {len(hits)}")
        path = hits[0]
        prov = os.path.join(intercepts_root, run.run, "provenance.json")
        if os.path.exists(prov):  # a stage that is still running or failed is not read
            import json
            code = json.load(open(prov)).get("exit_code")
            if code not in (0, "0"):
                raise SystemExit(f"{prov}: exit_code {code!r}; intercepts not used")
    else:
        path = run.random_intercepts_csv
    ri = pd.read_csv(path)
    ri = ri[ri["layer"] == "none"]
    if ri.empty or ri["fov"].duplicated().any():
        raise SystemExit(f"{path}: no single set of intercepts for layer none")
    return pd.Series(ri["random_intercept"].to_numpy(float), index=ri["fov"].astype(int).to_numpy()), path


FOV_ORDER = None  # --fov-order: the order of each FOV, a Series indexed by the FOV identifier


def read_fov_order(path):
    """A FOV order file: a CSV with the columns fov and order, one row per FOV."""
    table = pd.read_csv(path)
    if not {"fov", "order"} <= set(table.columns) or table["fov"].duplicated().any():
        raise SystemExit(f"{path}: the columns fov and order, one row per FOV, are required")
    return pd.Series(table["order"].to_numpy(float), index=table["fov"].astype(int).to_numpy())


def fov_rank(fovs):
    """Rank (0 to J - 1) of each FOV among fovs: by identifier or, with a FOV order file, by its order
    (the FOV index of batch_effect.py)."""
    ident = np.asarray(fovs).astype(int)
    if FOV_ORDER is None:
        key = ident.astype(float)
    else:
        key = FOV_ORDER.reindex(ident).to_numpy(float)
        if np.isnan(key).any():
            raise SystemExit(f"{int(np.isnan(key).sum())} of {len(ident)} FOVs have no order in the FOV order file")
        if len(np.unique(key)) != len(key):
            raise SystemExit("two FOVs share their order in the FOV order file")
    return np.argsort(np.argsort(key, kind="stable"), kind="stable").astype(float)


def drift(fovs, values):
    """OLS of values on the rank of the FOVs (fov_rank) and on the FOV identifier (as batch_effect.py)."""
    order = np.argsort(fovs)
    v = np.asarray(values, float)[order]
    ident = np.asarray(fovs, float)[order]
    rank = fov_rank(ident)
    out = {}
    for name, x in (("rank", rank), ("fovid", ident)):
        m = np.isfinite(v) & np.isfinite(x)
        if m.sum() <= 2 or np.std(v[m]) == 0 or np.std(x[m]) == 0:
            r = (np.nan,) * 4
        else:
            res = stats.linregress(x[m], v[m])
            r = (res.rvalue, res.pvalue, res.slope, res.stderr)
        out.update({f"drift_r_{name}": r[0], f"drift_p_{name}": r[1], f"drift_slope_{name}": r[2],
                    f"drift_slope_se_{name}": r[3]})
    return out


def cross(u, ls):
    j = pd.concat([u.rename("u"), ls.rename("ls")], axis=1, join="inner").dropna()
    if len(j) <= 2 or j["u"].std() == 0 or j["ls"].std() == 0:
        return {"cross_r": np.nan, "cross_p": np.nan, "cross_n_fov": int(len(j))}
    r, p = stats.pearsonr(j["u"], j["ls"])
    return {"cross_r": float(r), "cross_p": float(p), "cross_n_fov": int(len(j))}


def fit_melm(df, ycol):
    """The MELM (mixed-effects linear model) of batch_effect.py with ycol as the response. Returns the row and
    the REML intercepts."""
    import statsmodels.formula.api as smf
    d = df[[ycol, TISSUE, "fov"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    row = {"n_cells": int(len(d)), "n_fov": int(d["fov"].nunique()),
           "n_tissue_levels": int(d[TISSUE].nunique())}
    if len(d) == 0 or d[ycol].std() == 0 or d["fov"].nunique() < 3:
        row["status"] = "not_available"
        return row, None
    d[TISSUE] = d[TISSUE].astype(str).astype("category")
    d["fov_complete"] = "FOV" + d["fov"].astype(int).astype(str)
    d = d.rename(columns={ycol: "y"})
    formula = f"y ~ C({TISSUE})" if d[TISSUE].nunique() > 1 else "y ~ 1"

    def _fit(reml):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = smf.mixedlm(formula=formula, groups=d["fov_complete"], data=d,
                              re_formula="~1").fit(method=["powell"], reml=reml)
        return res, "; ".join(sorted({str(x.message)[:120] for x in w}))

    t0 = time.time()
    ols = smf.ols(formula=formula, data=d).fit()
    ml, w_ml = _fit(False)
    reml, w_reml = _fit(True)
    lr = max(2 * (ml.llf - ols.llf), 0.0)
    row.update(status="fitted", tau2_ml=float(ml.cov_re.iloc[0, 0]), tau2_reml=float(reml.cov_re.iloc[0, 0]),
               sigma2_reml=float(reml.scale), converged_ml=bool(ml.converged),
               converged_reml=bool(reml.converged), lrt_stat=float(lr),
               lrt_p=float(0.5 * (stats.chi2.sf(lr, 1) + float(lr <= 0))),
               fit_warnings=" | ".join(x for x in (w_ml, w_reml) if x), fit_seconds=round(time.time() - t0, 1))
    u = pd.Series({int(k.replace("FOV", "")): float(v["Group"]) for k, v in reml.random_effects.items()})
    return row, u.sort_index()


def residualize(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def fit_fov_level(tab, zcol, ls):
    """FOV-level OLS of z on the rank with the tissue composition as covariates."""
    import statsmodels.api as sm
    tc = [c for c in tab.columns if c.startswith("tissue_frac__")]
    d = tab[["fov", zcol] + tc].replace([np.inf, -np.inf], np.nan).dropna(subset=[zcol]).copy()
    d = d[d[tc].notna().all(axis=1)] if tc else d  # a FOV without labelled cells has no composition
    tc = [c for c in tc if d[c].abs().sum() > 0]
    K = len(tc)
    row = {"n_fov": int(len(d)), "n_tissue_levels": K, "n_cells": np.nan}
    if len(d) == 0 or d[zcol].std() == 0:
        row["status"] = "not_available"
        return row, None
    if len(d) < K + 3:
        row["status"] = "not_estimable"
        row["fit_warnings"] = f"{len(d)} FOVs for {K} tissue levels: fewer than K + 3"
        return row, None
    d = d.sort_values("fov")
    ref = max(tc, key=lambda c: d[c].sum()) if tc else None
    cov = [c for c in tc if c != ref]
    rank = fov_rank(d["fov"].to_numpy())
    z = d[zcol].to_numpy(float)
    C = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in cov])
    X = np.column_stack([C[:, :1], rank, C[:, 1:]])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        row["status"] = "not_estimable"
        row["fit_warnings"] = "the composition covariates are collinear with the rank or with each other"
        return row, None
    res = sm.OLS(z, X).fit()
    zr = residualize(z, C)
    rr = residualize(rank, C)
    r_part = float(np.corrcoef(zr, rr)[0, 1])
    row.update(status="fitted", reference_tissue_level=(ref or "").replace("tissue_frac__", ""),
               drift_r_rank=r_part, drift_p_rank=float(res.pvalues[1]), drift_slope_rank=float(res.params[1]),
               drift_slope_se_rank=float(res.bse[1]), df_resid=int(res.df_resid), r2=float(res.rsquared))
    # the identifier axis, same model
    ident = d["fov"].to_numpy(float)
    Xi = np.column_stack([C[:, :1], ident, C[:, 1:]])
    if np.linalg.matrix_rank(Xi) == Xi.shape[1]:
        ri = sm.OLS(z, Xi).fit()
        row.update(drift_r_fovid=float(np.corrcoef(zr, residualize(ident, C))[0, 1]),
                   drift_p_fovid=float(ri.pvalues[1]), drift_slope_fovid=float(ri.params[1]),
                   drift_slope_se_fovid=float(ri.bse[1]))
    # cross-signal: partial correlation of z with the library-size intercepts given the composition
    lsv = ls.reindex(d["fov"].to_numpy()).to_numpy(float)
    m = np.isfinite(lsv)
    if m.sum() >= K + 3:
        Cm = C[m]
        a, b = residualize(z[m], Cm), residualize(lsv[m], Cm)
        if a.std() > 0 and b.std() > 0:
            r = float(np.corrcoef(a, b)[0, 1])
            dfree = int(m.sum()) - Cm.shape[1] - 1
            t = r * np.sqrt(dfree / max(1e-300, 1 - r * r))
            row.update(cross_r=r, cross_p=float(2 * stats.t.sf(abs(t), dfree)), cross_n_fov=int(m.sum()))
    series = pd.Series(zr, index=d["fov"].astype(int).to_numpy())
    return row, series


def per_run(args):
    run, _ = common.resolve_run(args)
    os.makedirs(args.out, exist_ok=True)
    f_sum = os.path.join(args.out, f"{run.run}_signal_drift.csv")
    f_int = os.path.join(args.out, f"{run.run}_signal_intercepts.csv")
    common.refuse_overwrite(f_sum, args.force)
    t0 = time.time()
    obs = pd.read_parquet(os.path.join(args.obs_dir, f"{run.run}_obs_signals.parquet"))
    pre = pd.read_parquet(os.path.join(args.obs_dir, f"{run.run}_obs_preqc.parquet"))
    tab = pd.read_csv(os.path.join(args.obs_dir, f"{run.run}_per_fov.csv"))
    ls, ls_path = library_intercepts(run, args.intercepts_root)
    common.log(f"{run.run}: {len(obs)} cells, {obs['fov'].nunique()} FOVs; library-size intercepts {ls_path}")

    secondary = [c for c in obs.columns if c.startswith("if_")]
    per_cell = [("negative", "log1p"), ("system", "log1p"), ("dapi", "log1p")] \
        + [(c, "log1p") for c in secondary] + [("area", "log")]
    rows, series = [], []

    def add(signal, kind, response, sens, row, u, family=True):
        row = dict(run=run.run, platform=run.platform, signal=signal, signal_kind=kind,
                   response=response, sensitivity=sens, in_bh_family=family, **row)
        if u is not None:
            if kind == "per_cell":
                row.update(drift(u.index.to_numpy(), u.to_numpy()))
                row.update(cross(u, ls))
            rank = pd.Series(fov_rank(u.sort_index().index.to_numpy()).astype(int), index=u.sort_index().index)
            series.append(pd.DataFrame({"run": run.run, "signal": signal, "sensitivity": sens,
                                        "fov": u.index, "fov_rank": rank.reindex(u.index).to_numpy(),
                                        "value": u.to_numpy(),
                                        "value_kind": "reml_random_intercept" if kind == "per_cell"
                                        else "residual_given_composition"}))
        rows.append(row)
        common.log(f"  {signal} [{sens}] {row.get('status')}: drift r {row.get('drift_r_rank')}, "
                   f"cross r {row.get('cross_r')}")

    def transform(v, how):
        v = np.asarray(v, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log1p(v) if how == "log1p" else np.log(v)

    # library size itself, from the intercepts given: the same correlation as for the signals
    lrow = {"n_fov": int(len(ls)), "status": "published"}
    lrow.update(drift(ls.index.to_numpy(), ls.to_numpy()))
    rows.append(dict(run=run.run, platform=run.platform, signal="library_size", signal_kind="per_cell",
                     response="log(1 + total_counts), raw-count layer", sensitivity="none",
                     in_bh_family=False, **lrow))

    # control of the frame: the library-size model on the same cells
    d = obs[[TISSUE, "fov"]].copy()
    d["y"] = transform(obs["total_counts"], "log1p")
    row, u = fit_melm(d, "y")
    if u is not None:
        j = pd.concat([u.rename("u"), ls.rename("ls")], axis=1, join="inner")
        row["refit_max_abs_difference"] = float((j["u"] - j["ls"]).abs().max())
        row["refit_n_fov_published"] = int(len(ls))
    add("library_size_refit", "per_cell", "log(1 + total_counts of the metadata)", "none", row, u,
        family=False)

    for sig, how in per_cell:
        d = obs[[TISSUE, "fov"]].copy()
        d["y"] = transform(obs[sig], how)
        if np.nansum(np.abs(obs[sig].to_numpy(float))) == 0:
            d["y"] = np.nan
        resp = f"log(1 + {sig})" if how == "log1p" else f"log({sig})"
        row, u = fit_melm(d, "y")
        add(sig, "per_cell", resp, "none", row, u)

    # sensitivities of the negative probes
    if np.nansum(obs["negative"].to_numpy(float)) > 0:
        d = pre[[TISSUE, "fov"]].copy()
        d["y"] = transform(pre["negative"], "log1p")
        row, u = fit_melm(d, "y")
        add("negative", "per_cell", "log(1 + negative), cells before quality control", "pre_qc", row, u,
            family=False)
        d = obs[[TISSUE, "fov"]].copy()
        d["y"] = transform(obs["negative"], "log1p") - transform(obs["area"], "log")
        row, u = fit_melm(d, "y")
        add("negative", "per_cell", "log(1 + negative) - log(area)", "area_offset", row, u, family=False)

    # per-FOV signals
    t = tab.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        t["z_density"] = np.log(t["n_cells"].to_numpy(float))
        e = t["assigned_fraction"].to_numpy(float)
        t["z_assignment"] = np.log(e / (1 - e))
    for sig, zc, resp in (("density", "z_density", "log(n_cells)"),
                          ("assignment", "z_assignment", "logit(assigned_fraction)")):
        row, s = fit_fov_level(t, zc, ls)
        add(sig, "per_fov", resp, "none", row, s)

    out = pd.DataFrame(rows)
    fam = out["in_bh_family"].to_numpy(bool)
    for col in ("drift_p_rank", "cross_p"):
        if col not in out:
            out[col] = np.nan
        adj = np.full(len(out), np.nan)
        adj[fam] = bh(out.loc[fam, col].to_numpy(float))
        out[col + "_bh"] = adj
    out["library_size_intercepts"] = ls_path
    out["root"] = args.root
    out["code_commit"] = common.git_commit(os.path.dirname(os.path.abspath(__file__)))
    out["seed"] = "none (deterministic)"
    out.to_csv(f_sum, index=False)
    lss = ls.sort_index()
    lsdf = pd.DataFrame({"run": run.run, "signal": "library_size", "sensitivity": "none",
                         "fov": lss.index, "fov_rank": fov_rank(lss.index.to_numpy()).astype(int),
                         "value": lss.to_numpy(), "value_kind": "reml_random_intercept"})
    pd.concat(series + [lsdf], ignore_index=True).to_csv(f_int, index=False)
    common.log(f"wrote {f_sum}; {round(time.time() - t0, 1)} s; peak RSS {common.peak_rss_gb():.2f} GB")


def adjust_across_slides(summary):
    """Benjamini-Hochberg across all runs and the reported signals, one family for the drift p and one for
    the cross-signal p, on the main fits (sensitivity none). Adds in_bh_family_across_slides,
    drift_p_rank_bh_across_slides and cross_p_bh_across_slides; the within-run columns stay as they are."""
    out = summary.copy()
    fam = (out["sensitivity"] == "none") & out["signal"].isin(ACROSS_SLIDES_SIGNALS)
    out["in_bh_family_across_slides"] = fam
    for col in ("drift_p_rank", "cross_p"):
        adj = np.full(len(out), np.nan)
        adj[fam.to_numpy()] = bh(out.loc[fam, col].to_numpy(float))
        out[col + "_bh_across_slides"] = adj
        common.log(f"{col}: Benjamini-Hochberg across slides over {int(np.isfinite(adj).sum())} tests "
                   f"({int(out.loc[fam, 'run'].nunique())} runs)")
    return out


def collect(args):
    datasets = common.read_datasets(args.datasets)
    tables = args.tables or args.out
    os.makedirs(args.out, exist_ok=True)
    for suffix, name in (("_signal_drift.csv", "signal_drift_summary.csv"),
                         ("_signal_intercepts.csv", "signal_intercepts.csv")):
        parts, missing = [], []
        for run in datasets["run"]:
            p = os.path.join(tables, f"{run}{suffix}")
            if os.path.exists(p):
                parts.append(pd.read_csv(p))
            else:
                missing.append(run)
        table = pd.concat(parts, ignore_index=True, sort=False)
        if name == "signal_drift_summary.csv":
            table = adjust_across_slides(table)
        table.to_csv(os.path.join(args.out, name), index=False)
        common.log(f"{name}: {len(parts)} runs" + (f"; missing {missing}" if missing else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(p)
    p.add_argument("--obs_dir", default="", help="folder of the per-run frames of per_fov_signals.py")
    p.add_argument("--intercepts-root", default="",
                   help="folder with <run>/*_random_intercepts.csv (default: the file of the run folder)")
    p.add_argument("--fov-order", default="",
                   help="CSV with the columns fov and order: the FOV rank is the rank of this order "
                        "instead of the rank of the identifier")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--tables", default="",
                   help="--collect: folder of the per-run tables (default: --out)")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.collect:
        collect(args)
    else:
        if not args.obs_dir:
            raise SystemExit("--obs_dir is required per run")
        if args.fov_order:
            global FOV_ORDER
            FOV_ORDER = read_fov_order(args.fov_order)
        per_run(args)


if __name__ == "__main__":
    main()
