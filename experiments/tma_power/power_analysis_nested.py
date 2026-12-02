#!/usr/bin/env python
"""Power of the drift test on the in-house CRC TMA under the hierarchical model.

TMA = tissue microarray; CRC = colorectal cancer; FOV = field of view (on the TMA, one
core); MELM = mixed-effects linear model; REML = restricted maximum likelihood.

The drift test of BISTRO regresses the per-FOV random intercepts u_j of the MELM on the
FOV index (the rank of the FOV in the acquisition order). On the TMA the model is
hierarchical, cores nested in patients:

    log(1 + L_i) = fixed(site_i) + v_patient(i) + u_core(i) + e_i

with L_i the raw-count total of cell i, v ~ N(0, tau2_patient), u ~ N(0, tau2_fov) and
e ~ N(0, sigma2). This script asks how large a drift along the acquisition order that
test can detect on the TMA as it was acquired:

  1. it fits the model on the raw counts (REML, exactly the call of the pipeline's
     bin/evaluation/batch_effect.py) and keeps the fitted fixed part per cell and the three
     variance components;
  2. for each assumed slope it simulates datasets on the observed design (the same
     cells, cores, patients and sites): y_i = fixed_i + slope * rank(core_i) + v + u + e;
  3. it refits the hierarchical model on every dataset, extracts the core intercepts with
     the pipeline's own _fov_random_effects and applies the slope test as on the real data
     (ordinary least squares of u_j on the rank; detection is p < 0.05);
  4. it writes the detection rate per slope with its Wilson 95 percent interval, the
     rejection rate at slope 0 (the false-positive rate) and the minimum detectable slope
     at 80 percent power, read from the curve by linear interpolation between the two
     slopes that bracket 80 percent;
  5. it writes the same curve for a size-corrected threshold: the regression treats the
     core intercepts as independent observations, which they are not on a design with
     sites in blocks along the acquisition order, so the nominal test does not reject at
     its nominal rate. The size-corrected test rejects when |t| of the slope exceeds the
     95th percentile of |t| over the datasets simulated at slope 0 (5 percent rejections
     at slope 0 by construction), and the observed trend gets an empirical p against the
     same null datasets.

The slopes are 0, the median and the largest absolute slope of the benchmark slides
(raw counts, u_j on the rank) and multiples of the largest. A refit that fails or does not
converge is counted as failed, never as a non-detection.

Inputs (two files of the TMA run folder <root>/<tma-run>/norm/, read only; --root or
BISTRO_OUTPUT_ROOT names the cohort root, there is no default):
    *_counts_none.csv   cells by genes, the raw counts the pipeline models as layer none
    *_metadata.csv      per cell: fov, the patient column and the site column
and, for the benchmark slopes, either --benchmark-drift (fov_drift.csv of
aggregate/aggregate_runs.py) or the *_random_intercepts.csv of every run of --runs.

Outputs (--out): tma_fit.json, tma_core_intercepts.csv, benchmark_drift_stats.csv (one
row per benchmark slide and one for the TMA, column group), power_draws.csv (one row per
simulated dataset, with its seed), power_curve.csv, power_summary.json. plot_power.py
draws the panels from these files. The run folder name of the TMA is written to none of
them: recorded paths carry the label of --tma-label in its place.

--benchmark-only stops after the real fit and the benchmark table; with --reference
<folder of a finished run> it also writes reference_check.json, which says whether that
run's power curve holds for the inputs read now (same raw counts by checksum, same
design, that is the same cells with the same FOV, patient and site, same fitted
variances, same median and largest benchmark slope).

Usage
-----
    BISTRO_DIR=<BISTRO checkout> python power_analysis_nested.py \\
        --root "<cohort output root>" --tma-run <TMA run folder> --runs ../../datasets.csv \\
        --out <output folder> [--n-sim 1000] [--workers 8]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"          # one BLAS thread per process: 2 s per refit instead of 34 s

import argparse  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy.stats import false_discovery_control, linregress  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

ALPHA = 0.05
TARGET_POWER = 0.80
VC_FORMULA = {"fov": "0 + C(fov_complete)"}

# set in main() before the pool forks
FRAME = None            # the modelling frame of the TMA (one row per cell)
SIM = None              # dict: fixed, rank_of_cell, pat_of_cell, n_pat, n_fov, tau2_fov, tau2_pat, sigma2
ARGS = None
fov_random_effects = None


def log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# the model, as the pipeline fits it
# ----------------------------------------------------------------------------

def build_frame(counts_csv, metadata_csv, fixed_col, vc_col):
    """The modelling frame as batch_effect.py builds it (lines 166 to 219 at commit 9a3d22e
    of the BISTRO repository): the row sum of the layer, log1p, the fixed-effect column, fov and the nesting column;
    blank labels are missing; rows with a missing value are dropped; fov is cast to int
    and relabelled 'FOV<int>'. The row sum is taken in float64."""
    t0 = time.time()
    counts = pd.read_csv(counts_csv, index_col=0)
    counts.index = counts.index.astype(str)
    library_size = counts.to_numpy(dtype=np.float64).sum(axis=1)
    n_genes = counts.shape[1]
    cells = counts.index
    del counts
    meta = pd.read_csv(metadata_csv, index_col=0, usecols=lambda c: c in ("cell_id", "fov", fixed_col, vc_col)
                       or c.startswith("Unnamed"), low_memory=False)
    meta.index = meta.index.astype(str)
    df = meta.loc[cells, [fixed_col, "fov", vc_col]].copy()
    df["library_size"] = library_size
    df["log_LS"] = np.log1p(library_size)
    n_before = len(df)
    for col in (fixed_col, vc_col):
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(object).where(df[col].astype(str).str.strip() != "", np.nan)
    df.dropna(inplace=True)
    df[fixed_col] = df[fixed_col].astype("category")
    df["fov"] = df["fov"].astype("int")
    df["fov_complete"] = "FOV" + df["fov"].astype(str)
    df[vc_col] = df[vc_col].astype(str).astype("category")
    if (df.groupby("fov_complete")[vc_col].nunique() > 1).any():
        raise ValueError(f"FOVs must be nested in '{vc_col}'")
    log(f"frame: {n_before} cells read, {len(df)} modelled, {df['fov_complete'].nunique()} cores, "
        f"{df[vc_col].nunique()} levels of '{vc_col}', {n_genes} genes ({time.time() - t0:.0f} s)")
    return df, n_before, n_genes


def fit_nested(df, y_col, fixed_col, vc_col, maxiter=None):
    """The nested REML fit of batch_effect.py (lines 237 to 250): the nesting column is the
    group and the FOV a variance component inside it, Powell optimizer."""
    kwargs = {} if maxiter is None else {"maxiter": maxiter}
    return smf.mixedlm(
        formula=f"{y_col} ~ C({fixed_col})", groups=df[vc_col], data=df, re_formula="~1",
        vc_formula=VC_FORMULA,
    ).fit(method=["powell"], reml=True, **kwargs)


def drift(x, y):
    """The drift regression of batch_effect.py (lines 332 to 337): ordinary least squares
    with the gate on fewer than three points or a zero standard deviation."""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() <= 2 or np.std(y[m]) == 0 or np.std(x[m]) == 0:
        return dict(r=np.nan, p=np.nan, slope=np.nan, se=np.nan)
    res = linregress(x[m], y[m])
    return dict(r=float(res.rvalue), p=float(res.pvalue), slope=float(res.slope), se=float(res.stderr))


def drift_tests(re_df):
    """u_j on the FOV index (the test), on the FOV identifier, and the relative bias
    exp(u_j) - 1 on the FOV index (the response of the pipeline at commit 9a3d22e)."""
    re_sorted = re_df.sort_values("fov")
    u = re_sorted["random_intercept"].to_numpy(dtype=float)
    rank = np.arange(len(re_sorted), dtype=float)
    fov_id = re_sorted["fov"].to_numpy(dtype=float)
    return drift(rank, u), drift(fov_id, u), drift(rank, np.exp(u) - 1.0)


# ----------------------------------------------------------------------------
# one simulated dataset
# ----------------------------------------------------------------------------

def simulate_one(task):
    k, i, slope, seed = task
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, np.sqrt(SIM["tau2_pat"]), size=SIM["n_pat"])
    u = rng.normal(0.0, np.sqrt(SIM["tau2_fov"]), size=SIM["n_fov"])
    e = rng.normal(0.0, np.sqrt(SIM["sigma2"]), size=len(SIM["fixed"]))
    y = SIM["fixed"] + slope * SIM["rank_of_cell"] + v[SIM["pat_of_cell"]] + u[SIM["rank_of_cell"]] + e
    df = FRAME.assign(log_LS_sim=y)
    row = dict(slope_index=k, slope=slope, draw=i, seed=seed, fit_ok=False, converged=False)
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = fit_nested(df, "log_LS_sim", ARGS.fixed_effect_column, ARGS.vc_column, maxiter=ARGS.maxiter)
            re_df = fov_random_effects(fit, ARGS.vc_column)
        on_rank, on_id, b_on_rank = drift_tests(re_df)
        row.update(
            fit_ok=True, converged=bool(fit.converged),
            tau2_fov_hat=float(fit.vcomp[0]), tau2_patient_hat=float(fit.cov_re.iloc[0, 0]),
            sigma2_hat=float(fit.scale), n_cores=int(len(re_df)),
            slope_u_rank=on_rank["slope"], se_u_rank=on_rank["se"], r_u_rank=on_rank["r"], p_rank=on_rank["p"],
            slope_u_fovid=on_id["slope"], p_fovid=on_id["p"],
            slope_b_rank=b_on_rank["slope"], p_b_rank=b_on_rank["p"],
        )
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
    row["fit_seconds"] = round(time.time() - t0, 2)
    return row


# ----------------------------------------------------------------------------
# benchmark slopes
# ----------------------------------------------------------------------------

def read_runs(path):
    runs = pd.read_csv(path)
    if "run" not in runs.columns:
        sys.exit(f"{path} has no 'run' column")
    tech = runs["platform"] if "platform" in runs.columns else None
    return [(str(r), (str(tech.iloc[n]) if tech is not None else None)) for n, r in enumerate(runs["run"])]


def benchmark_from_runs(root, runs, tma_run):
    """Raw counts (layer none) of every run: ordinary least squares of the per-FOV random
    intercept u_j on the FOV index, and the Benjamini-Hochberg q of its p across the runs."""
    rows = []
    for run, tech in runs:
        if run == tma_run:
            continue
        found = sorted(p for p in glob.glob(os.path.join(root, run, "evaluation", "batch_effect",
                                                         "*_random_intercepts.csv")) if "/work/" not in p)
        if len(found) != 1:
            sys.exit(f"{run}: expected one *_random_intercepts.csv under evaluation/batch_effect, found {len(found)}")
        ri = pd.read_csv(found[0])
        ri = ri[ri["layer"] == "none"].sort_values("fov")
        index = np.arange(len(ri), dtype=float)
        if "fov_index" in ri.columns and ri["fov_index"].notna().all():   # the stage's FOV index
            index = ri["fov_index"].to_numpy(dtype=float)
        d = drift(index, ri["random_intercept"].to_numpy(dtype=float))
        rows.append(dict(run=run, technology=tech, n_fovs=int(len(ri)), slope_u_rank=d["slope"],
                         se_u_rank=d["se"], r_u_rank=d["r"], p_u_rank=d["p"], source=found[0]))
    out = pd.DataFrame(rows)
    ok = out["p_u_rank"].notna()
    out.loc[ok, "drift_q_bh"] = false_discovery_control(out.loc[ok, "p_u_rank"].to_numpy())
    out["q_source"] = "Benjamini-Hochberg over the p of u_j on the FOV index, computed here"
    return out


def benchmark_from_fov_drift(path, tma_run):
    """Layer none of fov_drift.csv (aggregate/aggregate_runs.py): slope_intercept_vs_index is
    the slope of u_j on the FOV index; drift_q_bh is the aggregate's own column."""
    fd = pd.read_csv(path)
    fd = fd[(fd["layer"] == "none") & (fd["run"] != tma_run)]
    out = pd.DataFrame(dict(
        run=fd["run"].values, technology=fd["technology"].values, n_fovs=fd["n_fovs"].values,
        slope_u_rank=fd["slope_intercept_vs_index"].values, r_u_rank=fd["r_intercept_vs_index"].values,
        p_u_rank=fd["p_intercept_vs_index"].values,
        se_u_rank=fd["se_intercept_vs_index"].values if "se_intercept_vs_index" in fd.columns else np.nan,
        drift_q_bh=fd["drift_q_bh"].values if "drift_q_bh" in fd.columns else np.nan,
    ))
    out["source"] = path
    out["q_source"] = "drift_q_bh of fov_drift.csv" if "drift_q_bh" in fd.columns else "not in the table"
    return out


def check_benchmark(bench, runs, tma_run):
    """Every run of the run list except the TMA must be in the benchmark table, once, with
    a finite slope: the median and the largest slope set the simulated grid."""
    expected = [run for run, _ in runs if run != tma_run]
    finite = bench[np.isfinite(bench["slope_u_rank"].to_numpy(dtype=float))]
    missing = sorted(set(expected) - set(finite["run"]))
    extra = sorted(set(bench["run"]) - set(expected))
    if missing or extra or bench["run"].duplicated().any():
        sys.exit(f"benchmark table: {len(finite)} slides with a slope for {len(expected)} runs listed; "
                 f"without a finite slope: {missing}; not in the run list: {extra}; "
                 f"listed twice: {sorted(bench.loc[bench['run'].duplicated(), 'run'])}")


# ----------------------------------------------------------------------------
# summaries
# ----------------------------------------------------------------------------

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # the bound is exactly 0 at no detection and exactly 1 at n detections; the formula
    # leaves a rounding residue there (2e-19)
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def power_curve(draws, slopes, labels, median_slope, largest_slope):
    rows = []
    tests = (("rank", "u_j", "p_rank"), ("fov_identifier", "u_j", "p_fovid"),
             ("rank", "relative_bias", "p_b_rank"))
    for axis, response, col in tests:
        abs_t = abs_t_of(draws, col)
        critical = null_critical_abs_t(draws, abs_t)
        for k, slope in enumerate(slopes):
            g = draws[draws["slope_index"] == k]
            ok = g[g["fit_ok"] & g["converged"]]
            n_ok, n_det = len(ok), int((ok[col] < ALPHA).sum())
            lo, hi = wilson(n_det, n_ok)
            n_corr = int((abs_t.loc[ok.index] > critical).sum())
            lo_c, hi_c = wilson(n_corr, n_ok)
            rows.append(dict(
                axis=axis, response=response, slope_index=k, slope=slope, slope_label=labels[k],
                slope_over_median=slope / median_slope, slope_over_largest=slope / largest_slope,
                n_total=int(len(g)), n_failed=int(len(g) - n_ok), n_detected=n_det,
                detection_rate=n_det / n_ok if n_ok else np.nan, wilson_lower=lo, wilson_upper=hi,
                null_critical_abs_t=critical, n_detected_size_corrected=n_corr,
                detection_rate_size_corrected=n_corr / n_ok if n_ok else np.nan,
                wilson_lower_size_corrected=lo_c, wilson_upper_size_corrected=hi_c,
            ))
    return pd.DataFrame(rows)


def abs_t_of(draws, p_col):
    """|t| of the slope of every converged refit, from the two-sided p of the regression and
    its degrees of freedom (number of cores minus 2); NaN for a failed refit."""
    ok = draws["fit_ok"] & draws["converged"]
    out = pd.Series(np.nan, index=draws.index)
    out[ok] = student_t.isf(draws.loc[ok, p_col].to_numpy(dtype=float) / 2.0,
                            draws.loc[ok, "n_cores"].to_numpy(dtype=float) - 2.0)
    return out


def null_critical_abs_t(draws, abs_t):
    """The size-corrected threshold: the (1 - ALPHA) quantile of |t| over the converged
    refits of the datasets simulated at slope 0 (slope index 0)."""
    null = abs_t[(draws["slope_index"] == 0) & abs_t.notna()]
    return float(np.quantile(null, 1.0 - ALPHA)) if len(null) else np.nan


def crossing(curve, target=TARGET_POWER, rate="detection_rate"):
    """The slope at which the curve (column `rate`) first reaches the target, by linear
    interpolation between the two bracketing slopes; None when the grid does not bracket it."""
    c = curve.sort_values("slope")
    s, r = c["slope"].to_numpy(), c[rate].to_numpy()
    for a in range(len(s) - 1):
        if r[a] < target <= r[a + 1]:
            x = s[a] + (target - r[a]) * (s[a + 1] - s[a]) / (r[a + 1] - r[a])
            return dict(slope=float(x), below=float(s[a]), above=float(s[a + 1]),
                        rate_below=float(r[a]), rate_above=float(r[a + 1]))
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def design_sha256(df, fixed_col, vc_col):
    """Checksum of the design the simulations are drawn on: the modelled cells, in order,
    with their FOV, nesting level and fixed-effect level. Other columns of the metadata
    file do not enter it."""
    text = df[["fov", vc_col, fixed_col]].astype(str).to_csv()
    return hashlib.sha256(text.encode()).hexdigest()


def git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def previous_run(out):
    """What the run already in an output folder was computed from: run_meta.json or, when the
    folder holds none, power_summary.json with tma_fit.json."""
    meta_path = os.path.join(out, "run_meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as fh:
            return json.load(fh)
    try:
        with open(os.path.join(out, "power_summary.json")) as fh:
            s = json.load(fh)
        with open(os.path.join(out, "tma_fit.json")) as fh:
            t = json.load(fh)
        return dict(counts_none_sha256=s["inputs"]["counts_none_sha256"], metadata_sha256=s["inputs"]["metadata_sha256"],
                    design_sha256=s["inputs"].get("design_sha256"),
                    seed_base=s["seed_base"], maxiter=s["maxiter"], n_sim=s["n_sim_per_slope"],
                    tau2_fov=t["tau2_fov"], tau2_patient=t["tau2_patient"], sigma2=t["sigma2"])
    except (OSError, KeyError, ValueError):
        return None


def same_run(old, new):
    """True when the draws on disk were simulated from the same inputs, seeds and settings
    and from variance components equal to six significant digits (between processor
    models the optimizer stops at points that differ in about the ninth digit)."""
    if old is None:
        return False
    for key, value in new.items():
        if isinstance(value, float):
            if not np.isclose(old.get(key, np.nan), value, rtol=1e-6, atol=0):
                return False
        elif old.get(key) != value:
            return False
    return True


def reference_check(reference, hashes, tma, median_slope, largest_slope, n_slides):
    """Does the power curve of an earlier run (folder `reference`) hold for the inputs read
    now? It does when the raw counts have the same checksum, the design is the same (its
    checksum; for a reference that recorded none, the checksum of the whole metadata file),
    the three fitted variances
    are equal to six significant digits (simulation_inputs_same) and the median and the
    largest benchmark slope, which set the simulated slopes, are equal to six significant
    digits (benchmark_marks_same). When only the marks moved, the detection rates still
    hold at the slopes that were simulated, but no simulated point sits on the new median:
    the job is rerun with the new benchmark table."""
    old = previous_run(reference) or {}
    try:
        with open(os.path.join(reference, "tma_fit.json")) as fh:
            old_bench = json.load(fh).get("benchmark", {})
    except (OSError, ValueError):
        old_bench = {}
    items = {}
    for key in ("counts_none_sha256", "design_sha256" if old.get("design_sha256") else "metadata_sha256"):
        items[key] = dict(reference=old.get(key), now=hashes[key], same=old.get(key) == hashes[key])
    now = dict(tau2_fov=tma["tau2_fov"], tau2_patient=tma["tau2_patient"], sigma2=tma["sigma2"],
               median_abs_slope=median_slope, largest_abs_slope=largest_slope)
    for key, value in now.items():
        ref = old.get(key, old_bench.get(key))
        items[key] = dict(reference=ref, now=value,
                          relative_difference=None if ref in (None, 0) else float(value / ref - 1.0),
                          same=bool(ref is not None and np.isclose(ref, value, rtol=1e-6, atol=0)))
    marks = ("median_abs_slope", "largest_abs_slope")
    inputs_same = bool(all(v["same"] for k, v in items.items() if k not in marks))
    marks_same = bool(all(items[k]["same"] for k in marks))
    return dict(reference=os.path.abspath(reference), items=items, simulation_inputs_same=inputs_same,
                benchmark_marks_same=marks_same, curve_holds=inputs_same and marks_same,
                n_slides=int(n_slides))


def find_one(folder, pattern):
    found = sorted(glob.glob(os.path.join(folder, pattern)))
    if len(found) != 1:
        sys.exit(f"expected one file matching {pattern} in {folder}, found {len(found)}")
    return found[0]


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("Usage")[0].strip(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("BISTRO_OUTPUT_ROOT", ""),
                   help="cohort output root: one folder per run (default: BISTRO_OUTPUT_ROOT; required)")
    p.add_argument("--tma-label", default="in-house-TMA",
                   help="label written in place of the TMA run folder name in every output")
    p.add_argument("--tma-run", default=os.environ.get("BISTRO_TMA_RUN", ""),
                   help="run folder of the TMA under --root (default: BISTRO_TMA_RUN; never recorded in the repository)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--runs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets.csv"),
                   help="datasets.csv: the benchmark runs whose slopes set the grid")
    p.add_argument("--benchmark-drift", default=None,
                   help="fov_drift.csv of the aggregate; when given, the benchmark slopes and drift_q_bh are read from it")
    p.add_argument("--bistro-dir", default=os.environ.get("BISTRO_DIR", ""),
                   help="BISTRO checkout whose bin/evaluation/batch_effect.py provides _fov_random_effects")
    p.add_argument("--fixed-effect-column", default="location", help="the site column (the TMA config's fixed_effect_column)")
    p.add_argument("--vc-column", default="patient", help="the nesting column (the TMA config's vc_column)")
    p.add_argument("--n-sim", type=int, default=1000, help="datasets per slope (at most 1000)")
    p.add_argument("--multipliers", default="2,3,4,5,6,8",
                   help="slopes above the largest benchmark slope, as multiples of it (comma or semicolon separated)")
    p.add_argument("--slopes", default=None,
                   help="explicit comma separated slopes; replaces the grid (0 must be the first)")
    p.add_argument("--seed-base", type=int, default=20261104,
                   help="dataset i of slope k uses numpy.random.default_rng(seed_base + 1000 k + i)")
    p.add_argument("--maxiter", type=int, default=200, help="Powell iterations of every refit")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    p.add_argument("--benchmark-only", action="store_true",
                   help="stop after the real fit and the benchmark table (tma_fit.json, tma_core_intercepts.csv, "
                        "benchmark_drift_stats.csv): no simulation. --out must hold no draws")
    p.add_argument("--reference", default=None,
                   help="with --benchmark-only: the folder of a finished run; writes reference_check.json, which "
                        "says whether its power curve holds for the inputs read now")
    p.add_argument("--tma-summary", default=None,
                   help="optional: the TMA batch-effect summary of the pipeline, compared with the fit of this "
                        "script; a file that is named and missing stops the run")
    return p.parse_args()


def main():
    global FRAME, SIM, ARGS, fov_random_effects
    ARGS = args = parse_args()
    if not args.tma_run:
        sys.exit("--tma-run (or BISTRO_TMA_RUN) is required")
    if not args.root:
        sys.exit("--root (or BISTRO_OUTPUT_ROOT) is required")
    if args.tma_summary and not os.path.isfile(args.tma_summary):
        sys.exit(f"--tma-summary: no such file: {args.tma_summary}")
    commits = dict(bistro=git_head(args.bistro_dir),
                   benchmark=git_head(os.path.dirname(os.path.abspath(__file__))))
    if args.n_sim > 1000:
        sys.exit("--n-sim above 1000 would repeat seeds across slopes")
    be_dir = os.path.join(args.bistro_dir, "bin", "evaluation")
    if not os.path.isfile(os.path.join(be_dir, "batch_effect.py")):
        sys.exit(f"--bistro-dir (or BISTRO_DIR) is not a BISTRO checkout: {args.bistro_dir!r}")
    sys.path.insert(0, be_dir)
    t0 = time.time()
    from batch_effect import _fov_random_effects   # the pipeline's extractor, never a copy
    fov_random_effects = _fov_random_effects
    log(f"batch_effect imported from {be_dir} in {time.time() - t0:.0f} s")
    os.makedirs(args.out, exist_ok=True)

    norm = os.path.join(args.root, args.tma_run, "norm")
    counts_csv = find_one(norm, "*_counts_none.csv")
    metadata_csv = find_one(norm, "*_metadata.csv")
    hashes = {"counts_none_sha256": sha256(counts_csv), "metadata_sha256": sha256(metadata_csv)}

    earlier = previous_run(args.out)       # read before this run rewrites tma_fit.json

    # ---- 1. the real fit -------------------------------------------------
    df, n_read, n_genes = build_frame(counts_csv, metadata_csv, args.fixed_effect_column, args.vc_column)
    hashes["design_sha256"] = design_sha256(df, args.fixed_effect_column, args.vc_column)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_nested(df, "log_LS", args.fixed_effect_column, args.vc_column)
    real_fit_seconds = time.time() - t0
    re_df = fov_random_effects(fit, args.vc_column)
    on_rank, on_id, b_on_rank = drift_tests(re_df)
    cells = df.groupby("fov")["log_LS"].size()
    site = df.groupby("fov")[args.fixed_effect_column].first()
    core = re_df.sort_values("fov").reset_index(drop=True)
    core_table = pd.DataFrame(dict(
        fov=core["fov"], fov_index=np.arange(len(core)), site=site.loc[core["fov"]].astype(str).values,
        n_cells=cells.loc[core["fov"]].values, random_intercept=core["random_intercept"],
        relative_bias=np.exp(core["random_intercept"]) - 1.0))
    tma = dict(
        n_cells_read=int(n_read), n_cells=int(len(df)), n_cores=int(df["fov_complete"].nunique()),
        n_groups=int(df[args.vc_column].nunique()), n_genes=int(n_genes),
        cells_per_core_min=int(cells.min()), cells_per_core_median=float(cells.median()),
        cells_per_core_max=int(cells.max()),
        cores_per_site={str(k): int(v) for k, v in site.value_counts().items()},
        formula=f"log_LS ~ C({args.fixed_effect_column}) + (1|{args.vc_column}) + (1|{args.vc_column}:fov)",
        tau2_fov=float(fit.vcomp[0]), tau2_patient=float(fit.cov_re.iloc[0, 0]), sigma2=float(fit.scale),
        fe_params={str(k): float(v) for k, v in fit.fe_params.items()}, converged=bool(fit.converged),
        drift_u_on_fov_index=on_rank, drift_u_on_fov_identifier=on_id,
        drift_relative_bias_on_fov_index=b_on_rank, real_fit_seconds=round(real_fit_seconds, 1),
        site_r2_of_fov_index=float(np.corrcoef(
            pd.get_dummies(core_table["site"]).to_numpy(dtype=float) @ np.linalg.lstsq(
                pd.get_dummies(core_table["site"]).to_numpy(dtype=float),
                core_table["fov_index"].to_numpy(dtype=float), rcond=None)[0],
            core_table["fov_index"].to_numpy(dtype=float))[0, 1] ** 2),
    )
    log(f"real fit ({real_fit_seconds:.1f} s): tau2_fov {tma['tau2_fov']:.6f}, tau2_patient {tma['tau2_patient']:.6f}, "
        f"sigma2 {tma['sigma2']:.6f}; u_j on the FOV index: slope {on_rank['slope']:.4e} (s.e. {on_rank['se']:.3e}), "
        f"r {on_rank['r']:.4f}, p {on_rank['p']:.4f}")
    if args.tma_summary:
        s = pd.read_csv(args.tma_summary)
        s = s[s["layer"] == "none"].iloc[0]
        tma["pipeline_summary"] = {c: (None if pd.isna(s[c]) else (float(s[c]) if isinstance(s[c], (int, float, np.floating)) else str(s[c])))
                                   for c in ("var_random_intercept_reml", "var_vc_reml", "sigma2_reml", "drift_slope",
                                             "drift_slope_se", "drift_pearson_r", "drift_pearson_p", "drift_response",
                                             "model_structure") if c in s.index}
        log(f"pipeline summary, layer none: {tma['pipeline_summary']}")

    # ---- 2. the benchmark slopes and the grid ------------------------------
    runs = read_runs(args.runs)
    if args.benchmark_drift:
        bench = benchmark_from_fov_drift(args.benchmark_drift, args.tma_run)
    else:
        bench = benchmark_from_runs(args.root, runs, args.tma_run)
    check_benchmark(bench, runs, args.tma_run)
    median_slope = float(bench["slope_u_rank"].abs().median())
    largest_slope = float(bench["slope_u_rank"].abs().max())
    log(f"benchmark, {len(bench)} slides: median |slope| {median_slope:.4e}, largest {largest_slope:.4e} "
        f"({bench.loc[bench['slope_u_rank'].abs().idxmax(), 'run']}); q < 0.05 on {(bench['drift_q_bh'] < 0.05).sum()}")
    if args.slopes:
        slopes = [float(x) for x in args.slopes.replace(";", ",").split(",")]
        labels = ["zero" if x == 0 else "given" for x in slopes]
    else:
        mult = [float(x) for x in args.multipliers.replace(";", ",").split(",")]
        slopes = [0.0, median_slope, largest_slope] + [m * largest_slope for m in mult]
        labels = ["zero", "benchmark median", "benchmark largest"] + [f"{m:g} x largest" for m in mult]
    if slopes[0] != 0.0:
        sys.exit("the first slope must be 0 (the false-positive rate)")
    tma["benchmark"] = dict(n_slides=int(len(bench)), median_abs_slope=median_slope, largest_abs_slope=largest_slope,
                            source=args.benchmark_drift or f"random intercepts under {args.root}")

    # ---- 3. the simulations ------------------------------------------------
    # Nothing has been written so far. Draws already in the output folder are kept only when
    # they come from the same input files, variance components, seeds, settings and slopes;
    # otherwise the run stops before it writes anything.
    meta = dict(seed_base=args.seed_base, maxiter=args.maxiter, n_sim=args.n_sim, tau2_fov=tma["tau2_fov"],
                tau2_patient=tma["tau2_patient"], sigma2=tma["sigma2"],
                counts_none_sha256=hashes["counts_none_sha256"], design_sha256=hashes["design_sha256"])
    on_disk = sorted(glob.glob(os.path.join(args.out, "power_draws_slope*.csv")))
    if on_disk and (args.benchmark_only or not same_run(earlier, meta)):
        sys.exit(f"{args.out} holds draws of another run (other inputs, components, seeds or settings"
                 f"{', or --benchmark-only was asked' if args.benchmark_only else ''}): "
                 "give a new --out; nothing was overwritten")
    for k, slope in enumerate(slopes):
        part_path = os.path.join(args.out, f"power_draws_slope{k}.csv")
        if os.path.isfile(part_path):
            part = pd.read_csv(part_path, usecols=["slope"])
            on_disk_slope = float(part["slope"].iloc[0]) if len(part) else float("nan")
            if len(part) != args.n_sim or not np.isclose(on_disk_slope, slope, rtol=1e-12, atol=0):
                sys.exit(f"{part_path} holds {len(part)} draws at slope {on_disk_slope:.6e}, this run "
                         f"asks {args.n_sim} at {slope:.6e} (another benchmark table or grid): give a new --out; "
                         "nothing was overwritten")
    core_table.to_csv(os.path.join(args.out, "tma_core_intercepts.csv"), index=False)
    bench["group"] = "benchmark slide"
    tma_row = dict(run=args.tma_label, technology="CosMx", n_fovs=tma["n_cores"], slope_u_rank=on_rank["slope"],
                   se_u_rank=on_rank["se"], r_u_rank=on_rank["r"], p_u_rank=on_rank["p"],
                   source="hierarchical fit of this script (tma_fit.json)",
                   group="in-house TMA (within-patient core intercepts)")
    pd.concat([bench, pd.DataFrame([tma_row])], ignore_index=True).to_csv(
        os.path.join(args.out, "benchmark_drift_stats.csv"), index=False)
    with open(os.path.join(args.out, "tma_fit.json"), "w") as fh:
        json.dump(tma, fh, indent=2)
    with open(os.path.join(args.out, "run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    if args.benchmark_only:
        if args.reference:
            check = reference_check(args.reference, hashes, tma, median_slope, largest_slope, len(bench))
            with open(os.path.join(args.out, "reference_check.json"), "w") as fh:
                json.dump(check, fh, indent=2)
            for key, item in check["items"].items():
                log(f"  {key}: reference {item['reference']}, now {item['now']}, same {item['same']}")
            if check["curve_holds"]:
                verdict = "holds for these inputs"
            elif check["simulation_inputs_same"]:
                verdict = ("was simulated from the same TMA files and variances, but the median or the largest "
                           "benchmark slope moved: rerun the job into a new folder with this benchmark table")
            else:
                verdict = "does NOT hold (other raw counts, design or variances): rerun the job into a new folder"
            log(f"the power curve of {check['reference']} {verdict}")
        log("--benchmark-only: the real fit and the benchmark table are written, no simulation")
        return
    fov_sorted = np.sort(df["fov"].unique())
    rank_of_fov = {f: r for r, f in enumerate(fov_sorted)}
    FRAME = df[[args.fixed_effect_column, args.vc_column, "fov", "fov_complete"]].copy()
    SIM = dict(
        fixed=np.asarray(fit.model.exog @ fit.fe_params.to_numpy(), dtype=float),
        rank_of_cell=df["fov"].map(rank_of_fov).to_numpy(dtype=int),
        pat_of_cell=df[args.vc_column].cat.codes.to_numpy(dtype=int),
        n_pat=int(df[args.vc_column].nunique()), n_fov=len(fov_sorted),
        tau2_fov=tma["tau2_fov"], tau2_pat=tma["tau2_patient"], sigma2=tma["sigma2"],
    )
    del fit
    parts = []
    t_all = time.time()
    with Pool(args.workers) as pool:
        for k, slope in enumerate(slopes):
            part_path = os.path.join(args.out, f"power_draws_slope{k}.csv")
            if os.path.isfile(part_path):          # checked above: same slope, complete
                part = pd.read_csv(part_path)
                log(f"slope {k} ({slope:.4e}): {len(part)} draws already on disk, kept")
                parts.append(part)
                continue
            t0 = time.time()
            tasks = [(k, i, slope, args.seed_base + 1000 * k + i) for i in range(args.n_sim)]
            part = pd.DataFrame(list(pool.imap_unordered(simulate_one, tasks, chunksize=1))).sort_values("draw")
            part.to_csv(part_path + ".tmp", index=False)     # a preempted job never leaves half a table
            os.replace(part_path + ".tmp", part_path)
            parts.append(part)
            ok = part[part["fit_ok"] & part["converged"]]
            log(f"slope {k} ({labels[k]}, {slope:.4e}): {len(ok)} of {len(part)} refits converged, "
                f"{int((ok['p_rank'] < ALPHA).sum())} detected, {part['fit_seconds'].mean():.2f} s per refit, "
                f"{time.time() - t0:.0f} s")
    draws = pd.concat(parts, ignore_index=True)
    draws.to_csv(os.path.join(args.out, "power_draws.csv"), index=False)

    # ---- 4. the curve --------------------------------------------------------
    curve = power_curve(draws, slopes, labels, median_slope, largest_slope)
    curve.to_csv(os.path.join(args.out, "power_curve.csv"), index=False)
    main_curve = curve[(curve["axis"] == "rank") & (curve["response"] == "u_j")]
    cross = crossing(main_curve)
    cross_c = crossing(main_curve, rate="detection_rate_size_corrected")
    null = main_curve.iloc[0]
    null_t = abs_t_of(draws, "p_rank")[(draws["slope_index"] == 0)].dropna()
    signed = draws[(draws["slope_index"] == 0) & draws["fit_ok"] & draws["converged"]]
    observed_t = abs(on_rank["slope"] / on_rank["se"])
    size_corrected = dict(
        rule="detection when |t| of the slope exceeds the 95th percentile of |t| over the datasets simulated at slope 0",
        null_critical_abs_t=float(null["null_critical_abs_t"]),
        nominal_critical_abs_t=float(student_t.isf(ALPHA / 2.0, tma["n_cores"] - 2)),
        null_sd_of_t=float((signed["slope_u_rank"] / signed["se_u_rank"]).std(ddof=1)),
        null_sd_of_slope=float(signed["slope_u_rank"].std(ddof=1)),
        null_mean_regression_se=float(signed["se_u_rank"].mean()),
        power_at_benchmark_median=None, power_at_benchmark_largest=None,
        minimum_detectable_slope_80=cross_c,
        minimum_detectable_over_median=(cross_c["slope"] / median_slope) if cross_c else None,
        minimum_detectable_over_largest=(cross_c["slope"] / largest_slope) if cross_c else None,
        tma_observed_abs_t=float(observed_t),
        tma_observed_p_against_simulated_null=float((null_t >= observed_t).mean()) if len(null_t) else None,
        n_null_datasets=int(len(null_t)),
    )
    summary = dict(
        test="ordinary least squares of the within-patient core intercepts u_j on the FOV index; detection at p < 0.05",
        n_sim_per_slope=args.n_sim, seed_base=args.seed_base, seed_rule="seed_base + 1000 * slope_index + draw",
        maxiter=args.maxiter, workers=args.workers, slopes=slopes, slope_labels=labels,
        false_positive_rate=dict(rate=float(null["detection_rate"]), n_detected=int(null["n_detected"]),
                                 n=int(null["n_total"] - null["n_failed"]),
                                 wilson95=[float(null["wilson_lower"]), float(null["wilson_upper"])]),
        power_at_benchmark_median=None, power_at_benchmark_largest=None,
        minimum_detectable_slope_80=cross,
        minimum_detectable_over_median=(cross["slope"] / median_slope) if cross else None,
        minimum_detectable_over_largest=(cross["slope"] / largest_slope) if cross else None,
        benchmark_median_abs_slope=median_slope, benchmark_largest_abs_slope=largest_slope,
        tma_observed_slope=tma["drift_u_on_fov_index"], n_failed_total=int(main_curve["n_failed"].sum()),
        mean_fit_seconds=float(draws["fit_seconds"].mean()), simulation_wall_seconds=round(time.time() - t_all),
        size_corrected=size_corrected,
        inputs=dict(counts_none=counts_csv.replace(args.tma_run, args.tma_label),
                    metadata=metadata_csv.replace(args.tma_run, args.tma_label), **hashes),
        bistro_dir=args.bistro_dir, bistro_commit=commits["bistro"],
        benchmark_repo_commit=commits["benchmark"],
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                      statsmodels=__import__("statsmodels").__version__, scipy=__import__("scipy").__version__),
        host=os.uname().nodename, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
    )
    for key, label in (("power_at_benchmark_median", "benchmark median"), ("power_at_benchmark_largest", "benchmark largest")):
        r = main_curve[main_curve["slope_label"] == label]
        if len(r):
            r = r.iloc[0]
            summary[key] = dict(rate=float(r["detection_rate"]), n_detected=int(r["n_detected"]),
                                n=int(r["n_total"] - r["n_failed"]),
                                wilson95=[float(r["wilson_lower"]), float(r["wilson_upper"])])
            size_corrected[key] = dict(
                rate=float(r["detection_rate_size_corrected"]), n_detected=int(r["n_detected_size_corrected"]),
                n=int(r["n_total"] - r["n_failed"]),
                wilson95=[float(r["wilson_lower_size_corrected"]), float(r["wilson_upper_size_corrected"])])
    with open(os.path.join(args.out, "power_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    log(main_curve[["slope_label", "slope", "n_total", "n_failed", "n_detected", "detection_rate",
                    "wilson_lower", "wilson_upper", "n_detected_size_corrected",
                    "detection_rate_size_corrected"]].to_string(index=False))
    log(f"rejection rate at slope 0: {null['detection_rate']:.4f} ({int(null['n_detected'])} of "
        f"{int(null['n_total'] - null['n_failed'])})")
    log(f"minimum detectable slope at 80 percent power: {cross}")
    log(f"size-corrected threshold |t| > {size_corrected['null_critical_abs_t']:.4f} (nominal "
        f"{size_corrected['nominal_critical_abs_t']:.4f}): minimum detectable slope {cross_c}; observed trend, "
        f"p against the simulated null {size_corrected['tma_observed_p_against_simulated_null']}")
    log(f"done in {time.time() - t_all:.0f} s of simulation")


if __name__ == "__main__":
    main()
