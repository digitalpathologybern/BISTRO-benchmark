#!/usr/bin/env python
"""Calibration of the FOV-effect test, the bootstrap interval and the drift test: shared library.

Supports every paragraph of the Supplementary Methods section "Calibration of the
FOV-effect test, the bootstrap interval and the drift test" (the simulators, the
modelling frame and the fits that the scripts of this folder share). MELM = mixed-effects
linear model; FOV = field of view; LRT = likelihood-ratio test; BE = the pipeline's
bin/evaluation/batch_effect.py at commit 9a3d22e of the BISTRO repository.

Everything here mirrors batch_effect.py line by line where it matters:
  - the modelling frame (BE 192 to 225): tissue as category, fov cast to int and
    relabelled 'FOV<int>' as an object column, formula 'log_LS ~ C(tissue_annotations)';
  - the fits (BE 229, 237 to 258): smf.ols(...).fit(); smf.mixedlm(formula, groups,
    re_formula='~1', vc_formula).fit(method=["powell"], reml=...); in the nested design
    groups = patient, vc_formula = {'fov': "0 + C(fov_complete)"} and the LRT null is the
    ML fit without the FOV component;
  - the LRT (BE 271) through the repository's helpers.lrt_pvalue;
  - the interval (BE 304 to 308) through the repository's helpers.bootstrap_var_ci;
  - the random intercepts (BE 404 to 429, copied verbatim as fov_random_effects, because
    importing batch_effect.py pulls spatialdata and dask, which takes minutes);
  - the drift regression (BE 316 to 340, copied as drift_stats).

BLAS threads are pinned to 1 before numpy is imported: on a 128-core node a 10,000-row
MixedLM fit takes 9 s with the default thread count and 0.3 s with one thread.

Two locations are read from the environment or the command line:
  - BISTRO_DIR, a checkout of the BISTRO repository;
    its utils/helpers.py provides lrt_pvalue, bootstrap_var_ci and _bootstrap_refit_worker,
    so the calibration is of the pipeline's own functions and never of a copy;
  - the output folder: --out DIR on the command line of any script of this folder, else
    the environment variable BISTRO_CALIBRATION_OUT, else out/ next to this file.
Every seed is BASE_SEED + OFFSET + 1000 k + i (k the setting, i the simulation).
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy.stats import chi2, linregress  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

BISTRO_DIR = os.environ.get('BISTRO_DIR', '')
if not os.path.isfile(os.path.join(BISTRO_DIR, 'utils', 'helpers.py')):
    sys.exit('BISTRO_DIR must point to a checkout of the BISTRO repository '
             f'(utils/helpers.py not found under {BISTRO_DIR!r})')
sys.path.insert(0, os.path.join(BISTRO_DIR, 'utils'))
from helpers import (  # noqa: E402,F401
    lrt_pvalue, bootstrap_var_ci, _bootstrap_refit_worker, calculate_library_size,
)

warnings.filterwarnings('ignore')


def _output_folder():
    """--out DIR (removed from sys.argv so that positional arguments keep their place),
    else BISTRO_CALIBRATION_OUT, else out/ next to this file."""
    out = os.environ.get('BISTRO_CALIBRATION_OUT') or os.path.join(HERE, 'out')
    if '--out' in sys.argv:
        i = sys.argv.index('--out')
        if i + 1 >= len(sys.argv):
            sys.exit('--out needs a directory')
        out = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    return out


OUT = _output_folder()
# Folder of the design files that are not part of the repository (BISTRO_CALIBRATION_DATA).
DATA = os.environ.get('BISTRO_CALIBRATION_DATA', os.path.join(HERE, 'data'))
TISSUE = 'tissue_annotations'
FOV = 'fov_complete'
FORMULA = f"log_LS ~ C({TISSUE})"
BASE_SEED = 20261029
N_WORKERS = 8


# ---------------------------------------------------------------------------
# The modelling frame and the fits, as batch_effect.py builds them
# ---------------------------------------------------------------------------

def frame_single(y, fov, tissue, y_col='log_LS'):
    """BE 192 to 203 for the single design (no vc column)."""
    df = pd.DataFrame({y_col: np.asarray(y), TISSUE: list(tissue), 'fov': fov})
    df.dropna(inplace=True)
    df[TISSUE] = df[TISSUE].astype('category')
    df['fov'] = df['fov'].astype('int')
    df[FOV] = 'FOV' + df['fov'].astype(str)
    return df


def frame_nested(y, fov, location, patient, y_col='log_LS'):
    """BE 192 to 219 for the nested design (vc_column = 'patient', fixed effect
    'location' as the TMA config sets it)."""
    df = pd.DataFrame({y_col: np.asarray(y), 'location': list(location), 'fov': fov,
                       'patient': list(patient)})
    df.dropna(inplace=True)
    df['location'] = df['location'].astype('category')
    df['fov'] = df['fov'].astype('int')
    df[FOV] = 'FOV' + df['fov'].astype(str)
    df['patient'] = df['patient'].astype(str).astype('category')
    n_per_fov = df.groupby(FOV)['patient'].nunique()
    assert not (n_per_fov > 1).any()
    return df


NESTED_FORMULA = "log_LS ~ C(location)"
NESTED_VC = {'fov': f"0 + C({FOV})"}


def fit_ols(df, formula=FORMULA):
    """BE 229."""
    return smf.ols(formula=formula, data=df).fit()


def fit_melm(df, reml, group_col=FOV, vc=None, formula=FORMULA):
    """BE 237 to 241: the exact mixedlm call of _fit_melm."""
    return smf.mixedlm(
        formula=formula, groups=df[group_col], data=df, re_formula='~1',
        vc_formula=vc,
    ).fit(method=["powell"], reml=reml)


def fov_random_effects(model, vc_column=None):
    """Verbatim copy of batch_effect._fov_random_effects (BE 404 to 429)."""
    rows = []
    for group, eff in model.random_effects.items():
        if vc_column is None:
            rows.append({'fov': group, 'random_intercept': eff['Group']})
            continue
        for name, value in eff.items():
            if name == 'Group':
                continue
            rows.append({
                'fov': name.rsplit('[', 1)[1].rstrip(']'),
                'random_intercept': value,
                vc_column: group,
                f'{vc_column}_intercept': eff['Group'],
            })
    re_df = pd.DataFrame(rows)
    re_df['fov'] = re_df['fov'].str.replace('FOV', '').astype(int)
    return re_df


def drift_stats(re_df, response='relative_bias'):
    """BE 316 to 340 on the rank axis: (r, p, slope, stderr) or NaNs."""
    re_sorted = re_df.sort_values('fov')
    intercepts = re_sorted[response].to_numpy(dtype=float)
    x = np.arange(len(re_sorted), dtype=float)
    finite = np.isfinite(intercepts)
    m = finite & np.isfinite(x)
    if m.sum() <= 2 or np.std(intercepts[m]) == 0 or np.std(x[m]) == 0:
        return (np.nan,) * 4
    res = linregress(x[m], intercepts[m])
    return res.rvalue, res.pvalue, res.slope, res.stderr


def degenerate_flag(y):
    """BE 394 to 397."""
    y = np.asarray(y, dtype=float)
    return bool(np.nanstd(y) / max(abs(float(np.nanmean(y))), 1e-12) < 1e-6)


def naive_p(stat):
    return float(chi2.sf(max(stat, 0.0), 1))


def boot_tau2(args):
    """One bootstrap refit through the pipeline's _bootstrap_refit_worker, as a float.
    At commit 9a3d22e the worker returns tau2; a worker that returns a tuple
    (tau2 first) is read the same way."""
    draw = _bootstrap_refit_worker(args)
    if isinstance(draw, (tuple, list, np.ndarray)):
        draw = draw[0]
    return float(draw)


# ---------------------------------------------------------------------------
# Simulators of the paper's shape
# ---------------------------------------------------------------------------

BETA4 = np.array([0.0, 0.2, -0.3, 0.5])


def sim_single(J, n_per, tau2, sigma2, seed, K=4, mu=6.0, composition='fov',
               drift_slope=0.0, n_dist='uniform'):
    """Single design. J FOVs; cells per FOV uniform on [n_per/2, 3 n_per/2]
    ('uniform') or lognormal around n_per with sd 0.7 on the log scale
    ('lognormal', floor 10). Tissue (K levels, effects BETA4) drawn per FOV
    from Dirichlet(1) proportions ('fov'), from proportions that move linearly
    with the FOV rank ('gradient'), or iid across cells ('iid'). The FOV
    intercepts are iid N(0, tau2) plus drift_slope times the centred rank.
    Returns the modelling frame and the realised FOV intercepts."""
    rng = np.random.default_rng(seed)
    if n_dist == 'uniform':
        n_j = rng.integers(n_per // 2, n_per * 3 // 2 + 1, size=J)
    else:
        n_j = np.clip(np.round(np.exp(rng.normal(np.log(n_per), 0.7, size=J))),
                      10, None).astype(int)
    fov = np.repeat(np.arange(J), n_j)
    N = len(fov)
    tissue = np.empty(N, dtype=int)
    if composition == 'iid':
        tissue[:] = rng.integers(0, K, size=N)
    else:
        if composition == 'fov':
            props = rng.dirichlet(np.ones(K), size=J)
        else:  # gradient: level 0 goes from 10 to 70 percent along the rank
            t = np.linspace(0.1, 0.7, J)
            props = np.column_stack([t] + [(1 - t) / (K - 1)] * (K - 1))
        start = 0
        for j in range(J):
            tissue[start:start + n_j[j]] = rng.choice(K, size=n_j[j], p=props[j])
            start += n_j[j]
    u = rng.normal(0.0, np.sqrt(tau2), size=J) if tau2 > 0 else np.zeros(J)
    u = u + drift_slope * (np.arange(J) - (J - 1) / 2.0)
    y = mu + BETA4[:K][tissue] + u[fov] + rng.normal(0.0, np.sqrt(sigma2), size=N)
    df = frame_single(y, fov, [f"T{t}" for t in tissue])
    return df, u


LOC_BETA = {'primary': 0.0, 'metastasis': 0.3, 'normal': -0.2}


def sim_nested(seed, n_pat=13, n_per=900, tau2_fov=0.03, tau2_pat=0.30,
               sigma2=0.5, mu=6.0, cores_range=(4, 13)):
    """Nested design of the in-house CRC TMA: n_pat patients with 4 to 13 cores
    each (drawn per simulation), about n_per cells per core (uniform on
    [2/3, 4/3] n_per), one location per core, patient intercept N(0, tau2_pat),
    core (FOV) intercept N(0, tau2_fov). Returns the frame, the realised FOV
    intercepts and the realised patient intercepts."""
    rng = np.random.default_rng(seed)
    cores = rng.integers(cores_range[0], cores_range[1] + 1, size=n_pat)
    fov_id = 0
    parts = []
    u_fov, v_pat = [], []
    for p in range(n_pat):
        v = rng.normal(0.0, np.sqrt(tau2_pat)) if tau2_pat > 0 else 0.0
        v_pat.append(v)
        for _ in range(cores[p]):
            u = rng.normal(0.0, np.sqrt(tau2_fov)) if tau2_fov > 0 else 0.0
            u_fov.append(u)
            loc = rng.choice(list(LOC_BETA))
            n = int(rng.integers(n_per * 2 // 3, n_per * 4 // 3 + 1))
            parts.append((p, fov_id, loc, v + u + LOC_BETA[loc], n))
            fov_id += 1
    pat = np.concatenate([[f"P{p:02d}"] * n for p, _, _, _, n in parts])
    fov = np.concatenate([[f] * n for _, f, _, _, n in parts])
    loc = np.concatenate([[l] * n for _, _, l, _, n in parts])
    eta = np.concatenate([[e] * n for _, _, _, e, n in parts])
    y = mu + eta + rng.normal(0.0, np.sqrt(sigma2), size=len(eta))
    df = frame_nested(y, fov.astype(int), loc, pat)
    return df, np.array(u_fov), np.array(v_pat), cores


# ---------------------------------------------------------------------------
# One complete single-design evaluation, as the pipeline computes it (no bootstrap)
# ---------------------------------------------------------------------------

def evaluate_single(df, with_reml=True, with_drift=True):
    """OLS, MixedLM ML (and REML), LRT, BIC, tau2 and the drift on exp(u) - 1."""
    ols = fit_ols(df)
    ml = fit_melm(df, reml=False)
    out = {
        'n_cells': int(len(df)), 'n_fov': int(df[FOV].nunique()),
        'llf_ols': float(ols.llf), 'llf_ml': float(ml.llf),
        'lrt_stat_raw': float(2 * (ml.llf - ols.llf)),
        'lrt_p': float(lrt_pvalue(ols, ml, n_vc=1)),
        'lrt_p_naive': float(lrt_pvalue(ols, ml, n_vc=1, boundary=False)),
        'bic_ols': float(ols.bic), 'bic_ml': float(ml.bic),
        'delta_bic': float(ols.bic - ml.bic),
        'tau2_ml': float(ml.cov_re.iloc[0, 0]), 'sigma2_ml': float(ml.scale),
        'converged_ml': bool(ml.converged),
    }
    if with_reml:
        reml = fit_melm(df, reml=True)
        out.update({'tau2_reml': float(reml.cov_re.iloc[0, 0]),
                    'sigma2_reml': float(reml.scale),
                    'converged_reml': bool(reml.converged)})
        if with_drift:
            re_df = fov_random_effects(reml)
            re_df['relative_bias'] = np.exp(re_df['random_intercept']) - 1
            r, p, s, se = drift_stats(re_df, 'relative_bias')
            out.update({'drift_r': r, 'drift_p': p, 'drift_slope': s,
                        'drift_se': se, 'blup_sd': float(re_df['random_intercept'].std())})
            out['_re_df'] = re_df
    return out
