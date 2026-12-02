"""Shared pieces of the in-house CRC TMA scripts (application/).

The in-house colorectal cancer tissue microarray (CRC TMA) is patient derived. Nothing in
this module names it: the run folder comes from --run or from the environment variable
BISTRO_TMA_RUN, its files are found by pattern, and every table or log the scripts write
carries pseudonyms (patients P01, P02, ...; cores C001, C002, ...) drawn with a fixed seed.
The block, core and field-of-view (FOV) identifiers and the original patient labels are
never written.
"""

import glob
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

# Output root of the benchmark cohort, one folder per run: --root, or BISTRO_OUTPUT_ROOT.
DEFAULT_ROOT = os.environ.get("BISTRO_OUTPUT_ROOT", "")

RUN_TOKEN = "<in-house-TMA>"

CLINICAL_COLUMNS = ["patient", "location", "origin", "sex", "histology",
                    "preOP_Therapy", "postOp_Therapy", "pT"]
# Metastatic organs other than the liver: their cores are dropped, so that
# "metastasis" means liver metastasis in every analysis.
NON_LIVER_ORIGINS = {"Pancreas", "Uterus", "Peritoneum", "Lymph Node"}

GROUP_ORDER = ["Right colon", "Left / Rectum", "Metastasis-R", "Metastasis-L"]

# Colour-vision-safe group colours (Okabe-Ito hues; blue family for right-sided, orange
# family for left-sided or rectal), validated on all pairs for protan, deutan and tritan.
GROUP_COLORS = {
    "Right colon": "#0072B2",
    "Left / Rectum": "#D55E00",
    "Metastasis-R": "#56B4E9",
    "Metastasis-L": "#E69F00",
    "Metastasis": "#009E73",
    "Liver metastasis": "#009E73",
}

# Cell types in the order the panels stack them, with a colour-vision-safe qualitative
# palette (Paul Tol's muted scheme, extended with grey and black for the two rarest types).
CELLTYPE_COLORS = {
    "B cells": "#88CCEE",
    "Cholangiocytes": "#BBBBBB",
    "Endothelial cells": "#DDCC77",
    "Epithelial/Tumor cells": "#CC6677",
    "Erythroid": "#000000",
    "Hepatic-Stellate-Cells": "#44AA99",
    "Hepatocytes": "#332288",
    "Myeloid cells": "#AA4499",
    "Plasma cells": "#999933",
    "Stromal cells": "#117733",
    "T/NK cells": "#882255",
    "undefined": "#EEEEEE",
}

NATURE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


# ── Paths ─────────────────────────────────────────────────────────────────────
def add_common_arguments(parser):
    parser.add_argument("--root", default=DEFAULT_ROOT, required=not DEFAULT_ROOT,
                        help="cohort output root, one folder per run (default: BISTRO_OUTPUT_ROOT)")
    parser.add_argument("--run", default=os.environ.get("BISTRO_TMA_RUN", ""),
                        help="name of the TMA run folder under --root (default: BISTRO_TMA_RUN; "
                             "never recorded in this repository)")
    parser.add_argument("--out", required=True, help="output folder (created)")
    parser.add_argument("--seed", type=int, default=20261110,
                        help="seed of the pseudonyms and of the plotting jitter (written to run_info.json)")
    parser.add_argument("--status", default="final", choices=["preview", "final"],
                        help="label of the outputs, written to run_info.json")


def resolve_run_dir(root, run):
    if not run:
        sys.exit("The TMA run folder is not set: pass --run or export BISTRO_TMA_RUN "
                 "(its name is never recorded in this repository).")
    run_name = os.path.basename(os.path.normpath(run))
    run_dir = os.path.join(root, run_name)
    if not os.path.isdir(run_dir):
        sys.exit(f"Run folder not found under --root: {mask(run_dir, run_name)}")
    return run_dir, run_name


def mask(text, run_name):
    """Replace the run name (which embeds a specimen identifier) in a string."""
    return str(text).replace(run_name, RUN_TOKEN) if run_name else str(text)


def code_commit():
    """Commit of the code that ran, with a mark when the working tree holds uncommitted changes."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        head = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", "."], capture_output=True, text=True,
                               check=True).stdout.strip()
        return head + (" (uncommitted changes in application/)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def external_stamp(path):
    """Stamp of a table outside the run folder (its path may name the TMA: only the content is recorded)."""
    st = os.stat(path)
    return {"bytes": st.st_size, "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            "sha256": sha256(path)}


def find_one(run_dir, *pattern):
    hits = sorted(glob.glob(os.path.join(run_dir, *pattern)))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one file for {os.path.join(*pattern)}, found {len(hits)}")
    return hits[0]


def file_stamp(path, run_name):
    st = os.stat(path)
    return {"path": mask(path, run_name), "bytes": st.st_size,
            "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}


class Log:
    """Print and keep the lines, with the run name masked."""

    def __init__(self, run_name):
        self.run_name = run_name
        self.lines = []

    def __call__(self, *parts):
        line = mask(" ".join(str(p) for p in parts), self.run_name)
        self.lines.append(line)
        print(line, flush=True)

    def write(self, path):
        with open(path, "w") as fh:
            fh.write("\n".join(self.lines) + "\n")


def versions():
    out = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scipy", "statsmodels", "matplotlib", "squidpy", "scanpy", "anndata"):
        mod = sys.modules.get(name)
        if mod is not None:
            out[name] = getattr(mod, "__version__", "unknown")
    return out


def plain(obj):
    """The object as json writes it: a float that is not a number becomes null."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(plain(obj), fh, indent=2, sort_keys=True, default=str, allow_nan=False)
        fh.write("\n")


# ── Loading ───────────────────────────────────────────────────────────────────
def norm_value(v):
    """Clinical values as comparable strings ('0', '0.0' and 0 are the same value)."""
    if pd.isna(v):
        return "NA"
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except (TypeError, ValueError):
        return str(v).strip()


def load_metadata(run_dir, extra_columns=()):
    path = find_one(run_dir, "norm", "*_filtered_filtered_metadata.csv")
    cols = ["cell_id", "fov", "x_global_um", "y_global_um", "donor_block_id"] + CLINICAL_COLUMNS + list(extra_columns)
    meta = pd.read_csv(path, usecols=cols, low_memory=False)
    meta["cell_id"] = meta["cell_id"].astype(str)
    if not meta["cell_id"].is_unique:
        raise ValueError("cell_id is not unique in the metadata")
    return meta.set_index("cell_id"), path


def load_annotation(run_dir, fraction, layer):
    path = os.path.join(run_dir, "annotation", f"{fraction}_HVG_{layer}_annotation.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"annotation file missing: {fraction}_HVG_{layer}_annotation.csv")
    ann = pd.read_csv(path, index_col=0)
    ann.index = ann.index.astype(str)
    if list(ann.columns) != ["sup.clust"]:
        raise ValueError(f"unexpected columns in the annotation file: {list(ann.columns)}")
    if not ann.index.is_unique:
        raise ValueError("the cell index of the annotation file is not unique")
    raw = ann["sup.clust"]
    missing = raw.isna() | (raw.astype(str).str.strip() == "")
    if missing.any():
        raise ValueError(f"{int(missing.sum())} cells have no label in {fraction}_HVG_{layer}_annotation.csv")
    return raw.astype(str).str.replace("Reference_", "", regex=False), path


def fov_table(meta):
    """One row per FOV (one FOV is one core) with its clinical values and cell count."""
    cols = ["donor_block_id"] + CLINICAL_COLUMNS
    for c in cols:
        nun = meta.groupby("fov")[c].agg(lambda s: len({norm_value(v) for v in s}))
        if int(nun.max()) > 1:
            raise ValueError(f"column {c} is not constant within a FOV")
    fov = meta.groupby("fov")[cols].first()
    fov["n_cells"] = meta.groupby("fov").size()
    return fov


def check_fov_summary(run_dir, meta, log):
    """The FOVs after quality control, as the batch-effect stage lists them."""
    hits = sorted(glob.glob(os.path.join(run_dir, "evaluation", "batch_effect", "*_fov_summary.csv")))
    if len(hits) != 1:
        log("fov_summary.csv not found (the batch-effect stage is optional): the FOVs of the metadata are used as they are")
        return None
    fs = pd.read_csv(hits[0])
    same = set(fs["fov"]) == set(meta["fov"]) and int(fs["n_cells"].sum()) == len(meta)
    if not same:
        raise ValueError("fov_summary.csv and the metadata disagree on the FOVs or on the number of cells")
    log(f"fov_summary.csv: {len(fs)} FOVs and {int(fs['n_cells'].sum())} cells, identical to the metadata")
    return hits[0]


def cross_check_clinical(fov, clinical_csv, log):
    """Compare the clinical columns the pipeline carried with the clinical table, by FOV."""
    clin = pd.read_csv(clinical_csv).set_index("fov")
    common = fov.index.intersection(clin.index)
    mismatches = {}
    for c in ["donor_block_id"] + CLINICAL_COLUMNS:
        a = fov.loc[common, c].map(norm_value)
        b = clin.loc[common, c].map(norm_value)
        mismatches[c] = int((a != b).sum())
    log(f"clinical cross-check: {len(common)} of {len(fov)} FOVs have a clinical row; mismatches per column: {mismatches}")
    if any(mismatches.values()):
        raise ValueError("the clinical columns of the metadata disagree with the clinical table")
    liver = clin[(clin["location"].map(norm_value) == "Metastasis") & (clin["origin"].map(norm_value) == "Liver")]
    return {"fovs_with_clinical_row": int(len(common)), "fovs_after_qc": int(len(fov)), "mismatches": mismatches,
            "liver_metastasis_sampled": {"cores": int(len(liver)), "patients": int(liver["patient"].map(norm_value).nunique())}}


# ── Pseudonyms ────────────────────────────────────────────────────────────────
def pseudonyms(labels, prefix, width, seed):
    """Seeded pseudonyms: the mapping is not written anywhere."""
    labels = sorted({norm_value(v) for v in labels if not pd.isna(v)})
    perm = np.random.default_rng(seed).permutation(len(labels))
    return {lab: f"{prefix}{perm[i] + 1:0{width}d}" for i, lab in enumerate(labels)}


# ── Groups ────────────────────────────────────────────────────────────────────
def site_broad(location, origin):
    if location == "Metastasis":
        return "Metastasis"
    if location == "Normal":
        return "Normal"
    o = str(origin).lower()
    if "right" in o:
        return "Right colon"
    if "left" in o or "rect" in o or "sigmoid" in o:
        return "Left / Rectum"
    return str(origin)


def assign_groups(fov):
    """Cores with their site, laterality group and inclusion flags.

    Rows whose origin is missing or a metastatic organ other than the liver are dropped.
    in_laterality is False for the normal cores and for every core of a patient who
    received pre-operative chemotherapy.
    """
    f = fov[~fov["origin"].isna()].copy()
    f = f[~f["origin"].isin(NON_LIVER_ORIGINS)].copy()
    f["site_broad"] = [site_broad(l, o) for l, o in zip(f["location"], f["origin"])]
    unexpected = set(f["site_broad"]) - {"Metastasis", "Normal", "Right colon", "Left / Rectum"}
    if unexpected:
        raise ValueError(f"unexpected site values: {sorted(unexpected)}")
    prim = f[f["site_broad"].isin(["Right colon", "Left / Rectum"])]
    side = prim.groupby("patient")["site_broad"].agg(lambda s: sorted(set(s)))
    if int(side.map(len).max()) != 1:
        raise ValueError("a patient has primary cores on both sides")
    side = side.map(lambda v: v[0])
    origin_detail = prim.groupby("patient")["origin"].agg(lambda s: sorted(set(map(str, s))))
    if int(origin_detail.map(len).max()) != 1:
        raise ValueError("a patient has primary cores with two origins")
    origin_detail = origin_detail.map(lambda v: v[0])
    f["primary_side"] = f["patient"].map(side)
    f["primary_origin"] = f["patient"].map(origin_detail)
    if f.loc[f["site_broad"] == "Metastasis", "primary_side"].isna().any():
        raise ValueError("a metastasis core belongs to a patient without a primary core")

    def group(row):
        if row["site_broad"] == "Metastasis":
            return "Metastasis-R" if row["primary_side"] == "Right colon" else "Metastasis-L"
        return row["site_broad"]

    f["group"] = f.apply(group, axis=1)
    f["site"] = f["site_broad"].map({"Metastasis": "Liver metastasis", "Normal": "Normal",
                                     "Right colon": "Primary tumour", "Left / Rectum": "Primary tumour"})
    treated = set(f.loc[f["preOP_Therapy"].map(norm_value) == "C", "patient"])
    f["preop_chemotherapy"] = f["patient"].isin(treated)
    f["in_laterality"] = (~f["preop_chemotherapy"]) & (f["site_broad"] != "Normal")
    return f


# ── Exact rank tests ──────────────────────────────────────────────────────────
def rank_sum_exact(x, y):
    """Two-sided exact Mann-Whitney U test by enumeration of every allocation.

    The null distribution is the permutation distribution of U over the C(n1 + n2, n1)
    allocations of the pooled mid-ranks. Without ties it is the distribution
    scipy.stats.mannwhitneyu(method="exact") uses; with ties (several patients at zero)
    it stays exact, which the scipy implementation does not.
    """
    from scipy.stats import rankdata
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    pooled = np.concatenate([x, y])
    ranks = rankdata(pooled)
    offset = n1 * (n1 + 1) / 2.0
    u_obs = ranks[:n1].sum() - offset
    us = np.array([ranks[list(c)].sum() for c in itertools.combinations(range(n1 + n2), n1)]) - offset
    tol = 1e-9
    p = min(1.0, 2.0 * min(np.mean(us <= u_obs + tol), np.mean(us >= u_obs - tol)))
    # smallest two-sided p any allocation of these ranks can give (2 / C(n1 + n2, n1) without ties)
    floor = min(1.0, 2.0 * min(np.mean(us <= us.min() + tol), np.mean(us >= us.max() - tol)))
    return {"U": float(u_obs), "p": float(p), "ties": bool(len(np.unique(pooled)) < len(pooled)),
            "floor": float(floor), "floor_no_ties": 2.0 / math.comb(n1 + n2, n1)}


def signed_rank_exact(d):
    """Two-sided exact Wilcoxon signed-rank test by enumeration of the 2^n sign patterns.

    Zero differences are discarded (the "wilcox" rule, scipy's default) and tied absolute
    differences receive mid-ranks. Without zeros or ties it equals
    scipy.stats.wilcoxon(method="exact").
    """
    from scipy.stats import rankdata
    d = np.asarray(d, dtype=float)
    n_pairs = len(d)
    nz = d[d != 0]
    n = len(nz)
    # floor: the smallest two-sided p the n nonzero differences can give, 2 / 2^n (zero differences
    # are discarded, so it is larger than 2 / 2^n_pairs when a patient has no difference)
    out = {"n_pairs": int(n_pairs), "n_nonzero": int(n), "floor": min(1.0, 2.0 / 2 ** n) if n else np.nan,
           "floor_no_zeros": 2.0 / 2 ** n_pairs if n_pairs else np.nan,
           "W_plus": np.nan, "p": np.nan, "ties": False}
    if n == 0:
        return out
    r = rankdata(np.abs(nz))
    w_obs = r[nz > 0].sum()
    signs = np.array(list(itertools.product([0.0, 1.0], repeat=n)))
    ws = signs @ r
    tol = 1e-9
    out["W_plus"] = float(w_obs)
    out["p"] = float(min(1.0, 2.0 * min(np.mean(ws <= w_obs + tol), np.mean(ws >= w_obs - tol))))
    out["floor"] = float(min(1.0, 2.0 * min(np.mean(ws <= ws.min() + tol), np.mean(ws >= ws.max() - tol))))
    out["ties"] = bool(len(np.unique(np.abs(nz))) < n)
    return out


def bh_adjust(pvalues):
    """Benjamini-Hochberg adjusted p values; NaN entries stay NaN and leave the family."""
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if ok.sum():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


# ── Figures ───────────────────────────────────────────────────────────────────
def save_figure(fig, out_dir, stem, log=None):
    """Vector PDF and SVG, and a 300 dpi PNG. No date and no random element id is written, so
    that a rerun on the same inputs gives the same bytes."""
    import matplotlib
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    formats = (("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
               ("svg", {"metadata": {"Date": None}}),
               ("png", {"dpi": 300}))
    with matplotlib.rc_context({"svg.hashsalt": f"bistro-{stem}"}):
        for ext, kwargs in formats:
            path = os.path.join(out_dir, f"{stem}.{ext}")
            fig.savefig(path, bbox_inches="tight", pad_inches=0.03, facecolor="white", **kwargs)
            paths.append(path)
    if log is not None:
        log("figure:", ", ".join(paths))
    return paths
