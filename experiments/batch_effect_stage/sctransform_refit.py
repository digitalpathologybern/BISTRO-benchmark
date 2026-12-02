#!/usr/bin/env python
"""
Refit of one layer of the simulation study with the batch-effect stage. By
default the scTransform layer, on the response the Methods describe: the
per-cell mean residual, every residual bounded at +/- sqrt(N / 30). --layer
names another layer (scran, spanorm-pearson, ...), which is fitted on the
response of its class.

For every simulation folder (<technology>_sim_<nnnn>_raw and _degraded under
the simulation output root) the script reads the layer and the enriched
metadata of the run (norm/*_<layer>.csv, norm/*_metadata.csv) and runs the
batch-effect stage's own functions on that one layer, without bootstrap:

    data_loader.load_layer_into_spatialdata   float64 row sums, float32 layer
    batch_effect.evaluate_batch_effect_single_layer(n_boot_ci=0)
        class gate, bounded per-cell mean residual, OLS (ordinary least squares)
        with tissue, MELM (mixed-effects linear model) with a random intercept per
        FOV (field of view), fitted with Powell by ML (maximum likelihood) and by
        REML (restricted maximum likelihood), boundary-mixture LRT
        (likelihood-ratio test)

so that the fit is the one the pipeline makes on a benchmark slide. The fixed
effect is the tissue_annotations column and the grouping factor the fov column
of the metadata, as in the simulation runs (which passed no annotation file).

Outputs (in --out):
    <layer in lower case>_refit_per_simulation.csv   one row per simulation folder
    detection_rates.csv                              detection rate (p < alpha) of the
                                                     FOV effect, raw and degraded
    manifest.json                                    commits, command, counts

The detection rate is given on two sets of simulations: those with a
batch-effect summary of the simulation study (the simulations the other bars
of Figure 2N are drawn from), and every simulation with the layer.
Nothing is drawn at random: there is no bootstrap and no subsampling.

    python sctransform_refit.py --bistro <checkout> --out <folder> \
        --root <simulation output root> [--layer scTransform] [--workers 8]

--root may be left out when BISTRO_SIM_OUTPUT_ROOT is set.
"""
import argparse
import contextlib
import datetime
import glob
import io
import json
import os
import re
import subprocess
import sys
import traceback
import types
from concurrent.futures import ProcessPoolExecutor

SIM_ROOT_VARIABLE = "BISTRO_SIM_OUTPUT_ROOT"
LAYER = "scTransform"
FOLDER = re.compile(r"^(?P<tech>[A-Za-z]+)_(?P<sim>sim_\d+)_(?P<cond>raw|degraded)$")
TECHNOLOGY = {"CosMx": "CosMx", "Xenium": "Xenium", "MERFISH": "MERSCOPE",
              "MERSCOPE": "MERSCOPE"}
ALPHA = 0.05
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

_STATE = {}


def _init_worker(bistro, code_version, layer):
    global LAYER
    LAYER = layer
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    for sub in ("utils", os.path.join("bin", "evaluation")):
        path = os.path.join(bistro, sub)
        if path not in sys.path:
            sys.path.insert(0, path)
    import batch_effect
    import data_loader
    _STATE["be"] = batch_effect
    _STATE["dl"] = data_loader
    _STATE["code_version"] = code_version


def _simstudy_summary(folder):
    """The rows of the layer and of the raw counts in the simulation study's own summary."""
    out = {"has_summary_simstudy": False, "simstudy_lrt_pvalue": float("nan"),
           "simstudy_has_none_row": False}
    hits = glob.glob(os.path.join(folder, "evaluation", "batch_effect",
                                  "*_batch_effect_summary.csv"))
    if not hits:
        return out
    import pandas as pd
    try:
        summ = pd.read_csv(hits[0])
    except Exception:
        return out
    out["has_summary_simstudy"] = True
    row = summ[summ["layer"] == LAYER]
    if len(row) and "lrt_pvalue" in summ.columns:
        out["simstudy_lrt_pvalue"] = float(row["lrt_pvalue"].iloc[0])
    out["simstudy_has_none_row"] = bool((summ["layer"] == "none").any())
    return out


def _refit(folder):
    import numpy as np
    import pandas as pd
    from scipy import sparse

    name = os.path.basename(folder.rstrip("/"))
    m = FOLDER.match(name)
    row = {"folder": name,
           "technology_folder": m.group("tech") if m else "",
           "technology": TECHNOLOGY.get(m.group("tech"), m.group("tech")) if m else "",
           "simulation": m.group("sim") if m else "",
           "condition": m.group("cond") if m else "",
           "status": ""}
    try:
        row.update(_simstudy_summary(folder))
        layer = glob.glob(os.path.join(folder, "norm", f"*_{LAYER}.csv"))
        meta = glob.glob(os.path.join(folder, "norm", "*_metadata.csv"))
        if not layer or not meta:
            row["status"] = (f"no_{LAYER.lower()}_layer" if not layer else "no_metadata")
            return row
        be, dl = _STATE["be"], _STATE["dl"]
        obs = pd.read_csv(meta[0], index_col=0)
        obs.index = obs.index.astype(str)
        missing = [c for c in ("fov", "tissue_annotations") if c not in obs.columns]
        if missing:
            row["status"] = f"metadata_without_{'_'.join(missing)}"
            return row
        with open(layer[0]) as fh:
            fh.readline()
            first = fh.readline().rstrip("\n").split(",")
        n_genes = len(first) - 1          # the first field of a data row is the cell id
        import anndata as ad
        adata = ad.AnnData(
            X=sparse.csr_matrix((len(obs), n_genes), dtype=np.float32),
            obs=obs[["fov", "tissue_annotations"]].copy())
        sd = types.SimpleNamespace(tables={"filtered": adata})
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            dl.load_layer_into_spatialdata(sd, LAYER, {LAYER: layer[0]})
            result = be.evaluate_batch_effect_single_layer(
                sd, LAYER, f"{row['technology_folder']}-{row['simulation']}_{row['condition']}",
                row["technology"], n_boot_ci=0, save_models="light",
                code_version=_STATE["code_version"])
        row.update(be._summary_row(result))
        row["status"] = "refitted"
    except Exception as e:
        row["status"] = f"failed: {type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc(limit=3)
    return row


def _wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return centre - half, centre + half


def _git(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def main():
    global LAYER
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get(SIM_ROOT_VARIABLE), required=not os.environ.get(SIM_ROOT_VARIABLE),
                   help=f"simulation output root, one folder per simulation run (default: {SIM_ROOT_VARIABLE})")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--bistro", required=True,
                   help="BISTRO checkout whose batch-effect functions are used")
    p.add_argument("--layer", default=LAYER,
                   help="normalization layer to refit (default scTransform)")
    p.add_argument("--workers", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    p.add_argument("--limit", type=int, default=0,
                   help="process only the first N folders (test)")
    args = p.parse_args()
    LAYER = args.layer

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    import pandas as pd

    os.makedirs(args.out, exist_ok=True)
    folders = sorted(d for d in glob.glob(os.path.join(args.root, "*"))
                     if os.path.isdir(d) and FOLDER.match(os.path.basename(d)))
    if args.limit:
        folders = folders[:args.limit]
    bistro_commit = _git(args.bistro)
    print(f"layer {LAYER}; {len(folders)} simulation folders under {args.root}; "
          f"BISTRO checkout {args.bistro} ({bistro_commit}); {args.workers} workers",
          flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=_init_worker,
                             initargs=(args.bistro, bistro_commit, LAYER)) as pool:
        for i, row in enumerate(pool.map(_refit, folders, chunksize=4), start=1):
            rows.append(row)
            if i % 100 == 0 or i == len(folders):
                done = sum(r["status"] == "refitted" for r in rows)
                print(f"  {i} / {len(folders)} folders, {done} refitted "
                      f"({datetime.datetime.now():%H:%M:%S})", flush=True)

    table = pd.DataFrame(rows)
    lead = ["folder", "technology_folder", "technology", "simulation", "condition",
            "status", "has_summary_simstudy", "simstudy_has_none_row",
            "simstudy_lrt_pvalue"]
    table = table[[c for c in lead if c in table.columns]
                  + [c for c in table.columns if c not in lead]]
    per_sim = os.path.join(args.out, f"{LAYER.lower()}_refit_per_simulation.csv")
    table.to_csv(per_sim, index=False)

    # ---- Detection rates: p < alpha of the boundary-mixture LRT ----
    ok = table[table["status"] == "refitted"].copy()
    ok["detected"] = ok["lrt_pvalue"] < ALPHA
    # the simulation study's own p for the same layer, under the rule of its
    # figure notebook (the stored p halved), reported beside the refitted rate
    ok["simstudy_detected_halved"] = (ok["simstudy_lrt_pvalue"] / 2.0) < ALPHA
    sets = {
        "simulations_with_simstudy_summary": ok[ok["has_summary_simstudy"].astype(bool)],
        "all_simulations_with_layer": ok,
    }
    rates = []
    for set_name, sub in sets.items():
        for cond in ("raw", "degraded"):
            for tech in ["all"] + sorted(sub["technology"].unique()):
                sel = sub[sub["condition"] == cond]
                if tech != "all":
                    sel = sel[sel["technology"] == tech]
                n, k = len(sel), int(sel["detected"].sum())
                lo, hi = _wilson(k, n)
                old = sel.dropna(subset=["simstudy_lrt_pvalue"])
                rates.append({
                    "simulation_set": set_name, "condition": cond, "technology": tech,
                    "layer": LAYER, "alpha": ALPHA, "n_simulations": n, "n_detected": k,
                    "detection_rate": k / n if n else float("nan"),
                    "wilson95_lower": lo, "wilson95_upper": hi,
                    "n_at_boundary_p1": int((sel["lrt_pvalue"] == 1.0).sum()),
                    "n_fit_not_converged": int((sel["fit_status"] != "fitted").sum()),
                    "n_library_size_class": int((sel["response_class"] == "library_size").sum()),
                    "n_pearson_residual_class": int((sel["response_class"] == "pearson_residual").sum()),
                    "n_constant_sum_class": int((sel["response_class"] == "constant_sum").sum()),
                    "n_with_simstudy_p": len(old),
                    "simstudy_rate_halved_p": (float(old["simstudy_detected_halved"].mean())
                                               if len(old) else float("nan")),
                })
    rates = pd.DataFrame(rates)
    rates_path = os.path.join(args.out, "detection_rates.csv")
    rates.to_csv(rates_path, index=False)

    status = table["status"].str.replace(r"^failed: .*", "failed", regex=True).value_counts()
    manifest = {
        "experiment": f"{LAYER} refit of the simulation study with the batch-effect stage",
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "simulation_root": args.root, "output": args.out,
        "bistro_checkout": args.bistro, "bistro_commit": bistro_commit,
        "benchmark_commit": _git(REPO),
        "command": " ".join(sys.argv),
        "layer": LAYER, "alpha": ALPHA, "n_boot_ci": 0,
        "random_draws": "none (no bootstrap, no subsampling)",
        "n_folders": len(folders),
        "status_counts": {k: int(v) for k, v in status.items()},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "files": [per_sim, rates_path],
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print("\nstatus of the folders:")
    print(status.to_string())
    print("\ndetection rates (all technologies):")
    print(rates[rates["technology"] == "all"].to_string(index=False))
    n_failed = int(table["status"].str.startswith("failed").sum())
    if n_failed:
        print(f"\nWARNING: {n_failed} folder(s) could not be refitted; their rows carry "
              f"the error in the column status.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
