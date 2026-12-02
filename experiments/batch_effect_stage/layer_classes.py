#!/usr/bin/env python
"""
Class of a normalization layer in every simulation of the simulation study, by
the batch-effect stage's own gate (helpers.classify_layer_response on the
float64 row sums of the layer's CSV). No model is fitted.

The class of scran depends on the number of cells: above 50,000 cells its size
factors are extrapolated in proportion to library size and every cell has the
same total (constant_sum). The simulations differ in size, so the layers shown
in Figure 2N are classified per simulation here.

    python layer_classes.py --bistro <checkout> --out <folder> \
        --root <simulation output root> [--layers scran] [--workers 8]

--root may be left out when BISTRO_SIM_OUTPUT_ROOT is set.

Writes <out>/layer_classes_per_simulation.csv (one row per simulation and
layer) and <out>/layer_classes_counts.csv (simulations per condition, layer
and class, for the simulations with a batch-effect summary of the simulation
study and for all). Nothing is drawn at random.
"""
import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

SIM_ROOT_VARIABLE = "BISTRO_SIM_OUTPUT_ROOT"
FOLDER = re.compile(r"^(?P<tech>[A-Za-z]+)_(?P<sim>sim_\d+)_(?P<cond>raw|degraded)$")
_STATE = {}


def _init_worker(bistro, layers):
    path = os.path.join(bistro, "utils")
    if path not in sys.path:
        sys.path.insert(0, path)
    _STATE["layers"] = layers


def _classify(folder):
    import numpy as np
    import pandas as pd
    from helpers import classify_layer_response  # numpy, pandas and scipy only

    name = os.path.basename(folder.rstrip("/"))
    m = FOLDER.match(name)
    base = {"folder": name, "technology_folder": m.group("tech"),
            "simulation": m.group("sim"), "condition": m.group("cond")}
    old = {}
    hits = glob.glob(os.path.join(folder, "evaluation", "batch_effect",
                                  "*_batch_effect_summary.csv"))
    base["has_summary_simstudy"] = bool(hits)
    if hits:
        try:
            summ = pd.read_csv(hits[0]).set_index("layer")
            old = summ[[c for c in ("lrt_pvalue", "delta_bic") if c in summ.columns]] \
                .to_dict("index")
        except Exception:
            old = {}
    rows = []
    for layer in _STATE["layers"]:
        row = dict(base, layer=layer, status="")
        path = glob.glob(os.path.join(folder, "norm", f"*_{layer}.csv"))
        if not path:
            row["status"] = "no_layer"
            rows.append(row)
            continue
        try:
            df = pd.read_csv(path[0], index_col=0)
            rowsum = df.sum(axis=1, skipna=False).to_numpy(dtype=np.float64)
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                gate = classify_layer_response(rowsum, layer, len(rowsum))
            row.update(gate)
            row["n_cells"] = len(rowsum)
            row["n_genes"] = df.shape[1]
            row["status"] = "classified"
        except Exception as e:
            row["status"] = f"failed: {type(e).__name__}: {e}"
        row["simstudy_lrt_pvalue"] = old.get(layer, {}).get("lrt_pvalue", float("nan"))
        row["simstudy_delta_bic"] = old.get(layer, {}).get("delta_bic", float("nan"))
        rows.append(row)
    return rows


def _git(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get(SIM_ROOT_VARIABLE), required=not os.environ.get(SIM_ROOT_VARIABLE),
                   help=f"simulation output root, one folder per simulation run (default: {SIM_ROOT_VARIABLE})")
    p.add_argument("--out", required=True)
    p.add_argument("--bistro", required=True,
                   help="BISTRO checkout whose class gate is used")
    p.add_argument("--layers", default="scran",
                   help="comma-separated layer names (file suffixes in norm/)")
    p.add_argument("--workers", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = p.parse_args()
    import pandas as pd

    layers = [l for l in args.layers.split(",") if l]
    os.makedirs(args.out, exist_ok=True)
    folders = sorted(d for d in glob.glob(os.path.join(args.root, "*"))
                     if os.path.isdir(d) and FOLDER.match(os.path.basename(d)))
    print(f"{len(folders)} simulation folders; layers {layers}; "
          f"checkout {args.bistro} ({_git(args.bistro)})", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=_init_worker,
                             initargs=(args.bistro, layers)) as pool:
        for i, chunk in enumerate(pool.map(_classify, folders, chunksize=4), start=1):
            rows.extend(chunk)
            if i % 200 == 0 or i == len(folders):
                print(f"  {i} / {len(folders)} folders ({datetime.datetime.now():%H:%M:%S})",
                      flush=True)
    table = pd.DataFrame(rows)
    per_sim = os.path.join(args.out, "layer_classes_per_simulation.csv")
    table.to_csv(per_sim, index=False)

    ok = table[table["status"] == "classified"]
    counts = []
    for set_name, sub in (("simulations_with_simstudy_summary",
                           ok[ok["has_summary_simstudy"].astype(bool)]),
                          ("all_simulations_with_layer", ok)):
        g = sub.groupby(["condition", "layer", "response_class"]).agg(
            n_simulations=("folder", "size"), n_cells_min=("n_cells", "min"),
            n_cells_max=("n_cells", "max")).reset_index()
        g.insert(0, "simulation_set", set_name)
        counts.append(g)
    counts = pd.concat(counts, ignore_index=True)
    counts_path = os.path.join(args.out, "layer_classes_counts.csv")
    counts.to_csv(counts_path, index=False)
    with open(os.path.join(args.out, "manifest_layer_classes.json"), "w") as fh:
        json.dump({"date": datetime.datetime.now().isoformat(timespec="seconds"),
                   "simulation_root": args.root, "layers": layers,
                   "bistro_checkout": args.bistro, "bistro_commit": _git(args.bistro),
                   "command": " ".join(sys.argv), "random_draws": "none",
                   "status_counts": {k: int(v) for k, v in table["status"].str.replace(
                       r"^failed: .*", "failed", regex=True).value_counts().items()},
                   "files": [per_sim, counts_path]}, fh, indent=2)
    print(counts.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
