#!/usr/bin/env python
"""Tissue labels of the per-cell frames against the cell overview of the batch-effect stage, per run.

    python check_labels.py --final <output folder of run_cohort.sh> --batch-effect-root <folder with <run>/*_cell_overview.csv> --out <csv>

Cells are matched on coordinates and FOV (float32, as the overview stores them); the coordinates come
from the metadata of the run named in <run>_per_fov_check.json.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--final", required=True)
ap.add_argument("--batch-effect-root", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = []
f32 = lambda v: pd.to_numeric(v, errors="coerce").to_numpy(np.float64).astype(np.float32)  # noqa: E731
for chk in sorted(glob.glob(os.path.join(a.final, "obs", "*_per_fov_check.json"))):
    c = json.load(open(chk))
    run = c["run"]
    ov_files = glob.glob(os.path.join(glob.escape(a.batch_effect_root), run, "*_cell_overview.csv"))
    if len(ov_files) != 1:
        rows.append(dict(run=run, note=f"{len(ov_files)} overview files"))
        continue
    ov = pd.read_csv(ov_files[0], keep_default_na=False, na_values=[""])
    head = list(pd.read_csv(c["metadata_csv"], nrows=0).columns)
    first = head[0]
    obs = pd.read_parquet(os.path.join(a.final, "obs", f"{run}_obs_signals.parquet"),
                          columns=["cell_id", "fov", "tissue_annotations"])
    best = None
    for xc, yc in (("x_global_um", "y_global_um"), ("x_local_um", "y_local_um")):
        if xc not in head or yc not in head:
            continue
        use = [first] + [k for k in ("cell_id", xc, yc) if k in head and k != first]
        meta = pd.read_csv(c["metadata_csv"], usecols=use, dtype={first: str}, low_memory=False)
        key = (meta["cell_id"] if "cell_id" in meta.columns else meta[first]).astype(str)
        if len(meta) != len(obs) or not np.array_equal(key.to_numpy(), obs["cell_id"].astype(str).to_numpy()):
            rows.append(dict(run=run, note="the frame and the metadata do not list the same cells in the same order"))
            best = "stop"
            break
        mine = pd.DataFrame({"x": f32(meta[xc]), "y": f32(meta[yc]), "fov": obs["fov"].to_numpy(),
                             "mine": obs["tissue_annotations"].to_numpy()}).drop_duplicates(["x", "y", "fov"], keep=False)
        o = ov.assign(x=f32(ov["x"]), y=f32(ov["y"])).drop_duplicates(["x", "y", "fov"], keep=False)
        j = o.merge(mine, on=["x", "y", "fov"], how="inner")
        if best is None or len(j) > best[1]:
            A = j["tissue"].astype(object).where(j["tissue"].notna(), "<missing>").astype(str)
            B = j["mine"].astype(object).where(j["mine"].notna(), "<missing>").astype(str)
            best = (xc, len(j), int((A == B).sum()), len(o))
    if best == "stop" or best is None:
        continue
    rows.append(dict(run=run, coordinates=best[0], n_overview=best[3], n_matched=best[1], n_equal=best[2],
                     overview=ov_files[0]))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(a.out, index=False)
