#!/usr/bin/env python
"""
Peak memory and wall time to request for the full batch-effect stage (bootstrap
intervals) of every run, from what was measured: an accounting table of a
preview (no bootstrap) and one or more accounting tables of tasks that ran the
bootstrap, both written by accounting_from_sacct.py.

    python size_full_stage.py --preview <preview accounting.csv> \
        --bootstrap <accounting.csv> [<accounting.csv> ...] \
        --summaries <preview output root>/all_batch_effect_summaries.csv \
        --out <sizing.csv>

For a run with a completed bootstrap task the measured peak and wall time are
taken as they are (source "measured"). For a run with a completed preview only,
the bootstrap is added from the measured runs (source "preview plus modelled
bootstrap"):

    wall = wall_preview + n_fitted_layers * n_cells * k
    peak = peak_preview + n_cells * g

k is the largest bootstrap cost per fitted layer and cell,
(wall_bootstrap - wall_preview) / (n_fitted_layers * n_cells), over the
measured runs of the same design (single or nested) whose number of FOVs is
within a factor --fov-factor (default 2.5) of the run's. The refit of a mixed
model costs more with more FOVs, hence the restriction; when no measured run is
that close, k is taken over all measured runs of the design and the line says
that its wall time is a lower bound. g is the largest memory the bootstrap
added per cell, (peak_bootstrap - peak_preview) / n_cells, over the measured
runs (the peak of the stage is set by the parsing of a layer; the bootstrap
workers hold the modelling frame, a few columns per cell). A run without a
completed preview gets no line and is listed.

The output has the columns of accounting_from_sacct.py (run, process, state,
job, maxrss_gb_completed, wall_max_h_completed) plus source, so that
make_run_table.py --accounting reads it.
"""
import argparse
import csv
import sys

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preview", required=True)
    p.add_argument("--bootstrap", required=True, nargs="+")
    p.add_argument("--summaries", required=True,
                   help="all_batch_effect_summaries.csv of the preview (collect_stage.py)")
    p.add_argument("--labels", default=None,
                   help="run table (make_run_table.py) mapping the labels of the accounting "
                        "tables to the run folder names of the summaries, when they differ")
    p.add_argument("--fov-factor", dest="fov_factor", type=float, default=2.5)
    p.add_argument("--process", default="batch_effect_evaluation")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    def read(path):
        t = pd.read_csv(path)
        t = t[(t["process"] == args.process) & t["maxrss_gb_completed"].notna()]
        return t.set_index("run")[["maxrss_gb_completed", "wall_max_h_completed"]]

    prev = read(args.preview)
    boot = pd.concat([read(f) for f in args.bootstrap])
    boot = boot[~boot.index.duplicated(keep="last")]

    s = pd.read_csv(args.summaries)
    if args.labels:
        with open(args.labels, newline="") as fh:
            to_label = {r["run"]: r["label"] for r in csv.DictReader(fh, delimiter="\t")}
        s["run"] = s["run"].map(lambda r: to_label.get(r, r))
    fitted = s[s["fit_status"].isin(["fitted", "fitted_not_converged"])]
    design = pd.DataFrame({
        "n_fitted": fitted.groupby("run").size(),
        "n_cells": fitted.groupby("run")["n_cells"].max(),
        "n_fov": fitted.groupby("run")["n_fov"].max(),
        "nested": fitted.groupby("run")["model_structure"].first().astype(str)
                        .str.startswith("fov_in_"),
    })

    both = boot.join(prev, lsuffix="_boot", rsuffix="_prev", how="inner").join(design, how="inner")
    both["k"] = ((both["wall_max_h_completed_boot"] - both["wall_max_h_completed_prev"])
                 / (both["n_fitted"] * both["n_cells"]))
    both["g"] = ((both["maxrss_gb_completed_boot"] - both["maxrss_gb_completed_prev"])
                 / both["n_cells"])
    if both.empty:
        sys.exit("no run has both a completed preview and a completed bootstrap task")
    g_max = max(0.0, float(both["g"].max()))

    lines, missing = [], []
    runs = sorted(set(prev.index) | set(boot.index) | set(design.index))
    for run in runs:
        if run in boot.index:
            lines.append((run, args.process, "COMPLETED", "",
                          round(float(boot.loc[run, "maxrss_gb_completed"]), 3),
                          round(float(boot.loc[run, "wall_max_h_completed"]), 4), "measured"))
            continue
        if run not in prev.index or run not in design.index:
            missing.append(run)
            continue
        d = design.loc[run]
        same = both[both["nested"] == d["nested"]]
        near = same[(same["n_fov"] <= d["n_fov"] * args.fov_factor)
                    & (same["n_fov"] >= d["n_fov"] / args.fov_factor)]
        pool = near if len(near) else (same if len(same) else both)
        k = float(pool["k"].max())
        wall = float(prev.loc[run, "wall_max_h_completed"]) + d["n_fitted"] * d["n_cells"] * k
        peak = float(prev.loc[run, "maxrss_gb_completed"]) + d["n_cells"] * g_max
        note = (f"preview plus modelled bootstrap (k from {len(pool)} runs with "
                f"{int(pool['n_fov'].min())} to {int(pool['n_fov'].max())} FOVs; "
                f"this run has {int(d['n_fov'])})")
        if not len(near):
            note += "; no measured run with a comparable number of FOVs: the wall time is a lower bound"
        lines.append((run, args.process, "COMPLETED", "", round(peak, 3), round(wall, 4), note))

    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "process", "state", "job", "maxrss_gb_completed",
                    "wall_max_h_completed", "source"])
        w.writerows(lines)
    n_meas = sum(1 for l in lines if l[-1] == "measured")
    print(f"{len(lines)} runs sized ({n_meas} measured with the bootstrap, "
          f"{len(lines) - n_meas} modelled; the bootstrap added at most "
          f"{g_max * 1e5:.2f} GB per 100,000 cells); written to {args.out}")
    if missing:
        print("no completed preview yet, not sized: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
