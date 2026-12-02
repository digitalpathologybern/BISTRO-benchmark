#!/usr/bin/env python
"""
Write the table of runs for the batch-effect stage array: one line per run with
its task index, run folder, dataset config and memory request.

The memory of a task is sized from the peak resident memory the stage reached
on that run (SLURM accounting, sacct MaxRSS, process batch_effect_evaluation:
the table given with --accounting, written by accounting_from_sacct.py from an
earlier submission or by size_full_stage.py), with a margin:

    mem_gb = max(floor, ceil((margin * peak_gb + headroom_gb) / 4) * 4)

With --time-margin the table also carries a time limit per task, from the wall
time of the same accounting, rounded up to a quarter of an hour:

    time_h = max(time_floor_h, time_margin * wall_h + time_headroom_h)

submit_stage_array.sh then submits every task with its own limit. The cluster's
preemptable lane caps the requested memory times the remaining time limit over
a user's running jobs, so both are sized per task.

The public runs come from datasets.csv. The in-house TMA is never recorded in
this repository: pass its run folder and config with --extra-run, which may be
repeated (label:run_folder:config_path, the label being the name of the run in
the accounting table).

    python make_run_table.py --bistro <checkout> --out <folder>/runs.tsv \
        --accounting <accounting table> \
        [--config-dir <folder of the dataset configs>] \
        [--extra-run in-house-tma:<run folder>:<config path>]

--config-dir names the folder of the dataset configs when they are not the
sample_configs/ of the checkout (a cohort that runs from its own copies).
"""
import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bistro", required=True, help="BISTRO checkout (for sample_configs/)")
    p.add_argument("--out", required=True, help="path of the table to write (TSV)")
    p.add_argument("--datasets", default=os.path.join(REPO, "datasets.csv"))
    p.add_argument("--accounting", required=True,
                   help="table with the columns run, process, maxrss_gb_completed and "
                        "wall_max_h_completed")
    p.add_argument("--process", default="batch_effect_evaluation")
    p.add_argument("--margin", type=float, default=1.25)
    p.add_argument("--headroom-gb", dest="headroom_gb", type=float, default=8.0)
    p.add_argument("--floor-gb", dest="floor_gb", type=int, default=16)
    p.add_argument("--extra-run", dest="extra", action="append", default=[],
                   help="label:run_folder:config_path of a run that is not in datasets.csv")
    p.add_argument("--config-dir", dest="config_dir", default=None,
                   help="folder of the dataset configs (default: sample_configs/ of --bistro)")
    p.add_argument("--time-margin", dest="time_margin", type=float, default=None,
                   help="write a time limit per task: this factor times the measured wall "
                        "time, plus --time-headroom-h (default: no time column)")
    p.add_argument("--time-headroom-h", dest="time_headroom_h", type=float, default=0.25)
    p.add_argument("--time-floor-h", dest="time_floor_h", type=float, default=0.5)
    p.add_argument("--skip-missing", dest="skip_missing", action="store_true",
                   help="leave out the runs without a measured peak instead of stopping; "
                        "the task index of the other runs does not change")
    args = p.parse_args()

    peaks, walls = {}, {}
    with open(args.accounting, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["process"] == args.process and row.get("maxrss_gb_completed"):
                peaks[row["run"]] = float(row["maxrss_gb_completed"])
                walls[row["run"]] = float(row.get("wall_max_h_completed") or "nan")

    config_dir = args.config_dir or os.path.join(args.bistro, "sample_configs")
    runs = []
    with open(args.datasets, newline="") as fh:
        for row in csv.DictReader(fh):
            runs.append((row["run"], row["run"],
                         os.path.join(config_dir, row["config"] + ".config")))
    for item in args.extra:
        label, run, config = item.split(":", 2)
        runs.append((label, run, config))

    lines = []
    for task, (label, run, config) in enumerate(runs, start=1):
        if not os.path.isfile(config):
            sys.exit(f"config not found for {label}: {config}")
        if label not in peaks:
            if args.skip_missing:
                print(f"task {task} ({label}): no measured peak, left out")
                continue
            sys.exit(f"no measured peak for {label} in {args.accounting}")
        mem = max(args.floor_gb,
                  int(math.ceil((args.margin * peaks[label] + args.headroom_gb) / 4.0) * 4))
        line = [task, label, run, config, f"{peaks[label]:.2f}",
                f"{walls[label]:.2f}", mem]
        if args.time_margin is not None:
            if not math.isfinite(walls[label]):
                sys.exit(f"no measured wall time for {label} in {args.accounting}")
            hours = max(args.time_floor_h,
                        args.time_margin * walls[label] + args.time_headroom_h)
            quarters = int(math.ceil(hours * 4 - 1e-9))
            line.append(f"{quarters // 4:02d}:{(quarters % 4) * 15:02d}:00")
        lines.append(tuple(line))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        header = ["task", "label", "run", "config", "peak_rss_gb_measured",
                  "wall_h_measured", "mem_gb"]
        if args.time_margin is not None:
            header.append("time_limit")
        w.writerow(header)
        w.writerows(lines)
    print(f"{len(lines)} runs written to {args.out}; memory requests "
          f"{min(l[6] for l in lines)} to {max(l[6] for l in lines)} GB"
          + ("" if args.time_margin is None else
             f"; time limits {min(l[7] for l in lines)} to {max(l[7] for l in lines)}"))


if __name__ == "__main__":
    main()
