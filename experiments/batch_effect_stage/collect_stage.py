#!/usr/bin/env python
"""
Collect the batch-effect stage outputs of an output root (run_stage.py) into
two tables: every summary row of every run, and one status line per run.

    python collect_stage.py --out <output root> [--runs <runs.tsv>]

Writes <out>/all_batch_effect_summaries.csv (the rows of every
<out>/<run>/*_batch_effect_summary.csv, with a leading column run) and
<out>/stage_status.csv (per run: rows, layers fitted, not converged, not
applicable and failed, the code version, the exit code and the wall time read
from provenance.json). With --runs, a run of the table without a summary is
listed as missing.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import sys

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output root of the stage runs")
    p.add_argument("--runs", default=None, help="run table of make_run_table.py")
    args = p.parse_args()

    runs = []
    if args.runs:
        with open(args.runs, newline="") as fh:
            runs = [row["run"] for row in csv.DictReader(fh, delimiter="\t")]
    else:
        runs = sorted(d for d in os.listdir(args.out)
                      if os.path.isdir(os.path.join(args.out, d)))

    frames, status = [], []
    for run in runs:
        folder = os.path.join(args.out, run)
        line = {"run": run, "state": "missing", "rows": 0, "fitted": 0,
                "fitted_not_converged": 0, "not_applicable": 0, "failed": 0,
                "code_version": "", "n_boot_ci": "", "exit_code": "", "wall_minutes": ""}
        prov_path = os.path.join(folder, "provenance.json")
        if os.path.exists(prov_path):
            with open(prov_path) as fh:
                prov = json.load(fh)
            line["exit_code"] = prov.get("exit_code", "")
            line["n_boot_ci"] = prov.get("n_boot_ci", "")
            if prov.get("started") and prov.get("finished"):
                t0 = datetime.datetime.fromisoformat(prov["started"])
                t1 = datetime.datetime.fromisoformat(prov["finished"])
                line["wall_minutes"] = round((t1 - t0).total_seconds() / 60.0, 1)
            line["state"] = "finished" if "finished" in prov else "running or interrupted"
        hits = glob.glob(os.path.join(folder, "*_batch_effect_summary.csv"))
        if hits:
            df = pd.read_csv(hits[0], dtype={"code_version": str})
            st = df["fit_status"].astype(str)
            line.update({
                "rows": len(df),
                "fitted": int((st == "fitted").sum()),
                "fitted_not_converged": int((st == "fitted_not_converged").sum()),
                "not_applicable": int((st == "not_applicable_constant_library_size").sum()),
                "failed": int(st.str.startswith("failed").sum()),
                "code_version": ";".join(sorted(set(df["code_version"].dropna()))),
            })
            df.insert(0, "run", run)
            frames.append(df)
        status.append(line)

    status = pd.DataFrame(status)
    status.to_csv(os.path.join(args.out, "stage_status.csv"), index=False)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(
            os.path.join(args.out, "all_batch_effect_summaries.csv"), index=False)
    done = int((status["state"] == "finished").sum())
    print(f"{done} of {len(status)} runs finished; "
          f"{int(status['rows'].sum())} summary rows; "
          f"{int(status['failed'].sum())} failed layers; "
          f"{int(status['fitted_not_converged'].sum())} not converged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
