#!/usr/bin/env python
"""
Peak memory and wall time of the stage tasks of one submission, from the SLURM
accounting, as a table make_run_table.py can size the next submission from.

    python accounting_from_sacct.py --record <logs>/<name>_submitted.tsv --out <file.csv>

Reads the job ids of the record written by submit_stage_array.sh, asks sacct for
the batch step of each (MaxRSS, Elapsed, State) and writes one line per run with
the columns run (the label of the run table), process, state,
maxrss_gb_completed and wall_max_h_completed. Only COMPLETED tasks get a peak;
the others are listed with an empty one. When a run was submitted more than
once, the last completed task counts.
"""
import argparse
import csv
import subprocess
import sys


def to_gb(text):
    text = text.strip()
    if not text:
        return None
    unit = text[-1].upper()
    factor = {"K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1.0, "T": 1024.0}.get(unit)
    return float(text[:-1]) * factor if factor else float(text) / 1024 ** 3


def to_hours(text):
    days, _, rest = text.partition("-") if "-" in text else ("0", "", text)
    parts = [float(x) for x in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return int(days) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--process", default="batch_effect_evaluation")
    args = p.parse_args()

    with open(args.record, newline="") as fh:
        record = list(csv.DictReader(fh, delimiter="\t"))
    rows = {}
    for rec in record:
        job = f"{rec['job_id']}_{rec['task']}"
        out = subprocess.run(["sacct", "-n", "-P", "-j", job,
                              "-o", "JobID,State,Elapsed,MaxRSS"],
                             capture_output=True, text=True, timeout=120).stdout
        state, wall, peak = "", None, None
        for line in out.splitlines():
            jobid, st, elapsed, maxrss = (line.split("|") + ["", "", "", ""])[:4]
            if jobid == job:
                state, wall = st.split()[0] if st else "", to_hours(elapsed) if elapsed else None
            elif jobid.endswith(".batch") and maxrss:
                peak = to_gb(maxrss)
        if state != "COMPLETED":
            peak = None
        if rec["label"] not in rows or state == "COMPLETED":
            rows[rec["label"]] = {"run": rec["label"], "process": args.process,
                                  "state": state, "job": job,
                                  "maxrss_gb_completed": "" if peak is None else f"{peak:.3f}",
                                  "wall_max_h_completed": "" if wall is None or state != "COMPLETED"
                                  else f"{wall:.4f}"}
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "process", "state", "job",
                                           "maxrss_gb_completed", "wall_max_h_completed"])
        w.writeheader()
        w.writerows(rows.values())
    done = sum(1 for r in rows.values() if r["maxrss_gb_completed"])
    print(f"{done} of {len(rows)} runs with a completed task; written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
