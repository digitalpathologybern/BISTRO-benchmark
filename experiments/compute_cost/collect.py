#!/usr/bin/env python
"""
Per-task and per-run cost tables of the computational cost experiment, from the Nextflow
trace files and the SLURM accounting (sacct).

Every run of the experiment writes a trace file (trace.txt in its run folder, one line per
task attempt with the SLURM job id as native_id) and every task is a SLURM job. The two
sources are joined on the job id: the trace gives the process, tag, attempt, status and
Nextflow's own measurements (realtime, %cpu, peak_rss), the accounting gives what the
cluster charged and measured (CPUTimeRAW, that is allocated cores times elapsed time;
TotalCPU, the CPU time consumed; MaxRSS, the peak resident memory of the batch step). The
tables report both; the "preferred" columns (alloc_cpu_h, used_cpu_h, peak_rss_gb) take
the accounting when it exists, so that the values are on the same basis as the cost
profile of the 21 benchmark slides, and the trace otherwise.

Outputs (in --out): compute_cost_tasks.csv (one row per task attempt),
compute_cost_runs.csv (one row per run and driver attempt), compute_cost_run_process.csv
(run x process aggregates) and collect_summary.txt.

Usage:

    python collect.py --root ROOT [--grid ROOT/configs/grid.csv] [--launch ROOT/launch/submitted.tsv]
        [--whole-slide-dir DIR --whole-slide-driver JOBID] (--sacct-dir DIR ... | --pull-sacct [--since DATE] [--until DATE])
        [--out ROOT/collect]

    python collect.py --cohort-mode --sacct-dir DIR --configs BISTRO/sample_configs --runs-root OUTPUT_ROOT --out DIR

--root is the root of the experiment outputs; it defaults to <BISTRO_OUTPUT_ROOT>/compute_cost
when that environment variable is set (env.example.sh). The whole-slide run is the 392-FOV
all-genes point of the full profile, the run of the whole slide with the trace enabled.

The second form computes the per-run cost profile of the benchmark cohort from the accounting
dumps of its runs (no trace files there) and serves as the test of the accounting parsers.
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta

# Root of the experiment outputs when --root is not given: <BISTRO_OUTPUT_ROOT>/compute_cost, or None.
DEFAULT_ROOT = (os.path.join(os.environ["BISTRO_OUTPUT_ROOT"], "compute_cost")
                if os.environ.get("BISTRO_OUTPUT_ROOT") else None)
SAN = re.compile(r"TMA_?\d+")
FMT_ALLOC = ("JobID,JobName%80,State,ExitCode,Elapsed,ElapsedRaw,AllocCPUS,ReqCPUS,ReqMem,Timelimit,"
             "Submit,Start,End,WorkDir%250,NodeList,Partition,CPUTimeRAW,NNodes")
FMT_STEPS = ("JobID,JobName,State,ExitCode,Elapsed,ElapsedRaw,AllocCPUS,ReqMem,MaxRSS,MaxVMSize,AveRSS,"
             "TotalCPU,UserCPU,SystemCPU,CPUTimeRAW,NodeList")
PROC_ORDER = ["readZarr", "assignFOV", "noneNorm", "cpmNorm", "cp10kNorm", "cp100Norm", "tmmNorm", "scranNorm",
              "deseq2Norm", "areaNorm", "spaNormLog", "spaNormPearson", "scTransformV2", "hvg_selection",
              "hvg_upset_plot", "pathway_analysis_hvg", "insitutype_annotation", "cell_type_to_colormap",
              "batch_effect_evaluation", "transformation_analysis", "hvg_benchmark", "annotation_agreement",
              "generate_report"]
PROC_RE = re.compile(r"^nf-(.+?)(?:_\(\d+\))?$")
WHOLE_SLIDE_ID = "fov392_gall_s1"


def san(s):
    """The in-house tissue microarray's block number never reaches a written file."""
    return SAN.sub("in-house-tma", s) if isinstance(s, str) else s


def pkey(p):
    return (PROC_ORDER.index(p) if p in PROC_ORDER else 99, p)


# ----------------------------------------------------------------------------------------
# Accounting parsers
# ----------------------------------------------------------------------------------------

def parse_hms(s):
    """'[d-]hh:mm:ss' or 'mm:ss.fff' -> seconds. Empty -> 0."""
    if not s:
        return 0.0
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = s.split(":")
    if len(parts) == 3:
        h, m, sec = int(parts[0]), int(parts[1]), float(parts[2])
    elif len(parts) == 2:
        h, m, sec = 0, int(parts[0]), float(parts[1])
    else:
        raise ValueError(s)
    return days * 86400 + h * 3600 + m * 60 + sec


MULT = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4, "": 1}


def parse_mem_gb(s):
    """SLURM memory string ('905217K', '256G', '18431M', '0') -> binary GB (GiB)."""
    if s is None or s == "":
        return None
    m = re.fullmatch(r"([0-9.]+)([KMGT]?)[nc]?", s)
    if not m:
        raise ValueError(s)
    return float(m.group(1)) * MULT[m.group(2)] / 1024 ** 3


def parse_dt(s):
    if not s or s in ("None", "Unknown"):
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")


def read_psv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="|"))


# ----------------------------------------------------------------------------------------
# Trace parsers (raw = true values and Nextflow's humanized strings)
# ----------------------------------------------------------------------------------------

_DUR = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|d|h|m|s)")


def parse_trace_duration_s(s):
    if s is None or s in ("-", ""):
        return None
    try:
        return float(s) / 1000.0            # raw: milliseconds
    except ValueError:
        pass
    total = 0.0
    for val, unit in _DUR.findall(s):
        v = float(val)
        total += {"ms": v / 1000, "s": v, "m": 60 * v, "h": 3600 * v, "d": 86400 * v}[unit]
    return total


_MEMU = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4, "PB": 1024 ** 5}


def parse_trace_mem_gb(s):
    if s is None or s in ("-", ""):
        return None
    try:
        return float(s) / 1024 ** 3          # raw: bytes
    except ValueError:
        pass
    m = re.fullmatch(r"\s*([0-9.]+)\s*([KMGTP]?B)\s*", s)
    if not m:
        return None
    return float(m.group(1)) * _MEMU[m.group(2)] / 1024 ** 3


def parse_trace_pct(s):
    if s is None or s in ("-", ""):
        return None
    return float(s.rstrip("%"))


def parse_trace_ts(s):
    if s is None or s in ("-", ""):
        return None
    if re.fullmatch(r"\d+", s):
        return datetime.fromtimestamp(int(s) / 1000.0)
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def parse_trace_int(s):
    if s is None or s in ("-", ""):
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def read_trace(path):
    """Rows of a Nextflow trace file with normalized fields."""
    rows = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for r in reader:
            g = lambda k: r.get(k, "-")
            rows.append({
                "task_id": g("task_id"), "hash": g("hash"), "native_id": g("native_id").strip(),
                "process": g("process"), "tag": g("tag"), "name": g("name"), "status": g("status"),
                "exit": g("exit"), "attempt": parse_trace_int(g("attempt")),
                "submit": parse_trace_ts(g("submit")), "start": parse_trace_ts(g("start")),
                "complete": parse_trace_ts(g("complete")),
                "duration_s": parse_trace_duration_s(g("duration")), "realtime_s": parse_trace_duration_s(g("realtime")),
                "pct_cpu": parse_trace_pct(g("%cpu")), "cpus": parse_trace_int(g("cpus")),
                "req_mem_gb": parse_trace_mem_gb(g("memory")), "peak_rss_gb": parse_trace_mem_gb(g("peak_rss")),
                "peak_vmem_gb": parse_trace_mem_gb(g("peak_vmem")),
                "rchar_gb": parse_trace_mem_gb(g("rchar")), "wchar_gb": parse_trace_mem_gb(g("wchar")),
                "workdir": san(g("workdir")),
            })
    return rows


# ----------------------------------------------------------------------------------------
# Run folders: cells, genes, FOVs and annotation files of a run
# ----------------------------------------------------------------------------------------

def run_meta_from_folder(root):
    """cells, genes, FOVs and platform from a run folder (fov_summary, hvg list, fov_info)."""
    out = {"cells": None, "cells_source": "", "genes": None, "fovs": None, "platform": "", "fov_source": "",
           "annotation_files": None, "annotation_skipped": None, "annotation_per_fraction": ""}
    if not root or not os.path.isdir(root):
        return out
    fs = glob.glob(os.path.join(root, "evaluation", "batch_effect", "*_fov_summary.csv"))
    if fs:
        with open(fs[0], newline="") as fh:
            out["cells"] = sum(int(float(x["n_cells"])) for x in csv.DictReader(fh))
        out["cells_source"] = "fov_summary"
    else:
        md = glob.glob(os.path.join(root, "norm", "*_metadata.csv"))
        if md:
            with open(md[0], "rb") as fh:
                out["cells"] = sum(1 for _ in fh) - 1
            out["cells_source"] = "metadata_rows"
    hv = glob.glob(os.path.join(root, "hvg", "*_none_hvg.csv"))
    if hv:
        with open(hv[0], "rb") as fh:
            out["genes"] = sum(1 for _ in fh) - 1
    else:
        nn = glob.glob(os.path.join(root, "norm", "*_none.csv"))
        if nn:
            with open(nn[0]) as fh:
                out["genes"] = len(fh.readline().rstrip("\n").split(",")) - 1
    fi = os.path.join(root, "norm", "fov_info.json")
    if os.path.exists(fi):
        with open(fi) as fh:
            j = json.load(fh)
        out["fovs"] = j.get("n_fovs")
        out["platform"] = j.get("technology", "")
        out["fov_source"] = j.get("fov_source", "")
    # Annotation completeness: BISTRO skips, with a warning and no output file, a normalization
    # whose HVG list at a fraction shares fewer than 10 genes with the reference (InSituType's
    # minimum; a 300-gene panel at the 10% fraction can fall below it).
    # annotation_skipped counts the (fraction, normalization) files missing relative to the
    # normalizations of the HVG selection table, over the fractions that were annotated.
    ann = sorted(glob.glob(os.path.join(root, "annotation", "*_annotation.csv")))
    per = {}
    for a in ann:
        frac = os.path.basename(a).split("_HVG_")[0]
        per[frac] = per.get(frac, 0) + 1
    sel = sorted(glob.glob(os.path.join(root, "hvg", "top_*_selected_hvg_per_method.csv")))
    n_methods = None
    if sel:
        with open(sel[0], newline="") as fh:
            n_methods = len(next(csv.reader(fh))) - 1
    out["annotation_files"] = len(ann)
    out["annotation_per_fraction"] = ";".join(f"{k}:{v}" for k, v in sorted(per.items()))
    if per and n_methods:
        out["annotation_skipped"] = sum(max(n_methods - v, 0) for v in per.values())
    return out


def read_provenance(path):
    if not path or not os.path.isfile(path):
        return {}
    with open(path) as fh:
        p = json.load(fh)
    b = p.get("block", {})
    w = p.get("written") or {}
    # the store's own dimensions (after the QC on the drawn panel) when the provenance has
    # them; the block as drawn otherwise (a provenance file without the entry written)
    return {"cells": w.get("cells") or b.get("n_cells"), "genes": w.get("genes") or p.get("genes", {}).get("n_genes"),
            "fovs": w.get("n_fov") or b.get("n_fov"),
            "cells_drawn": b.get("n_cells"), "fovs_drawn": b.get("n_fov"),
            "qc_cells_removed": (p.get("qc") or {}).get("cells_removed"),
            "qc_fovs_removed": len((p.get("qc") or {}).get("fovs_removed") or []) if p.get("qc") else None,
            "start_rank": b.get("start_rank"), "first_fov": (b.get("fov_ids") or [None])[0],
            "last_fov": (b.get("fov_ids") or [None])[-1], "annotation_coverage": b.get("annotation_coverage"),
            "coverage_fallback": b.get("coverage_fallback"), "zarr": p.get("store"),
            "n_panel_genes_in_reference": p.get("reference", {}).get("n_panel_genes_in_reference")}


# ----------------------------------------------------------------------------------------
# sacct: dumps and pulls
# ----------------------------------------------------------------------------------------

def load_dumps(dirs):
    alloc, steps = [], {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "alloc_*.psv"))):
            alloc += read_psv(f)
        for f in sorted(glob.glob(os.path.join(d, "steps_*.psv"))):
            for r in read_psv(f):
                if r["JobID"].endswith(".batch"):
                    steps[r["JobID"][:-6]] = r
                elif "." not in r["JobID"]:
                    steps.setdefault(r["JobID"] + "#alloc", r)
    for r in alloc:
        r["JobName"] = san(r["JobName"])
        r["WorkDir"] = san(r.get("WorkDir", ""))
    return alloc, steps


def sacct(args):
    out = subprocess.run(["sacct"] + args, capture_output=True, text=True, check=True)
    return out.stdout


def pull_sacct(out_dir, since, until, user, keep_workdir_tokens, driver_names, stamp):
    """Pull the allocations of the window, keep the nf jobs of the experiment, then their
    steps; save both as sanitized pipe-separated dumps and return their folder."""
    os.makedirs(out_dir, exist_ok=True)
    text = sacct(["-u", user, "-S", since, "-E", until, "-X", "-P", "--format=" + FMT_ALLOC])
    lines = text.splitlines()
    header, body = lines[0], lines[1:]
    cols = header.split("|")
    i_name, i_wd = cols.index("JobName"), cols.index("WorkDir")
    kept = []
    for ln in body:
        f = ln.split("|")
        if len(f) < len(cols):
            continue
        name, wd = f[i_name], f[i_wd]
        is_child = name.startswith("nf-") and any(tok in wd for tok in keep_workdir_tokens)
        is_driver = name in driver_names or name.startswith("nf_cc_")
        if is_child or is_driver:
            kept.append(san(ln))
    alloc_path = os.path.join(out_dir, f"alloc_pull_{stamp}.psv")
    with open(alloc_path, "w") as fh:
        fh.write(header + "\n" + "\n".join(kept) + ("\n" if kept else ""))
    ids = [ln.split("|")[0] for ln in kept]
    step_lines = []
    step_header = None
    for k in range(0, len(ids), 300):
        chunk = ids[k:k + 300]
        if not chunk:
            continue
        t = sacct(["-j", ",".join(chunk), "-P", "--format=" + FMT_STEPS])
        sl = t.splitlines()
        if not sl:
            continue
        step_header = sl[0]
        step_lines += [san(x) for x in sl[1:]]
    steps_path = os.path.join(out_dir, f"steps_pull_{stamp}.psv")
    with open(steps_path, "w") as fh:
        fh.write((step_header or FMT_STEPS.replace(",", "|")) + "\n" + "\n".join(step_lines) + ("\n" if step_lines else ""))
    print(f"sacct pull: {len(kept)} allocations and {len(step_lines)} step rows saved under {out_dir}")
    return out_dir


# ----------------------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------------------

def agg(jlist):
    comp = [j for j in jlist if j["completed"]]
    d = {
        "n_attempts": len(jlist), "n_completed": len(comp),
        "n_failed_oom": sum(1 for j in jlist if j["state"] in ("FAILED", "OUT_OF_MEMORY")),
        "n_oom": sum(1 for j in jlist if j["state"] == "OUT_OF_MEMORY"),
        "n_preempted": sum(1 for j in jlist if j["state"] == "PREEMPTED"),
        "n_cancelled": sum(1 for j in jlist if j["state"] == "CANCELLED"),
        "alloc_cpu_h_completed": sum(j["alloc_cpu_h"] or 0 for j in comp),
        "alloc_cpu_h_all": sum(j["alloc_cpu_h"] or 0 for j in jlist),
        "used_cpu_h_completed": sum(j["used_cpu_h"] or 0 for j in comp),
        "used_cpu_h_all": sum(j["used_cpu_h"] or 0 for j in jlist),
        "alloc_cpu_h_trace_completed": sum(j["alloc_cpu_h_trace"] or 0 for j in comp),
        "used_cpu_h_trace_completed": sum(j["used_cpu_h_trace"] or 0 for j in comp),
        "wall_sum_h_completed": sum(j["elapsed_s"] or 0 for j in comp) / 3600,
        "wall_max_h_completed": max([j["elapsed_s"] or 0 for j in comp], default=0) / 3600,
        "wall_sum_h_all": sum(j["elapsed_s"] or 0 for j in jlist) / 3600,
        "maxrss_gb_completed": max([j["peak_rss_gb"] for j in comp if j["peak_rss_gb"] is not None], default=None),
        "maxrss_gb_all": max([j["peak_rss_gb"] for j in jlist if j["peak_rss_gb"] is not None], default=None),
        "alloc_cpus": ";".join(str(x) for x in sorted({j["cpus"] for j in jlist if j["cpus"]})),
        "req_mem_gb": ";".join(f"{x:g}" for x in sorted({j["req_mem_gb"] for j in jlist if j["req_mem_gb"]})),
        "n_with_sacct": sum(1 for j in jlist if j["source"] in ("trace+sacct", "sacct")),
        "n_with_trace": sum(1 for j in jlist if j["source"] in ("trace+sacct", "trace")),
    }
    d["cpu_efficiency_completed"] = (d["used_cpu_h_completed"] / d["alloc_cpu_h_completed"]) if d["alloc_cpu_h_completed"] else None
    return d


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT,
                    help="root of the experiment outputs (default <BISTRO_OUTPUT_ROOT>/compute_cost); "
                         "not needed with --cohort-mode when --out is given")
    ap.add_argument("--grid", default=None, help="plan table of make_grid.py (default <root>/configs/grid.csv)")
    ap.add_argument("--launch", default=None, help="submission record of launch_grid.sh (default <root>/launch/submitted.tsv)")
    ap.add_argument("--whole-slide-dir", default=None, help="run folder of the whole-slide run, the 392-FOV all-genes point of the full configuration")
    ap.add_argument("--whole-slide-driver", default=None, help="driver job id of the whole-slide run")
    ap.add_argument("--whole-slide-jobname", default=None, help="driver job name of the whole-slide run (used when --whole-slide-driver is not given)")
    ap.add_argument("--sacct-dir", action="append", default=[], help="folder(s) of sacct dumps (alloc_*.psv, steps_*.psv); may repeat")
    ap.add_argument("--pull-sacct", action="store_true", help="query sacct for the experiment's jobs and save the dumps under <out>/sacct")
    ap.add_argument("--since", default=None, help="window start for --pull-sacct (YYYY-MM-DDTHH:MM); default: first submission minus one hour")
    ap.add_argument("--until", default=None, help="window end for --pull-sacct; default now")
    ap.add_argument("--user", default=os.environ.get("USER", ""))
    ap.add_argument("--out", default=None, help="output folder (default <root>/collect)")
    ap.add_argument("--cohort-mode", action="store_true", help="benchmark cohort mode: runs from the WorkDir of the dumps, drivers from nf_<config> names")
    ap.add_argument("--configs", default=None, help="cohort mode: BISTRO sample_configs folder (config name -> run folder)")
    ap.add_argument("--runs-root", default=None, help="cohort mode: the nextflow_output root (cells, genes and FOVs per run)")
    args = ap.parse_args()

    if args.root is None and not (args.cohort_mode and args.out):
        sys.exit("give --root or set BISTRO_OUTPUT_ROOT (the experiment root is <BISTRO_OUTPUT_ROOT>/compute_cost)")
    root = (args.root or "").rstrip("/")
    out = args.out or os.path.join(root, "collect")
    os.makedirs(out, exist_ok=True)
    summary = []

    def note(msg):
        print(msg)
        summary.append(msg)

    # ---- runs to collect ----
    runs = {}          # run_key -> info
    workdir_map = []   # (token in WorkDir, run_key)
    driver_names = set()
    if args.cohort_mode:
        if not args.sacct_dir:
            sys.exit("--cohort-mode needs --sacct-dir")
    else:
        grid = args.grid or os.path.join(root, "configs", "grid.csv")
        if not os.path.isfile(grid):
            sys.exit(f"no plan at {grid}")
        with open(grid, newline="") as fh:
            for r in csv.DictReader(fh):
                # every run with a config is collected, whatever its launch flag (in a
                # relaunch plan the runs already in flight carry launch = no); the only row
                # without a config is the whole-slide run, added below from --whole-slide-dir
                if not r.get("config"):
                    continue
                key = f"{r['profile']}/{r['run_id']}"
                prov = os.path.join(r["run_dir"], "provenance.json")
                if not os.path.isfile(prov):
                    prov = r["provenance"]
                runs[key] = {"run_key": key, "profile": r["profile"], "run_id": r["run_id"], "level": int(r["level"]),
                             "genes_panel": r["genes_panel"], "seed": int(r["seed"]), "run_dir": r["run_dir"],
                             "zarr": r["zarr"], "provenance": prov, "drivers": [], "trace": os.path.join(r["run_dir"], "trace.txt")}
                workdir_map.append((f"/compute_cost/{r['profile']}/{r['run_id']}/work/", key))
                driver_names.add(f"nf_cc_{r['profile']}_{r['run_id']}")
        if args.whole_slide_dir:
            rd = args.whole_slide_dir.rstrip("/") + "/"
            key = f"full/{WHOLE_SLIDE_ID}"
            prov = os.path.join(rd, "provenance.json")
            if not os.path.isfile(prov):
                prov = os.path.join(root, "inputs", WHOLE_SLIDE_ID + ".provenance.json")
            runs[key] = {"run_key": key, "profile": "full", "run_id": WHOLE_SLIDE_ID, "level": 392, "genes_panel": "all",
                         "seed": 1, "run_dir": rd, "zarr": "", "provenance": prov, "drivers": [],
                         "trace": os.path.join(rd, "trace.txt"), "note": "whole-slide run"}
            workdir_map.append((rd + "work/", key))
            if args.whole_slide_jobname:
                driver_names.add(args.whole_slide_jobname)
        launch = args.launch or os.path.join(root, "launch", "submitted.tsv")
        if os.path.isfile(launch):
            with open(launch, newline="") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    key = f"{r['profile']}/{r['run_id']}"
                    if key in runs:
                        runs[key]["drivers"].append(r["driver_jobid"])
        if args.whole_slide_dir and args.whole_slide_driver:
            runs[f"full/{WHOLE_SLIDE_ID}"]["drivers"].append(args.whole_slide_driver)
        note(f"runs in the plan: {len(runs)} ({sum(1 for r in runs.values() if r['drivers'])} with a recorded driver)")

    # ---- accounting ----
    dump_dirs = list(args.sacct_dir)
    if args.pull_sacct:
        if not args.user:
            sys.exit("--pull-sacct needs --user")
        since = args.since
        if not since:
            launch = args.launch or os.path.join(root, "launch", "submitted.tsv")
            stamps = []
            if os.path.isfile(launch):
                with open(launch, newline="") as fh:
                    stamps = [parse_dt(r["submitted_at"]) for r in csv.DictReader(fh, delimiter="\t")]
            stamps = [s for s in stamps if s]
            since = (min(stamps) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M") if stamps else (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M")
        until = args.until or datetime.now().strftime("%Y-%m-%dT%H:%M")
        tokens = ["/compute_cost/"] + ([args.whole_slide_dir.rstrip("/") + "/work/"] if args.whole_slide_dir else [])
        dump_dirs.append(pull_sacct(os.path.join(out, "sacct"), since, until, args.user, tokens, driver_names,
                                    datetime.now().strftime("%Y%m%d_%H%M%S")))
    alloc, steps = load_dumps(dump_dirs) if dump_dirs else ([], {})
    note(f"accounting rows: {len(alloc)} allocations from {len(dump_dirs)} dump folder(s)")

    # ---- cohort mode: runs and drivers from the dumps ----
    if args.cohort_mode:
        cfg_to_run = {}
        if args.configs:
            for f in glob.glob(os.path.join(args.configs, "*.config")):
                cfg = san(os.path.basename(f)[:-7])
                with open(f) as fh:
                    for line in fh:
                        m = re.search(r"output_folder_path\s*=\s*'([^']+)'", line)
                        if m:
                            cfg_to_run[cfg] = san(os.path.basename(m.group(1).rstrip("/")))
        real_run = {}
        if args.runs_root and os.path.isdir(args.runs_root):
            real_run = {san(d): d for d in os.listdir(args.runs_root) if os.path.isdir(os.path.join(args.runs_root, d))}
        for r in alloc:
            m = re.search(r"/nextflow_output/([^/]+)/work/", r["WorkDir"])
            if r["JobName"].startswith("nf-") and m:
                key = san(m.group(1))
                if key not in runs:
                    real_dir = os.path.join(args.runs_root, real_run[key]) if key in real_run else ""
                    # the real folder is read; only its sanitized name is ever written
                    runs[key] = {"run_key": key, "profile": "benchmark", "run_id": key, "level": "", "genes_panel": "",
                                 "seed": "", "run_dir": san(real_dir), "run_dir_real": real_dir,
                                 "zarr": "", "provenance": "", "drivers": [], "trace": ""}
        for r in alloc:
            if r["JobName"].startswith("nf_"):
                cfg = r["JobName"][3:]
                key = cfg_to_run.get(cfg, "")
                if key and key in runs:
                    runs[key]["drivers"].append(r["JobID"])
                    runs[key]["config"] = cfg
        workdir_map = [(f"/nextflow_output/{k}/work/", k) for k in runs]
        note(f"cohort mode: {len(runs)} runs found in the dumps")

    # ---- drivers: one record per driver job ----
    alloc_by_id = {r["JobID"]: r for r in alloc}
    drivers = {}
    for key, run in runs.items():
        for jid in run["drivers"]:
            r = alloc_by_id.get(jid)
            d = {"jobid": jid, "run_key": key, "state": r["State"].split()[0] if r else "", "exit": r["ExitCode"] if r else "",
                 "wall_s": int(r["ElapsedRaw"] or 0) if r else None, "submit": parse_dt(r["Submit"]) if r else None,
                 "start": parse_dt(r["Start"]) if r else None, "end": parse_dt(r["End"]) if r else None,
                 "node": r["NodeList"] if r else "",
                 "used_cpu_s": parse_hms(steps.get(jid, steps.get(jid + "#alloc", {})).get("TotalCPU", "")) if r else None,
                 "maxrss_gb": parse_mem_gb(steps.get(jid, {}).get("MaxRSS", "")) if r else None}
            drivers[jid] = d
    for key, run in runs.items():
        ds = [drivers[j] for j in run["drivers"] if j in drivers]
        # Drivers that never started (duplicate submissions cancelled in the queue, or ids
        # the accounting does not know) are kept apart, so that the last driver that ran is
        # the final attempt.
        for d in ds:
            if d["start"] is None:
                d["kind"] = "cancelled_before_start" if d["state"] else "not_in_accounting"
        started = sorted([d for d in ds if d["start"] is not None],
                         key=lambda d: (d["start"], int(d["jobid"]) if d["jobid"].isdigit() else 0))
        for i, d in enumerate(started):
            if d["state"] == "FAILED" and i < len(started) - 1:
                d["kind"] = "earlier_failed_attempt"
            elif i == len(started) - 1:
                d["kind"] = "final"
            else:
                d["kind"] = "earlier_attempt"
        run["driver_records"] = started

    def run_key_of_workdir(wd):
        for tok, key in workdir_map:
            if tok in wd:
                return key
        return None

    # ---- children from the accounting ----
    sacct_children = defaultdict(list)
    for r in alloc:
        if not r["JobName"].startswith("nf-"):
            continue
        key = run_key_of_workdir(r["WorkDir"])
        if key is None:
            continue
        st = steps.get(r["JobID"], {})
        sacct_children[key].append({
            "jobid": r["JobID"], "process": PROC_RE.match(r["JobName"]).group(1), "jobname": r["JobName"],
            "state": r["State"].split()[0], "exit": r["ExitCode"], "elapsed_s": int(r["ElapsedRaw"] or 0),
            "alloc_cpus": int(r["AllocCPUS"] or 0), "req_cpus": int(r["ReqCPUS"] or 0), "req_mem_gb": parse_mem_gb(r["ReqMem"]),
            "cputime_raw_s": int(r["CPUTimeRAW"] or 0),
            "totalcpu_s": parse_hms(st.get("TotalCPU", "") or steps.get(r["JobID"] + "#alloc", {}).get("TotalCPU", "")),
            "maxrss_gb": parse_mem_gb(st.get("MaxRSS", "")) if st else None,
            "submit": r["Submit"], "start": r["Start"], "end": r["End"], "node": r["NodeList"], "workdir": r["WorkDir"],
        })

    # ---- per run: merge trace and accounting into task rows ----
    task_rows = []
    per_run = []
    per_run_proc = []
    for key in sorted(runs):
        run = runs[key]
        trace_rows = read_trace(run["trace"]) if run.get("trace") and os.path.isfile(run["trace"]) else []
        merged = {}
        for t in trace_rows:
            if t["native_id"] in ("", "-") and t["hash"] in ("", "-") and sacct_children.get(key):
                continue  # no join key (a trace that lists neither native_id nor hash): the accounting alone counts the task
            k = t["native_id"] if t["native_id"] and t["native_id"] != "-" else f"hash:{t['hash']}"
            merged.setdefault(k, {})["trace"] = t
        for c in sacct_children.get(key, []):
            merged.setdefault(c["jobid"], {})["sacct"] = c
        tasks = []
        for k, m in merged.items():
            t, c = m.get("trace"), m.get("sacct")
            process = (t["process"] if t else c["process"])
            tag = t["tag"] if t else ""
            status_trace = t["status"] if t else ""
            state = c["state"] if c else ""
            completed = (status_trace == "COMPLETED") if t else (state == "COMPLETED")
            alloc_trace = (t["cpus"] * t["realtime_s"] / 3600) if (t and t["cpus"] and t["realtime_s"]) else None
            used_trace = (t["pct_cpu"] / 100 * t["realtime_s"] / 3600) if (t and t["pct_cpu"] is not None and t["realtime_s"]) else None
            alloc_sacct = (c["cputime_raw_s"] / 3600) if c else None
            used_sacct = (c["totalcpu_s"] / 3600) if c else None
            peak_candidates = [x for x in ((c["maxrss_gb"] if c else None), (t["peak_rss_gb"] if t else None)) if x is not None]
            submit_dt = parse_dt(c["submit"]) if c else (t["submit"] if t else None)
            drv = None
            for d in run.get("driver_records", []):
                if d["start"] and submit_dt and d["start"] <= submit_dt <= (d["end"] or datetime.max):
                    drv = d
            if drv is None and run.get("driver_records"):
                # A task submitted before the start of every recorded driver belongs to a
                # discarded run in the same work directory (for example a run cancelled before
                # its store was regenerated): it stays unassigned instead of inflating the
                # final attempt. Only a task without a submit time, or one submitted after the first
                # recorded driver started, falls back to the last driver.
                starts = [d["start"] for d in run["driver_records"] if d["start"]]
                if submit_dt is None or not starts or submit_dt >= min(starts):
                    drv = run["driver_records"][-1]
            row = {
                "run_key": key, "profile": run["profile"], "run_id": run["run_id"], "level": run["level"],
                "genes_panel": run["genes_panel"], "seed": run["seed"],
                "process": process, "tag": tag, "name": t["name"] if t else (c["jobname"] if c else ""),
                "task_id": t["task_id"] if t else "", "hash": t["hash"] if t else "",
                "native_id": (t["native_id"] if t else c["jobid"]), "attempt": t["attempt"] if t else "",
                "status_trace": status_trace, "exit_trace": t["exit"] if t else "",
                "submit": (submit_dt.isoformat() if submit_dt else ""),
                "start": (t["start"].isoformat() if (t and t["start"]) else (c["start"] if c else "")),
                "complete": (t["complete"].isoformat() if (t and t["complete"]) else (c["end"] if c else "")),
                "duration_s": t["duration_s"] if t else None, "realtime_s": t["realtime_s"] if t else None,
                "pct_cpu": t["pct_cpu"] if t else None, "cpus": (t["cpus"] if (t and t["cpus"]) else (c["alloc_cpus"] if c else None)),
                "req_mem_gb": (t["req_mem_gb"] if (t and t["req_mem_gb"]) else (c["req_mem_gb"] if c else None)),
                "peak_rss_gb_trace": t["peak_rss_gb"] if t else None, "peak_vmem_gb_trace": t["peak_vmem_gb"] if t else None,
                "rchar_gb": t["rchar_gb"] if t else None, "wchar_gb": t["wchar_gb"] if t else None,
                "alloc_cpu_h_trace": alloc_trace, "used_cpu_h_trace": used_trace,
                "sacct_state": state, "sacct_exit": c["exit"] if c else "", "elapsed_s": (c["elapsed_s"] if c else (t["realtime_s"] if t else None)),
                "sacct_alloc_cpus": c["alloc_cpus"] if c else None, "sacct_req_mem_gb": c["req_mem_gb"] if c else None,
                "alloc_cpu_h_sacct": alloc_sacct, "used_cpu_h_sacct": used_sacct, "maxrss_gb_sacct": c["maxrss_gb"] if c else None,
                "node": c["node"] if c else "", "driver": drv["jobid"] if drv else "", "attempt_kind": drv["kind"] if drv else "unassigned",
                "completed": completed, "state": state if c else ("COMPLETED" if completed else status_trace),
                "alloc_cpu_h": alloc_sacct if alloc_sacct is not None else alloc_trace,
                "used_cpu_h": used_sacct if (used_sacct is not None and c and c["totalcpu_s"]) else used_trace,
                "peak_rss_gb": max(peak_candidates) if peak_candidates else None,
                "source": "trace+sacct" if (t and c) else ("trace" if t else "sacct"),
            }
            tasks.append(row)
        task_rows += tasks
        if not tasks and not run.get("driver_records"):
            continue

        # per driver attempt
        groups = defaultdict(list)
        for j in tasks:
            groups[(j["attempt_kind"], j["driver"])].append(j)
        if not groups:
            groups[("final", run["driver_records"][-1]["jobid"] if run.get("driver_records") else "")] = []
        prov = read_provenance(run.get("provenance"))
        meta = run_meta_from_folder(run.get("run_dir_real") or run.get("run_dir"))
        for (kind, drv), jl in sorted(groups.items()):
            procs = defaultdict(list)
            for j in jl:
                procs[j["process"]].append(j)
            tot = agg(jl)
            rows = []
            for p in sorted(procs, key=pkey):
                a = agg(procs[p])
                a.update({"run_key": key, "profile": run["profile"], "run_id": run["run_id"], "level": run["level"],
                          "genes_panel": run["genes_panel"], "seed": run["seed"], "attempt_kind": kind, "driver": drv, "process": p})
                a["share_alloc_completed"] = (a["alloc_cpu_h_completed"] / tot["alloc_cpu_h_completed"]) if tot["alloc_cpu_h_completed"] else None
                a["share_used_completed"] = (a["used_cpu_h_completed"] / tot["used_cpu_h_completed"]) if tot["used_cpu_h_completed"] else None
                rows.append(a)
            per_run_proc += rows
            dinfo = drivers.get(drv)
            real_dir = run.get("run_dir_real") or run.get("run_dir")
            report = os.path.join(real_dir, "BISTRO_report.html") if real_dir else ""
            if report and os.path.exists(report) and kind == "final":
                status = "completed"
            elif dinfo and dinfo["state"] in ("RUNNING", "PENDING", "REQUEUED", "SUSPENDED"):
                status = "running"
            elif kind == "final":
                status = "failed" if dinfo else "unknown"
            else:
                status = kind
            top = max(rows, key=lambda a: a["alloc_cpu_h_completed"]) if rows else None
            peak = max((a for a in rows if a["maxrss_gb_all"] is not None), key=lambda a: a["maxrss_gb_all"], default=None)
            per_run.append({
                "run_key": key, "profile": run["profile"], "run_id": run["run_id"], "level": run["level"],
                "genes_panel": run["genes_panel"], "seed": run["seed"], "note": run.get("note", ""),
                "attempt_kind": kind, "pipeline_status": status, "platform": meta.get("platform", "") or "CosMx",
                "cells": prov.get("cells") or meta.get("cells"), "cells_source": "provenance" if prov.get("cells") else meta.get("cells_source", ""),
                "genes": prov.get("genes") or meta.get("genes"), "fovs": prov.get("fovs") or meta.get("fovs"),
                "cells_drawn": prov.get("cells_drawn"), "fovs_drawn": prov.get("fovs_drawn"),
                "qc_cells_removed": prov.get("qc_cells_removed"), "qc_fovs_removed": prov.get("qc_fovs_removed"),
                "start_rank": prov.get("start_rank"), "first_fov": prov.get("first_fov"), "last_fov": prov.get("last_fov"),
                "annotation_coverage": prov.get("annotation_coverage"), "coverage_fallback": prov.get("coverage_fallback"),
                "n_panel_genes_in_reference": prov.get("n_panel_genes_in_reference"), "zarr": run.get("zarr") or prov.get("zarr", ""),
                "annotation_files": meta.get("annotation_files"), "annotation_skipped": meta.get("annotation_skipped"),
                "annotation_per_fraction": meta.get("annotation_per_fraction", ""),
                "run_dir": run.get("run_dir", ""), "config": run.get("config", ""),
                "driver_jobid": drv, "driver_state": dinfo["state"] if dinfo else "",
                "driver_start": dinfo["start"].isoformat() if dinfo and dinfo["start"] else "",
                "driver_end": dinfo["end"].isoformat() if dinfo and dinfo["end"] else "",
                "driver_wall_h": (dinfo["wall_s"] / 3600) if dinfo and dinfo["wall_s"] is not None else None,
                "driver_used_cpu_h": (dinfo["used_cpu_s"] / 3600) if dinfo and dinfo["used_cpu_s"] is not None else None,
                "n_processes": len(rows), "n_tasks_completed": tot["n_completed"], "n_attempts_total": tot["n_attempts"],
                "n_preempted": tot["n_preempted"], "n_failed_oom": tot["n_failed_oom"], "n_cancelled": tot["n_cancelled"],
                "alloc_cpu_h_completed": tot["alloc_cpu_h_completed"], "alloc_cpu_h_all": tot["alloc_cpu_h_all"],
                "used_cpu_h_completed": tot["used_cpu_h_completed"], "used_cpu_h_all": tot["used_cpu_h_all"],
                "cpu_efficiency_completed": tot["cpu_efficiency_completed"],
                "alloc_cpu_h_trace_completed": tot["alloc_cpu_h_trace_completed"],
                "used_cpu_h_trace_completed": tot["used_cpu_h_trace_completed"],
                "task_wall_sum_h_completed": tot["wall_sum_h_completed"],
                "top_process_alloc": top["process"] if top else "", "top_share_alloc": top["share_alloc_completed"] if top else None,
                "peak_rss_gb": peak["maxrss_gb_all"] if peak else None, "peak_rss_process": peak["process"] if peak else "",
                "n_tasks_with_sacct": tot["n_with_sacct"], "n_tasks_with_trace": tot["n_with_trace"],
            })

    # ---- write ----
    def wcsv(name, rows, fields=None):
        path = os.path.join(out, name)
        if not rows:
            with open(path, "w") as fh:
                fh.write("")
            return path
        fields = fields or list(rows[0].keys())
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
        return path

    p1 = wcsv("compute_cost_tasks.csv", task_rows)
    p2 = wcsv("compute_cost_runs.csv", per_run)
    p3 = wcsv("compute_cost_run_process.csv", per_run_proc)
    note(f"tasks: {len(task_rows)} rows ({sum(1 for t in task_rows if t['source'] == 'trace+sacct')} trace+sacct, "
         f"{sum(1 for t in task_rows if t['source'] == 'trace')} trace only, {sum(1 for t in task_rows if t['source'] == 'sacct')} sacct only) -> {p1}")
    note(f"runs: {len(per_run)} rows -> {p2}; run x process: {len(per_run_proc)} rows -> {p3}")
    for r in per_run:
        note(f"  {r['run_key']:42s} {r['attempt_kind']:22s} {r['pipeline_status']:9s} cells={r['cells']} genes={r['genes']} fovs={r['fovs']} "
             f"tasks_ok={r['n_tasks_completed']}/{r['n_attempts_total']} allocCPUh={r['alloc_cpu_h_completed']:.1f} "
             f"usedCPUh={r['used_cpu_h_completed']:.1f} peak={(r['peak_rss_gb'] or 0):.0f}GB@{r['peak_rss_process']} top={r['top_process_alloc']}")
    with open(os.path.join(out, "collect_summary.txt"), "w") as fh:
        fh.write(f"collect.py run {datetime.now().isoformat(timespec='seconds')}\n" + "\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
