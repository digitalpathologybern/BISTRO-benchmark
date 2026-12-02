#!/usr/bin/env python
"""
Cost of every run of a cohort, per run and per pipeline step, from the accounting of the
cluster scheduler.

The cost of a run is the sum over its completed tasks of reserved cores times elapsed time
(allocated CPU hours); peak memory is the largest resident memory of any task. The tables
have the columns that fit_and_plot.py reads (per_run.csv, per_run_process.csv).

Inputs
    --sacct DIR        alloc_*.psv (one row per job allocation: sacct -X -P --duplicates with
                       JobID, JobName, State, ExitCode, Elapsed, ElapsedRaw, AllocCPUS, ReqCPUS,
                       ReqMem, Timelimit, Submit, Start, End, WorkDir, NodeList, Partition,
                       CPUTimeRAW, NNodes, QOS, Restarts) and steps_*.psv (one row per job step:
                       sacct -P --duplicates with JobID, JobName, State, ExitCode, Elapsed,
                       ElapsedRaw, AllocCPUS, ReqMem, MaxRSS, MaxVMSize, AveRSS, TotalCPU,
                       UserCPU, SystemCPU, CPUTimeRAW, NodeList, Start, End).
    --cohort-logs DIR  submitted.tsv (run, config, driver_jobid ...) and one folder per run
                       with the Nextflow trace of every leg of its driver.
    --cohort DIR       the run folders (the report marks a completed run).
    --datasets CSV     dataset_summary.csv of aggregate_runs.py (cells, genes, FOVs (fields of
                       view), platform).
    --prefix TEXT      prefix of the job names of the cohort's pipeline jobs (default: none).

  A step is read from the Nextflow sessions like every other task unless its job records are
  given as a job table:
    --stage-jobs TSV   job table of the batch-effect step (experiments/batch_effect_stage:
                       job_id, task, label ...), one job per run. It needs the next three.
    --stage-out DIR    output root of those jobs: <run>/checkpoints/<dataset>_<layer>_summary.csv.
    --stage-since T    only the jobs of the table submitted at or after T (YYYY-MM-DDTHH:MM:SS)
                       are counted, the submissions that produced the outputs.
    --stage-name NAME  the job name of those jobs.
    --niche-jobs TSV [TSV ...]
                       job tables of the spatial niche step (jobs.tsv of
                       experiments/spatial_niches/run_niches.py: submitted, job_id, run, kind ...).
                       Each table lies in the output root of its jobs, where
                       <run>/jobs/layers_<submitted>.txt names the layer of every array task and
                       <run>/checkpoints/<layer>/ and <run>/*_niche_labels_<layer>_lambda*.csv
                       are the files a layer task writes.

Counting rules
    Tasks. A pipeline task is one SLURM job named <prefix>nf-<process>, mapped to its run by
    its work directory. The tasks of a run are those its last Nextflow session lists as
    COMPLETED or CACHED: a task that completed under an earlier leg of a resumed driver and
    was reused is counted once, with the cost of the job that computed it. An attempt that
    was preempted, cancelled, failed or ran out of memory is not part of the cost
    (alloc_cpu_h_completed); it is counted in the "_all" columns. A retried task therefore
    enters with its final, completed attempt only.
    Steps read from a job table. Their tasks write a checkpoint after every layer or setting,
    and an attempt that follows a preemption resumes from the checkpoints. Such a task costs
    its reserved cores times the elapsed time of the completing attempt in full and, of every
    earlier attempt, the time from its start to the last checkpoint it wrote that is still on
    disk; the work lost at a preemption and a repeated job that only reloaded the checkpoints
    are counted in the "_all" columns.
    Batch-effect step. With --stage-jobs it is the process batch_effect_evaluation of the run
    its job names, one task whatever the number of attempts.
    Niche step. With --niche-jobs every task of an array job of kind "layers" is one task of
    the process niche_identification (one per layer) and the job of kind "pairwise" the task
    of niche_pairwise_ari, both of the run named in the table; a task is counted once whatever
    the number of its attempts. Rows of another kind are not tasks of a run. An attempt listed
    in more than one accounting dump is read once. The step is part of the cost of its run and
    of the number of its tasks, whichever way its records are read.
    Lightweight configuration. lightweight.csv sums, per run, the steps that the profile
    diagnose runs: every step but the HVG (highly variable gene) benchmark and the niche step
    (LIGHT_SKIP), with annotation and pathway analysis at the HVG threshold only.
    Driver. The Nextflow driver job (one core) is reported per run (wall time over its
    legs) and is not part of the cost.

Writes into --out: jobs.csv, drivers.csv, tasks.csv, per_run_process.csv, per_run.csv,
process_shares.csv, scaling.csv, memory_headroom.csv, lightweight.csv, checks.txt and, when a
run holds niche tasks, niche_step.csv (per run: the tasks, reserved cores, cost and share of
the niche step, and its elapsed time from the first start of a task to the last end).
"""

import argparse
import csv
import glob
import math
import os
import re
import statistics
from collections import defaultdict
from datetime import datetime

LABEL_RE = re.compile(r"TMA_?\d+")
TMA = "in-house-tma"


def label(s):
    """Run labels as written to the tables (the tissue microarray is named by its kind)."""
    return LABEL_RE.sub(TMA, s)


def parse_hms(s):
    """'[d-]hh:mm:ss' or 'mm:ss.fff' in seconds; empty is 0."""
    if not s:
        return 0.0
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = s.split(":")
    if len(parts) == 3:
        h, m, sec = int(parts[0]), int(parts[1]), float(parts[2])
    else:
        h, m, sec = 0, int(parts[0]), float(parts[1])
    return days * 86400 + h * 3600 + m * 60 + sec


MULT = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4, "": 1}


def parse_mem_gb(s):
    """SLURM memory string ('905217K', '256G') in binary gigabytes."""
    if s is None or s == "":
        return None
    m = re.fullmatch(r"([0-9.]+)([KMGT]?)[nc]?", s)
    return float(m.group(1)) * MULT[m.group(2)] / 1024 ** 3


def parse_dt(s):
    if not s or s in ("None", "Unknown"):
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")


def read_psv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="|"))


PROC_ORDER = ["readZarr", "assignFOV", "control_features", "noneNorm", "cpmNorm", "cp10kNorm", "cp100Norm",
              "tmmNorm", "scranNorm", "deseq2Norm", "areaNorm", "spaNormLog", "spaNormPearson", "scTransformV2",
              "hvg_selection", "hvg_upset_plot", "niche_identification", "niche_pairwise_ari",
              "pathway_analysis_hvg", "insitutype_annotation",
              "cell_type_to_colormap", "batch_effect_evaluation", "transformation_analysis", "hvg_benchmark",
              "annotation_agreement", "generate_report"]
NORMALIZATIONS = ["noneNorm", "cpmNorm", "cp10kNorm", "cp100Norm", "tmmNorm", "scranNorm", "deseq2Norm",
                  "areaNorm", "spaNormLog", "spaNormPearson", "scTransformV2"]
# The two processes of the spatial niche step, by the kind of their job in a niche job table.
NICHE_PROCESS = {"layers": "niche_identification", "pairwise": "niche_pairwise_ari"}
NICHE = list(NICHE_PROCESS.values())
# The lightweight configuration (profile diagnose): no HVG benchmark, no niche step, annotation
# and pathway analysis at the HVG threshold only.
LIGHT_SKIP = {"hvg_benchmark", *NICHE}
LIGHT_AT_THRESHOLD = {"insitutype_annotation", "pathway_analysis_hvg"}


def pkey(p):
    return (PROC_ORDER.index(p) if p in PROC_ORDER else 99, p)


def ols_loglog(xs, ys):
    pts = [(math.log10(x), math.log10(y)) for x, y in zip(xs, ys) if x and y and x > 0 and y > 0]
    n = len(pts)
    if n < 3:
        return {"n": n}
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    syy = sum((p[1] - my) ** 2 for p in pts)
    b = sxy / sxx
    return {"n": n, "slope": b, "intercept": my - b * mx, "r2": (sxy ** 2) / (sxx * syy) if syy else None,
            "slope_se": math.sqrt(max(syy - b * sxy, 0) / (n - 2) / sxx)}


def credit_legs(legs, checkpoints):
    """The attempts (legs) of one task that checkpoints and resumes, in start order: the first completed leg
    counts in full and every earlier leg from its start to the last of `checkpoints` (modification times of the
    files still on disk) that it wrote; a leg after the completing one counts nothing. Sets kept_s, completed and
    checkpoints_written on the legs that are counted (attempt_kind "final") and returns whether a leg completed."""
    first_done = False
    for l in legs:
        if l["attempt_kind"] != "final" or parse_dt(l["start"]) is None:
            continue
        t0, t1 = parse_dt(l["start"]).timestamp(), parse_dt(l["end"]).timestamp()
        wrote = [c for c in checkpoints if t0 <= c <= t1 + 1]
        if l["state"] == "COMPLETED" and not first_done:
            l["kept_s"] = l["elapsed_s"]
            l["completed"] = True
            first_done = True
        elif wrote and not first_done:
            l["kept_s"] = int(round(max(wrote) - t0))
            l["completed"] = True
        l["checkpoints_written"] = len(wrote)
    return first_done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sacct", required=True)
    ap.add_argument("--cohort-logs", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--stage-jobs", default=None, help="job table of the batch-effect step (default: none; the step "
                                                       "is then read from the Nextflow sessions)")
    ap.add_argument("--stage-out", default=None, help="output root of the jobs of --stage-jobs")
    ap.add_argument("--stage-since", default=None, help="first submission time of the jobs of --stage-jobs that count")
    ap.add_argument("--work-root", default="cohort_work", help="folder name that holds <run>/<hash> work directories")
    ap.add_argument("--prefix", default="", help="prefix of the job names of the cohort (default: none)")
    ap.add_argument("--stage-name", default=None, help="job name of the jobs of --stage-jobs")
    ap.add_argument("--niche-jobs", nargs="+", default=[], metavar="TSV",
                    help="job tables of the niche step, each in the output root of its jobs (default: none; the "
                         "step is then read from the Nextflow sessions)")
    ap.add_argument("--threshold", default="0.75", help="HVG threshold of the lightweight configuration")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.stage_jobs and not (args.stage_out and args.stage_since and args.stage_name):
        ap.error("--stage-jobs needs --stage-out, --stage-since and --stage-name")
    os.makedirs(args.out, exist_ok=True)
    checks = []

    def note(msg):
        checks.append(msg)
        print(msg)

    # ---------------------------------------------------------------- accounting dumps
    alloc = []
    for f in sorted(glob.glob(os.path.join(args.sacct, "alloc_*.psv"))):
        alloc += read_psv(f)
    batch = {}                                   # (job id, start) -> its batch step
    for f in sorted(glob.glob(os.path.join(args.sacct, "steps_*.psv"))):
        for r in read_psv(f):
            if r["JobID"].endswith(".batch"):
                batch[(r["JobID"][:-6], r["Start"])] = r

    def step_of(r):
        return batch.get((r["JobID"], r["Start"]), {})

    # ---------------------------------------------------------------- runs and drivers
    with open(os.path.join(args.cohort_logs, "submitted.tsv"), newline="") as fh:
        submitted = list(csv.DictReader(fh, delimiter="\t"))
    run_dir = {}                                 # label -> folder name on disk (never written out)
    config_of = {}
    driver_ids = defaultdict(list)
    for s in submitted:
        run = label(s["run"])
        run_dir[run] = s["run"]
        config_of[run] = label(s["config"])
        driver_ids[run].append(s["driver_jobid"])
    id_run = {j: run for run, ids in driver_ids.items() for j in ids}

    drivers = []
    for r in alloc:
        if r["JobID"] in id_run and r["JobName"].startswith(args.prefix + "nf_"):
            st = step_of(r)
            drivers.append({"jobid": r["JobID"], "run": id_run[r["JobID"]], "config": config_of[id_run[r["JobID"]]],
                            "leg": int(r["Restarts"] or 0), "state": r["State"].split()[0], "exit": r["ExitCode"],
                            "partition": r["Partition"], "wall_s": int(r["ElapsedRaw"] or 0),
                            "submit": r["Submit"], "start": r["Start"], "end": r["End"],
                            "totalcpu_s": parse_hms(st.get("TotalCPU", "")), "maxrss_gb": parse_mem_gb(st.get("MaxRSS", "")),
                            "kind": "never_started" if parse_dt(r["Start"]) is None else "leg"})
    drivers.sort(key=lambda d: (d["run"], d["submit"], d["leg"]))
    final_driver = {}
    for d in drivers:
        if d["kind"] == "leg" and d["state"] == "COMPLETED":
            final_driver[d["run"]] = d["jobid"]
            d["kind"] = "final_leg"

    # ---------------------------------------------------------------- tasks of the last Nextflow session
    trace = {}                                   # run -> {native id: trace row}
    for run, jid in final_driver.items():
        path = os.path.join(args.cohort_logs, run_dir[run], f"trace_{jid}.txt")
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        trace[run] = {r["native_id"]: r for r in rows if r["status"] in ("COMPLETED", "CACHED")}

    def fraction_of(workdir):
        """HVG fraction of an annotation or pathway task: the top_<fraction>_ table staged in its work directory."""
        hits = glob.glob(os.path.join(workdir, "top_*_selected_hvg_per_method.csv"))
        fr = {re.match(r"top_([0-9.]+)_", os.path.basename(h)).group(1) for h in hits}
        return fr.pop() if len(fr) == 1 else ""

    # ---------------------------------------------------------------- child jobs
    child_re = re.compile(r"^" + re.escape(args.prefix) + r"nf-(.+?)(?:_\(\d+\))?$")
    work_re = re.compile(r"/" + re.escape(args.work_root) + r"/([^/]+)/[0-9a-f]{2}/[0-9a-f]+$")
    jobs = []
    for r in alloc:
        m = child_re.match(r["JobName"])
        if not m:
            continue
        w = work_re.search(r["WorkDir"])
        if not w:
            note(f"child job {r['JobID']} ({m.group(1)}) outside {args.work_root}: left out")
            continue
        run = label(w.group(1))
        st = step_of(r)
        state = r["State"].split()[0]
        tr = trace.get(run, {}).get(r["JobID"])
        # the work directory as the trace of the session gives it
        frac = fraction_of(tr["workdir"]) if (m.group(1) in LIGHT_AT_THRESHOLD and tr is not None) else ""
        jobs.append({"jobid": r["JobID"], "run": run, "process": m.group(1), "state": state, "exit": r["ExitCode"],
                     "elapsed_s": int(r["ElapsedRaw"] or 0), "alloc_cpus": int(r["AllocCPUS"] or 0),
                     "req_cpus": int(r["ReqCPUS"] or 0), "req_mem_gb": parse_mem_gb(r["ReqMem"]),
                     "cputime_raw_s": int(r["CPUTimeRAW"] or 0), "totalcpu_s": parse_hms(st.get("TotalCPU", "")),
                     "maxrss_gb": parse_mem_gb(st.get("MaxRSS", "")) if st else None,
                     "submit": r["Submit"], "start": r["Start"], "end": r["End"], "partition": r["Partition"],
                     "in_final_session": tr is not None, "session_status": tr["status"] if tr else "",
                     "hvg_fraction": frac, "attempt_kind": "final",
                     "completed": state == "COMPLETED" and tr is not None,
                     "kept_s": int(r["ElapsedRaw"] or 0) if (state == "COMPLETED" and tr is not None) else 0})
    by_run = defaultdict(list)
    for j in jobs:
        by_run[j["run"]].append(j)
    for run in sorted(final_driver):
        ok_sacct = {j["jobid"] for j in by_run[run] if j["state"] == "COMPLETED"}
        ok_trace = set(trace[run])
        if ok_sacct != ok_trace:
            note(f"{run}: {len(ok_sacct - ok_trace)} completed jobs not in the last session, "
                 f"{len(ok_trace - ok_sacct)} session tasks without a completed job")
    note(f"children: {len(jobs)} jobs, {sum(j['completed'] for j in jobs)} tasks of the last sessions; "
         f"states {dict(sorted((s, sum(1 for j in jobs if j['state'] == s)) for s in {j['state'] for j in jobs}))}")
    cached = sum(1 for run in trace for r in trace[run].values() if r["status"] == "CACHED")
    note(f"tasks reused from an earlier leg (CACHED in the last session): {cached}")

    # ---------------------------------------------------------------- batch-effect step read from its job table
    since = parse_dt(args.stage_since) if args.stage_jobs else None
    stage_label = {}
    if args.stage_jobs:
        with open(args.stage_jobs, newline="") as fh:
            stage_label = {r["job_id"]: label(r["label"]) for r in csv.DictReader(fh, delimiter="\t")}
    stage_legs = defaultdict(list)
    for r in alloc:
        if not args.stage_jobs or r["JobName"] != args.stage_name:
            continue
        jid = r["JobID"].split("_")[0]
        if jid not in stage_label:
            note(f"stage job {r['JobID']} not in {args.stage_jobs}: left out")
            continue
        run = stage_label[jid]
        st = step_of(r)
        leg = {"jobid": r["JobID"], "run": run, "process": "batch_effect_evaluation", "state": r["State"].split()[0],
               "exit": r["ExitCode"], "elapsed_s": int(r["ElapsedRaw"] or 0), "alloc_cpus": int(r["AllocCPUS"] or 0),
               "req_cpus": int(r["ReqCPUS"] or 0), "req_mem_gb": parse_mem_gb(r["ReqMem"]),
               "cputime_raw_s": int(r["CPUTimeRAW"] or 0), "totalcpu_s": parse_hms(st.get("TotalCPU", "")),
               "maxrss_gb": parse_mem_gb(st.get("MaxRSS", "")) if st else None,
               "submit": r["Submit"], "start": r["Start"], "end": r["End"], "partition": r["Partition"],
               "in_final_session": False, "session_status": "", "hvg_fraction": "",
               "attempt_kind": "", "restarts": int(r["Restarts"] or 0), "completed": False, "kept_s": 0}
        stage_legs[run].append(leg)
    # a requeued leg carries the submit time of its requeue: the first submission of its job decides whether it
    # is counted
    for run, legs in stage_legs.items():
        first_submit = {}
        for l in legs:
            first_submit[l["jobid"]] = min(first_submit.get(l["jobid"], l["submit"]), l["submit"])
        for l in legs:
            l["attempt_kind"] = "final" if parse_dt(first_submit[l["jobid"]]) >= since else "earlier_pass"
    for run, legs in sorted(stage_legs.items()):
        legs.sort(key=lambda l: l["start"] or "9")
        cps = sorted(os.path.getmtime(p) for p in glob.glob(
            os.path.join(args.stage_out, run_dir[run], "checkpoints", "*_summary.csv")))
        first_done = credit_legs(legs, cps)
        n_cp = sum(l.get("checkpoints_written", 0) for l in legs)
        if n_cp != len(cps) or not first_done:
            note(f"{run}: batch-effect step, {len(cps)} checkpoints on disk, {n_cp} attributed to its legs, "
                 f"completed {first_done}")
        jobs += legs
        by_run[run] += legs

    # ---------------------------------------------------------------- niche step read from its job tables
    niche_legs = defaultdict(list)               # (run, process, task) -> its attempts
    niche_files = {}                             # (run, process, task) -> the files the task writes
    seen = set()
    for table in args.niche_jobs:
        root = os.path.dirname(os.path.abspath(table))
        with open(table, newline="") as fh:
            registry = {r["job_id"]: r for r in csv.DictReader(fh, delimiter="\t") if r["kind"] in NICHE_PROCESS}
        layers_of = {}                           # job id of an array of layer tasks -> its layers, by array index
        for jid, reg in registry.items():
            listing = os.path.join(root, reg["run"], "jobs", f"layers_{reg['submitted']}.txt")
            if reg["kind"] == "layers" and os.path.isfile(listing):
                with open(listing) as fh:
                    layers_of[jid] = [line.strip() for line in fh if line.strip()]
            elif reg["kind"] == "layers":
                note(f"niche job {jid} ({label(reg['run'])}): no {os.path.basename(listing)} beside its job script; "
                     f"its tasks are named by their array index and an attempt that did not complete counts nothing")
        for r in alloc:
            jid, _, index = r["JobID"].partition("_")
            attempt = (r["JobID"], r["Submit"], r["Start"], r["End"], r["State"])
            if jid not in registry or attempt in seen:
                continue
            seen.add(attempt)
            reg = registry[jid]
            run = label(reg["run"])
            process = NICHE_PROCESS[reg["kind"]]
            layer = layers_of[jid][int(index)] if jid in layers_of and index.isdigit() else None
            task = (layer or index) if reg["kind"] == "layers" else "pairwise"
            st = step_of(r)
            leg = {"jobid": r["JobID"], "run": run, "process": process, "task": task, "state": r["State"].split()[0],
                   "exit": r["ExitCode"], "elapsed_s": int(r["ElapsedRaw"] or 0), "alloc_cpus": int(r["AllocCPUS"] or 0),
                   "req_cpus": int(r["ReqCPUS"] or 0), "req_mem_gb": parse_mem_gb(r["ReqMem"]),
                   "cputime_raw_s": int(r["CPUTimeRAW"] or 0), "totalcpu_s": parse_hms(st.get("TotalCPU", "")),
                   "maxrss_gb": parse_mem_gb(st.get("MaxRSS", "")) if st else None,
                   "submit": r["Submit"], "start": r["Start"], "end": r["End"], "partition": r["Partition"],
                   "in_final_session": False, "session_status": "", "hvg_fraction": "",
                   "attempt_kind": "final", "restarts": int(r["Restarts"] or 0), "completed": False, "kept_s": 0}
            key = (run, process, task)
            niche_legs[key].append(leg)
            if layer is not None:
                niche_files[key] = (glob.glob(os.path.join(root, reg["run"], "checkpoints", layer, "*"))
                                    + glob.glob(os.path.join(root, reg["run"], f"*_niche_labels_{layer}_lambda*.csv")))
    for key, legs in sorted(niche_legs.items()):
        legs.sort(key=lambda l: l["start"] or "9")
        cps = sorted(os.path.getmtime(p) for p in niche_files.get(key, []))
        if not credit_legs(legs, cps):
            note(f"{key[0]}: niche step, task {key[2]} of {key[1]} has no completed attempt")
        jobs += legs
        by_run[key[0]] += legs
    if niche_legs:
        legs = [l for ll in niche_legs.values() for l in ll]
        note(f"niche step from its job tables: {len(niche_legs)} tasks of {len({k[0] for k in niche_legs})} runs in "
             f"{len(legs)} attempts; states "
             f"{dict(sorted((s, sum(1 for l in legs if l['state'] == s)) for s in {l['state'] for l in legs}))}")

    # ---------------------------------------------------------------- per-run metadata
    with open(args.datasets, newline="") as fh:
        meta = {label(r["run"]): dict(r, source="dataset_summary") for r in csv.DictReader(fh)}

    def meta_from_folder(run):
        """A run that the dataset summary does not list: cells, genes and FOVs from its run folder."""
        import json
        root = os.path.join(args.cohort, run_dir[run])
        with open(glob.glob(os.path.join(root, "norm", "*_metadata.csv"))[0], "rb") as fh:
            cells = sum(1 for _ in fh) - 1
        with open(glob.glob(os.path.join(root, "hvg", "*_none_hvg.csv"))[0], "rb") as fh:
            genes = sum(1 for _ in fh) - 1
        with open(os.path.join(root, "norm", "fov_info.json")) as fh:
            info = json.load(fh)
        return {"technology": info.get("technology", ""), "fov_source": info.get("fov_source", ""),
                "n_cells_after_qc": cells, "n_genes": genes, "n_fovs": info.get("n_fovs"), "source": "run_folder"}

    for run in final_driver:
        if run not in meta:
            meta[run] = meta_from_folder(run)

    # ---------------------------------------------------------------- aggregation
    def agg(jl):
        fin = [j for j in jl if j["attempt_kind"] == "final"]
        comp = [j for j in fin if j["completed"]]
        cpu_h = lambda j: j["alloc_cpus"] * j["kept_s"] / 3600
        used_h = lambda j: (j["totalcpu_s"] * j["kept_s"] / j["elapsed_s"] / 3600) if j["elapsed_s"] else 0.0
        d = {"n_attempts": len(fin),
             # the batch-effect step is one task of its run, whatever the number of legs it took; a niche task read
             # from a job table is one task, whatever the number of its attempts that enter the cost
             "n_completed": (min(len(comp), 1) if fin and fin[0]["process"] == "batch_effect_evaluation"
                             else len({j["task"] for j in comp if "task" in j}) + sum(1 for j in comp if "task" not in j)),
             "n_failed_oom": sum(1 for j in fin if j["state"] in ("FAILED", "OUT_OF_MEMORY")),
             "n_oom": sum(1 for j in fin if j["state"] == "OUT_OF_MEMORY"),
             "n_preempted": sum(1 for j in fin if j["state"] == "PREEMPTED"),
             "n_cancelled": sum(1 for j in fin if j["state"] == "CANCELLED"),
             "alloc_cpu_h_completed": sum(cpu_h(j) for j in comp),
             "alloc_cpu_h_all": sum(j["cputime_raw_s"] for j in fin) / 3600,
             "used_cpu_h_completed": sum(used_h(j) for j in comp),
             "used_cpu_h_all": sum(j["totalcpu_s"] for j in fin) / 3600,
             "wall_sum_h_completed": sum(j["kept_s"] for j in comp) / 3600,
             "wall_max_h_completed": max([j["kept_s"] for j in comp], default=0) / 3600,
             "wall_sum_h_all": sum(j["elapsed_s"] for j in fin) / 3600,
             "maxrss_gb_completed": max([j["maxrss_gb"] for j in comp if j["maxrss_gb"] is not None], default=None),
             "maxrss_gb_all": max([j["maxrss_gb"] for j in fin if j["maxrss_gb"] is not None], default=None),
             "alloc_cpus": ";".join(str(x) for x in sorted({j["alloc_cpus"] for j in fin if j["alloc_cpus"]})),
             "req_mem_gb": ";".join(f"{x:g}" for x in sorted({j["req_mem_gb"] for j in fin if j["req_mem_gb"]}))}
        d["cpu_efficiency_completed"] = (d["used_cpu_h_completed"] / d["alloc_cpu_h_completed"]
                                         if d["alloc_cpu_h_completed"] else None)
        return d

    per_run_proc, per_run, light, niche_step = [], [], [], []
    shares_alloc, shares_used = {}, {}
    for run in sorted(final_driver):
        jl = by_run[run]
        procs = defaultdict(list)
        for j in jl:
            procs[j["process"]].append(j)
        rows = []
        for p in sorted(procs, key=pkey):
            a = agg(procs[p])
            a.update({"run": run, "attempt_kind": "final", "driver": final_driver[run], "process": p})
            rows.append(a)
        tot_alloc = sum(a["alloc_cpu_h_completed"] for a in rows)
        tot_used = sum(a["used_cpu_h_completed"] for a in rows)
        for a in rows:
            a["share_alloc_completed"] = a["alloc_cpu_h_completed"] / tot_alloc if tot_alloc else None
            a["share_used_completed"] = a["used_cpu_h_completed"] / tot_used if tot_used else None
        per_run_proc += rows
        legs = [d for d in drivers if d["run"] == run and d["jobid"] == final_driver[run]]
        m = meta[run]
        top = max(rows, key=lambda a: a["alloc_cpu_h_completed"])
        topu = max(rows, key=lambda a: a["used_cpu_h_completed"])
        peak = max((a for a in rows if a["maxrss_gb_all"] is not None), key=lambda a: a["maxrss_gb_all"])
        peak_c = max((a for a in rows if a["maxrss_gb_completed"] is not None), key=lambda a: a["maxrss_gb_completed"])
        done = os.path.exists(os.path.join(args.cohort, run_dir[run], "BISTRO_report.html"))
        fin = [j for j in jl if j["attempt_kind"] == "final"]
        per_run.append({
            "run": run, "config": config_of[run], "attempt_kind": "final",
            "pipeline_status": "completed" if done else "failed",
            "platform": m["technology"], "fov_source": m["fov_source"], "cells": int(m["n_cells_after_qc"]),
            "cells_source": m["source"], "genes": int(m["n_genes"]), "fovs": int(m["n_fovs"]),
            "driver_jobid": final_driver[run], "driver_state": legs[-1]["state"], "driver_start": legs[0]["start"],
            "driver_end": legs[-1]["end"], "driver_wall_h": sum(d["wall_s"] for d in legs) / 3600,
            "driver_used_cpu_h": sum(d["totalcpu_s"] for d in legs) / 3600,
            "driver_maxrss_gb": max([d["maxrss_gb"] for d in legs if d["maxrss_gb"] is not None], default=None),
            "n_processes": len(rows), "n_tasks_completed": sum(a["n_completed"] for a in rows),
            "n_attempts_total": len(fin),
            "n_preempted": sum(1 for j in fin if j["state"] == "PREEMPTED"),
            "n_failed_oom": sum(1 for j in fin if j["state"] in ("FAILED", "OUT_OF_MEMORY")),
            "n_cancelled": sum(1 for j in fin if j["state"] == "CANCELLED"),
            "alloc_cpu_h_completed": tot_alloc, "alloc_cpu_h_all": sum(a["alloc_cpu_h_all"] for a in rows),
            "used_cpu_h_completed": tot_used, "used_cpu_h_all": sum(a["used_cpu_h_all"] for a in rows),
            "cpu_efficiency_completed": tot_used / tot_alloc if tot_alloc else None,
            "task_wall_sum_h_completed": sum(a["wall_sum_h_completed"] for a in rows),
            "top_process_alloc": top["process"], "top_share_alloc": top["share_alloc_completed"],
            "top_process_used": topu["process"], "top_share_used": topu["share_used_completed"],
            "peak_rss_gb": peak["maxrss_gb_all"], "peak_rss_process": peak["process"],
            "peak_rss_gb_completed": peak_c["maxrss_gb_completed"], "peak_rss_process_completed": peak_c["process"],
            "driver_legs": len(legs)})
        shares_alloc[run] = {a["process"]: a["share_alloc_completed"] for a in rows}
        shares_used[run] = {a["process"]: a["share_used_completed"] for a in rows}

        # the niche step of this run: its two processes together, the cores of a layer task, and the time from
        # the first start of an attempt to the last end of a completed one
        nj = [j for j in fin if j["process"] in NICHE]
        if nj:
            kept = [j for j in nj if j["completed"]]
            per_task = defaultdict(int)
            for j in kept:
                per_task[(j["process"], j.get("task", j["jobid"]))] += j["kept_s"]
            starts = [parse_dt(j["start"]) for j in nj if parse_dt(j["start"]) is not None]
            ends = [parse_dt(j["end"]) for j in kept if j["state"] == "COMPLETED" and parse_dt(j["end"]) is not None]
            na = sum(a["alloc_cpu_h_completed"] for a in rows if a["process"] in NICHE)
            cores = {p: ";".join(str(x) for x in sorted({j["alloc_cpus"] for j in nj if j["process"] == p and j["alloc_cpus"]}))
                     for p in NICHE}
            niche_step.append({
                "run": run, "platform": m["technology"], "cells": int(m["n_cells_after_qc"]), "genes": int(m["n_genes"]),
                "n_tasks_completed": sum(a["n_completed"] for a in rows if a["process"] in NICHE),
                "n_attempts": len(nj), "n_preempted": sum(1 for j in nj if j["state"] == "PREEMPTED"),
                "alloc_cpus_niche_identification": cores["niche_identification"],
                "alloc_cpus_niche_pairwise_ari": cores["niche_pairwise_ari"],
                "alloc_cpu_h_completed": na,
                "alloc_cpu_h_all": sum(a["alloc_cpu_h_all"] for a in rows if a["process"] in NICHE),
                "used_cpu_h_completed": sum(a["used_cpu_h_completed"] for a in rows if a["process"] in NICHE),
                "run_alloc_cpu_h_completed": tot_alloc, "share_alloc_completed": na / tot_alloc if tot_alloc else None,
                "task_wall_sum_h_completed": sum(per_task.values()) / 3600,
                "longest_task_h": max(per_task.values(), default=0) / 3600,
                "first_start": min(starts).isoformat() if starts else "", "last_end": max(ends).isoformat() if ends else "",
                "elapsed_h": (max(ends) - min(starts)).total_seconds() / 3600 if starts and ends else None,
                "maxrss_gb_completed": max([j["maxrss_gb"] for j in kept if j["maxrss_gb"] is not None], default=None)})

        # the lightweight configuration on this run: every step but the HVG benchmark and the niche step,
        # annotation and pathway analysis at the HVG threshold only (the task of that fraction; and, for
        # comparison, one fifth of the five fractions)
        la = lu = la5 = lu5 = longest = 0.0
        n_thr = 0
        for a in rows:
            p = a["process"]
            if p in LIGHT_SKIP:
                continue
            if p in LIGHT_AT_THRESHOLD:
                kept = [j for j in procs[p] if j["completed"] and j["hvg_fraction"] == args.threshold]
                n_thr += len(kept)
                la += sum(j["cputime_raw_s"] for j in kept) / 3600
                lu += sum(j["totalcpu_s"] for j in kept) / 3600
                longest = max([longest] + [j["elapsed_s"] / 3600 for j in kept])
                n_frac = len({j["hvg_fraction"] for j in procs[p] if j["completed"]})
                la5 += a["alloc_cpu_h_completed"] / n_frac
                lu5 += a["used_cpu_h_completed"] / n_frac
            else:
                la += a["alloc_cpu_h_completed"]
                lu += a["used_cpu_h_completed"]
                la5 += a["alloc_cpu_h_completed"]
                lu5 += a["used_cpu_h_completed"]
                longest = max(longest, a["wall_max_h_completed"])
        bench = next((a for a in rows if a["process"] == "hvg_benchmark"), None)
        peak_light = max((a for a in rows if a["process"] not in LIGHT_SKIP and a["maxrss_gb_completed"] is not None),
                         key=lambda a: a["maxrss_gb_completed"])
        light.append({"run": run, "platform": m["technology"], "cells": int(m["n_cells_after_qc"]), "genes": int(m["n_genes"]),
                      "full_alloc_cpu_h": tot_alloc, "full_used_cpu_h": tot_used,
                      "hvg_benchmark_alloc_cpu_h": bench["alloc_cpu_h_completed"] if bench else 0.0,
                      "hvg_benchmark_share": bench["share_alloc_completed"] if bench else 0.0,
                      "other_steps_alloc_cpu_h": tot_alloc - (bench["alloc_cpu_h_completed"] if bench else 0.0),
                      "light_alloc_cpu_h": la, "light_used_cpu_h": lu, "light_share_of_full": la / tot_alloc,
                      "light_tasks_at_threshold": n_thr, "light_longest_task_h": longest,
                      "light_alloc_cpu_h_one_fifth": la5, "light_used_cpu_h_one_fifth": lu5,
                      "light_share_of_full_one_fifth": la5 / tot_alloc,
                      "light_peak_rss_gb": peak_light["maxrss_gb_completed"], "light_peak_rss_process": peak_light["process"],
                      "normalizations_alloc_cpu_h": sum(a["alloc_cpu_h_completed"] for a in rows if a["process"] in NORMALIZATIONS),
                      "normalizations_share": sum(a["alloc_cpu_h_completed"] for a in rows if a["process"] in NORMALIZATIONS) / tot_alloc})

    # ---------------------------------------------------------------- cross-run shares, scaling, memory
    public = [p["run"] for p in per_run if p["pipeline_status"] == "completed" and p["run"] != TMA]
    all_procs = sorted({a["process"] for a in per_run_proc}, key=pkey)
    share_rows = []
    for p in all_procs:
        va = [shares_alloc[r][p] for r in public if shares_alloc[r].get(p) is not None]
        vu = [shares_used[r][p] for r in public if shares_used[r].get(p) is not None]
        share_rows.append({"process": p, "n_runs": len(va),
                           "median_share_alloc": statistics.median(va) if va else None,
                           "min_share_alloc": min(va) if va else None, "max_share_alloc": max(va) if va else None,
                           "median_share_used": statistics.median(vu) if vu else None,
                           "min_share_used": min(vu) if vu else None, "max_share_used": max(vu) if vu else None,
                           "tma_share_alloc": shares_alloc.get(TMA, {}).get(p),
                           "tma_share_used": shares_used.get(TMA, {}).get(p)})
    prmap = {p["run"]: p for p in per_run}
    subsets = {"completed_public": public,
               "cosmx_completed_public": [r for r in public if prmap[r]["platform"] == "CosMx"],
               "xenium_completed_public": [r for r in public if prmap[r]["platform"] == "Xenium"],
               "merscope_completed_public": [r for r in public if prmap[r]["platform"] == "MERSCOPE"],
               "completed_incl_tma": public + ([TMA] if TMA in prmap else [])}
    scaling = []
    for name, rs in subsets.items():
        for metric in ("alloc_cpu_h_completed", "used_cpu_h_completed", "driver_wall_h"):
            fit = ols_loglog([prmap[r]["cells"] for r in rs], [prmap[r][metric] for r in rs])
            fit.update({"subset": name, "y": metric, "x": "cells"})
            scaling.append(fit)
        for metric in ("alloc_cpu_h_completed", "used_cpu_h_completed"):
            fit = ols_loglog([prmap[r]["cells"] * prmap[r]["genes"] for r in rs], [prmap[r][metric] for r in rs])
            fit.update({"subset": name, "y": metric, "x": "cells_x_genes"})
            scaling.append(fit)
    headroom = []
    fin_jobs = [j for j in jobs if j["attempt_kind"] == "final"]
    for p in all_procs:
        jl = [j for j in fin_jobs if j["process"] == p and j["maxrss_gb"] is not None and j["req_mem_gb"]]
        if not jl:
            continue
        jmax = max(jl, key=lambda j: j["maxrss_gb"])
        jratio = max(jl, key=lambda j: j["maxrss_gb"] / j["req_mem_gb"])
        comp = [j["maxrss_gb"] for j in jl if j["completed"]]
        headroom.append({"process": p, "n_jobs": len(jl),
                         "req_mem_gb_values": ";".join(f"{x:g}" for x in sorted({j["req_mem_gb"] for j in jl})),
                         "max_maxrss_gb": jmax["maxrss_gb"], "max_maxrss_run": jmax["run"],
                         "max_maxrss_req_gb": jmax["req_mem_gb"], "max_maxrss_state": jmax["state"],
                         "max_ratio": jratio["maxrss_gb"] / jratio["req_mem_gb"], "max_ratio_run": jratio["run"],
                         "max_ratio_maxrss_gb": jratio["maxrss_gb"], "max_ratio_req_gb": jratio["req_mem_gb"],
                         "max_ratio_state": jratio["state"],
                         "n_oom": sum(1 for j in fin_jobs if j["process"] == p and j["state"] == "OUT_OF_MEMORY"),
                         "max_maxrss_gb_completed": max(comp) if comp else None,
                         "median_maxrss_gb_completed": statistics.median(comp) if comp else None})

    # ---------------------------------------------------------------- tables
    def wcsv(name, rows, fields=None):
        fields = fields or list(rows[0].keys())
        with open(os.path.join(args.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in r.items()})

    job_fields = ["jobid", "run", "process", "state", "exit", "elapsed_s", "kept_s", "alloc_cpus", "req_cpus", "req_mem_gb",
                  "cputime_raw_s", "totalcpu_s", "maxrss_gb", "submit", "start", "end", "partition", "attempt_kind",
                  "completed", "in_final_session", "session_status", "hvg_fraction"]
    wcsv("jobs.csv", jobs, job_fields)
    wcsv("tasks.csv", [j for j in jobs if j["completed"]], job_fields)
    wcsv("drivers.csv", drivers)
    wcsv("per_run_process.csv", per_run_proc,
         ["run", "attempt_kind", "driver", "process", "n_attempts", "n_completed", "n_failed_oom", "n_oom", "n_preempted",
          "n_cancelled", "alloc_cpus", "req_mem_gb", "alloc_cpu_h_completed", "alloc_cpu_h_all", "used_cpu_h_completed",
          "used_cpu_h_all", "cpu_efficiency_completed", "wall_sum_h_completed", "wall_max_h_completed", "wall_sum_h_all",
          "maxrss_gb_completed", "maxrss_gb_all", "share_alloc_completed", "share_used_completed"])
    wcsv("per_run.csv", per_run)
    wcsv("process_shares.csv", share_rows)
    wcsv("scaling.csv", scaling, ["subset", "x", "y", "n", "slope", "slope_se", "intercept", "r2"])
    wcsv("memory_headroom.csv", headroom)
    wcsv("lightweight.csv", light)
    if niche_step:
        wcsv("niche_step.csv", niche_step)
    note(f"runs: {len(per_run)} ({sum(1 for p in per_run if p['pipeline_status'] == 'completed')} completed); "
         f"benchmark slides: {len(public)}")
    for p in sorted(per_run, key=lambda p: -p["cells"]):
        note(f"{p['run']:30s} {p['platform']:8s} cells={p['cells']:7d} genes={p['genes']:5d} fovs={p['fovs']:5d} "
             f"tasks={p['n_tasks_completed']:3d}/{p['n_attempts_total']:3d} alloc={p['alloc_cpu_h_completed']:8.1f} "
             f"used={p['used_cpu_h_completed']:8.1f} top={p['top_process_alloc']} ({100 * p['top_share_alloc']:.0f}%) "
             f"peak={p['peak_rss_gb']:.0f} GB ({p['peak_rss_process']})")
    with open(os.path.join(args.out, "checks.txt"), "w") as fh:
        fh.write("\n".join(checks) + "\n")


if __name__ == "__main__":
    main()
