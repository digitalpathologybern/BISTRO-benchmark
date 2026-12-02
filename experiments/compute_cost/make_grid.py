#!/usr/bin/env python
"""
Write one Nextflow config per run of the computational cost experiment, from the slide-12
config of a BISTRO checkout, plus the plan table (grid.csv) that launch_grid.sh follows.

Series: blocks of 392, 196, 98, 49, 25, 12, 6 and 3 consecutive FOVs (fields of view) of
CosMx-Colon-18k-12, int(392 / 2**k + 0.5) for k = 0 to 7; gene panels of 300, 1,000, 5,000
and all genes.

- Profile ``full`` (the settings of the study): seed 1 (``--seed-full``), the four panels
  (PANELS_A, so that the exponent in panel size rests on four panels), every level except
  the 392-FOV all-genes point. That point is the run of the whole slide with the trace
  enabled (the whole-slide run): it is launched apart, is not generated here and is recorded
  in the plan with ``--whole-slide-dir``.
- Profile ``diagnose`` (the lightweight configuration): seed 1 (``--seeds-diagnose``, comma
  separated; a second seed gives replicates), the four panels (PANELS_B), the eight levels.
  Only the seeds given are in the plan.

Each config is the slide-12 config of the checkout with only these changes: ``workDir``,
``zarrFile`` (the subsampled store, or the original store for the 392-FOV all-genes
points), ``datasetName`` (suffixed with the run id), ``output_folder_path`` (the run
folder), ``restore_published = false`` (every task computes), and a trace, report and
timeline block written into the run folder with ``raw = true`` so that the per-task
fields are machine readable. The process resource blocks are left untouched and the
script checks that they are byte-identical to the template's.

The plan orders the runs of each profile in waves of L runs (L = the lanes the launcher
runs at once, 8 for diagnose and 4 for full) balanced by the estimated peak disk of the
runs, so that the runs that are alive at the same time never add up to more than a wave.

Relaunch plan after a failure: with ``--job-states auto`` the latest driver
of every run recorded in the launch record (``launch/submitted.tsv``) is looked up in the
scheduler's accounting (sacct). A run whose driver is pending, running or completed gets
``launch = no`` (its note names the driver and its state); a run whose driver failed, was
cancelled, timed out or was lost gets ``launch = yes`` with the note "launch again"; a run
never submitted stays ``launch = yes``. The waves and lanes are then planned over the
``launch = yes`` runs only, with ``--lanes-relaunch-diagnose`` (4) and
``--lanes-relaunch-full`` (2) lanes, so that the lanes already running stay within the
disk budget, and the same rows are also written to ``grid_relaunch.csv``, the plan that
``launch_grid.sh --grid`` takes. ``--clear-run-dirs`` empties the run folder of every run
that is launched again (the outputs of the failed attempt would otherwise mix with the new
one); the folder itself stays, and what was deleted is printed. The configs and run.json
files of the runs that are not launched again are left untouched. ``cells_est`` always
comes from the current manifest, so a regenerated store is reflected in the plan.

Usage:

    python make_grid.py --checkout /path/to/BISTRO --root ROOT [--inputs ROOT/inputs]
        [--out ROOT/configs] [--lanes-diagnose 8] [--lanes-full 4] [--whole-slide-dir DIR]
        [--seeds-diagnose 1] [--seed-full 1]
        [--job-states auto [--submitted ROOT/launch/submitted.tsv] [--relaunch-out ROOT/configs/grid_relaunch.csv]
         [--lanes-relaunch-diagnose 4] [--lanes-relaunch-full 2] [--clear-run-dirs]]

--root is the root of the experiment outputs; it defaults to <BISTRO_OUTPUT_ROOT>/compute_cost
when that environment variable is set (env.example.sh).
"""

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys

# Root of the experiment outputs when --root is not given: <BISTRO_OUTPUT_ROOT>/compute_cost, or None.
DEFAULT_ROOT = (os.path.join(os.environ["BISTRO_OUTPUT_ROOT"], "compute_cost")
                if os.environ.get("BISTRO_OUTPUT_ROOT") else None)
TEMPLATE_REL = os.path.join("sample_configs", "cosmx-crc-18k-12.config")
SLIDE_FOV = 392
SLIDE_CELLS = 730807
SLIDE_GENES = 7122
LEVELS = [int(SLIDE_FOV / 2 ** k + 0.5) for k in range(8)]       # 392 ... 3
PANELS_A = ["300", "1000", "5000", "all"]
PANELS_B = ["300", "1000", "5000", "all"]
TRACE_FIELDS = ("task_id,hash,native_id,process,tag,name,status,exit,attempt,submit,start,complete,"
                "duration,realtime,%cpu,cpus,memory,peak_rss,peak_vmem,rchar,wchar,workdir")

# Disk calibration, measured on completed benchmark runs. CosMx-Colon-18k-11
# (682,290 cells x 9,655 genes = 6.59e9 values, 378 FOVs): published norm/ 357 GB, work/
# 612 GB, evaluation/batch_effect 147 GB. CosMx-NormalPancreas-18k (48,416 cells x 9,317
# genes, 18 FOVs): norm/ 24 GB, work/ 26 GB, evaluation/batch_effect 2.3 GB. The
# batch-effect folder holds the pickled statsmodels fits of every layer (twice: the models
# file and the per-layer checkpoints); solving the two runs gives about 39 KB per cell plus
# 466 bytes per cell x FOV (the dense FOV design matrices), which predicts 11 GB for the
# Xenium 300-plex slide S1R1 (161,005 cells, 91 FOVs; measured 11 GB). The diagnose
# profile writes the same normalized matrices but a smaller work directory (no HVG
# benchmark tasks, one annotation fraction), taken as norm plus one copy.
BYTES_PER_VALUE_NORM = 357e9 / 6.59e9        # about 54 bytes per cell x gene value
BYTES_PER_VALUE_WORK_FULL = 612e9 / 6.59e9   # about 93
BYTES_PER_CELL_MODELS = 39110.0              # per cell
BYTES_PER_CELL_FOV_MODELS = 466.0            # per cell x FOV

# Cost guesses for the plan only (CPU hours): a power of the number of cells anchored on
# about 1,400 CPU h for the whole slide in the full configuration, and for the lightweight
# configuration cells^0.93 x genes^0.65 anchored on 191 CPU h for the whole slide.
def est_cpu_h(profile, cells, genes):
    if profile == "full":
        return 1400.0 * (cells / SLIDE_CELLS) ** 0.55
    return 191.0 * (cells / SLIDE_CELLS) ** 0.93 * (genes / SLIDE_GENES) ** 0.65


def est_disk_peak_gb(profile, cells, genes):
    values = cells * genes
    if profile == "full":
        return values * (BYTES_PER_VALUE_NORM + BYTES_PER_VALUE_WORK_FULL) / 1e9
    return values * 2 * BYTES_PER_VALUE_NORM / 1e9


def est_kept_models_gb(cells, n_fov):
    return cells * (BYTES_PER_CELL_MODELS + n_fov * BYTES_PER_CELL_FOV_MODELS) / 1e9


def run_id_of(level, panel, seed):
    return f"fov{level}_g{panel}_s{seed}"


# SLURM job states (sacct): a driver in a live or completed state is never launched again;
# one in a terminal failure state is. Anything else is treated as live (and reported) so that
# an unknown state never causes a double launch.
LIVE_STATES = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "REQUEUED", "REQUEUE_HOLD",
               "REQUEUE_FED", "RESIZING", "RESV_DEL_HOLD", "SIGNALING", "STAGE_OUT", "STOPPED", "SPECIAL_EXIT"}
DONE_STATES = {"COMPLETED"}
RELAUNCH_STATES = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL",
                   "DEADLINE", "REVOKED"}


def read_submitted(path):
    """The latest recorded driver of every (profile, run_id) in launch/submitted.tsv."""
    latest = {}
    if not os.path.isfile(path):
        return latest
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            latest[(r["profile"], r["run_id"])] = r        # the last line of a run wins
    return latest


def job_states_sacct(job_ids):
    """{job id: state} from sacct; 'CANCELLED by 123' becomes CANCELLED."""
    if not job_ids:
        return {}
    out = subprocess.run(["sacct", "-j", ",".join(sorted(job_ids)), "-X", "-n", "-P", "-o", "JobID,State"],
                         capture_output=True, text=True, check=True).stdout
    states = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 2 and parts[0]:
            states[parts[0]] = parts[1].split()[0] if parts[1].strip() else "UNKNOWN"
    return states


def job_states_file(path):
    """{job id: state} from a file with one 'jobid state' per line (a saved squeue or sacct listing)."""
    states = {}
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                states[parts[0]] = parts[1].upper()
    return states


def clear_run_dir(run_dir):
    """Delete everything inside a run folder (the folder itself stays). Returns the names deleted."""
    if not os.path.isdir(run_dir):
        return []
    deleted = []
    for name in sorted(os.listdir(run_dir)):
        p = os.path.join(run_dir, name)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
            deleted.append(name + "/")
        else:
            os.remove(p)
            deleted.append(name)
    return deleted


def read_manifest(inputs_dir):
    """Actual cells and genes per store from subsamples.csv, if the stores exist already."""
    path = os.path.join(inputs_dir, "subsamples.csv")
    if not os.path.isfile(path):
        return {}
    with open(path, newline="") as fh:
        return {r["run_id"]: r for r in csv.DictReader(fh)}


def sub_once(text, pattern, repl, what):
    new, n = re.subn(pattern, repl, text, flags=re.M)
    if n != 1:
        sys.exit(f"template: expected exactly one line for {what}, found {n}")
    return new


def process_block(text):
    m = re.search(r"^process \{.*?^\}", text, flags=re.M | re.S)
    return m.group(0) if m else None


def make_config(template, run):
    rd = run["run_dir"]
    t = template
    t = sub_once(t, r"^(workDir\s*=\s*)'[^']*'", lambda m: f"{m.group(1)}'{rd}work/'", "workDir")
    t = sub_once(t, r"^(\s*zarrFile\s*=\s*)'[^']*'", lambda m: f"{m.group(1)}'{run['zarr']}'", "zarrFile")
    t = sub_once(t, r"^(\s*datasetName\s*=\s*)'([^']*)'",
                 lambda m: f"{m.group(1)}'{m.group(2)}_{run['run_id']}'", "datasetName")
    t = sub_once(t, r"^(\s*output_folder_path\s*=\s*)'[^']*'", lambda m: f"{m.group(1)}'{rd}'", "output_folder_path")
    if re.search(r"^\s*restore_published\s*=", t, flags=re.M):
        t = sub_once(t, r"^(\s*restore_published\s*=\s*)\S+", lambda m: f"{m.group(1)}false", "restore_published")
    else:
        t = sub_once(t, r"^(\s*output_folder_path\s*=\s*'[^']*'[^\n]*)$",
                     lambda m: m.group(1) + "\n\n    // Computational cost experiment: every task computes, nothing is restored\n"
                                            "    restore_published   = false",
                     "output_folder_path (insertion point)")
    t = t.rstrip("\n") + f"""

// ============================================================================
// COMPUTATIONAL COST EXPERIMENT (BISTRO-benchmark, experiments/compute_cost)
// Run {run['run_id']}, profile {run['profile']}: {run['level']} FOVs, {run['genes_label']} genes, seed {run['seed']}.
// Per-task trace, report and timeline in the run folder; raw = true keeps the trace
// fields machine readable (milliseconds, bytes, epoch milliseconds).
// ============================================================================
trace {{
    enabled   = true
    overwrite = true
    raw       = true
    file      = "{rd}trace.txt"
    fields    = '{TRACE_FIELDS}'
}}
report   {{ enabled = true; overwrite = true; file = "{rd}nextflow_report.html" }}
timeline {{ enabled = true; overwrite = true; file = "{rd}timeline.html" }}
"""
    return t


def plan_waves(runs, lanes):
    """Order the runs in waves of ``lanes`` runs with balanced estimated peak disk.
    Greedy: runs sorted by size descending go to the wave with the smallest sum that still
    has room; inside a wave the order snakes so that lane totals stay balanced too."""
    n_waves = max(1, math.ceil(len(runs) / lanes))
    waves = [[] for _ in range(n_waves)]
    sums = [0.0] * n_waves
    # every wave but the last holds exactly ``lanes`` runs, so that the short wave comes last
    cap = [lanes] * (n_waves - 1) + [len(runs) - lanes * (n_waves - 1)]
    for r in sorted(runs, key=lambda r: -r["est_disk_peak_gb"]):
        open_waves = [i for i in range(n_waves) if len(waves[i]) < cap[i]]
        i = min(open_waves, key=lambda i: sums[i])
        waves[i].append(r)
        sums[i] += r["est_disk_peak_gb"]
    ordered = []
    for w, wave in enumerate(waves):
        wave.sort(key=lambda r: -r["est_disk_peak_gb"])
        if w % 2 == 1:
            wave.reverse()
        for lane, r in enumerate(wave):
            r["wave"] = w
            r["lane"] = lane
            ordered.append(r)
    return ordered, sums


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", required=True, help="BISTRO checkout whose sample_configs/cosmx-crc-18k-12.config is the template")
    ap.add_argument("--template", default=None, help="template config (default <checkout>/sample_configs/cosmx-crc-18k-12.config)")
    ap.add_argument("--root", default=DEFAULT_ROOT, required=DEFAULT_ROOT is None,
                    help="root of the experiment outputs (default <BISTRO_OUTPUT_ROOT>/compute_cost)")
    ap.add_argument("--inputs", default=None, help="folder of the subsampled stores (default <root>/inputs)")
    ap.add_argument("--out", default=None, help="where the configs and grid.csv are written (default <root>/configs)")
    ap.add_argument("--lanes-diagnose", type=int, default=8)
    ap.add_argument("--lanes-full", type=int, default=4)
    ap.add_argument("--whole-slide-dir", default=None,
                    help="run folder of the whole-slide run (the 392-FOV all-genes point of the full profile), recorded in grid.csv")
    ap.add_argument("--seeds-diagnose", default="1",
                    help="seeds of the diagnose runs, comma separated (default 1; a further seed adds replicates)")
    ap.add_argument("--seed-full", type=int, default=1)
    ap.add_argument("--job-states", default="none",
                    help="none: the first plan, every run launch = yes; auto: the latest driver of every run in the launch "
                         "record is looked up with sacct and only runs whose driver failed, was cancelled or was never "
                         "submitted keep launch = yes; <file>: the same from a file with one 'jobid state' per line")
    ap.add_argument("--submitted", default=None, help="launch record of launch_grid.sh (default <root>/launch/submitted.tsv)")
    ap.add_argument("--relaunch-out", default=None, help="with --job-states: the plan of the launch = yes runs alone (default <out>/grid_relaunch.csv)")
    ap.add_argument("--lanes-relaunch-diagnose", type=int, default=4, help="lanes of the relaunch plan, diagnose profile")
    ap.add_argument("--lanes-relaunch-full", type=int, default=2, help="lanes of the relaunch plan, full profile")
    ap.add_argument("--clear-run-dirs", action="store_true",
                    help="with --job-states: empty the run folder of every run that is launched again after a failed or cancelled driver")
    args = ap.parse_args()
    relaunch = args.job_states != "none"

    root = args.root.rstrip("/")
    inputs = (args.inputs or os.path.join(root, "inputs")).rstrip("/")
    out = (args.out or os.path.join(root, "configs")).rstrip("/")
    template_path = args.template or os.path.join(args.checkout, TEMPLATE_REL)
    if not os.path.isfile(template_path):
        sys.exit(f"no template config at {template_path}")
    with open(template_path) as fh:
        template = fh.read()
    m = re.search(r"^\s*zarrFile\s*=\s*'([^']*)'", template, flags=re.M)
    original_zarr = m.group(1) if m else None
    if not original_zarr:
        sys.exit("template has no zarrFile line")
    template_process = process_block(template)
    manifest = read_manifest(inputs)
    os.makedirs(out, exist_ok=True)

    def cells_genes(level, panel, rid):
        if rid in manifest:
            return int(manifest[rid]["n_cells"]), int(manifest[rid]["n_genes"]), "manifest"
        cells = int(round(SLIDE_CELLS * level / SLIDE_FOV))
        genes = SLIDE_GENES if panel == "all" else int(panel)
        return cells, genes, "estimate"

    runs = []
    seeds_b = [int(s) for s in args.seeds_diagnose.split(",") if s.strip()]
    for profile, seeds, panels in (("diagnose", seeds_b, PANELS_B), ("full", [args.seed_full], PANELS_A)):
        for seed in seeds:
            for level in LEVELS:
                for panel in panels:
                    rid = run_id_of(level, panel, seed)
                    is_whole_slide = (profile == "full" and level == SLIDE_FOV and panel == "all")
                    original = (level == SLIDE_FOV and panel == "all")
                    zarr = original_zarr if original else os.path.join(inputs, rid + ".zarr")
                    cells, genes, src = cells_genes(level, panel, rid)
                    run = {
                        "profile": profile, "run_id": rid, "level": level, "genes_panel": panel,
                        "genes_label": ("all " + str(SLIDE_GENES) if panel == "all" else panel),
                        "seed": seed, "launch": "no" if is_whole_slide else "yes",
                        "zarr": zarr, "cells_est": cells, "genes_est": genes, "size_source": src,
                        "run_dir": (args.whole_slide_dir.rstrip("/") + "/" if (is_whole_slide and args.whole_slide_dir)
                                    else f"{root}/{profile}/{rid}/"),
                        "config": "" if is_whole_slide else os.path.join(out, f"{profile}_{rid}.config"),
                        "run_json": "" if is_whole_slide else os.path.join(out, f"{profile}_{rid}.run.json"),
                        "provenance": os.path.join(inputs, rid + ".provenance.json"),
                        "est_cpu_h": round(est_cpu_h(profile, cells, genes), 1),
                        "est_disk_peak_gb": round(est_disk_peak_gb(profile, cells, genes), 1),
                        "est_kept_models_gb": round(est_kept_models_gb(cells, level), 2),
                        "note": "whole-slide run with the trace enabled; not launched by launch_grid.sh" if is_whole_slide else "",
                    }
                    runs.append(run)

    # ---- relaunch mode: the state of every run's latest driver decides its launch flag ----
    state_counts = {}
    cleared = {}
    if relaunch:
        submitted_path = args.submitted or os.path.join(root, "launch", "submitted.tsv")
        latest = read_submitted(submitted_path)
        if not latest:
            sys.exit(f"--job-states given but no launch record at {submitted_path}")
        ids = {d["driver_jobid"] for d in latest.values()}
        states = job_states_sacct(ids) if args.job_states == "auto" else job_states_file(args.job_states)
        for r in runs:
            if r["launch"] == "no":
                continue                                    # the whole-slide run
            d = latest.get((r["profile"], r["run_id"]))
            if d is None:
                r["note"] = "never submitted"
                state_counts["never submitted"] = state_counts.get("never submitted", 0) + 1
                continue
            st = states.get(d["driver_jobid"], "UNKNOWN")
            state_counts[st] = state_counts.get(st, 0) + 1
            if st in RELAUNCH_STATES:
                r["note"] = f"launch again: driver {d['driver_jobid']} {st}"
                r["relaunch"] = True
                if args.clear_run_dirs:
                    deleted = clear_run_dir(r["run_dir"])
                    cleared[f"{r['profile']}/{r['run_id']}"] = deleted
                    r["note"] += f"; run folder cleared ({len(deleted)} entries)" if deleted else "; run folder already empty"
            elif st in LIVE_STATES or st in DONE_STATES:
                r["launch"] = "no"
                r["note"] = f"driver {d['driver_jobid']} {st}; not launched again"
            else:
                r["launch"] = "no"
                r["note"] = f"driver {d['driver_jobid']} state {st} not recognized; not launched again (check by hand)"
        lanes_d, lanes_f = args.lanes_relaunch_diagnose, args.lanes_relaunch_full
    else:
        lanes_d, lanes_f = args.lanes_diagnose, args.lanes_full

    ordered = []
    summary = []
    for profile, lanes in (("diagnose", lanes_d), ("full", lanes_f)):
        prof_runs = [r for r in runs if r["profile"] == profile and r["launch"] == "yes"]
        if not prof_runs:
            summary.append({"profile": profile, "runs": 0, "lanes": lanes, "waves": 0, "est_cpu_h_total": 0,
                            "est_disk_peak_gb_largest_wave": 0, "est_disk_peak_gb_largest_run": 0, "est_kept_models_gb_total": 0})
            continue
        ordered_p, sums = plan_waves(prof_runs, lanes)
        ordered += ordered_p
        summary.append({
            "profile": profile, "runs": len(prof_runs), "lanes": lanes, "waves": len(sums),
            "est_cpu_h_total": round(sum(r["est_cpu_h"] for r in prof_runs)),
            "est_disk_peak_gb_largest_wave": round(max(sums)),
            "est_disk_peak_gb_largest_run": round(max(r["est_disk_peak_gb"] for r in prof_runs)),
            "est_kept_models_gb_total": round(sum(r["est_kept_models_gb"] for r in prof_runs)),
        })
    for r in runs:
        if r["launch"] == "no":
            r["wave"] = ""
            r["lane"] = ""
            ordered.append(r)

    # configs and run.json files
    for r in ordered:
        if r["launch"] != "yes":
            continue
        cfg = make_config(template, r)
        if process_block(cfg) != template_process:
            sys.exit(f"{r['run_id']}: the process block changed; refusing to write")
        with open(r["config"], "w") as fh:
            fh.write(cfg)
        with open(r["run_json"], "w") as fh:
            json.dump({k: r[k] for k in r}, fh, indent=1)

    fields = ["profile", "run_id", "level", "genes_panel", "seed", "launch", "wave", "lane", "zarr", "config",
              "run_json", "run_dir", "provenance", "cells_est", "genes_est", "size_source", "est_cpu_h",
              "est_disk_peak_gb", "est_kept_models_gb", "note"]
    for r in ordered:
        for k in fields:
            if "," in str(r[k]):
                sys.exit(f"field {k} of {r['run_id']} contains a comma; grid.csv must stay comma free")
    grid_path = os.path.join(out, "grid.csv")
    with open(grid_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in ordered:
            w.writerow(r)
    relaunch_path = None
    if relaunch:
        relaunch_path = args.relaunch_out or os.path.join(out, "grid_relaunch.csv")
        with open(relaunch_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in ordered:
                if r["launch"] == "yes":
                    w.writerow(r)
    with open(os.path.join(out, "grid_summary.json"), "w") as fh:
        json.dump({"template": template_path, "checkout": args.checkout, "root": root, "inputs": inputs,
                   "levels": LEVELS, "panels_full": PANELS_A, "panels_diagnose": PANELS_B,
                   "seeds_diagnose": seeds_b, "seed_full": args.seed_full, "profiles": summary,
                   "mode": ("relaunch" if relaunch else "first plan"),
                   "job_states": (args.job_states if relaunch else None),
                   "driver_states": (state_counts if relaunch else None),
                   "relaunch_plan": relaunch_path,
                   "run_dirs_cleared": (cleared if relaunch else None),
                   "calibration": {"bytes_per_value_norm": BYTES_PER_VALUE_NORM,
                                   "bytes_per_value_work_full": BYTES_PER_VALUE_WORK_FULL,
                                   "bytes_per_cell_models": BYTES_PER_CELL_MODELS,
                                   "bytes_per_cell_fov_models": BYTES_PER_CELL_FOV_MODELS,
                                   "measured_on": "CosMx-Colon-18k-11 and CosMx-NormalPancreas-18k"}}, fh, indent=1)

    n_cfg = sum(1 for r in ordered if r["launch"] == "yes")
    print(f"template : {template_path}")
    print(f"inputs   : {inputs} ({'manifest found, actual cells and genes used' if manifest else 'no manifest yet, cells estimated as 730,807 x level / 392'})")
    print(f"configs  : {n_cfg} written under {out}; plan {grid_path}")
    if relaunch:
        print(f"relaunch : driver states {state_counts}; plan of the launch = yes runs {relaunch_path}")
        for rid, deleted in cleared.items():
            print(f"  cleared {rid}: {' '.join(deleted) if deleted else 'already empty'}")
    for s in summary:
        print(f"  {s['profile']:9s} {s['runs']:3d} runs in {s['waves']} waves of {s['lanes']} lanes; "
              f"est. {s['est_cpu_h_total']:,} CPU h; est. peak disk of the largest wave {s['est_disk_peak_gb_largest_wave']:,} GB "
              f"(largest run {s['est_disk_peak_gb_largest_run']:,} GB); kept batch-effect pickles {s['est_kept_models_gb_total']:,} GB")
    for r in ordered:
        if r["launch"] == "no":
            print(f"  not launched: {r['profile']} {r['run_id']} ({r['note']})")


if __name__ == "__main__":
    main()
