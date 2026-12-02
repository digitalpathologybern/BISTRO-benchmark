#!/usr/bin/env python
"""
Run the batch-effect stage of BISTRO on one run folder, read-only, with every
output written elsewhere.

The stage is bin/evaluation/batch_effect.py of a BISTRO checkout. This script
builds the command of the Nextflow process batch_effect_evaluation
(run_BISTRO.nf) from the run's dataset config and executes it, with three
differences that keep the run folder untouched:

  --output_dir      <out>/<run>              (Nextflow: the task directory,
                                              published to <run folder>/evaluation/batch_effect)
  --checkpoint_dir  <out>/<run>/checkpoints  (Nextflow: <run folder>/evaluation/batch_effect/checkpoints)
  --metadata        <run folder>/norm/*_metadata.csv, the published file of
                    assignFOV (Nextflow stages the same file into the task)

Everything else is the process's command: --zarr, --technology,
--tissue_annotation, --dataset_name, --pixel_size, --he_alignment, --vc_column,
--fixed_effect_column and --fov_order (fovOrderPath, or --fov-order here) from
the config, --nextflow_output the run folder,
--n_jobs the CPUs of the task, --ci_scheme cluster, --use_log, with
PYTHONPATH=<checkout>/utils and one BLAS thread exported before the call.
--n_boot_ci defaults to the config's value (200 in the benchmark configs);
0 is the preview mode without intervals. A fovOrderPath written with
${projectDir}, Nextflow's name for the folder of run_BISTRO.nf, is read with
the checkout of --bistro in its place.

    python run_stage.py --run CosMx-NormalPancreas-18k --bistro <checkout> \
        --out <output root> --root <cohort output root> [--n-boot-ci 0]

The bootstrap of the stage is seeded in the stage itself (draw b uses seed
42 + b); this script draws nothing.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

CONFIG_KEYS = ("zarrFile", "tissueAnnotation", "heAlignmentPath", "pixelSize",
               "datasetName", "technology", "output_folder_path", "outputNorm",
               "outputEval", "vc_column", "fixed_effect_column", "n_boot_ci",
               "fovOrderPath")


def read_config(path):
    """The params of a BISTRO dataset config that the stage's command uses.

    Reads `key = 'value'`, `key = "value"` and `key = number` lines of the
    params block; a line whose first non-blank characters are // is a comment.
    """
    values = {}
    pattern = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$")
    with open(path) as fh:
        for line in fh:
            if line.lstrip().startswith("//"):
                continue
            m = pattern.match(line)
            if not m or m.group(1) not in CONFIG_KEYS:
                continue
            raw = m.group(2)
            if raw[0] in "'\"":
                end = raw.find(raw[0], 1)
                value = raw[1:end]
            else:
                value = raw.split("//")[0].strip()
            values.setdefault(m.group(1), value)
    return values


def resolve_project_dir(value, checkout):
    """A config value with ${projectDir} (or $projectDir), the folder of
    run_BISTRO.nf in Nextflow, replaced by the path of the BISTRO checkout."""
    root = checkout.rstrip("/") or "/"
    return value.replace("${projectDir}", root).replace("$projectDir", root)


def config_of_run(run, datasets_csv):
    with open(datasets_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["run"] == run:
                return row["config"]
    return None


def build_command(args):
    root = args.root.rstrip("/")
    run_dir = os.path.join(root, args.run)
    out_dir = os.path.join(os.path.abspath(args.out), args.run)

    if os.path.commonpath([os.path.realpath(out_dir), os.path.realpath(root)]) \
            == os.path.realpath(root):
        sys.exit(f"refused: the output folder {out_dir} is inside the cohort "
                 f"root {root}; nothing is written into a run folder")

    config_path = args.config
    if not config_path:
        name = config_of_run(args.run, args.datasets)
        if name is None:
            sys.exit(f"run {args.run} is not in {args.datasets}; pass --config")
        config_path = os.path.join(args.bistro, "sample_configs", f"{name}.config")
    if not os.path.isfile(config_path):
        sys.exit(f"config not found: {config_path}")
    cfg = read_config(config_path)
    for key in ("zarrFile", "tissueAnnotation", "datasetName", "technology", "pixelSize"):
        if key not in cfg:
            sys.exit(f"{key} missing in {config_path}")

    norm_dir = os.path.join(run_dir, cfg.get("outputNorm", "norm"))
    metadata = sorted(glob.glob(os.path.join(norm_dir, "*_metadata.csv")))
    checks = {
        "run folder": os.path.isdir(run_dir),
        "norm folder": os.path.isdir(norm_dir),
        "one enriched metadata CSV in norm/": len(metadata) == 1,
        "zarr": os.path.isdir(cfg["zarrFile"]),
        "tissue annotation": os.path.isfile(cfg["tissueAnnotation"]),
        "batch_effect.py": os.path.isfile(
            os.path.join(args.bistro, "bin", "evaluation", "batch_effect.py")),
    }
    he = cfg.get("heAlignmentPath", "")
    if he:
        checks["H&E alignment"] = os.path.isfile(he)
    fov_order = args.fov_order or resolve_project_dir(cfg.get("fovOrderPath", ""), args.bistro)
    if fov_order:
        checks["FOV order file"] = os.path.isfile(fov_order)
    if args.expect_layers is not None:
        # the layers as the stage discovers them (data_loader.discover_norm_layers)
        layers = {os.path.splitext(os.path.basename(f))[0].split("_")[-1]
                  for f in glob.glob(os.path.join(norm_dir, "*.csv"))
                  if not any(tok in os.path.basename(f)
                             for tok in ("metadata", "SF", "counts.csv"))}
        checks[f"{args.expect_layers} normalization layers in norm/ "
               f"(found {len(layers)})"] = len(layers) == args.expect_layers
    missing = [name for name, ok in checks.items() if not ok]
    if missing:
        sys.exit(f"{args.run}: input missing or ambiguous: {', '.join(missing)} "
                 f"(run folder {run_dir}, config {config_path})")

    n_boot = args.n_boot_ci if args.n_boot_ci is not None else int(cfg.get("n_boot_ci", 200))
    cmd = [
        sys.executable, os.path.join(args.bistro, "bin", "evaluation", "batch_effect.py"),
        "--zarr", cfg["zarrFile"],
        "--nextflow_output", run_dir + "/",
        "--technology", cfg["technology"],
        "--tissue_annotation", cfg["tissueAnnotation"],
        "--output_dir", out_dir,
        "--dataset_name", cfg["datasetName"],
        "--metadata", metadata[0],
        "--pixel_size", str(cfg["pixelSize"]),
        "--n_boot_ci", str(n_boot),
        "--checkpoint_dir", os.path.join(out_dir, "checkpoints"),
    ]
    if he:
        cmd += ["--he_alignment", he]
    if cfg.get("vc_column"):
        cmd += ["--vc_column", cfg["vc_column"]]
    if cfg.get("fixed_effect_column"):
        cmd += ["--fixed_effect_column", cfg["fixed_effect_column"]]
    if fov_order:
        cmd += ["--fov_order", fov_order]
    cmd += ["--n_jobs", str(args.cpus), "--ci_scheme", "cluster", "--use_log",
            "--save_models", args.save_models]
    if args.diagnostic_fov_ols:
        cmd += ["--diagnostic_fov_ols"]

    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(args.bistro, "utils") + ":" + env.get("PYTHONPATH", "")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[var] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return cmd, env, out_dir, config_path, cfg, n_boot, fov_order


def git_commit(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder name under --root")
    p.add_argument("--root", required=True,
                   help="cohort output root, one folder per run")
    p.add_argument("--out", required=True,
                   help="output root; the stage writes to <out>/<run>/")
    p.add_argument("--bistro", required=True,
                   help="BISTRO checkout whose batch_effect.py runs (a frozen checkout)")
    p.add_argument("--config", default=None,
                   help="dataset config (default: sample_configs/<config>.config of the "
                        "checkout, <config> from the run's row of --datasets)")
    p.add_argument("--datasets", default=os.path.join(REPO, "datasets.csv"),
                   help="table of the benchmark runs with their config names")
    p.add_argument("--fov-order", dest="fov_order", default=None,
                   help="FOV order file of the run, a CSV with the columns fov and order "
                        "(default: fovOrderPath of the config, with ${projectDir} read as "
                        "the checkout of --bistro)")
    p.add_argument("--n-boot-ci", dest="n_boot_ci", type=int, default=None,
                   help="bootstrap draws (default: n_boot_ci of the config; 0 = preview)")
    p.add_argument("--save-models", dest="save_models", choices=["light", "full"],
                   default="light")
    p.add_argument("--diagnostic-fov-ols", dest="diagnostic_fov_ols", action="store_true")
    p.add_argument("--cpus", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2")),
                   help="CPUs of the task, passed as --n_jobs (default: SLURM_CPUS_PER_TASK, else 2)")
    p.add_argument("--expect-layers", dest="expect_layers", type=int, default=None,
                   help="refuse to start unless norm/ holds this many normalization layers "
                        "(a run whose normalization is still being published)")
    p.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="print the command and exit (exit code 0 means every input is there)")
    args = p.parse_args()

    cmd, env, out_dir, config_path, cfg, n_boot, fov_order = build_command(args)
    printable = ("export PYTHONPATH=" + shlex.quote(os.path.join(args.bistro, "utils"))
                 + ":${PYTHONPATH:-}\n"
                 "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
                 + " \\\n    ".join(shlex.quote(c) for c in cmd))
    print(printable, flush=True)
    if args.dry_run:
        return 0

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "command.txt"), "w") as fh:
        fh.write(printable + "\n")
    provenance = {
        "run": args.run, "cohort_root": args.root, "output_dir": out_dir,
        "config": config_path, "dataset_name": cfg["datasetName"],
        "bistro_checkout": args.bistro, "bistro_commit": git_commit(args.bistro),
        "runner_commit": git_commit(REPO),
        "n_boot_ci": n_boot, "save_models": args.save_models, "fov_order": fov_order,
        "bootstrap_seed": "42 + draw index (utils/helpers.py, bootstrap_var_ci)",
        "cpus": args.cpus,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "host": os.uname().nodename,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(out_dir, "provenance.json"), "w") as fh:
        json.dump(provenance, fh, indent=2)

    rc = subprocess.call(cmd, env=env)

    summary = glob.glob(os.path.join(out_dir, "*_batch_effect_summary.csv"))
    provenance["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    provenance["exit_code"] = rc
    provenance["summary"] = summary[0] if summary else ""
    with open(os.path.join(out_dir, "provenance.json"), "w") as fh:
        json.dump(provenance, fh, indent=2)
    if rc == 0 and not summary:
        print("the stage exited 0 without a summary", file=sys.stderr)
        return 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
