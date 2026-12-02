#!/usr/bin/env python
"""
Publish the batch-effect stage outputs of an output root (run_stage.py) into the
run folders of a cohort, where the report stage and the aggregate read them.

A run made with the option skip_batch_effect = true (the default is false) has no
<root>/<run>/evaluation/batch_effect/. When the stage is computed outside the
pipeline (run_stage.py, outputs in <out>/<run>/), this script checks its outputs
and copies them to <root>/<run>/evaluation/batch_effect/: the files the Nextflow process
batch_effect_evaluation publishes (summary, random intercepts, model pickle,
FOV summary, tissue library sizes, drift comparison and its intercepts, FOV
centres, cell overview). The per-layer checkpoints stay in <out>/<run>/.

    python publish_stage.py --out <stage output root> --root <cohort output root> \
        --runs <runs.tsv> [--tasks <array spec>] [--expect-n-boot 200] [--apply]

Without --apply nothing is written: the checks are printed for every run. A run
is published only when
  - its stage exited 0 on that cohort root (provenance.json);
  - its summary has one row per normalization layer of <root>/<run>/norm/, no
    failed layer, one code version, and the fitted rows carry the expected
    number of bootstrap draws (--expect-n-boot; 0 for a preview);
  - <root>/<run>/evaluation/batch_effect/ holds none of the files to write
    (nothing is overwritten; an existing folder is moved aside by hand first).
Each file is copied under a temporary name and renamed, the summary last, and
published_from.json records the source folder, the code version and the date.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import shutil
import sys

import pandas as pd

# Output patterns of the process batch_effect_evaluation (run_BISTRO.nf), the
# summary last.
PATTERNS = ("*_random_intercepts.csv", "*_batch_effect_models.pkl", "*_fov_summary.csv",
            "*_tissue_ls.csv", "*_drift_comparison.csv", "*_drift_intercepts.csv",
            "*_fov_centers_*.csv", "*_cell_overview.csv", "*_batch_effect_summary.csv")
REQUIRED = ("*_batch_effect_summary.csv", "*_random_intercepts.csv",
            "*_batch_effect_models.pkl", "*_fov_summary.csv")
FITTED = ("fitted", "fitted_not_converged")


def in_tasks(task, spec):
    if not spec:
        return True
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        if int(lo) <= task <= int(hi or lo):
            return True
    return False


def norm_layers(norm_dir):
    """The normalization layers of a run, by the rule of the stage
    (data_loader.discover_norm_layers): every CSV of norm/ except the metadata,
    the size-factor files and the raw counts; the layer is the last
    underscore-separated token of the file name."""
    names = set()
    for path in glob.glob(os.path.join(norm_dir, "*.csv")):
        base = os.path.basename(path)
        if any(tok in base for tok in ("metadata", "SF", "counts.csv")):
            continue
        names.add(os.path.splitext(base)[0].split("_")[-1])
    return names


def check_run(src, run_dir, root, expect_n_boot, check_target=True):
    """(problems, files, facts) for one run."""
    problems, facts = [], {}
    prov_path = os.path.join(src, "provenance.json")
    if not os.path.isfile(prov_path):
        return [f"no provenance.json in {src}"], [], facts
    prov = json.load(open(prov_path))
    if prov.get("exit_code") != 0:
        problems.append(f"stage exit code {prov.get('exit_code')!r} (not finished or failed)")
    if os.path.realpath(prov.get("cohort_root", "")) != os.path.realpath(root):
        problems.append(f"the stage ran on {prov.get('cohort_root')!r}, not on this cohort root")
    facts["code"] = prov.get("bistro_commit", "")

    files = []
    for pattern in PATTERNS:
        hits = sorted(glob.glob(os.path.join(src, pattern)))
        if pattern in REQUIRED and len(hits) != 1:
            problems.append(f"{len(hits)} files match {pattern}")
        files += hits
    summary = [f for f in files if f.endswith("_batch_effect_summary.csv")]
    if len(summary) == 1:
        s = pd.read_csv(summary[0])
        status = s["fit_status"].astype(str)
        fitted = status.isin(FITTED)
        facts.update(rows=len(s), fitted=int(fitted.sum()),
                     not_applicable=int((status == "not_applicable_constant_library_size").sum()),
                     not_converged=int((status == "fitted_not_converged").sum()),
                     boot_failed=int(pd.to_numeric(s.get("n_boot_failed"), errors="coerce")
                                     .fillna(0).sum()))
        n_failed = int(status.str.startswith("failed").sum())
        if n_failed:
            problems.append(f"{n_failed} failed layers")
        if s["code_version"].nunique() != 1:
            problems.append(f"code versions {sorted(s['code_version'].astype(str).unique())}")
        boots = pd.to_numeric(s.loc[fitted, "n_boot_ci"], errors="coerce")
        if not (boots == expect_n_boot).all():
            problems.append(f"n_boot_ci of the fitted rows is {sorted(boots.unique())}, "
                            f"expected {expect_n_boot}")
        if expect_n_boot > 0:
            ok = pd.to_numeric(s.loc[fitted, "n_boot_ok"], errors="coerce")
            if (ok < 0.9 * expect_n_boot).any():
                problems.append(f"fewer than 90 percent of the draws succeeded on "
                                f"{int((ok < 0.9 * expect_n_boot).sum())} layers")
        layers = norm_layers(os.path.join(run_dir, "norm"))
        if layers and len(s) != len(layers):
            problems.append(f"{len(s)} summary rows for {len(layers)} layers in norm/")

    target = os.path.join(run_dir, "evaluation", "batch_effect")
    clash = [os.path.basename(f) for f in files
             if os.path.lexists(os.path.join(target, os.path.basename(f)))]
    if clash and check_target:
        problems.append(f"{len(clash)} of the files already exist in {target}")
    if not os.path.isdir(run_dir):
        problems.append(f"no run folder {run_dir}")
    return problems, files, facts


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output root of the stage (run_stage.py)")
    p.add_argument("--root", required=True, help="cohort output root to publish into")
    p.add_argument("--runs", required=True, help="run table of make_run_table.py")
    p.add_argument("--tasks", default="", help="array spec of the tasks to publish (default all)")
    p.add_argument("--expect-n-boot", dest="expect_n_boot", type=int, default=200)
    p.add_argument("--apply", action="store_true", help="copy the files (default: check only)")
    p.add_argument("--source-only", dest="source_only", action="store_true",
                   help="check the stage outputs only, not whether the target folder is free "
                        "(not with --apply)")
    args = p.parse_args()

    if args.apply and args.source_only:
        sys.exit("--source-only is a check: it cannot be combined with --apply")
    root = args.root.rstrip("/")
    with open(args.runs, newline="") as fh:
        table = [r for r in csv.DictReader(fh, delimiter="\t") if in_tasks(int(r["task"]), args.tasks)]

    n_ok = n_published = 0
    for row in table:
        label, run = row["label"], row["run"]
        src = os.path.join(os.path.abspath(args.out), run)
        run_dir = os.path.join(root, run)
        problems, files, facts = check_run(src, run_dir, root, args.expect_n_boot,
                                           check_target=not args.source_only)
        if problems:
            print(f"task {row['task']} ({label}): NOT publishable: " + "; ".join(problems))
            continue
        n_ok += 1
        print(f"task {row['task']} ({label}): ok, {len(files)} files, {facts.get('rows')} rows "
              f"({facts.get('fitted')} fitted, {facts.get('not_applicable')} not applicable, "
              f"{facts.get('not_converged')} not converged, {facts.get('boot_failed')} failed "
              f"draws), code {facts.get('code')}")
        if not args.apply:
            continue
        target = os.path.join(run_dir, "evaluation", "batch_effect")
        os.makedirs(target, exist_ok=True)
        for f in files:   # the summary is last in PATTERNS
            dest = os.path.join(target, os.path.basename(f))
            shutil.copy2(f, dest + ".tmp")
            os.replace(dest + ".tmp", dest)
        with open(os.path.join(target, "published_from.json"), "w") as fh:
            json.dump({"source": src, "code_version": facts.get("code"),
                       "n_boot_ci": args.expect_n_boot,
                       "files": [os.path.basename(f) for f in files],
                       "published": datetime.datetime.now().isoformat(timespec="seconds")},
                      fh, indent=2)
        n_published += 1
    print(f"{n_ok} of {len(table)} runs publishable; {n_published} published"
          + ("" if args.apply else " (check only: pass --apply to copy)"))
    return 0 if n_ok == len(table) else 1


if __name__ == "__main__":
    sys.exit(main())
