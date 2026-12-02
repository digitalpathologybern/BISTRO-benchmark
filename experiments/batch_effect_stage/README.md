# The FOV batch-effect stage on existing runs

A BISTRO run executes the batch-effect stage itself (`bin/evaluation/batch_effect.py`, the
mixed-effects linear model with the FOV, field of view, as random intercept; the option
`skip_batch_effect` is `false` by default). The scripts of this folder run the same stage
directly on run folders that exist already, for example to preview every layer
without bootstrap intervals or to compute the stage with another checkout, and build what
follows from it:

1. **The stage on a cohort of runs, read-only.** The command of the Nextflow process
   `batch_effect_evaluation` is rebuilt from each run's dataset config and executed with
   its outputs and checkpoints in a separate folder. With `--n-boot-ci 0` it is a preview
   of every layer without bootstrap intervals; with 200 draws it is the full stage.
2. **The cohort-level tables**: the aggregate of the stage outputs, the summary
   numbers of the stage, the benchmark table and the power analysis of the nested run
   (`run_cohort.sh`).
3. **The scTransform layer of the simulation study**, refitted on the per-cell mean
   residual with the stage's own functions, for the scTransform bar of the detection-rate
   panel (Figure 2N), with the class of every shown layer in every simulation.

The job scripts are written for a SLURM cluster; the cohort root, the simulation output root
and the checkouts are options or environment variables without a default. The scheduler
options that depend on the site (account, partition and QOS, the quality of service) are not in the scripts: they are
passed to `sbatch`, set as `SBATCH_ACCOUNT`, `SBATCH_PARTITION` and `SBATCH_QOS`, or given
in `FINAL_LANE` (`run_cohort.sh`) and `STAGE_LANE` (`submit_stage_array.sh`). The jobs call
the interpreter named by `BISTRO_PYTHON` (default: `python` on `PATH`), which must be the
one of the pipeline's Python environment. Nothing here writes into a run folder or a
simulation folder, except `publish_stage.py --apply`.

## Files

| File | What it does |
|---|---|
| `run_stage.py` | Runs the stage on one run folder: reads the run's config, checks the inputs, writes `command.txt` and `provenance.json`, executes the stage. Refuses an output folder inside the cohort root. `--fov-order <csv>` (default: `fovOrderPath` of the config, with `${projectDir}` read as the checkout given by `--bistro`) passes a FOV order file to the stage; `submit_stage_array.sh --fov-order <folder>` and `FINAL_FOV_ORDER` pass `<folder>/<run>_fov_order.csv` to the run that has one. |
| `make_run_table.py` | Writes the run table (task, label, run folder, config, memory, time limit) from `datasets.csv` and an accounting table. Runs that are not in `datasets.csv` are added with `--extra-run`. |
| `run_stage_array.sbatch`, `submit_stage_array.sh` | One SLURM array task per run, each submitted as its own single-task array with the memory and the time limit of its line of the table; with `--waiters`, each after the job that signals that the run is ready. |
| `run_cohort.sh` | `submit`: the stage jobs, the collection job after all of them and the power job after the collection. `collect` and `power` are the two later steps. |
| `collect_stage.py` | Concatenates the summaries of an output root and writes one status line per run. |
| `preview_numbers.py` | Summary numbers of the stage (range of the FOV variance share of the residual layers; drift p with its Benjamini-Hochberg q across the public slides, bias shift and shrinkage factor on raw counts; the nested run apart). |
| `accounting_from_sacct.py` | Peak memory and wall time of the tasks of one submission, as a table for `make_run_table.py --accounting`. |
| `size_full_stage.py` | Peak memory and wall time to request for the full stage of every run: measured where a bootstrap task completed, else the preview's values plus the bootstrap cost of the measured runs with a comparable number of FOVs. |
| `publish_stage.py` | Checks the stage outputs of an output root and, with `--apply`, copies them into `<cohort root>/<run>/evaluation/batch_effect/`, where the report stage reads them. Check only by default; never overwrites. `--source-only` checks the outputs without looking at the target. |
| `optimizer_check.py`, `optimizer_check.sbatch` | The stopping error of the Powell optimizer at its default tolerances on real layers, against a fit at the tolerances of the stage (xtol 1e-10, ftol 1e-14), on the same frame and on two scales of the response. |
| `sctransform_refit.py`, `sctransform_refit.sbatch` | The scTransform refit over the simulation folders. |
| `layer_classes.py`, `layer_classes.sbatch` | The class of the chosen layers in every simulation (the stage's gate on the row sums; no fit). |

## The stage command

`run_stage.py` executes, for run `<RUN>` under the cohort root `<ROOT>` with output root
`<OUT>` and BISTRO checkout `<BISTRO>`:

```
export PYTHONPATH=<BISTRO>/utils:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python <BISTRO>/bin/evaluation/batch_effect.py \
    --zarr <zarrFile of the config> \
    --nextflow_output "<ROOT>/<RUN>/" \
    --technology <technology of the config> \
    --tissue_annotation "<tissueAnnotation of the config>" \
    --output_dir <OUT>/<RUN> \
    --dataset_name "<datasetName of the config>" \
    --metadata <ROOT>/<RUN>/norm/<the one *_metadata.csv> \
    --pixel_size <pixelSize of the config> \
    --n_boot_ci <n_boot_ci of the config, or --n-boot-ci> \
    --checkpoint_dir <OUT>/<RUN>/checkpoints \
    [--he_alignment "<heAlignmentPath>"] [--vc_column <vc_column>] \
    [--fixed_effect_column <fixed_effect_column>] [--fov_order <FOV order file>] \
    --n_jobs <CPUs of the task> --ci_scheme cluster --use_log --save_models light
```

This is the command of the process in `run_BISTRO.nf`, with three differences that keep
the run folder untouched: `--output_dir` is `<OUT>/<RUN>` (the pipeline writes into the
task directory and publishes to `<RUN>/evaluation/batch_effect/`), `--checkpoint_dir` is
`<OUT>/<RUN>/checkpoints`, and `--metadata` is the published `norm/*_metadata.csv` of
`assignFOV` (the pipeline stages the same file into the task). The environment is that of
the pipeline's Python processes.

The stage reuses a per-layer checkpoint only when it was written by the same code version
with the same settings (bootstrap draws, scheme, nesting column, fixed effect). A preview
and the full stage therefore keep separate output roots. The bootstrap draws are seeded in
the stage (draw b uses seed 42 + b) and do not depend on the number of workers.

## Sizing and the run table

```
python accounting_from_sacct.py --record <logs>/<name>_submitted.tsv --out <accounting.csv>
python size_full_stage.py --preview <preview accounting.csv> \
    --bootstrap <bootstrap accounting.csv> [...] \
    --summaries <OUT>/all_batch_effect_summaries.csv --labels <OUT>/runs.tsv \
    --out <sizing.csv>
python make_run_table.py --bistro <BISTRO> --config-dir <folder of the cohort's configs> \
    --out <runs.tsv> --accounting <sizing.csv> --margin 1.25 --headroom-gb 4 \
    --floor-gb 8 --time-margin 1.5 --time-headroom-h 0.25 \
    [--extra-run <label>:<run folder>:<config path>]
```

Two CPUs per task. Memory and time are sized per task because a preemptable lane may cap
the requested memory times the remaining time limit over a user's running jobs.

## The stage and the cohort-level tables as chained jobs

```
export FINAL_RUNS=<runs.tsv> FINAL_WAITERS=<table: run, waiter_jobid> FINAL_ROOT=<cohort root> \
       FINAL_STAGE_OUT=<stage output root> FINAL_OUT=<tables folder> FINAL_LOGS=<log folder> \
       FINAL_BISTRO=<BISTRO checkout> FINAL_BENCH=<checkout with aggregate/ and experiments/tma_power/> \
       FINAL_CODE=<this folder in a frozen checkout> FINAL_PYTHON=<python> FINAL_NAME=<job name prefix> \
       FINAL_LANE="--account=<account> --partition=<partition> --qos=<qos>"
bash $FINAL_CODE/run_cohort.sh submit
```

- **Stage jobs**: `submit_stage_array.sh` with `--expect-layers 11 --n-boot-ci 200
  --waiters`. A task starts after its waiter has ended with exit code 0 and stops before
  the stage when `norm/` does not hold eleven layers. A task that is preempted, or killed
  at its time limit and resubmitted with `submit_stage_array.sh ... --tasks <task>`,
  reuses the layers already checkpointed. With `FINAL_MAX_TIME` (`--max-time`, the longest
  limit of the lane), a task whose limit in the table is longer is submitted as consecutive
  jobs, each after the previous one has ended, and the collection waits for the last.
- **Collection** (`run_cohort.sh collect`, after every stage job): `stage_status.csv` and
  `all_batch_effect_summaries.csv` in the stage output root; in the tables folder
  `stage_check.txt` (every run must have exited 0 on this cohort root with one row per
  layer, one code version and 200 draws, else nothing more is written), `aggregate/`
  (`aggregate/aggregate_runs.py` on a view of symbolic links: `batch_effect_summary.csv`,
  `random_intercepts.csv`, `fov_drift.csv` with `drift_q_bh`, `fov_summary.csv`,
  `tissue_ls.csv`, `drift_comparison.csv`, `aggregation_manifest.json`), `numbers/`
  (`preview_numbers.py`) and `benchmark/` (`benchmark_drift_stats.csv`, `tma_fit.json`,
  `tma_core_intercepts.csv` of `experiments/tma_power/power_analysis_nested.py
  --benchmark-only`). The step fails when the family of the drift test does not hold
  every public run, when the counts of slides with drift differ between the aggregate and
  the stage tables, or when the bias shift of the aggregate differs from the stage's.
- **Power** (`run_cohort.sh power`, after the collection): the power simulation of the
  nested run on the benchmark slopes of `aggregate/fov_drift.csv`, into `power/`, and its
  panels with their Source Data in `power/figures/`.

`collect` and `power` can be run again by hand with the same environment.

## Publishing the outputs into the run folders

```
python publish_stage.py --out <stage output root> --root <cohort root> --runs <runs.tsv> \
    [--tasks <array spec>] [--expect-n-boot 200]            # check only
python publish_stage.py ... --apply                         # copy
```

`publish_stage.py` is for run folders without `evaluation/batch_effect/` (runs made with the
option `skip_batch_effect = true`; its default is `false`). A run is published when its stage exited 0 on that
cohort root, its summary has one row per layer of `norm/`, no failed layer, one code version
and the expected number of bootstrap draws, and `<run>/evaluation/batch_effect/` holds none
of the files. The files
are those the Nextflow process publishes; the checkpoints stay in the stage output root.
The report of each run is regenerated afterwards (`bin/report/generate_report.py` with
the arguments of the process `generate_report`).

## The scTransform refit of the simulation study

```
sbatch --output=<logs>/<name>_%j.out --error=<logs>/<name>_%j.err \
    --export=ALL,REFIT_BISTRO=<BISTRO>,REFIT_OUT=<OUT>,REFIT_CODE=<this folder>,REFIT_ROOT=<simulation output root>,BISTRO_PYTHON=<python> \
    sctransform_refit.sbatch
```

`REFIT_ROOT` may be left out when `BISTRO_SIM_OUTPUT_ROOT` is set. For each folder
`<technology>_sim_<nnnn>_raw` and `_degraded` of the simulation output root it reads
`norm/*_scTransform.csv` and `norm/*_metadata.csv`, loads the layer with the stage's loader
(float64 row sums, float32 layer) and calls
`evaluate_batch_effect_single_layer(n_boot_ci=0)`: the class gate, the per-cell mean of
the residuals bounded at ±√(N/30), the linear model with tissue, the mixed model by ML
(maximum likelihood) and by REML (restricted maximum likelihood), and the boundary-mixture
likelihood-ratio test. The fixed effect is the
`tissue_annotations` column and the grouping factor the `fov` column of the metadata, as
in the simulation runs. Outputs: one row per simulation
(`sctransform_refit_per_simulation.csv`, with the stage's summary columns, among them
`lrt_pvalue` and `lrt_reference`) and the detection rates at p < 0.05 with Wilson
intervals (`detection_rates.csv`), on the simulations that have a batch-effect summary
of the simulation study (the simulations the other bars of the panel are drawn from) and
on every simulation with a scTransform layer. Nothing is drawn at random.
`REFIT_LAYER=<layer>` (`--layer`) refits another layer the same way, on the response of its
class, and writes `<layer>_refit_per_simulation.csv`.

`layer_classes.sbatch` writes the class of the chosen layers in every simulation
(`REFIT_LAYERS`, comma separated). The simulations have 10,000 to 211,600 cells (ten grid
sizes). Their scran layer is constant-sum in none of them: its row sums vary at every
size. In 134 of the 1,068 simulations with a scran layer, 1 to 20 cells have a non-finite
scran row sum, and the data rule of the gate then puts the layer in the Pearson-residual
class.
