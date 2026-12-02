# Computational cost of BISTRO

How the cost of a BISTRO run scales with the number of cells and genes of a dataset, for
the two configurations the pipeline ships: the full configuration (Nextflow profile
`full`, the configuration of the 21 benchmark runs of the manuscript) and the lightweight
configuration (profile `diagnose`, the recommended entry point for a new dataset, which
skips the HVG (highly variable gene) selection benchmark and the spatial niche step and
annotates at the configured HVG threshold only, `hvgThreshold`, 0.75 by default).
The experiment subsamples the largest benchmark slide into blocks of consecutive FOVs
(fields of view) and gene panels, runs the pipeline on every block with its per-task trace
enabled, and reads the cost of every task from the trace and from the cluster scheduler's
accounting. Together with the cost profile of the 21 benchmark slides (measured from the
accounting of the benchmark runs), it gives the four panels of the manuscript's
computational cost figure and its Source Data.

All numbers below were measured on a SLURM cluster (UBELIX, University of Bern). The roots
are options of the scripts or environment variables (`BISTRO_OUTPUT_ROOT`,
`BISTRO_DATA_ROOT`; `env.example.sh` at the repository root); the scheduler options that
depend on the site (account, partition and QOS, the quality of service) are given at submission.

## Design

**Source slide.** CosMx-Colon-18k-12 (CosMx whole transcriptome, colorectal cancer slide
12 of the Crowell et al. release): 730,807 cells after QC (quality control) in 392 FOVs
(FOV ids 1 to 396, four of them without cells after QC), 7,122 genes after QC, 1,864
cells per FOV on average (304 to 3,274), 98.3 percent of the cells inside an annotated
tissue region. Store:
`<BISTRO_DATA_ROOT>/CosMx-Colon-18k/12/Colon_12_filtered.zarr`
(8.8 GB on disk, of which `tables/filtered` 3.4 GB, the pre-QC `tables/table` 4.2 GB and
the label image 1.3 GB).

**Series.** Blocks of n consecutive FOVs in acquisition rank (the sorted unique `fov`
values of the QC-passing table), halving at each level: 392, 196, 98, 49, 25, 12, 6 and 3
FOVs (`int(392 / 2**k + 0.5)`, k = 0 to 7; about 731,000 down to 5,600 cells). Gene
panels of 300, 1,000, 5,000 and all 7,122 genes, drawn stratified by decile of mean
expression over the block (ten strata by rank, n // 10 genes per decile, the remainder
one per decile from the highest decile down) and nested: for a given block and seed the
300-gene panel is a subset of the 1,000-gene panel, which is a subset of the 5,000-gene
panel. The block start is drawn with the run's seed among the starts whose block has at
least half of its cells inside an annotated tissue region (the coverage is computed with
the pipeline's own loader, `utils/data_loader.py`, on the slide's tissue GeoJSON at pixel
size 0.12 um). Random draws use `numpy.random.default_rng([seed, level])` for the start
and `default_rng([seed, level, 1000003])` for the genes, so every point is reproducible
from its seed and level alone.

**Runs.** Both configurations are run once on every block at every panel size, so that the
exponent of the cost in panel size rests on four panel sizes in each configuration.

| Configuration | Profile | Seed | Panels | Levels | Runs |
|---|---|---|---|---|---|
| full | `full` | 1 | 300, 1,000, 5,000, all | 8 | 32 points, 31 launched by `launch_grid.sh`; the 392-FOV all-genes point is the run of the whole slide with the same trace settings (the whole-slide run), launched apart |
| lightweight | `diagnose` | 1 | 300, 1,000, 5,000, all | 8 | 32 points, one run each |
| lightweight, replicates | `diagnose` | 2 | 300, 1,000, 5,000, all | 8 | up to 15 runs with a second seed, kept on disk and left out of the figure and the fits unless `fit_and_plot.py --seeds 1,2` asks for them |

In total 64 points (63 runs launched by the script plus the whole-slide run), plus up to 15
seed-2 replicates.

The seed-1 stores serve both configurations (at a given level and panel the full run and the
lightweight run read the same store); 62 stores exist in all, 31 per seed, and the
392-FOV all-genes point of each seed reads the original store. The cell count of a point is
the number of cells left after the QC on the drawn panel (next section), so the 300-gene
points hold fewer cells than the other panels at the same level.

## QC on the drawn panel

A panel of 300 genes drawn from 7,122 leaves some cells of a block with no count at all over
the panel (3 to 2,699 cells per 300-gene store, 0 to 50 per 1,000-gene store, none at 5,000
or all genes). The normalizations are undefined for such a cell: edgeR's `normLibSizes`
computes a 75th percentile factor of NaN for a column whose library size is 0, and TMM (trimmed mean of M-values) stops
with "Error in if (median(f75) < 1e-20): missing value where TRUE/FALSE needed"; DESeq2
(`estimateSizeFactorsForMatrix`) and scran have no size factor for it either. The pipeline
does not meet this case on a real dataset because the quality control that builds its input
store removes those cells: on CosMx a cell needs at least 20 transcripts and 20 detected
genes, and a FOV that keeps fewer than 200 cells is dropped (Supplementary Information,
"Quality control per platform").

`subsample_zarr.py` therefore applies the same two rules to every copied store, after the
gene draw and before the write:

1. cells with fewer than 20 counts or fewer than 20 detected genes over the drawn panel are
   removed (`--qc-min-counts`, `--qc-min-genes`);
2. FOVs left with fewer than 200 cells are dropped with their remaining cells
   (`--qc-min-cells-per-fov`), unless that would leave the block with fewer than 3 FOVs
   (`--qc-min-fov`): the FOV rule is then suspended, every FOV is kept with its remaining
   cells, and the provenance records it (`qc.fov_rule_suspended`, with the reason). No block
   of the series triggers the suspension.

The block start, the mean expression that stratifies the gene draw and the nested draws are
computed on the block before the QC, so the seeds, starts and gene panels never depend on
it: a store on which the QC removes nothing is the same byte for byte as the store written
without the QC (compared with `diff -r` on `fov3_gall_s1`, `fov6_gall_s2` and, with the
thresholds at 0, `fov3_g5000_s1`), and the 300-gene panel of a block stays nested in its
1,000-gene panel. The two 392-FOV all-genes
points read the original store and are never filtered.

What the QC removes in the 62 stores (the counts are in the provenance of every store
under `qc` and in the
manifest columns `n_cells_drawn`, `qc_cells_removed`, `qc_fovs_removed`,
`qc_fov_rule_suspended`):

| Panel | Stores with a zero-count cell | Cells removed by the cell rule | FOVs dropped |
|---|---|---|---|
| 300 genes | 16 of 16 | 23 to 48 percent of the block (2,689 of 5,621 at 3 FOVs; 273,527 of 730,807 at 392 FOVs) | 1 to 14 in six stores (392 FOVs: 10 and 14; 98: 2; 196, 49 and 6: 1); none below 3 FOVs |
| 1,000 genes | 10 of 16 | 3 to 12 percent (161 to 54,158 cells) | none |
| 5,000 genes | 0 of 16 | 0.04 to 0.3 percent (6 to 1,411 cells) | none |
| all genes | 0 of 16 | none (the store's own QC was computed on these genes) | none |

Every store carries the QC in its provenance (`qc.applied`; `qc_applied` is `yes` for the 62
subsampled stores of the manifest), the provenance copy in each run folder is byte-identical
to the one beside its store, and the full run and the lightweight run of a point read the
same store. The cell count that the cost tables and the figure use is the number of cells in
the store the run read (`written.cells` of the provenance, `n_cells` of the manifest); the
block as drawn is kept beside it (`block.n_cells`, `n_cells_drawn`).

Cells per point after the QC (seed 1 / seed 2), the `n_cells` column of the manifest, that
is the cells of the store the runs of that point read:

| FOVs | 300 genes | 1,000 genes | 5,000 genes | all genes |
|---|---|---|---|---|
| 392 | 456,229 / 447,545 | 676,649 / 679,428 | 729,396 / 729,655 | 730,807 / 730,807 |
| 196 | 249,723 / 269,536 | 349,639 / 355,628 | 371,097 / 372,761 | 371,541 / 373,178 |
| 98 | 100,512 / 122,191 | 153,433 / 176,901 | 167,131 / 185,836 | 167,537 / 186,040 |
| 49 | 71,054 / 73,113 | 94,442 / 95,040 | 98,918 / 99,248 | 98,980 / 99,306 |
| 25 | 37,566 / 38,344 | 50,144 / 48,356 | 52,582 / 50,015 | 52,603 / 50,035 |
| 12 | 14,677 / 16,465 | 24,559 / 21,982 | 27,750 / 22,608 | 27,763 / 22,617 |
| 6 | 5,945 / 6,613 | 8,767 / 10,176 | 9,343 / 10,901 | 9,356 / 10,933 |
| 3 | 2,932 / 3,787 | 5,053 / 4,802 | 5,614 / 4,957 | 5,621 / 4,963 |

**What a run writes.** Every run has its own output folder with a per-task Nextflow trace
(`trace.txt`, fields `task_id, hash, native_id, process, tag, name, status, exit, attempt,
submit, start, complete, duration, realtime, %cpu, cpus, memory, peak_rss, peak_vmem,
rchar, wchar, workdir`, raw values), the Nextflow report and timeline, the pipeline's
outputs, and copies of its config (`run.config`), its plan row (`run.json`) and its input
provenance (`provenance.json`). `restore_published` is false, so every task computes. The
process resource blocks of the slide-12 config are unchanged.

**What is measured.** Per task: allocated CPU hours (reserved cores times elapsed time,
`CPUTimeRAW` of the accounting; what the cluster charges), used CPU hours (`TotalCPU`, the
CPU time consumed), peak resident memory (`MaxRSS` of the batch step), joined to the trace
on the SLURM job id; the trace's own `realtime`, `%cpu` and `peak_rss` are kept beside
them as a cross-check and as the fallback when a job is missing from the accounting.
Per run: the sums over completed task attempts (and over all attempts, so retries after
preemptions count separately), the peak memory and its process, the driver's wall time.
Cost against cells and genes is fitted by least squares on logarithmic scales.

## Files

| File | Role |
|---|---|
| `subsample_zarr.py` | writes the subsampled stores (SpatialData zarr: `tables/filtered` subset, with obs, var, X, layers, obsm and uns, plus the cell-centroid shapes of the block's FOVs so that the table's region annotation stays valid) after the QC on the drawn panel, and a provenance JSON per point; validates every store by reading it back with `load_spatialdata` of the BISTRO checkout; writes the manifest `subsamples.csv` and `block_coverage.csv` (the coverage of every candidate start). `--only` regenerates named stores in place and carries the other manifest rows over; `--check-existing` compares every recomputed draw with the provenance on disk before anything is written; `--dry-run` and `--qc-table` report the QC counts without writing |
| `make_subsamples.sbatch` | the single SLURM job that writes every store (1 node, 8 CPUs, 96 GB, 6 h, job name `bistro-subsample`); extracts the InSituType reference gene names with R first so that each provenance records the overlap of its panel with the reference. With `CC_ONLY=<file of run ids>` it regenerates only those stores, skipping any whose driver is in the queue (exit 3 lists them); without `CC_ONLY` it writes every store; with `CC_CHECK=<run ids>` it first proves byte identity on the named stores (exit 4 and nothing written otherwise). Its header lists the environment variables it reads |
| `make_grid.py` | one Nextflow config per run from the slide-12 config of a checkout, `grid.csv` (the plan: one row per run, in launch order, with estimated cost and disk) and `grid_summary.json`; `PANELS_A` (full) and `PANELS_B` (diagnose) are the four panels and `--seeds-diagnose` (default `1`) the seeds of the lightweight runs; `--job-states auto` turns it into a relaunch plan (`grid_relaunch.csv`: only the runs whose driver failed, was cancelled or was never submitted, in 4 diagnose and 2 full lanes), `--clear-run-dirs` empties the folders of those runs (never while a run of the plan has a driver alive) |
| `launch_grid.sh` | submits the runs through the launcher of the site (`--launcher`, a script outside this repository that submits one Nextflow driver job; its call is in the header of `launch_grid.sh`) as throttled chains built with `--dependency=afterany`: at most L diagnose drivers and L full drivers at once (L from the plan's lane column: 8 and 4 in the default plan, 4 and 2 in a relaunch plan), diagnose first, a cleanup job after every driver and the next driver of the lane after that cleanup, or with `--no-cleanup` the next driver directly after the previous one and no deletion at all; refuses to submit a run whose driver or cleanup job is already in the queue; prints the whole plan without `--submit` |
| `cleanup_run.sh` | the cleanup job: deletes `<run>/work` and `<run>/norm/*.csv` when the driver ends, keeps evaluation, report, trace and provenance; `--prune-models` also drops the pickled batch-effect models (see the disk budget) |
| `collect.py` | per-task (`compute_cost_tasks.csv`), per-run (`compute_cost_runs.csv`) and run x process (`compute_cost_run_process.csv`) tables from the trace files and the accounting, for every run of `grid.csv` that has a config whatever its launch flag; `--pull-sacct` queries the scheduler and saves the dumps; `--cohort-mode` computes the per-run profile of the benchmark runs from their accounting dumps (the test of the parsers) |
| `account_cohort.py` | the cost of every run of a cohort per run and per step (`per_run.csv`, `per_run_process.csv`, the inputs of panels A and B), with `tasks.csv` (one row per task attempt that enters the cost: the completed attempt of every task and, for a step read from a job table, the earlier attempts up to their last checkpoint), `lightweight.csv` (the steps of the lightweight configuration summed per run: every step but the HVG benchmark and the spatial niche step), `niche_step.csv` (the niche step of each run: tasks, reserved cores, cost, share of the run and elapsed time), `process_shares.csv`, `scaling.csv` and `memory_headroom.csv`, from the accounting dumps of the scheduler and the trace of the last Nextflow session of each run; the job records of the batch-effect step and of the niche step are read from the session or, with `--stage-jobs` and `--niche-jobs`, from the job tables of `experiments/batch_effect_stage` and `experiments/spatial_niches`; the counting rules are in its header |
| `fit_and_plot.py` | the power-law fits (`fits.csv`), the four-panel figure (`compute_cost_figure.pdf/.png/.svg`) and the Source Data workbook (`source_data.xlsx`, one sheet per panel plus the fits and, when given, the per-task table of the same seeds); panel B sums the eleven normalizations into one row and the two processes of the niche step into another; `--seeds` (default `1`) selects the seeds of the grid runs shown, fitted and listed in panels C and D and in the Tasks sheet |

The stores, configs, run folders, submission records and collected tables live under the
experiment root, not in this repository:

```
<root> = <BISTRO_OUTPUT_ROOT>/compute_cost/      (or --root, or CC_ROOT)
  inputs/      fov<n>_g<genes>_s<seed>.zarr, fov<n>_g<genes>_s<seed>.provenance.json, subsamples.csv,
               block_coverage.csv, reference_genes.txt, qc_<job>.csv (the QC counts of every point),
               regenerate_<job>.txt (the stores a job with CC_ONLY wrote)
  configs/     <profile>_fov<n>_g<genes>_s<seed>.config and .run.json, grid.csv, grid_summary.json,
               grid_relaunch.csv (the runs to launch again after a failure, with their own lanes)
  diagnose/fov<n>_g<genes>_s<seed>/   run folders of the lightweight configuration
  full/fov<n>_g<genes>_s<seed>/       run folders of the full configuration
  launch/submitted.tsv                one line per submitted driver and cleanup job; the last column,
                                      repo, holds the checkout the driver ran
  collect/     compute_cost_tasks.csv, compute_cost_runs.csv, compute_cost_run_process.csv, sacct/ dumps
```

The figure and its Source Data are written to `experiments/compute_cost/output/` (ignored
by git) unless `--out` says otherwise.

## How to run

The pipeline reads its workflow and scripts from the checkout at task start, so the runs use
a frozen checkout (a git worktree of BISTRO at a fixed commit) that carries the `full` and
`diagnose` profiles, never a working copy. Python is the environment of the pipeline
(spatialdata 0.2.6, anndata 0.10.8, zarr 2.15, pandas 2.0, numpy 1.26, matplotlib 3.9,
openpyxl 3.1).

1. **Inputs** (once; about 1 h): `sbatch --export=ALL,BISTRO_CHECKOUT=<frozen checkout>,
   BISTRO_OUTPUT_ROOT=<cohort output root>,BISTRO_DATA_ROOT=<data root> make_subsamples.sbatch`.
   Reads the source table once, writes the 62 stores and validates each with the checkout's
   loader.
2. **Configs and plan**: `python make_grid.py --checkout <frozen checkout> --root <root>`. Run
   it after step 1 so that `grid.csv` carries the actual cell and gene counts of every store
   (before that it estimates them as 730,807 x level / 392). `--whole-slide-dir` records the
   run folder of the whole-slide run in the plan.
3. **Dry run**: `bash launch_grid.sh --repo <frozen checkout> --launcher <launcher> --root <root>`
   prints the whole plan (lanes, dependencies, every launcher and cleanup command) and submits
   nothing.
4. **Launch**: `bash launch_grid.sh --repo <frozen checkout> --launcher <launcher> --root <root>
   --submit [--no-cleanup] [--a-after-b]`. A cleanup job with the batch-effect pickles pruned
   follows every driver by default; `--no-cleanup` keeps every output and chains the drivers
   of a lane directly. The diagnose lanes are submitted first; the full lanes run alongside
   them unless `--a-after-b` makes them wait for the end of every diagnose lane. Every
   submission is appended to `<root>/launch/submitted.tsv`.
5. **Collect** (any time, also while runs are in flight): `python collect.py --root <root>
   --pull-sacct --whole-slide-dir <run folder of the whole-slide run> --whole-slide-driver
   <job id>`. Runs whose report exists are `completed`; the rest are `running` or `failed`.
6. **Cost profile of the benchmark runs**: `python account_cohort.py --sacct <accounting
   dumps> --cohort-logs <submission records and traces of the runs> --cohort <cohort output
   root> --datasets <dataset_summary.csv of aggregate_runs.py> --out <tables>` writes
   `per_run.csv`, `per_run_process.csv`, `tasks.csv` and the other tables of the 21 benchmark
   runs. Every task of a run counts, the batch-effect evaluation and the niche step
   included. `--stage-jobs` (with `--stage-out`, `--stage-since` and `--stage-name`) and
   `--niche-jobs` name the job tables of `experiments/batch_effect_stage` and
   `experiments/spatial_niches` when the job records of these two steps are kept there.
7. **Figure**: `python fit_and_plot.py --cohort-per-run <per_run.csv of account_cohort.py>
   --cohort-tasks <tasks.csv of account_cohort.py> --runs <root>/collect/compute_cost_runs.csv
   --tasks <root>/collect/compute_cost_tasks.csv`.
   Panels A and B come from the cost profile of the benchmark runs and can be drawn before
   the grid has run; C and D show "no completed runs collected yet" until then.

**Launching again after a failure.** When drivers fail or are cancelled (and, if the input
was at fault, after the stores are regenerated with `CC_ONLY`):

1. `python make_grid.py --checkout <frozen checkout> --root <root> --job-states auto
   --clear-run-dirs` reads the latest driver of every run from `launch/submitted.tsv`, asks
   `sacct` for its state, keeps `launch = yes` only for the runs whose driver failed, was
   cancelled, timed out or was never submitted, empties their run folders, rewrites `grid.csv`
   (every run, `cells_est` from the manifest) and writes `grid_relaunch.csv` with the lanes of
   `--lanes-relaunch-diagnose` (4) and `--lanes-relaunch-full` (2), small enough to run beside
   the lanes still in flight. Run it again right before launching if the queue has changed.
2. `bash launch_grid.sh --repo <frozen checkout> --launcher <launcher> --root <root> --grid
   <root>/configs/grid_relaunch.csv --only diagnose --submit`, then the same with `--only
   full`. The lane count comes from the plan; a run whose driver or whose cleanup job of an
   earlier attempt is still in the queue stops the script before anything is submitted,
   because that cleanup job would delete the work directory of the new attempt when it runs.
   With `--no-cleanup` each lane chains its drivers directly and nothing deletes files;
   `cleanup_run.sh <run folder>` remains the tool to free a run by hand.

Tests that need no cluster job: `python make_grid.py --checkout <checkout> --root <root> --out
<scratch>`, `nextflow run <checkout>/run_BISTRO.nf -c <one generated config> -preview`, `bash
launch_grid.sh --repo <checkout> --launcher <launcher> --root <root> --grid <scratch>/grid.csv
--dry-run`, and `python collect.py --cohort-mode --sacct-dir <accounting dumps of the benchmark
runs> --configs <checkout>/sample_configs --runs-root <cohort output root> --out <scratch>`,
which computes the per-run totals of the benchmark runs from their accounting alone (the test
of the accounting parsers).

## Disk budget

Measured on completed benchmark runs. A run publishes its eleven normalized
matrices as dense CSV (`norm/`, about 54 bytes per cell x gene value over all layers,
357 GB for CosMx-Colon-18k-11 with 682,290 cells x 9,655 genes) and keeps a copy of every
published file in its Nextflow work directory (`work/`, about 93 bytes per value for a
full run, 612 GB for the same slide; smaller for a diagnose run, taken as one copy of
`norm/`). The pickled batch-effect models (`evaluation/batch_effect/*_models.pkl` and
`checkpoints/*_model.pkl`) take about 39 KB per cell plus 466 bytes per cell x FOV (147 GB
for CosMx-Colon-18k-11, 50 GB for CosMx-Colon-18k-23, 2.3 GB for CosMx-NormalPancreas-18k).

| Item | Estimate |
|---|---|
| The 62 input stores | about 10 GB (9.8 GB measured; the filtered table of the whole slide is 3.4 GB; the series sums to about two slide equivalents per seed at all genes, less at the smaller panels; the pre-QC table, the raw slot and the label image are not copied) |
| Peak disk of one run while alive | full: about 770 GB at 392 FOVs and all genes (the whole-slide run), 540 GB at 5,000 genes, 100 GB at 1,000 genes and 20 GB at 300 genes; 390 GB at 196 FOVs and all genes, 270 GB at 5,000 genes; diagnose: about 560 GB at 392 FOVs and all genes, 400 GB at 5,000 genes, halving with every level (estimates of the plan) |
| Peak disk of the grid | bounded by the case in which every lane reaches its largest run at once: about 2.5 TB for 8 diagnose lanes at the four panels and 4 full lanes at 300 and all genes (with the lanes in step, about 570 GB plus 380 GB); the 16 full runs at 1,000 and 5,000 genes in 2 lanes add 537 GB with the lanes in step (their largest wave) and about 810 GB in the worst case (fov392_g5000_s1, 536 GB, and fov196_g5000_s1, 273 GB, alive at once) |
| Kept after cleanup, per run | the summary CSVs, the report, the trace and, when `cleanup_run.sh` runs without `--prune-models`, the pickled batch-effect models: 162 GB at 392 FOVs, 48 GB at 196, 15 GB at 98, 5.7 GB at 49, under 2.5 GB below that |
| Kept after cleanup, whole grid | about 2 TB of pickled models if nothing prunes them (839 GB per configuration for its 32 points, four of them at 392 FOVs, the whole-slide run included; plus about 315 GB in the 15 seed-2 replicates, two of them at 392 FOVs), under 50 GB with the pruning (`prune_models` in `launch/submitted.tsv`) |

The pruning of the models, the default of `launch_grid.sh`, is what keeps the grid within a
budget of a few terabytes; the pickles hold the fitted model objects, which no cost table
reads (the batch-effect summary CSVs stay in every case).

## Provenance

Every point has a provenance JSON (beside its store, copied into its run folder at launch)
with: the seed, level and panel; the block (start rank, FOV ids, cells, cells per FOV,
annotation coverage, number of eligible and candidate starts, whether the threshold had
to be relaxed); the genes (count, stratification rule, genes per decile, the larger panel
it is nested in, the names); the overlap with the InSituType reference genes
(`ColonCRC.RData`, read with R by the subsampling job; skipped when R is unavailable); the
GeoJSON, pixel size and loader used for the coverage; what the store contains and what
was dropped; the validation result; software versions, the script's git commit and the
time. `subsamples.csv` summarizes the points, `block_coverage.csv` lists the coverage of
every candidate start of every level and seed, `grid.csv` records the plan and the
estimates it was built with, `submitted.tsv` the job ids and dependencies, and
`compute_cost_runs.csv` carries the actual cells, genes, FOVs, start rank and coverage of
each run next to its cost.

## Notes and limitations

- The cost of a benchmark run includes the spatial niche step. A run with `-profile full`
  has 108 tasks on a slide with eleven normalization layers and five HVG fractions, 12 of
  them in the niche step (process `niche_identification`, one task per layer, and process
  `niche_pairwise_ari`, one task that compares the layers). `account_cohort.py` counts the
  step in the totals and the task number of each run (`per_run.csv`), lists its two
  processes in `per_run_process.csv` and summarizes it per run in `niche_step.csv`. A
  layer task of the niche step reserved 4 cores on the ten smallest benchmark slides and 8
  on the other eleven (`alloc_cpus_niche_identification`). Panel A shows the runs with the
  step and panel B has a row for it. The grid runs behind panels C and D hold no niche
  task: panel C and its fits describe the full configuration without the niche step, and
  the lightweight configuration of panel D does not run it.
- `lightweight.csv` of `account_cohort.py` sums, per benchmark run, the steps that the
  profile `diagnose` runs: every process but the HVG benchmark and the two of the niche
  step (`LIGHT_SKIP`), with annotation and pathway analysis at the HVG threshold only.
- Allocated and used CPU hours are both reported; the figure uses allocated hours, the
  basis of the benchmark profile, and the Source Data carries both.
- The accounting is the preferred source of every per-task value and the trace the
  fallback; `compute_cost_tasks.csv` says which source each row has (`source`).
- A run that is launched again overwrites its trace (`overwrite = true`); `submitted.tsv` and
  the accounting keep every driver, and `collect.py` separates the attempts before the final one.
- The subsampled stores omit the pre-QC `tables/table`, the `raw` slot of the filtered
  table and the label image, none of which a BISTRO process reads for this platform; the
  two 392-FOV all-genes points read the original store, which carries them, so their
  loading time includes about 6 GB that the subsampled points do not pay (a few minutes
  per task that reads the store).
- The QC on the drawn panel makes the cell axis of the 300-gene series shorter than that
  of the other panels at the same level (about half to three quarters of the block's
  cells); the fits use the cells actually in each store.
- The pickled batch-effect models are large because the model with FOV as a fixed effect
  stores dense design matrices of cells x FOVs; this is a property of the pipeline's
  outputs, not of the experiment.
- InSituType needs at least 10 genes shared between a call and the reference profiles. On the
  300-gene panel at the 10 percent HVG fraction (30 HVGs) a normalization can share fewer (7
  shared genes in `full/fov12_g300_s1` for one normalization). BISTRO skips such a combination
  with a warning and writes no annotation file for that normalization and fraction.
  `collect.py` reports per run how many annotation files exist, how many are missing relative
  to the normalizations of the HVG table and the count per fraction (`annotation_files`,
  `annotation_skipped`, `annotation_per_fraction`). The diagnose profile annotates only at 0.75
  (225 of 300 genes) and the 1,000-gene panel keeps 100 HVGs at 0.1, so neither can fall below
  the minimum.
- One lightweight run per point enters the figure: `--seeds-diagnose` of `make_grid.py`
  defaults to `1` and `grid.csv` lists the seed-1 runs only (64 rows, 32 per profile). The
  seed-2 replicates of the lightweight configuration are collected only when `collect.py` is
  pointed with `--grid` at a plan that lists them (a plan made with `--seeds-diagnose 1,2`);
  `fit_and_plot.py --seeds` (default `1`) keeps the figure, the fits and the Source Data to
  one run per point either way.
