# Per-FOV quality-control signals and their drift

Does a per-FOV (field of view) quality-control (QC) signal drift with the FOV index as library size does, and does its FOV
effect co-occur with that of library size? The scripts answer this for the 21 benchmark slides of
`datasets.csv`. They read the pipeline outputs of each run and the vendor exports; nothing is written
into a run folder.

## Signals

| Signal | Level | Source | Response in the model |
|---|---|---|---|
| Negative probes | cell | `total_counts_Negative` of `norm/*_metadata.csv` | log(1 + count) |
| System probes | cell | `total_counts_System` (zero on MERSCOPE: not available) | log(1 + count) |
| DAPI intensity | cell | computed here from the image and the cell shape (`cell_intensity.py`) | log(1 + mean) |
| Other fluorescence channels | cell | the vendor's per-cell columns (`Mean.*`, `mean_*`, `*_raw`), each on its own | log(1 + value) |
| Cell area | cell | `area_um2`; on MERSCOPE the exported `volume` (the two columns are equal there) | log(value) |
| Cell density | FOV | number of cells of the FOV after quality control | log(n) |
| Transcript assignment | FOV | assigned over detected transcripts (`assignment_fraction.py`) | logit(fraction) |

A signal the export does not allow is NaN, never 0.

## Steps

All scripts take `--root` (the cohort output root, one folder per run; default: `BISTRO_OUTPUT_ROOT`),
`--configs` (the `sample_configs` folder of a BISTRO checkout: the store, the tissue annotation, the
alignment and the pixel size of each run are read from the run's config) and `--out`. `--run <name>` selects
a run; inside a SLURM array the task id is the row of `datasets.csv`. `run_python.sbatch` wraps any of them.

0. `download_colorectal_dapi.sbatch <folder>`: the DAPI archive (`DNA.tar.gz`) of the six CosMx colorectal
   slides from their public Zenodo records (15556499, 15556609, 15556207, 15555405, 15552301, 15551924;
   45.2 GB), each file requested once, with md5, sha256 and the member list.
   `unpack_colorectal_dapi.sbatch <folder> [level]` checks the md5 against the one the server sent,
   unpacks the zarr metadata and one pyramid level (default 3, 0.9624 micrometre per pixel) and verifies
   every chunk of that level (`verify_zarr_level.py`).
1. `inventory.py`: what each slide provides, verified on disk (`inventory.csv`, `inventory.json`).
2. `cell_intensity.py --run <run> [--images <folder of step 0>]`: per-cell mean DAPI inside the cell shape.
   Xenium: level 2 of the OME-TIFF pyramid (0.85 micrometre per pixel) and the vendor polygons. MERSCOPE:
   level 3 of the store's pyramid (0.86 micrometre per pixel), the vendor polygons of the mosaic's plane
   (ZIndex 3) on Brain-1K, the store's circles elsewhere (read one by one, because they overlap). CosMx with
   per-FOV images in the store: native resolution, label mask of the same FOV, DAPI = last channel, verified
   against the vendor's per-cell mean. CosMx colorectal: the DAPI zarr of the record and the label pyramid of
   the slide, both at level 3 (one grid; a label is the Szudzik pair of FOV and cell number). Every reader
   checks the registration of image and shapes; the vendor's per-cell DAPI, where exported, is written
   beside ours with the Pearson and Spearman correlation (a check, never a source).
3. `assignment_fraction.py --run <run>`: per-FOV assigned fraction. Xenium: `transcripts.parquet`, gene
   transcripts with qv >= 20, per vendor tile or, without tile labels, per pseudo-FOV of the pipeline's
   grid. CosMx pancreas: the transcript table. CosMx colorectal: 1 minus the vendor's per-FOV
   `unassignedTranscripts`. CosMx liver pair and cortex: the vendor's target-call table of each FOV
   (a transcript outside every cell has `CellId` 0), with the FOV numbering compared with the run's.
   MERSCOPE: NaN (no transcript-level file).
4. `per_fov_signals.py --run <run> --bistro <BISTRO checkout> --intensity <folder> --assignment <folder>`:
   attaches the tissue label with the pipeline's own loader (`utils/data_loader.py`), joins the DAPI table,
   writes the per-cell frame, the pre-QC frame and the per-FOV table (with the tissue composition). The
   labels are compared with those of the pipeline's cell overview. The two files of the batch-effect stage
   it uses (`*_fov_summary.csv` for `mean_ls`, `*_cell_overview.csv` for that comparison) are read from
   `--batch-effect-root/<run>/` or from `evaluation/batch_effect/` of the run folder; before that stage
   has run, `mean_ls` is NaN and the comparison is left out. `--collect` builds `per_fov_signals.csv`
   (filling `mean_ls` once the summary exists) and `per_fov_tissue_composition.csv`.
5. `fit_signal_drift.py --run <run> --obs_dir <folder of step 4> [--intercepts-root <folder>] [--fov-order <csv>]`: the fits (`--fov-order`: a CSV with the columns fov and order; the FOV rank is then the rank of that order).
   Per-cell signals: the mixed-effects model of the pipeline (tissue fixed effect, FOV random intercept,
   statsmodels MixedLM, Powell, maximum likelihood, ML, and restricted maximum likelihood, REML); drift = regression of the REML intercepts on the FOV rank;
   cross-signal readout = Pearson correlation of those intercepts with the library-size intercepts of the
   raw-count layer (`--intercepts-root/<run>/*_random_intercepts.csv`, default: the file of the run folder).
   Per-FOV signals: ordinary least squares on the FOV rank with the tissue composition as covariates (one
   level as reference; reported with at least K + 3 FOVs for K levels); drift and cross-signal readout as
   partial correlations given the composition. Per run, Benjamini-Hochberg across the signals within the
   slide (`drift_p_rank_bh`, `cross_p_bh`). Sensitivities of the negative probes: cells before quality
   control; log area as an offset (outside every adjustment).
   `--collect [--tables <folder of the per-run tables>]` builds `signal_drift_summary.csv` and
   `signal_intercepts.csv` in `--out` and adds the adjustment across slides: one Benjamini-Hochberg family
   per question (drift; correlation with library size) over all slides and the six reported signals
   (negative, system, DAPI, area, density, assignment; the other channels are not in it), columns
   `in_bh_family_across_slides`, `drift_p_rank_bh_across_slides`, `cross_p_bh_across_slides`.
6. `summarize_results.py --fits <folder of step 5> [--adjustment across_slides|within_slide]`: the counts
   behind the result sentences (`results_by_signal.csv`, `results_by_slide.csv`, `results_sensitivity.csv`,
   `results_digest.md`), by default with the adjustment across slides.
7. `figures/supp_figure_fov_signals.py --fits <folder of step 5> --out <folder> [--stem <name>]`: the figure
   (SVG with editable text, PDF and 300 dpi PNG) and its Source Data, one CSV per panel
   (`<stem>_source_data_<a to e>.csv`), with the calls of the adjustment across slides and, per test, the
   number of FOVs and the degrees of freedom (checked against the P of the fits table). It saves through
   `figures/svg_text.py` (`--svg-text-dir` names another folder that holds it). `collect_and_plot.sbatch`
   runs the two `--collect` calls and steps 6 and 7 in one job.

## A whole cohort in one go

`run_cohort.sh` submits steps 3 to 7 (and step 2 for the runs named with `--recompute-intensity`) for every run of
`datasets.csv` on a cohort root, as chained SLURM jobs, in two stages:

    bash run_cohort.sh tables --cohort <root> --configs <folder> --bistro <checkout> --out <folder> \
         --waiters <table: run, any column, job id> --intensity <folder of step 2> \
         [--recompute-intensity <run,run>] [--images <folder of step 0>]
    bash run_cohort.sh fits --cohort <root> --configs <folder> --out <folder> \
         [--intercepts-root <folder>] [--after <job ids, colon separated>] [--images <folder of step 0>]

`tables` needs the metadata of each run only (`norm/`) and starts each run after the job named for it in
the waiter table. `fits` needs the library-size intercepts of the batch-effect stage
(`<intercepts-root>/<run>/*_random_intercepts.csv`, or `evaluation/batch_effect/` of the run folder) and
ends with the collected tables, the digest, the figure and the inventory. The job ids are written to
`<out>/jobs/`. The script reads the scheduler options of the site (account, partition and QOS, the quality of service) from
`FOV_SIGNALS_SBATCH` and the interpreter from `FOV_SIGNALS_PYTHON`.

## What depends on the pipeline run

The DAPI table is keyed by the vendor's cell identifiers and holds every segmented cell, so it only has to
be recomputed when a store or an export changes. The assignment fraction depends on the run through the FOV
of each cell only. The per-cell frame, the per-FOV table and the fits read the run's metadata and its
library-size intercepts and are recomputed per run (`--run`), one slide at a time if needed.

## Environment

Python 3.11 with tifffile 2024.9.20, rasterio 1.3.9, shapely 2.0.4, zarr 2.15.0, pyarrow
16.1.0, numba 0.61.0, statsmodels 0.14.2 and pandas 2.0.0. Nothing is random: no seed is drawn.
