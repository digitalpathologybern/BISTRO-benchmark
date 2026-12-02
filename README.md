# BISTRO-benchmark

The code of the cross-platform benchmark of the BISTRO (Bias Identification in Image-based
Spatial Transcriptomics) manuscript. It does four things:

- it aggregates individual BISTRO runs into the benchmark of 21 slides from 14 public
  datasets (`aggregate/`);
- it builds the reference table that ships with BISTRO (`reference/`);
- it draws the data panels of the manuscript figures (`figures/`, with `experiments/`,
  `application/` and `scrnaseq/` for the analyses behind them);
- it runs the calibration simulations of the batch-effect tests (`calibration/`).

`figures/README.md` lists, panel by panel, what a script draws.

Nothing in BISTRO depends on this repository except the reference table it receives from
it. This is a repository of scripts and notebooks, not a package.

## Layout

```
BISTRO-benchmark/
├── README.md               this file
├── LICENSE                 MIT, the same as BISTRO
├── datasets.csv            the 21 benchmark slides (columns below)
├── env.example.sh          template of the BISTRO_* variables; copy it to env.local.sh and source it
├── envs/                   packages of the analyses beyond the environment of BISTRO
├── configs/                README: where the BISTRO settings of the runs are
├── aggregate/              one command: run folders -> cross-dataset tables
│   ├── aggregate_runs.py
│   ├── README.md           table catalogue and the derived quantities
│   └── output/             the tables (ignored by git, regenerated from the runs)
├── reference/              the reference table of the BISTRO report and its builder
│   ├── build_reference.py
│   ├── benchmark_reference_2026-12-01.csv   the 21 slides of the cohort of 2026-11-11
│   └── benchmark_reference_2026-12-01.json  its sidecar: commits, slides, slides per metric
├── figures/                scripts that draw the data panels
│   ├── README.md           panel by panel: script, command and inputs
│   ├── bistro_benchmark_paths.py   roots and run list from the BISTRO_* variables
│   ├── display_names.py    names of the slides and methods as the figures print them
│   ├── data/               per-slide summaries of Figure 1c
│   ├── figure1.ipynb ... figure5.ipynb, figure_supplementary.ipynb   interactive versions
│   ├── tests/, test_*.py   tests on synthetic inputs
│   └── output/             figure files (ignored by git)
├── scrnaseq/               human single-cell comparison manifest, QC (quality control) and statistics
├── experiments/            nine analyses beyond the aggregation, one folder each
├── application/            analysis of the in-house TMA (tissue microarray)
└── calibration/            simulations that calibrate the batch-effect tests
```

## The benchmark

`datasets.csv` lists the 21 slides: ten CosMx (six colorectal cancer slides of the Crowell
et al. whole transcriptome (WTx) release, liver cancer, normal liver, normal pancreas,
prefrontal cortex), seven Xenium (three 313-plex breast cancer slides, the Prime 5K breast,
ovarian and cervical cancer slides, healthy colon) and four MERSCOPE (Alzheimer's disease
brain; colon, liver and lung cancer). The 14 datasets follow the manuscript's count, which
takes the liver cancer and normal liver slides of one vendor release as two datasets.

| Column | Content |
|---|---|
| `dataset` | the dataset of the slide (14 labels) |
| `slide` | short key of the slide in the notebooks; the names that the figures and Supplementary Tables 2 to 4 print are in `figures/display_names.py` |
| `run` | output folder of the BISTRO run under the output root; the only key the aggregation uses, so nothing else under that root is ever read |
| `config` | configuration of the run: `sample_configs/<config>.config` of BISTRO |
| `dataset_name` | the `datasetName` the pipeline writes into its files |
| `platform`, `panel`, `tissue` | CosMx, Xenium or MERSCOPE; plex name of the panel, followed by the number of custom add-on targets that the name does not count (`5k Prime plus 100 custom`, `6k plus 200 custom`), the exact numbers of targets being in Supplementary Tables 2 to 4; organ and state |
| `cohort_date`, `bistro_commit` | the cohort the results of the paper were computed from and the commit of BISTRO of its runs |
| `batch_effect_commit`, `niche_commit` | the commits of BISTRO that computed the batch-effect evaluation and the spatial niche step of the slide (see [Provenance](#provenance-of-the-results)) |
| `source_url`, `source_note` | address of the public release (`not available` where none is recorded) and what identifies the slide in it |

The per-slide cell and gene counts before and after QC that Figure 1c shows are in
`figures/data/figure1c_slide_metrics.csv`; the after-QC counts of the run folders are in
`dataset_summary.csv` of the aggregation.

The in-house colorectal cancer tissue microarray (CRC TMA) of the manuscript's application
section is not part of the benchmark and no identifier of it (block, patient, core, slide,
file or run name) is recorded anywhere in this repository. The scripts and notebook cells
that analyse it read its run folder and files from the environment variables
`BISTRO_TMA_*`.

## Inputs

Everything here is computed from files that are not part of the repository. The run
folders and the processed inputs of the public runs are not deposited. The releases of the
21 slides are public: `datasets.csv` names them and gives their address where one is
recorded. The table gives, for each input, where it comes from.

| Input | Given by | Where it comes from |
|---|---|---|
| Run folders of the 21 benchmark slides | `BISTRO_OUTPUT_ROOT`, one folder per `run` of `datasets.csv` | BISTRO, run once per slide with the sample configuration of the slide and `-profile full`. Not deposited. |
| Input stores of the public slides (quality-controlled SpatialData zarr archives) and their images | `BISTRO_DATA_ROOT`, and the paths of the sample configurations | Built from the public releases that `datasets.csv` lists (`source_url`, `source_note`), in the format that the README of BISTRO describes. Not deposited. |
| Tissue annotations of the public slides | the paths of the sample configurations; `BISTRO_HE_ANNOTATION_DIR` for the Xenium slides | One of three sources: region polygons or niche labels of the release (the six CosMx colon slides, the two CosMx liver slides, the prefrontal cortex slide); regions that a pathologist delineated for the manuscript on the H&E (hematoxylin and eosin) images of the seven Xenium slides; domains computed on the raw counts with BANKSY, a spatial clustering method (CosMx pancreas, the four MERSCOPE slides). The column `Tissue annotation` of `experiments/cohort_design_table/output/supp_table_cohort_design.csv` names the source of each slide. Not deposited. |
| Files of the public releases that experiments read beside the stores (panel files, count matrices, transcript tables, FOV (field of view) position files, images) | `--data-root` (default `BISTRO_DATA_ROOT`), the paths that the sample configurations and the run folders record, `--images` of `experiments/fov_signals` | The releases that `datasets.csv` lists, as downloaded, and for the six CosMx colon slides the nuclear stain images of the Zenodo records that `experiments/fov_signals/README.md` lists. Read by `experiments/custom_genes`, `experiments/cohort_design_table`, `experiments/fov_provenance` and `experiments/fov_signals`. Not part of the repository. |
| Reference profiles of the cell-type annotation | `scReferenceFile` of the sample configurations; `CC_REFERENCE` of `experiments/compute_cost/make_subsamples.sbatch` | Built from public single-cell datasets or vendor cell profiles (Methods of the manuscript, "Reference profiles for cell type annotation in iST data"). Not part of the repository. |
| Outputs of BISTRO runs of seven Xenium and MERSCOPE slides with pseudo-FOVs (FOVs assigned by rasterizing the cell centroids on a grid) | `--pseudo-root` of `experiments/fov_provenance` | BISTRO, run on those slides with that FOV assignment; `experiments/fov_provenance/README.md` names the slides and the folders read. Not deposited. |
| The code and the sample configurations of BISTRO | `BISTRO_DIR`, `BISTRO_CHECKOUT`, `BISTRO_PIPELINE_UTILS`, and the options of the scripts that name a checkout or its `sample_configs/` folder | A checkout of the [BISTRO repository](https://github.com/digitalpathologybern/BISTRO). |
| Per-run accounting table | `--per_run` of `reference/build_reference.py` | `per_run.csv`, written by `experiments/compute_cost/account_cohort.py` from the scheduler accounting of the runs. Not part of the repository. |
| Files of the spatial niche step | `--niche_root` of `reference/build_reference.py`, `--out` of `experiments/spatial_niches/aggregate_niches.py` | `evaluation/niche/` of a run, or the output root of `experiments/spatial_niches/run_niches.py`, which calls the niche module of BISTRO on the layers of a run folder. Not part of the repository. |
| scRNA-seq (single-cell RNA sequencing) statistics | `BISTRO_SCRNASEQ_STATS_DIR` | Written by `scrnaseq/` from the public datasets of `scrnaseq/datasets.csv`, which its workflow retrieves. |
| Simulated slides and their BISTRO runs | `BISTRO_SIM_ZARR_ROOT`, `BISTRO_SIM_OUTPUT_ROOT` | The simulation study of the manuscript (Methods, "Simulations"). No script of this repository generates them. |
| Pickles with the results of the batch-effect model (`*_library_size_stats.pkl`), one per simulated archive and one per slide | `BISTRO_SIM_CHECKPOINT_DIR`, `BISTRO_LEGACY_PICKLE_DIR` | Read only by the power-analysis cell of `figures/figure_supplementary.ipynb`. No script of this repository or of BISTRO writes them. |
| Gene sets | `--gene-sets` of `experiments/pathway_random`, the output folder of `experiments/custom_genes` | Exported from the local msigdbr cache by `experiments/pathway_random/export_gene_sets.R` and `experiments/custom_genes/export_msigdb_sets.R`. |
| Run folder, archive and tables of the in-house TMA | `BISTRO_TMA_RUN`, `BISTRO_TMA_ZARR`, `BISTRO_TMA_HE_PROPS`, `BISTRO_TMA_CLINICAL` | The in-house cohort; the Data availability statement of the manuscript says what is available. No file of it is in this repository. |
| Core sequence file of `calibration/` (`C6c_tma_fov_patient_sequence.csv`: which cores of the TMA share a patient, in FOV order) | `BISTRO_CALIBRATION_DATA`, the folder that holds it | Derived from the cell metadata of the TMA run, the patient recoded to a rank (`calibration/README.md`). No script of this repository writes it, and it is not part of the repository. |

Bundled with the repository: the reference table and its sidecar (`reference/`), the
per-slide summaries of Figure 1c (`figures/data/`), the manifest of the scRNA-seq
comparison (`scrnaseq/datasets.csv`), and the curated inputs and the output of the cohort
design table (`experiments/cohort_design_table/`).

## How to run each part

### 0. Configuration

Scripts take their roots from options and, where an option is left out, from environment
variables; the notebooks take them from `figures/bistro_benchmark_paths.py`. `env.example.sh`
is the template of the variables: copy it to `env.local.sh` (ignored by git), fill in the
roots of your site and source it.

```
cp env.example.sh env.local.sh      # then edit the values
source env.local.sh
```

| Variable | Meaning |
|---|---|
| `BISTRO_BENCHMARK_REPO` | this repository (default: found from the location of the file that reads it; `experiments/tma_power/run_power.sbatch` requires it) |
| `BISTRO_OUTPUT_ROOT` | the BISTRO runs, one folder per run (`run` column of `datasets.csv`) |
| `BISTRO_DATA_ROOT` | the public datasets as the pipeline consumed them (zarr archives, annotations, images); the raw-data figures read it, and the defaults of `BISTRO_SCRNASEQ_STATS_DIR` and `BISTRO_LEGACY_PICKLE_DIR` derive from it |
| `BISTRO_DIR` | a checkout of the BISTRO repository: `calibration/` and `experiments/tma_power` import its functions, and its `sample_configs/` folder is the default of `experiments/cohort_design_table/build_design_table.py` and `figures/supp_figure_snr.py` |
| `BISTRO_TABLES_DIR` | the aggregated tables (default `aggregate/output`) |
| `BISTRO_FIGURES_DIR` | where figure files are written (default `figures/output`) |
| `BISTRO_SIM_ZARR_ROOT`, `BISTRO_SIM_OUTPUT_ROOT` | the simulated slides and their BISTRO runs |
| `BISTRO_SCRNASEQ_STATS_DIR` | per-dataset scRNA-seq mean and variance statistics, the output folder of `scrnaseq/` |
| `BISTRO_SIM_CHECKPOINT_DIR`, `BISTRO_LEGACY_PICKLE_DIR` | pickles with the results of the batch-effect model, one per simulated archive and one per slide, which the power-analysis cell of `figures/figure_supplementary.ipynb` reads |
| `BISTRO_HE_ANNOTATION_DIR` | folder, under `BISTRO_DATA_ROOT`, of the pathologist annotations of the Xenium slides (default `HE_Annotations`) |
| `BISTRO_PIPELINE_UTILS`, `BISTRO_PATHWAY_RATIO_DIR`, `BISTRO_PROXIMITY_CSV` | inputs of single figure scripts: the `utils/` folder of BISTRO (`figures/supp_figure_pairs.py prepare`), the output of `experiments/pathway_random` (`figures/figure4.py`, `figures/supp_hvg.py`), the per-patient proximity table of the TMA (`figures/point_summaries.py`) |
| `BISTRO_TMA_RUN`, `BISTRO_TMA_ZARR`, `BISTRO_TMA_HE_PROPS`, `BISTRO_TMA_CLINICAL` | the in-house TMA: run folder name, archive, H&E proportion table, clinical table; set locally, never committed |
| `BISTRO_PYTHON`, `BISTRO_R_MODULES`, `BISTRO_CHECKOUT` | job scripts: the interpreter they call (default `python`), the environment modules that provide R (default none), and the BISTRO checkout of `experiments/compute_cost/make_subsamples.sbatch` (default `BISTRO_DIR`) |
| `BISTRO_CALIBRATION_OUT`, `BISTRO_CALIBRATION_DATA` | `calibration/`: output folder (default `calibration/out`) and folder of the core sequence file, which is not part of the repository (default `calibration/data`) |
| `BISTRO_SCRNA_SCRIPT_DIR`, `BISTRO_SCRNA_MANIFEST`, `BISTRO_SCRNA_PREVIOUS_STATS` | `scrnaseq/process_dataset.R`: folder of its helper script and manifest, the manifest itself, and an optional folder of statistics files to compare with |

The job scripts (`*.sbatch`, `*.sh`) are written for a SLURM cluster. Account, partition
and QOS (quality of service) are given to `sbatch` or set as `SBATCH_ACCOUNT`,
`SBATCH_PARTITION` and `SBATCH_QOS`; the header of each script lists its other variables.

The [human single-cell comparison](scrnaseq/README.md) supplies the reference statistics
for Figure 3. Its workflow retrieves the versioned datasets, applies quality control and
writes a validated cohort table alongside raw and log-normalized summaries.

### 1. Aggregate the runs

```
python aggregate/aggregate_runs.py \
    --output-root "$BISTRO_OUTPUT_ROOT" --runs datasets.csv --out aggregate/output
```

Writes 18 tables (batch effect summaries and per-FOV intercepts, FOV drift, library size
per FOV and per tissue region, transformation summaries, HVG (highly variable gene)
benchmark, annotation agreement, pathway overlaps, HVG selection patterns, per-gene
statistics and the derived mean against PC1 (first principal component) correlations,
binned CV (coefficient of variation) and PC1 loading similarities, and a dataset summary)
plus a manifest of the runs read and the files a run lacks. `aggregate/README.md` documents
the source and the main columns of every table, every derived recipe and the panels that
read each table. About a minute and a half for the 21 runs; `--tables light` skips the five
tables that read the large per-gene and per-cell files.

### 2. Build the reference table

```
python reference/build_reference.py \
    --per_run /path/to/per_run.csv --output_root "$BISTRO_OUTPUT_ROOT" \
    --bistro_dir "$BISTRO_DIR" --out reference/benchmark_reference_<date>.csv \
    --cohort 2026-11-11=03b7316 --status final \
    --stage_commit batch_effect=f4e6587 \
    --stage_commit niche=29008ab --niche_root /path/to/niche_output --niche_hvg_threshold 0.75 \
    --niche_regions_not_reported CosMx-Colon-18k-11 --niche_regions_not_reported CosMx-Colon-18k-12 \
    --niche_regions_not_reported CosMx-Colon-18k-21 --niche_regions_not_reported CosMx-Colon-18k-22 \
    --niche_regions_not_reported CosMx-Colon-18k-23 --niche_regions_not_reported CosMx-Colon-18k-24
```

This is the command of `reference/benchmark_reference_2026-12-01.csv`, the table that ships
with BISTRO. It has 14,593 rows, one per slide, metric and, where it applies, normalization
layer, transformation and HVG fraction, with the columns `dataset`, `platform`, `layer`,
`transformation`, `hvg_fraction`, `metric`, `value`, `ci_lower`, `ci_upper`,
`bistro_commit` and `cohort_date`. It holds the 21 slides of the cohort of 2026-11-11; the
in-house TMA is never part of it.

The rows of the spatial niche step (8,316) cover all 21 slides: the number of niches, the
spatial chaos score and the mean ARI (adjusted Rand index) between the niches of a layer and those of the other
layers, for each of the 11 layers and 9 settings of the step (297 rows per slide). The
three metrics computed against region annotations (the normalized mutual information, NMI,
between niche and region, the mean over the regions of the largest enrichment of a niche
in the region, and the NMI between niche and FOV within regions) are in the table for the
seven Xenium slides (another 297 rows per slide); `--niche_regions_not_reported` leaves
them out for the six CosMx colon slides, whose region codes have no published legend. Not
every slide has every metric: the sidecar gives the number of slides per metric.

The builder computes every metric with `collect_run_metrics` of the BISTRO report
generator (`bin/report/generate_report.py` of the BISTRO checkout given in
`--bistro_dir`), so the benchmark values and the values of a new dataset never come from
two implementations. Its options:

- `--per_run` is the per-run accounting table of the cohort, `per_run.csv` of
  `experiments/compute_cost/account_cohort.py` (columns `run`, `pipeline_status`,
  `attempt_kind`, `platform` and `driver_start` among others). Only its completed runs are
  read, each from `<output_root>/<run>`. The sidecar records the checksum of the table.
- `--cohort DATE=COMMIT` gives the date of the cohort and the commit of BISTRO of its runs;
  the rows carry them in `cohort_date`, with the word of `--status`, and in
  `bistro_commit`.
- `--stage_commit GROUP=COMMIT` writes another commit into `bistro_commit` for the rows of
  one input group of the report generator (`batch_effect`, `hvg_benchmark`, `pathway`,
  `annotation_agreement`, `niche`): in the table that ships, `f4e6587` for the rows of the
  batch-effect evaluation and `29008ab` for the niche rows, the commits of BISTRO that
  computed those files.
- `--niche_root` names a folder with one subfolder per run that holds the files of the
  niche step: those that a run publishes in `evaluation/niche/`, which
  `experiments/spatial_niches/run_niches.py` writes into `<out>/<run>/`. The option needs
  `--stage_commit niche=COMMIT`. Run folders that hold `evaluation/niche/` are read without
  the option. `--niche_hvg_threshold` is the HVG fraction of the genes the step clustered.

The CSV (comma separated values) table and its JSON (JavaScript Object Notation) sidecar
are then copied into `reference/` of the BISTRO repository, which is how the decision
summary of every BISTRO report gets its benchmark values: the report reads the last of the
sorted `benchmark_reference_*.csv` names of that folder.

### 3. Draw the data panels

```
python figures/figure1.py
python figures/batch_effect_figures.py --tables "$BISTRO_TABLES_DIR" \
    --out "$BISTRO_FIGURES_DIR/panels" --only panels --panels 2j
```

`figures/README.md` lists, for every data panel of Figures 1 to 5 and for Supplementary
Figs. 1 to 23, the script, the command and the inputs. For Figures 1 to 5 a script writes
single panels (vector files with editable text, a PNG and the plotted values as CSV);
setting the panels side by side and lettering them is not part of this repository. Figure
1c can be generated directly from its bundled summary with `python figures/figure1.py`
from the repository root, without the aggregation step or original archives. The notebooks
`figure1.ipynb` to `figure5.ipynb` and `figure_supplementary.ipynb` hold interactive
versions of the plotting code, with layouts of their own; run the configuration cell of a
notebook first.

### 4. Experiments, application and calibration

Each folder has a README with its design, commands and outputs.

| Folder | What it holds |
|---|---|
| `experiments/` | Nine analyses beyond the aggregation (`experiments/README.md`): computational cost (Supplementary Fig. 18), pathway representation relative to random gene sets (Supplementary Figs. 11 and 23), the design table of the cohort (the design that Supplementary Tables 2 to 4 give), the custom add-on genes (Figure 4d, Supplementary Fig. 20), the batch-effect stage on existing run folders and the refits of the simulated slides (Figure 2m and 2n), the power of the drift test on the TMA (Figure 5c, Supplementary Fig. 14), FOV provenance, per-FOV quality-control signals (Supplementary Fig. 19) and spatial niches (Figure 4e and 4f, Supplementary Fig. 21). |
| `application/` | The analysis of the in-house TMA: cell-type composition, agreement with the H&E proportions and the hierarchical model of the cell-type proportions (the tables behind Figure 5d, 5e, 5g, 5h and 5i, Supplementary Figs. 16 and 17 and Supplementary Table 6). |
| `calibration/` | The simulations behind the Supplementary Methods section "Calibration of the FOV-effect test, the bootstrap interval and the drift test", with their seeds. |
| `scrnaseq/` | The human single-cell comparison: manifest, per-dataset quality control and statistics. |
| `configs/` | A README: the BISTRO settings of the runs are the files of `sample_configs/` of BISTRO. |

## Provenance of the results

The results of the paper were computed from the cohort of 2026-11-11: the 21 benchmark
slides, each run with its sample configuration (`sample_configs/` of BISTRO, column `config`
of `datasets.csv`) and `-profile full`. A run of one of these 21 configurations with that
profile executes every stage, the batch-effect evaluation, the HVG benchmark and the
spatial niche step included. The configuration of the in-house TMA, also a file of
`sample_configs/`, switches off the HVG benchmark and the niche step. `docs/manuscript.md` of
BISTRO describes the configurations and the launch settings.

`datasets.csv` and the sidecar of the reference table name the commits. All of them are
commits of the [BISTRO repository](https://github.com/digitalpathologybern/BISTRO).

| What | BISTRO commit | Recorded in |
|---|---|---|
| the runs of the 21 slides | `03b7316` | `cohort_date` and `bistro_commit` of `datasets.csv`; `pipeline_commits` of the sidecar |
| the batch-effect evaluation of the 21 slides | `f4e6587` | `batch_effect_commit` of `datasets.csv`; `stage_commits` of the sidecar |
| the spatial niche step of the 21 slides | `29008ab` | `niche_commit` of `datasets.csv`; `stage_commits` of the sidecar |
| the report generator that computed the metrics of the reference table | `7a9b438` | `bistro_commit_at_build` of the sidecar |
| the functions that the calibration simulations call | `9a3d22e` | `calibration/README.md` |

Every row of the reference table carries, in `bistro_commit`, the one of the first three
commits that computed it. The aggregation writes its own record,
`aggregation_manifest.json`, next to the tables.

## Environment and tests

Python: the environment of BISTRO (Python 3.11; `envs/environment.yml` and
`envs/requirements-lock.txt` of the BISTRO repository, with pandas 2.0.0, numpy 1.26.4,
scipy 1.13.1 and matplotlib 3.9.0) with the packages of `envs/requirements-analysis.txt`
installed on top (`pip install --no-deps -r envs/requirements-analysis.txt`). That file
pins the packages
that only analyses of this repository import (pylibCZIrw, rasterio, openpyxl, squidpy)
with the dependencies they add. The aggregation needs only pandas, numpy and scipy; the
reference builder imports the report generator of a BISTRO checkout, which also needs
matplotlib. The panels at their printed size need the font Arial.

R: the hierarchical model of the TMA (`application/tma_glmm.R`) runs in R 4.4.2 with the
packages of `envs/R_analysis_packages.csv` (glmmTMB 1.1.10, TMB 1.9.15, data.table 1.16.2,
jsonlite 1.8.9); `scrnaseq/README.md` lists the packages of the single-cell comparison.

```
python -m pytest -p no:cacheprovider
```

runs, from the repository root, the tests of `aggregate/`, `application/`, `experiments/`
and `figures/`: in process, on synthetic inputs and the bundled summaries of Figure 1c,
without network.

## License

MIT, as BISTRO (see `LICENSE`).
