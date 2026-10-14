# BISTRO-benchmark

The cross-platform benchmark of the BISTRO (Bias Identification in Image-based Spatial
Transcriptomics) manuscript, as code: it aggregates individual BISTRO runs into the
benchmark of 21 slides from 14 public datasets, builds the reference table that ships with
BISTRO, and holds the code of the manuscript figures (the panels still drawn elsewhere are
listed in `figures/README.md`).

**The split.** [BISTRO](https://github.com/digitalpathologybern/BISTRO) is the tool: an
integrative preprocessing and diagnostic pipeline for imaging-based spatial
transcriptomics (iST) that runs end to end on one dataset and ends in a diagnostic report
with a decision summary. BISTRO-benchmark is the house of the benchmark: it takes the
output folders of many BISTRO runs (one per slide), turns them into cross-dataset tables,
computes from the same run folders, with BISTRO's own `collect_run_metrics`, the reference
values the BISTRO report positions a new dataset against, and draws the manuscript
figures. The tables are the pipeline's own, except the derived ones (`fov_drift`,
`hvg_selection_patterns`, `pc1_mean_correlation`, `binned_cv`, `pc1_loading_similarity`
and the mean ARI (adjusted Rand index) matrix), which recompute what the figures need from
the pipeline's per-gene, per-FOV (field of view) and per-run files (two of them repeat
quantities the pipeline also writes, see `aggregate/README.md`); nothing in BISTRO depends
on this repository except the reference table it receives from it. This is a repository
of scripts and notebooks, not a package.

## Layout

```
BISTRO-benchmark/
├── README.md               this file
├── LICENSE                 MIT, the same as BISTRO
├── datasets.csv            the 21 benchmark slides: dataset, slide, run folder, config,
│                           platform, panel, tissue, pipeline commit, source web address
├── env.example.sh          template of the roots; copy it to env.local.sh and source it
├── aggregate/              one command: run folders -> cross-dataset tables
│   ├── aggregate_runs.py
│   ├── README.md           table catalogue, derived quantities, what used to be inline
│   └── output/             the tables (ignored by git, regenerated from the runs)
├── reference/              builds benchmark_reference_<date>.csv for the BISTRO report
│   ├── build_reference.py
│   ├── benchmark_reference_2026-10-11.csv   provisional, 20 slides
│   └── benchmark_reference_2026-10-11.json  its provenance sidecar
├── figures/                the manuscript figure notebooks (Figure 1C, 3A to 3D and
│                           3F, the radar plots of Figure 4B and Supplementary Figure
│                           11, and the TMA (tissue microarray) analysis panels are
│                           still outside: task list of figures/README.md)
│   ├── bistro_benchmark_paths.py   roots and run list for the notebooks
│   ├── figure1.ipynb ... figure5.ipynb, figure_supplementary.ipynb
│   ├── README.md           panel by panel: what each notebook reads and writes
│   └── output/             figure files (ignored by git)
├── application/            placeholder for the in-house TMA analysis
└── configs/                placeholder for the exact BISTRO settings of the runs
```

## The benchmark

`datasets.csv` lists the 21 slides: ten CosMx (six colorectal cancer slides of the Crowell
et al. whole transcriptome (WTx) release, liver cancer, normal liver, normal pancreas,
prefrontal cortex), seven Xenium (three 313-plex breast cancer slides, the Prime 5K breast,
ovarian and cervical cancer slides, healthy colon) and four MERSCOPE (Alzheimer's disease
brain; colon, liver and lung cancer).
The `run` column names the output folder of each BISTRO run under the output root; it is
the only key the aggregation uses, so nothing else under that root is ever read. The 14
datasets follow the manuscript's count, which takes the liver cancer and normal liver
slides of one vendor release as two datasets.

The in-house colorectal cancer tissue microarray (CRC TMA) of the manuscript's application
section is not part of the benchmark and no identifier of it (block, patient, core, slide,
file or run name) is recorded anywhere in this repository. The notebook cells that analyse
it read its run folder and files from the environment variables `BISTRO_TMA_*`.

## How to run each part

### 0. Configuration

The notebooks take their roots from environment variables with a documented default
(`figures/bistro_benchmark_paths.py` is the reference); the two scripts take them as
command line arguments, as in the commands below. `env.example.sh` is the template of
these variables: copy it to `env.local.sh` (ignored by git), fill in the roots of your
site and source it.

```
cp env.example.sh env.local.sh      # then edit the values
source env.local.sh
```

| Variable | Meaning |
|---|---|
| `BISTRO_OUTPUT_ROOT` | the BISTRO runs, one folder per run (`run` column of `datasets.csv`) |
| `BISTRO_DATA_ROOT` | the public datasets as the pipeline consumed them (zarr archives, annotations, images); the raw-data figures read it, and the defaults of `BISTRO_SCRNASEQ_STATS_DIR` and `BISTRO_LEGACY_PICKLE_DIR` derive from it |
| `BISTRO_TABLES_DIR` | the aggregated tables (default `aggregate/output`) |
| `BISTRO_FIGURES_DIR` | where the notebooks write figure files (default `figures/output`) |
| `BISTRO_SIM_OUTPUT_ROOT`, `BISTRO_SIM_ZARR_ROOT`, `BISTRO_SIM_CHECKPOINT_DIR` | the simulation study (runs, archives, legacy pickles) |
| `BISTRO_SCRNASEQ_STATS_DIR` | per dataset scRNA-seq (single-cell RNA sequencing) mean and variance statistics |
| `BISTRO_LEGACY_PICKLE_DIR` | legacy per slide pickles of the batch effect model (power analysis) |
| `BISTRO_TMA_RUN`, `BISTRO_TMA_ZARR`, `BISTRO_TMA_HE_PROPS`, `BISTRO_TMA_CLINICAL` | the in-house TMA: run folder name, archive, H and E (hematoxylin and eosin) proportion table, clinical table; set locally, never committed |
| `BISTRO_BENCHMARK_REPO` | this repository (default: inferred from the notebook location) |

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
plus a manifest of what every run provided. `aggregate/README.md` documents the source and
the main columns of every table and every derived recipe. About four minutes for the full
set on 20 runs; `--tables light` skips the five tables that read the large per-gene and
per-cell files.

### 2. Build the reference table

```
python reference/build_reference.py \
    --per_run /path/to/per_run.csv --output_root "$BISTRO_OUTPUT_ROOT" \
    --bistro_dir /path/to/BISTRO --out reference/benchmark_reference_<date>.csv \
    --cohort 2026-09-17=b4d3f86 --cohort 2026-10-06=37eb65d \
    --status provisional --pending CosMx-Colon-18k-12
```

The builder computes every metric with `collect_run_metrics` of the BISTRO report
generator (`bin/report/generate_report.py` of the BISTRO checkout given in
`--bistro_dir`), so the benchmark values and the values of a new dataset never come from
two implementations. `--per_run` is the per-run accounting table of the cohort (run name,
status, platform, driver start), kept with the launch records on the cluster. The CSV (comma separated values) table and
its JSON (JavaScript Object Notation) sidecar are then copied into `reference/` of the BISTRO repository, which is how
the decision summary of every BISTRO report gets its benchmark strips.

### 3. Draw the figures

```
cd figures && jupyter lab
```

Run the configuration cell first in each notebook (`figure1.ipynb` is a note and has
none). `figures/README.md` lists, per notebook and cell, the panels, the tables or raw
files read and the files written.

## Provenance of the benchmark runs

| Cohort | Launched | BISTRO commit | Runs |
|---|---|---|---|
| 2026-09-17 cohort | 2026-09-17 to 2026-09-20 (finished 2026-09-21) | `b4d3f86` | 19 slides: 18 completed; colorectal slide 12 (`CosMx-Colon-18k-12`) failed (out of memory in `scTransformV2`) and is rerun with the cohort relaunch |
| 2026-10-06 runs | 2026-10-06 (finished 2026-10-07) | `37eb65d`, with `a9d741b` and the configs of `fbef189` in the working copy | the Xenium Prime 5K ovarian and cervical cancer slides, which joined the benchmark on 2026-10-11 |

The pipeline settings of every run are the `sample_configs/` files of BISTRO (column
`config` of `datasets.csv`): at `b4d3f86` for the 2026-09-17 cohort, and for the two
2026-10-06 runs the configs committed in `fbef189` the same day, which the drivers read
from the working copy (`fbef189` reproduces both runs). They will be copied into
`configs/`. The 2026-10-11 aggregation and the provisional reference table read the 20
completed runs; the sidecar `reference/benchmark_reference_2026-10-11.json` records the
commits, the slides and the pending run. After the planned relaunch of the whole cohort on
the current pipeline code, the tables and the reference are rebuilt and the reference
loses its provisional status.

The submission reported 19 slides from 12 datasets and 7.7 million cells (a total before
quality control, QC); the revised benchmark is 21 slides from 14 datasets, and the cell
totals are those of `aggregate/output/dataset_summary.csv` (after QC) and of the zarr
archives (before QC).

## Environment

Python 3.11 with pandas 2.0, numpy 1.26 and scipy 1.13 for the aggregation; the reference
builder also needs matplotlib 3.9 and a BISTRO checkout (it imports
`bin/report/generate_report.py`). The notebooks add matplotlib 3.9, seaborn, statsmodels,
tqdm and joblib, and the raw-data cells spatialdata, geopandas, shapely, tifffile,
scikit-image and pylibCZIrw. These are the versions of the py311 environment (Python 3.11)
on the Bern cluster, the kernel the notebooks name; no lock file is kept here.

## License

MIT, as BISTRO (see `LICENSE`).
