# Spatial niches across preprocessing pipelines

Does the choice of normalization change the cellular niches a spatial clustering method finds?
A BISTRO run with `-profile full` executes the niche step itself (processes
`niche_identification` and `niche_pairwise_ari`). The experiment calls the same module
(`bin/evaluation/niche_identification.py`) on every normalized layer of the 21 benchmark
slides and compares the layers with four diagnostics. Tissue regions are drawn region
annotations: on the Xenium slides the areas a pathologist delineated on H&E (hematoxylin and
eosin) images, on the six CosMx colon slides the region polygons released with the data;
cellular niches are the clusters BANKSY infers.

The job scripts are written for a SLURM cluster. The cohort root (`--root`, default: the
environment variable `BISTRO_OUTPUT_ROOT`), the output root (`--out`), the BISTRO checkout
(`--bistro_repo`) and the scheduler options of the site (`--account`, `--partition`, `--qos`)
are options; the jobs call the interpreter named by `BISTRO_PYTHON` (default: `python`).

## Design

**Model.** Per slide and layer: the layer restricted to its highly variable genes (HVGs) at
the default threshold (the column of the layer in `hvg/top_0.75_selected_hvg_per_method.csv`);
BANKSY (pybanksy 1.3.4) with `k_geom` 15, scaled Gaussian decay and the azimuthal Gabor filter
of order 1; mixing parameter lambda 0.2 and 0.8, and lambda 0 as the non-spatial baseline (the
z-scored own expression alone); PCA (principal component analysis) to 20 components; Leiden at resolution 0.5, 0.8 and 1.0
with the clustering stack of the HVG benchmark (15 nearest neighbours on the embedding, seed
1234). Nine partitions per layer; the settings are fixed and never tuned per slide or layer.

**Diagnostics**, per partition:

1. Enrichment of each niche within each drawn region on the labelled cells,
   `E_kr = n_kr N / (n_k n_r)`, as log2, summarized per layer as the mean over regions of the
   largest log2 enrichment of any niche in that region. Its upper bound on a slide, the mean over
   regions of `log2(N / n_r)`, is reached when every region holds a niche that lies entirely
   within it.
2. CHAOS (spatial chaos score): on coordinates standardized per axis within the slide, the
   mean over all cells of the distance to the nearest cell of the same niche. Lower is more
   continuous; comparable within a slide only.
3. Pairwise adjusted Rand index (ARI) between the layers at the same setting, on shared cells,
   and the mean ARI of each layer against the others.
4. Within each region that spans at least two fields of view (FOVs), the normalized mutual
   information (NMI) between niche and FOV; the mean over regions weighted by their number of cells.

The number of niches and the ARI between adjacent settings of the same layer are written
beside them. Every setting is also clustered with a second Leiden seed on the same graph; the
ARI between the two partitions measures the reproducibility of the clustering step, the
reference against which the ARI between layers is read. Only the enrichment is agreement with an independent reference; the other three
describe internal consistency and agreement between layers.

**Slides** (`slides.csv`). The 21 benchmark slides. All four diagnostics on the slides with
drawn regions (`regions` = `pathologist` in `slides.csv`): the seven Xenium slides and the six CosMx colon slides
(CosMx-Colon-18k-11, -12, -21 to -24). Diagnostics 2 and 3 only where the region labels are
computational: BANKSY clusters on CosMx-NormalPancreas-18k and the four MERSCOPE slides (run
folders `MERFISH-*`), vendor-computed niches on the two CosMx liver slides and
CosMx-PrefrontalCortex-6k. Two caveats: on Xenium-OvarianCancer-5K 30.5 percent of the cells
lie outside the annotated regions; the region codes of the CosMx colon slides have no legend on
disk, so their region diagnostics are computed but not drawn (`--exclude_region_runs` of
`figures/supp_figure_niches.py`). `aggregate_niches.py --out` takes one or several output
roots; a run found in more than one is read from the last.

**Statistics.** Descriptive: every value is one slide, layer and setting; layers are ranked
within a slide; nothing is averaged across slides and no test is run.

## Files

| File | What it does |
|---|---|
| `slides.csv` | the slide set, whether the regions are pathologist or computational, caveats |
| `resources.csv` | CPUs, memory and time limit per layer task and slide, with the peak memory and the longest task where they were measured |
| `run_niches.py` | one run: checks the inputs, writes and submits one array task per layer and a dependent job for the pairwise ARI |
| `launch_all.py` | `run_niches.py` over the slides of `resources.csv`, then the jobs that write the tables and the figure |
| `aggregate_niches.py` | the long tables over all runs, the rankings, the job costs, the rows for the reference table |
| `../../figures/supp_figure_niches.py` | the figure of the paper (Supplementary Figure 21, panels a to h), Source Data per panel; `--split_before e` cuts it into two pages, `--split_before e fg` into three (21 slides; with `--page_width 170` each page fits 170 x 175 mm); `--layout onepage` draws a to h on one page of 180 x 255 mm (21 slides; d and h as matrices, e as a grid with one key matrix; Source Data of d and h only); `--panel maps` and `--panel enrichment` draw the maps of a or the matrices of b alone, without a letter, on a page of `--panel_size` (default 118 x 46 mm and 62 x 46 mm), with their Source Data; `--values` writes the numbers that describe c, d and h |

The run to config and dataset-name mapping comes from `datasets.csv` at the repository root;
the region file, the H&E alignment and the pixel size are read from the sample config of the
run in the BISTRO repository. Nothing is written into a run folder.

## How to run

```bash
PY=python
ROOT=<cohort output root>
OUT=<output root>
BISTRO=<a BISTRO checkout that holds bin/evaluation/niche_identification.py>
# the six CosMx colon slides, whose region diagnostics are computed but not drawn
COLON="CosMx-Colon-18k-11 CosMx-Colon-18k-12 CosMx-Colon-18k-21 CosMx-Colon-18k-22 CosMx-Colon-18k-23 CosMx-Colon-18k-24"

# one slide: the 11 layers, then the pairwise ARI
env -u PYTHONPATH $PY run_niches.py --run Xenium-Colon-300 --root $ROOT --out $OUT --bistro_repo $BISTRO \
    --mem 5G --time 00:45:00 --submit

# every slide with the resources of resources.csv, then the tables and the figure
env -u PYTHONPATH $PY launch_all.py --root $ROOT --out $OUT --bistro_repo $BISTRO --collect \
    --hide_region_diagnostics "${COLON// /,}" --submit

# the same on a cohort that is still being computed: the tasks of a run wait for its waiter job
env -u PYTHONPATH $PY launch_all.py --root $ROOT --out $OUT --bistro_repo $BISTRO \
    --waiters <waiters.tsv> --collect --status final \
    --hide_region_diagnostics "${COLON// /,}" --submit

# tables and figure by hand
env -u PYTHONPATH $PY aggregate_niches.py --out $OUT --dest $OUT/tables --sacct \
    --hvg_benchmark_csv <aggregate output>/hvg_benchmark.csv
env -u PYTHONPATH $PY ../../figures/supp_figure_niches.py --tables $OUT/tables --out $OUT \
    --root $ROOT --dest $OUT/figures --stem supp_figure_niches \
    --exclude_region_runs $COLON [--split_before e [fg] | --layout onepage] [--page_width 170] [--values <csv>] \
    [--panel maps|enrichment [--panel_size WIDTH HEIGHT]]
```

`--root` selects the cohort; the same commands with another `--root` and a new `--out` run the
analysis on another cohort. `--account`, `--partition` and `--qos` are passed on to the job
scripts. `--layers` and `--exclude_layers` restrict the layers. Without
`--submit` the job scripts are written and nothing is submitted. `--waiters` names a
tab-separated table (run, driver_jobid, waiter_jobid): the layer tasks of a run start when its
waiter job has ended successfully and locate their inputs at that moment; the tables are then
written once after the pairwise jobs and again, with the spatial coherence of the HVG
benchmark, when the driver jobs have ended.

The job scripts carry `--requeue`. A requeued task resumes: the embedding of each lambda and
every finished setting are checkpointed under `<out>/<run>/checkpoints/<layer>/`. A checkpoint
written with other parameters or another input file is refused, so a new cohort needs a new
`--out`.

## Outputs

Per run, in `<out>/<run>/` (prefix `<dataset>_niche_`): `labels_<layer>_lambda<l>_res<r>.csv`
(cell_ID, niche), `enrichment_...csv` and `counts_...csv` (niches by regions),
`summary_<layer>.csv`, `stability_<layer>.csv`, `seed_replicates_<layer>.csv`,
`fov_nmi_<layer>.csv`, `timing_<layer>.csv`,
`pairwise_ari_lambda<l>_res<r>.csv`, `mean_ari.csv`, and `<dataset>_cell_regions.csv`.
`<out>/jobs.tsv` lists every submitted job with its script and the commit of the module.

Aggregated, in `--dest`: `niche_summary.csv` (one row per run, layer and setting, each
diagnostic also as the difference from lambda 0 of the same layer and resolution),
`niche_pairwise_ari.csv`, `niche_enrichment.csv`, `niche_stability.csv`,
`niche_seed_replicates.csv`, `niche_fov_nmi.csv`,
`niche_rankings.csv`, `niche_rank_agreement.csv` (Spearman correlation, per slide and setting,
between the ranking of the layers by a niche diagnostic and by the spatial coherence of the
HVG benchmark), `niche_timing.csv`, `niche_jobs.csv` (sacct), `reference_rows_niche.csv`.

## Implementation notes

- The module's default engine keeps the three blocks of the BANKSY matrix (own expression,
  neighbour mean, azimuthal Gabor filter term) in single precision and computes the PCA
  exactly from their covariance, so the matrix of each lambda is never held in memory. It
  reproduces the matrix of pybanksy's `generate_banksy_matrix` and scikit-learn's PCA of it
  (tests of the BISTRO repository, `tests/test_niche_identification.py`); `--engine pybanksy`
  runs that reference path, at about three times the memory on a 300-gene panel and more on
  larger ones.
- pybanksy 1.3.4 computes the filter term of order 1 over `2 k_geom` neighbours and without
  centring the neighbourhood; the module reproduces this.
- The gene names of the layer files are matched to the HVG mask after the replacement
  `hvg_upset_plot.py` applies (the characters `-`, `/`, space, `:` and `_` become a dot).
