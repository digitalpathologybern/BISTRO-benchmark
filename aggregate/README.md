# aggregate: from BISTRO runs to the cross-dataset tables

One command turns the run folders of the benchmark slides into the cross-dataset tables
that the figure scripts and notebooks of `figures/` read.

```
source ../env.local.sh             # your filled-in copy of ../env.example.sh (root README)
python aggregate_runs.py \
    --output-root "$BISTRO_OUTPUT_ROOT" \
    --runs ../datasets.csv \
    --out output/
```

`--output-root` (also `--root`) defaults to `BISTRO_OUTPUT_ROOT` and is required when
that variable is not set; `--runs` defaults to the `datasets.csv` of the repository, so
the same command runs on another cohort root by changing one argument.

`--runs` is `datasets.csv` (column `run` names the run folder under the output root;
`dataset_name` and `platform` fill `dataset` and `technology` where a pipeline file lacks
them, and `slide` goes into `dataset_summary.csv`) or a plain text file with one run
folder name per line. Only the listed runs are read: nothing else under the output root is
touched, which is how the in-house TMA (tissue microarray) stays out of every table.
`--tables` restricts the output to a comma separated list of table names, or to `light`
(everything but the five tables that read the large per-gene and per-cell files).
`--hvg-threshold` is the HVG (highly variable gene) fraction at which the pipeline wrote
its annotation agreement matrix (0.75 in every benchmark run).

A run whose folder or files are missing is reported and skipped. The manifest
`aggregation_manifest.json` written next to the tables records the output root, the run
list, the runs found, the files each run lacks, the row count of every table, the family
of the drift test (`drift_family`), the comparison of the bias shift with the pipeline's
(`bias_shift_check`) and the commit of this repository.

The 18 tables of the 21 benchmark runs take about a minute and a half. The five tables
that `light` leaves out read, one run at a time, the per-gene statistics file (up to
100 MB per run) and the per-cell metadata file (up to 450 MB per run). Only pandas, numpy
and scipy are needed. From the repository root,
`python -m pytest -p no:cacheprovider aggregate` runs the tests of the drift table on
synthetic intercepts.

## The tables

Every table except `annotation_agreement_mean.csv` (a method by method matrix) has `run`
(the run folder) as its first column and carries `dataset` (the `datasetName` the pipeline
wrote into its files) and `technology` (CosMx, Xenium or MERSCOPE). The other columns are
the pipeline's own, unchanged, unless the table is marked derived. The last column names
the panels of the manuscript drawn from the table, with the script that reads it; the
commands are in `figures/README.md`.

| Table | Source in each run folder | Rows | Read by |
|---|---|---|---|
| `batch_effect_summary.csv` | `evaluation/batch_effect/<dataset>_batch_effect_summary.csv` | one per normalization layer (11) | Figure 2b, 2e, 2h and 2j, Supplementary Figs. 8 and 15 (`figures/batch_effect_figures.py`) |
| `random_intercepts.csv` | `evaluation/batch_effect/<dataset>_random_intercepts.csv` | one per FOV (field of view) and layer | Figure 2c, 2f and 2i, Supplementary Fig. 9 (`figures/batch_effect_figures.py`); the source of `fov_drift.csv` |
| `fov_drift.csv` (derived) | `random_intercepts.csv` plus the columns of the summary | one per layer | Figure 2c, 2f, 2i and 2k, Figure 5c, Supplementary Figs. 9, 14f and 15 (`figures/batch_effect_figures.py`), Supplementary Fig. 19 (`figures/supp_figure_fov_signals.py`); `experiments/tma_power` (`--benchmark-drift`) and `experiments/fov_signals/compute_signals.py` (`--drift-table`); `experiments/batch_effect_stage/run_cohort.sh` runs this command on the outputs of its stage jobs and passes the table to `experiments/tma_power` |
| `fov_summary.csv` | `evaluation/batch_effect/<dataset>_fov_summary.csv` | one per FOV: `mean_ls` (mean library size), `n_cells`, `fov_center_x_um`, `fov_center_y_um` | Supplementary Fig. 6 (`figures/supp_figure_library.py`); `experiments/cohort_design_table/cohort_recount.py` (`--fov-summary`) |
| `tissue_ls.csv` | `evaluation/batch_effect/<dataset>_tissue_ls.csv` | one per tissue region: `mean_ls`, `std_ls` (standard deviation of the library size), `n_cells` | Supplementary Fig. 5 (`figures/supp_figure_library.py`) |
| `drift_comparison.csv` | `evaluation/batch_effect/<dataset>_drift_comparison.csv` | two per run (`scan_direction` `row` and `col`), on the Xenium slides only | no script of this repository |
| `transformation_summary.csv` | `evaluation/transformation/<dataset>_transformation_summary.csv` | one per normalization and transformation: `slope`, `spearman`, `lowess_r2` (LOWESS: locally weighted scatterplot smoothing), `binned_cv` (CV: coefficient of variation) | Figure 5d (`figures/figure_tma.py`) |
| `pc1_correlation.csv` | `evaluation/transformation/<dataset>_pc1_correlation.csv` | one per normalization and transformation: `correlation` (Spearman r of the mean and the absolute loading on PC1, the first principal component) | no script of this repository: the pipeline's own form of the quantity of `pc1_mean_correlation.csv` |
| `hvg_benchmark.csv` | `evaluation/hvg_benchmark/checkpoints/<layer>_<fraction>.csv`, deduplicated on layer and fraction | one per layer and HVG fraction, plus `delta_ari` = `hvg_stability` minus `random_stability_mean` | Figure 4b (`figures/figure4_clustering_stability.py`), Figure 4c (`figures/figure4.py`), Figure 5d (`figures/figure_tma.py`), Supplementary Figs. 12 and 13 (`figures/supp_hvg.py`); `experiments/spatial_niches/aggregate_niches.py` (`--hvg_benchmark_csv`) |
| `annotation_agreement.csv` | `evaluation/annotation_agreement/<dataset>_pairwise_ari_<threshold>.csv`, long format | one per method pair: `hvg_threshold`, `method_a`, `method_b`, `ari` (adjusted Rand index) | Supplementary Fig. 22b (`figures/point_summaries.py`, through `agreement_tables` of `figures/figure4.py`) |
| `annotation_agreement_mean.csv` | the mean of the matrices above over the runs, for the methods present in all of them | one matrix (index `method`) | no script of this repository: `agreement_tables` averages `annotation_agreement.csv` over the slides with a curated tissue annotation |
| `pathway_overlap.csv` | `pathway/pathway_analysis_top_<fraction>_HVG_<collection>.csv` | one per gene set, method, fraction and collection (`Hallmarks`, `CellAtlas`): `total_n_genes`, `total_genes_overlap`, `percentage_overlap` | keys `B` of `figures/figure4.py` and `S11` of `figures/supp_hvg.py` (radar displays the manuscript does not show); `experiments/pathway_random/check_aggregate.py` |
| `hvg_selection_patterns.csv` (derived) | `hvg/top_<fraction>_selected_hvg_per_method.csv` | one per selection pattern and fraction: one boolean column per method and `n_genes` with that pattern, `n_genes_total` in the run | Figure 4a (`figures/figure4.py`) |
| `gene_mean_variance.csv` | `evaluation/transformation/<dataset>_mean_variance_stats.csv`, layers `none` and `none-log(x+1)` only | one per gene and layer: `mean`, `variance` | Figure 3b and 3d (`figures/figure3_mean_variance.py`), Figure 3e (`figures/figure3_cohort_panels.py`); key `E` of `figures/figure3_cohort.py` (the same quantity in a layout of its own) |
| `pc1_mean_correlation.csv` (derived) | the same statistics file, every derived layer | one per layer: `normalization`, `transformation`, `n_genes`, `correlation` | Figure 3g (`figures/figure3_cohort_panels.py`), Supplementary Fig. 22a (`figures/point_summaries.py`); keys `G` and `GP` of `figures/figure3_cohort.py` (the same quantity in layouts of their own) |
| `binned_cv.csv` (derived) | the same statistics file | one per layer: `binned_cv` and `cv_capped5` | Figure 3h (`figures/figure3_cohort_panels.py`), Supplementary Fig. 10 (`figures/figure3_cohort.py`) |
| `pc1_loading_similarity.csv` (derived) | the same statistics file | one per method pair: `abs_pearson_r` of the per-gene PC1 loadings, `n_genes` | key `PC1` of `figures/supp_hvg.py` (a display the manuscript does not show) |
| `dataset_summary.csv` | `norm/fov_info.json`, `norm/<zarr>_counts.csv` (header only), `norm/<zarr>_metadata.csv` | one per run: `n_fovs`, `fov_source`, `n_genes`, `n_cells_after_qc`, `median_total_counts`, `median_genes_per_cell` and the metadata columns they came from | inventory of the slides after QC (quality control); `experiments/compute_cost/account_cohort.py` (`--datasets`). Figure 1c uses matrix-derived summaries in `figures/data/` because inherited cell metadata may predate gene filtering |

The reference builder reads the same pipeline files from the run folders, not these tables.

Cell counts before QC are not in the run folders (they live in the
`table` element of each zarr archive), so `dataset_summary.csv` holds after-QC counts
only.

Figure 5b, Figure 5c and Supplementary Figs. 14 and 15 also show the in-house TMA. Its
rows come from a second aggregation, made with a run list that also names the TMA run:
`figures/batch_effect_figures.py` reads that folder through `--tma-tables` and takes as
the TMA the one run that `datasets.csv` does not list.

## The derived quantities, exactly

`fov_drift.csv` carries, per run and layer, the drift of the per-FOV random intercept along
the acquisition order. The FOV index is the column `fov_index` of the intercepts table:
the rank of the FOV identifier or, for a run whose configuration names a FOV order file
(`fovOrderPath`), the rank of that order. For an intercepts table without the column, the
FOVs are sorted by their `fov` value and the index is their rank 0 to n minus 1. The
quantity of the paper is the first item; the two relative-bias regressions that follow are
written beside it.

* `slope_intercept_vs_index`, `se_intercept_vs_index`, `r_intercept_vs_index`,
  `p_intercept_vs_index`: ordinary least squares of `random_intercept` (u_j, the REML,
  restricted maximum likelihood, estimate) on the FOV index (slope, its standard error,
  Pearson r and p value), and `bias_shift_pct` = 100 (exp((n minus 1) |slope|) minus 1),
  the fitted difference between the last and the first FOV. This is the drift test and the quantity of Figure 2k, and it equals the
  pipeline's own `bias_shift_pct` (copied as `pipeline_bias_shift_pct`; the manifest
  records the largest relative difference under `bias_shift_check`). The shift is formed
  on the library-size layers only (`response_class` `library_size` in the summary). On
  the two Pearson-residual layers (scTransform and SpaNorm pearson, `response_class`
  `pearson_residual`) the pipeline models the bounded per-cell mean residual: their
  `random_intercept` is in residual units, no relative bias and no shift is written for
  them, and their FOV effect is read from `pipeline_icc_reml` (ICC, intraclass
  correlation coefficient: the FOV variance share) with its interval
  (`pipeline_icc_ci_lower`, `pipeline_icc_ci_upper`). A constant-sum layer (CP100, CP10K
  and CPM, counts per 100, per 10,000 and per million, and scran on large datasets) is not
  fitted: it has no intercepts and no drift columns, and its row says why in
  `pipeline_fit_status`.
* `drift_q_bh`: the Benjamini-Hochberg q of `pipeline_drift_pearson_p` on raw counts
  (layer `none`) across the benchmark slides, one test per slide; empty on every other
  row. A run listed with `--drift-family-exclude` (by default the run named by
  `BISTRO_TMA_RUN`) or fitted with a nested model (`pipeline_model_structure`
  `fov_in_<column>`, the in-house TMA) is never in the family. The manifest records the
  family under `drift_family`: its size (21 for the benchmark), its runs and the number
  of slides with q below 0.05, the count the Discussion states.
* `pipeline_*`: the summary's columns of the same layer, unchanged: `delta_bic`
  (difference in BIC, Bayesian information criterion), `lrt_pvalue` and `lrt_statistic`
  (LRT: likelihood-ratio test), `var_random_intercept_reml`, `sigma2_reml`, `icc_reml`
  with its interval, `shrinkage_factor`, the drift columns, `response_class`,
  `fit_status`, `bias_shift_pct`, `n_cells`, `n_fov`, `model_structure` and
  `code_version`. A summary without `response_class` is aggregated without the columns
  it lacks; the shift is then formed where `response_is_library_size` is true, which does
  not recognise the constant-sum layers, and `pipeline_drift_pearson_p` is the p of the
  regression that the stage ran for that summary. Where the summaries name the response
  of that regression (`drift_response`: the random intercept or the relative bias), the
  manifest lists it under `drift_family.drift_response`.
* `slope_bias_vs_index`, `r_bias_vs_index`, `p_bias_vs_index`, `se_bias_vs_index`: the same
  regression on `relative_bias` = exp(u) minus 1, and `total_degradation_index` =
  slope (n minus 1); empty off the library-size class.
* `slope_bias_vs_fov`, `r_bias_vs_fov`, `p_bias_vs_fov`: the regression of `relative_bias`
  on the FOV values themselves (not their rank), with `total_drift_fov` = slope times the
  FOV range; empty off the library-size class.
* `sd_relative_bias` (standard deviation of the relative bias over the FOVs), `fov_min`
  and `fov_max` (smallest and largest FOV value), `n_fovs`.

`pc1_mean_correlation.csv` and `binned_cv.csv` follow the Figure 3G and 3H cells of
`figure3.ipynb`: the layer name is split into normalization and transformation
(`spanorm-logpac` and `spanorm-pearson` are compound names, so `spanorm-logpac-sqrt` is
SpaNorm logpac at sqrt); model based methods (scTransform, both SpaNorm modes) are taken
only in their own output (`raw`); the correlation is Spearman's r between the per-gene
mean and the absolute PC1 loading over genes with finite values (at least 10 genes); the
binned CV takes genes with positive mean and variance (at least 20), splits them by mean
into 20 equal-count bins (genes with equal means keep the order of numpy's default sort, which can differ between processors, so that a rerun elsewhere can move a value by up to about 0.015), takes the median variance per bin
and reports the standard deviation over the mean of these medians, uncapped in
`binned_cv` and capped at 5 in `cv_capped5`. The pipeline writes the same two quantities
in `pc1_correlation.csv` and `transformation_summary.csv`; the derived tables hold them
by layer, in the form the scripts of Figure 3 read.

`pc1_loading_similarity.csv` follows the last cell of `figure_supplementary.ipynb`: for
each run, the per-gene PC1 loadings of eleven layers (the scale factor methods at
log(x+1), the model based methods as such) are pivoted to genes by method, genes with a
missing loading in any method are dropped, and the absolute Pearson correlation between
every pair of loading vectors is written (the sign of a principal component is arbitrary).

`hvg_selection_patterns.csv` counts, per run and fraction, the genes that share a
selection pattern across methods (which methods selected the gene as highly variable).
Summing `n_genes` over runs per pattern gives the intersection counts of the UpSet panels
of Figure 4a. Method names in this table are the pipeline's file names (`spanorm-logpac`),
while the annotation tables use the R form (`spanorm.logpac`).

## The notebooks, and what is read from elsewhere

The notebooks of `figures/` read the same tables through `load_table` of
`figures/bistro_benchmark_paths.py`:

| Notebook | Tables |
|---|---|
| `figure2.ipynb` | `batch_effect_summary.csv`, `random_intercepts.csv`, `fov_drift.csv`, `fov_summary.csv` |
| `figure3.ipynb` | `gene_mean_variance.csv`, `pc1_mean_correlation.csv`, `binned_cv.csv` |
| `figure4.ipynb` | `hvg_selection_patterns.csv`, `pathway_overlap.csv`, `hvg_benchmark.csv`, `annotation_agreement.csv` |
| `figure5.ipynb` | `transformation_summary.csv`, `annotation_agreement.csv`, `hvg_benchmark.csv` |
| `figure_supplementary.ipynb` | `fov_summary.csv`, `batch_effect_summary.csv`, `random_intercepts.csv`, `hvg_benchmark.csv`, `pc1_loading_similarity.csv` |

The tables hold what a run writes. Scripts and notebook cells that draw anything else read
it from its own root, none of which this command touches:

- The raw-data panels (Figure 2a, 2d and 2g, Supplementary Figs. 1 to 4) read the slide
  archives, images and annotations under `BISTRO_DATA_ROOT`.
- The simulation panels (Figure 2l to 2n, Figure 3f, Supplementary Figs. 7 and 14e) read
  the simulated archives under `BISTRO_SIM_ZARR_ROOT` and their BISTRO runs under
  `BISTRO_SIM_OUTPUT_ROOT`.
- The panels of the in-house TMA read its run folder (`BISTRO_TMA_RUN`) and the tables of
  `application/`.
- The power-analysis cell of `figure_supplementary.ipynb` reads pickles with the results
  of the batch-effect model (`BISTRO_SIM_CHECKPOINT_DIR` for the simulated archives,
  `BISTRO_LEGACY_PICKLE_DIR` for the slides) and fits the model of the TMA on its archive
  (`BISTRO_TMA_ZARR`).
