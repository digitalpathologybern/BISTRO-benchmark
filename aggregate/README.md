# aggregate: from BISTRO runs to the cross-dataset tables

One command turns the run folders of the benchmark slides into the tables the figure
notebooks read. The tables are also the Source Data of the manuscript figures.

```
source ../env.local.sh             # your filled-in copy of ../env.example.sh (root README)
python aggregate_runs.py \
    --output-root "$BISTRO_OUTPUT_ROOT" \
    --runs ../datasets.csv \
    --out output/
```

`--runs` is `datasets.csv` (column `run` names the run folder under the output root;
`dataset_name` and `platform` fill `dataset` and `technology` where a pipeline file lacks
them, and `slide` goes into `dataset_summary.csv`) or a plain text file with one run
folder name per line. Only the listed runs are read: nothing else under the output root is
touched, which is how the in-house TMA (tissue microarray) stays out of every table.
`--tables` restricts the output to a comma separated list of table names, or to `light`
(everything but the five tables that read the large per-gene and per-cell files).
`--hvg-threshold` is the HVG (highly variable gene) fraction at which the pipeline wrote
its annotation agreement matrix (0.75 in every benchmark run).

A run whose folder or files are missing is reported and skipped; the manifest
`aggregation_manifest.json` written next to the tables records the output root, the
run list, which files each run provided, the row count of every table and the commit of
this repository. The 2026-10-11 build read 20 runs: colorectal slide 12
(`CosMx-Colon-18k-12`) has no evaluation output until the cohort relaunch.

Running time on the Bern cluster (measured 2026-10-11 on 20 runs): about 1.5 minutes for
the light tables and about 2.5 minutes more for the per-gene and per-cell tables, which
read a 50 to 100 MB statistics file and a 100 to 450 MB metadata file per run, one run at
a time. Only pandas, numpy and scipy are needed.

## The tables

Every table except `annotation_agreement_mean.csv` (a method by method matrix) has `run`
(the run folder) as its first column and carries `dataset` (the `datasetName` the pipeline
wrote into its files) and `technology` (CosMx, Xenium or MERSCOPE). The other columns are
the pipeline's own, unchanged, unless the table is marked derived.

| Table | Source in each run folder | Rows | Read by |
|---|---|---|---|
| `batch_effect_summary.csv` | `evaluation/batch_effect/<dataset>_batch_effect_summary.csv` | one per normalization layer (11) | Figure 2B, 2E, 2H and 2J, Supplementary Figure 8 |
| `random_intercepts.csv` | `evaluation/batch_effect/<dataset>_random_intercepts.csv` | one per FOV (field of view) and layer | Figure 2C, Supplementary Figure 9, Figure 2K through `fov_drift` |
| `fov_drift.csv` (derived) | `random_intercepts.csv` plus the drift columns of the summary | one per layer | Figure 2K (the power analysis and the Figure 5B dashboard use the same recipes on their own inputs; see the task list) |
| `fov_summary.csv` | `evaluation/batch_effect/<dataset>_fov_summary.csv` | one per FOV: `mean_ls` (mean library size), `n_cells`, `fov_center_x_um`, `fov_center_y_um` | Supplementary Figure 6, Figure 2 diagnostics |
| `tissue_ls.csv` | `evaluation/batch_effect/<dataset>_tissue_ls.csv` | one per tissue region: `mean_ls`, `std_ls`, `n_cells` | candidate input of Supplementary Figure 5 (see the task list) |
| `drift_comparison.csv` | `evaluation/batch_effect/<dataset>_drift_comparison.csv` | two per run (row and column scan assumption), only on the Xenium slides | not drawn in the manuscript; kept for the drift direction discussion |
| `transformation_summary.csv` | `evaluation/transformation/<dataset>_transformation_summary.csv` | one per normalization and transformation: `slope`, `spearman`, `lowess_r2`, `binned_cv` | Figure 5C (left panel) |
| `pc1_correlation.csv` | `evaluation/transformation/<dataset>_pc1_correlation.csv` | one per normalization and transformation: `correlation` (Spearman r of the mean and the absolute loading on PC1, the first principal component) | the pipeline's own form of the Figure 3G quantity |
| `hvg_benchmark.csv` | `evaluation/hvg_benchmark/checkpoints/<layer>_<fraction>.csv`, deduplicated on layer and fraction | one per layer and HVG fraction, plus `delta_ari` = `hvg_stability` minus `random_stability_mean` | Figure 4C, Supplementary Figures 12 and 13, Figure 5C (left panel of the second cell) |
| `annotation_agreement.csv` | `evaluation/annotation_agreement/<dataset>_pairwise_ari_<threshold>.csv`, long format | one per method pair: `hvg_threshold`, `method_a`, `method_b`, `ari` (adjusted Rand index) | Figure 4D, Figure 5C |
| `annotation_agreement_mean.csv` | the mean of the matrices above over the runs, for the methods present in all of them | one matrix (index `method`) | the matrix Figure 4D draws and its Source Data (the Figure 4D cell computes the same mean from `annotation_agreement.csv`) |
| `pathway_overlap.csv` | `pathway/pathway_analysis_top_<fraction>_HVG_<collection>.csv` | one per gene set, method, fraction and collection (`Hallmarks`, `CellAtlas`): `total_n_genes`, `total_genes_overlap`, `percentage_overlap` | the text of Results 2.4 and Supplementary Table 1 (`figure4.ipynb`); the radar plots of Figure 4B and Supplementary Figure 11 will read it (not in this repository yet) |
| `hvg_selection_patterns.csv` (derived) | `hvg/top_<fraction>_selected_hvg_per_method.csv` | one per selection pattern and fraction: one boolean column per method and `n_genes` with that pattern, `n_genes_total` in the run | Figure 4A |
| `gene_mean_variance.csv` | `evaluation/transformation/<dataset>_mean_variance_stats.csv`, layers `none` and `none-log(x+1)` only | one per gene and layer: `mean`, `variance` | Figure 3E (the panels 3B and 3D, not in this repository yet, would read it too) |
| `pc1_mean_correlation.csv` (derived) | the same statistics file, every derived layer | one per layer: `normalization`, `transformation`, `n_genes`, `correlation` | Figure 3G |
| `binned_cv.csv` (derived) | the same statistics file | one per layer: `binned_cv` and `cv_capped5` | Figure 3H, Supplementary Figure 10 |
| `pc1_loading_similarity.csv` (derived) | the same statistics file | one per method pair: `abs_pearson_r` of the per-gene PC1 loadings, `n_genes` | the supplementary PC1 similarity heatmap |
| `dataset_summary.csv` | `norm/fov_info.json`, `norm/<zarr>_counts.csv` (header only), `norm/<zarr>_metadata.csv` | one per run: `n_fovs`, `fov_source`, `n_genes`, `n_cells_after_qc`, `median_total_counts`, `median_genes_per_cell` and the metadata columns they came from | Figure 1C (to be redrawn from it), the text of Results 2.1 |

The reference builder reads the same pipeline files from the run folders, not these tables.

Cell counts before quality control (QC) are not in the run folders (they live in the
`table` element of each zarr archive), so `dataset_summary.csv` holds after-QC counts
only.

## The derived quantities, exactly

`fov_drift.csv` carries, per run and layer, the drift of the per-FOV random intercept along
the acquisition order in the three conventions the notebooks used, so that each figure can
be reproduced without recomputing anything. The FOVs are sorted by their `fov` value first;
the acquisition index is their rank 0 to n minus 1.

* `slope_intercept_vs_index`, `r_intercept_vs_index`, `p_intercept_vs_index`: ordinary
  least squares of `random_intercept` (log scale, the REML, restricted maximum likelihood,
  estimate) on the acquisition index, and `bias_shift_pct` = 100 (exp(|n slope|) minus 1).
  This is the Figure 2K quantity. On a layer whose row sum is not a library size
  (`response_is_library_size` False in the summary: the scTransform and SpaNorm pearson
  residual layers) the pipeline models the untransformed residual total, the intercepts are
  on that linear scale and the exponential overflows (10 SpaNorm pearson rows): the value
  is then `inf`, as it was in the notebook.
* `slope_bias_vs_index`, `r_bias_vs_index`, `p_bias_vs_index`, `se_bias_vs_index`: the same
  regression on `relative_bias` = exp(u) minus 1, and `total_degradation_index` =
  slope (n minus 1). This is the recipe of the simulation panels (Figure 2M) and of the
  power analysis, and on the 180 rows where the pipeline regressed the relative bias it
  equals the pipeline's own `drift_slope`, `drift_pearson_r` and `drift_pearson_p` (copied
  here as `pipeline_*` columns, with `delta_bic`, `lrt_pvalue` and
  `var_random_intercept_reml`), as the 2026-10-11 build verified. On the 40 scTransform and
  SpaNorm pearson rows the pipeline regressed the raw intercept instead (`drift_response`
  `random_intercept`) and wrote no relative bias, so every relative bias column of this
  table (the five of this item, the four of the next and `sd_relative_bias`) is empty
  there.
* `slope_bias_vs_fov`, `r_bias_vs_fov`, `p_bias_vs_fov`: the regression of `relative_bias`
  on the FOV values themselves (not their rank), with `total_drift_fov` = slope times the
  FOV range. This is the recipe of Supplementary Figure 9 and of the Figure 5B dashboard.
* `sd_relative_bias`, `fov_min`, `fov_max`, `n_fovs`.

`pc1_mean_correlation.csv` and `binned_cv.csv` follow the Figure 3G and 3H cells of
`figure3.ipynb`: the layer name is split into normalization and transformation
(`spanorm-logpac` and `spanorm-pearson` are compound names, so `spanorm-logpac-sqrt` is
SpaNorm logpac at sqrt); model based methods (scTransform, both SpaNorm modes) are taken
only in their own output (`raw`); the correlation is Spearman's r between the per-gene
mean and the absolute PC1 loading over genes with finite values (at least 10 genes); the
binned CV (coefficient of variation) takes genes with positive mean and variance (at
least 20), splits them by mean into 20 equal-count bins, takes the median variance per bin
and reports the standard deviation over the mean of these medians, uncapped in
`binned_cv` and capped at 5 in `cv_capped5`. The pipeline writes the same two quantities
in `pc1_correlation.csv` and `transformation_summary.csv`; the derived tables exist so that
the figure reads exactly what the notebook computed.

`pc1_loading_similarity.csv` follows the last cell of `figure_supplementary.ipynb`: for
each run, the per-gene PC1 loadings of eleven layers (the scale factor methods at
log(x+1), the model based methods as such) are pivoted to genes by method, genes with a
missing loading in any method are dropped, and the absolute Pearson correlation between
every pair of loading vectors is written (the sign of a principal component is arbitrary).

`hvg_selection_patterns.csv` counts, per run and fraction, the genes that share a
selection pattern across methods (which methods selected the gene as highly variable).
Summing `n_genes` over runs per pattern gives the intersection counts of the UpSet panels
of Figure 4A exactly as the notebook built them from the per-gene tables. Method names in
this table are the pipeline's file names (`spanorm-logpac`), while the annotation tables
use the R form (`spanorm.logpac`).

## What the notebooks used to aggregate inline, and what remains

Before this repository every cross-dataset figure walked the output root with a glob and
excluded the TMA by its name. The table that replaces each of those cells:

| Notebook cell (original) | Aggregated inline | Now reads |
|---|---|---|
| figure2, Figure 2J | the `none` row of every batch effect summary | `batch_effect_summary.csv` |
| figure2, Figure 2K (three variants) | per-run drift slope of the random intercepts | `fov_drift.csv` |
| figure2, FOV xy diagnostic | intercepts joined to FOV centres | `random_intercepts.csv`, `fov_summary.csv` |
| figure3, Figure 3E | per-gene means of the raw layer (legacy copies of the statistics files) | `gene_mean_variance.csv` |
| figure3, Figure 3G and 3H | all per-gene statistics files, then Spearman r and binned CV | `pc1_mean_correlation.csv`, `binned_cv.csv` |
| figure4, Figure 4A | the per-gene HVG selection tables of every run | `hvg_selection_patterns.csv` |
| figure4, pathway fold change (text of Results 2.4) | the Hallmark and 3CA (Curated Cancer Cell Atlas) overlap tables at 25 percent | `pathway_overlap.csv` |
| figure4, Figure 4C (three cells) | every HVG benchmark checkpoint | `hvg_benchmark.csv` |
| figure4, Figure 4D | the annotation files, recomputing pairwise ARI with scikit-learn | `annotation_agreement.csv` (the pipeline's own matrix, at 0.75) |
| figure5, Figure 5C (two variants) | transformation summaries plus ARI matrices or HVG checkpoints | `transformation_summary.csv`, `annotation_agreement.csv`, `hvg_benchmark.csv` |
| figure_supplementary, Supplementary Figures 8 and 9 | batch effect summaries and intercepts | `batch_effect_summary.csv`, `random_intercepts.csv` |
| figure_supplementary, Supplementary Figure 6 | per-FOV mean library size recomputed from the zarr archives | `fov_summary.csv` |
| figure_supplementary, HVG benchmark figures (Supplementary Figures 12 and 13; headed Supplementary 11 in the notebook) | every HVG benchmark checkpoint | `hvg_benchmark.csv` |
| figure_supplementary, PC1 similarity | per-gene PC1 loadings of every run | `pc1_loading_similarity.csv` |

Still aggregating on their own, by design or pending a decision (task list):

- [ ] Supplementary Figure 1 (signal to noise before and after QC), Supplementary Figures
      2 to 4 (composites) and Supplementary Figure 5 (library size per tissue region)
      read the zarr archives under `BISTRO_DATA_ROOT`: they draw raw data the pipeline
      does not write. Supplementary Figure 5 could read `tissue_ls.csv` instead, but the
      pipeline writes the standard deviation (`std_ls`) and the figure draws the standard
      error of the mean; switch it once the choice of error bar is confirmed.
- [ ] The simulation panels (Figure 2 L to N, Figure 3F, Supplementary Figure 7) walk the
      simulation runs under `BISTRO_SIM_OUTPUT_ROOT` and `BISTRO_SIM_ZARR_ROOT`. A
      simulation aggregation (one table of per-simulation drift slopes and likelihood
      ratio test (LRT) p values) belongs here once the simulation outputs are settled.
- [ ] The power analysis cell reads the legacy pickles of fitted models
      (`BISTRO_LEGACY_PICKLE_DIR`, 19 slides of the submission) and refits the TMA model
      live. Its benchmark panel can read `fov_drift.csv` (`slope_bias_vs_index` and
      `se_bias_vs_index` on the `none` layer) and should, once it is rewritten for the 21
      slides.
- [ ] Figure 1C (dataset summary) was drawn by a notebook of the TMA project with hard
      coded counts; it is to be redrawn from `dataset_summary.csv` plus the before-QC
      counts of the zarr archives.
