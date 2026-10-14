# figures: the manuscript figures from the aggregated tables

The six notebooks of the submission (`figure1.ipynb` to `figure5.ipynb` and
`figure_supplementary.ipynb`) moved here from an unversioned folder on 2026-10-11, with
their outputs cleared, every absolute path replaced by the roots of
`bistro_benchmark_paths.py`, the in-house TMA (tissue microarray) reachable only through
environment variables, and every cell that used to walk the pipeline output root now
reading the tables of `aggregate/output/` (see `aggregate/README.md` for the table
catalogue and for what each cell used to aggregate inline).

## Running a notebook

```
source ../env.local.sh         # your filled-in copy of ../env.example.sh
python ../aggregate/aggregate_runs.py --output-root "$BISTRO_OUTPUT_ROOT" \
    --runs ../datasets.csv --out ../aggregate/output      # once, see aggregate/README.md
jupyter lab                    # from this directory, so that bistro_benchmark_paths imports
```

Run the configuration cell at the top of each notebook (`figure1.ipynb` is a note and has
none) first: it imports the roots, prints them, and warns about the ones that do not
exist. Figure files are written under `FIGURES_DIR` (default `figures/output/`, ignored by
git), in the same subfolders and with the same file names as before (`figure2/`,
`supp-figure8/`, and so on). Nothing in a notebook needs to be edited to run it on another
machine.

Environment: Python 3.11 with pandas 2.0, numpy 1.26, scipy 1.13, matplotlib 3.9,
seaborn, statsmodels, tqdm and joblib. The cells that draw raw data (Supplementary
Figures 1 to 5, Figure 2A, the power analysis) also need spatialdata, geopandas, shapely,
tifffile, scikit-image and pylibCZIrw.

The in-house TMA cells (all of `figure5.ipynb` except the public half of Figure 5C,
and the power analysis cell of the supplementary notebook) need `BISTRO_TMA_RUN`,
`BISTRO_TMA_ZARR`, `BISTRO_TMA_HE_PROPS` and `BISTRO_TMA_CLINICAL` set in the
environment. With them unset those cells stop at the first missing file. No identifier of
the TMA is written in this repository.

## What each notebook produces and reads

| Notebook | Panels | Reads | Writes (under `FIGURES_DIR`) |
|---|---|---|---|
| `figure1.ipynb` | nothing (a note only) | | |
| `figure2.ipynb` | Figure 2A composite, 2B, 2C, 2E, 2F, 2H, 2I, 2J, 2K, 2L to 2N | `batch_effect_summary.csv`, `random_intercepts.csv`, `fov_drift.csv`, `fov_summary.csv`; the liver cancer zarr archive; the simulation runs and one simulated archive | `figure2/` |
| `figure3.ipynb` | Figure 3E, 3G, 3H and their supplementary variants (Supplementary Figure 10) | `gene_mean_variance.csv`, `pc1_mean_correlation.csv`, `binned_cv.csv`; the scRNA-seq (single-cell RNA sequencing) statistics files | `figure3/` |
| `figure4.ipynb` | Figure 4A, 4C, 4D and the numbers of Results 2.4 behind Figure 4B | `hvg_selection_patterns.csv`, `pathway_overlap.csv`, `hvg_benchmark.csv`, `annotation_agreement.csv` | `figure4/` |
| `figure5.ipynb` | Figure 5B, 5C, 5D | `transformation_summary.csv`, `annotation_agreement.csv`, `hvg_benchmark.csv`; the TMA run folder and its H and E (hematoxylin and eosin) proportion table | `figure5/`, plus `tma_celltype_metrics.csv` in `TABLES_DIR` |
| `figure_supplementary.ipynb` | Supplementary Figures 1, 2 to 4, 5, 6, 7, 8, 9, 12, 13, 14 E to G and the PC1 (first principal component) similarity heatmap | `fov_summary.csv`, `batch_effect_summary.csv`, `random_intercepts.csv`, `hvg_benchmark.csv`, `pc1_loading_similarity.csv`; zarr archives and images; simulated archives; legacy pickles; the TMA archive and clinical table | `supp-figure*/`, `supplementary/power_analysis/` |

### figure1.ipynb

The notebook was empty in the submission folder. Panels A, B and D of Figure 1 are
schematics drawn outside this repository (A and B were revised by the authors in the 2026
revision). Panel C, the dataset summary, was drawn by a notebook of the TMA analysis
project with hard coded cell counts (some of them typing errors); it is to be redrawn from
`aggregate/output/dataset_summary.csv`, which holds the cells after quality control (QC),
the genes, the fields of view (FOVs) and the median transcripts and genes per cell of the
21 slides, plus the before-QC counts of the zarr archives.

### figure2.ipynb: the FOV acquisition effect

| Cell | Panel | Reads | Writes |
|---|---|---|---|
| `datasets` dictionary | inputs of the raw-data cells: zarr archive, tissue annotation, images and alignment of each slide under `DATA_ROOT`, run folder under `OUTPUT_ROOT` (the two Xenium Prime 5K slides added 2026-10-11) | | |
| Figure 2A | stitches the CosMx immunofluorescence FOV images of the liver cancer slide into a two colour composite | the liver cancer zarr archive | `figure2/composites/CosMx_Composite_LiverCancer_2COLORS.png` |
| Figure 2A, annotated cells | draws the cell polygons coloured by tissue annotation with FOV rectangles; as found, it uses an object `normPipeline` of the former pipeline class that this notebook does not define, so it does not run as is | | |
| `plotter_bic_analysis`, `plotter_random_intercept_trend` | the two panel functions (bars of delta BIC, the difference in Bayesian information criterion, 72 by 58 mm; drift scatter with fit and 95 percent band, 49 by 45 mm) | | |
| Figure 2B, 2E, 2H | delta BIC per normalization for the three example slides (CosMx liver cancer, MERSCOPE brain, Xenium breast S1R1, that is sample 1 replicate 1) | `batch_effect_summary.csv` filtered by run | `figure2/<slide>/bic_analysis_new.svg` |
| Figure 2C, 2F, 2I | per-FOV relative bias against acquisition order, raw counts layer | `random_intercepts.csv` filtered by run | `figure2/<slide>/drift_none.svg` |
| Figure 2J | delta BIC on raw counts for every slide, grouped by platform | `batch_effect_summary.csv`, layer `none` | `figure2/delta_bic_barplot.svg` |
| Figure 2K | distribution of the FOV bias shift per platform, three variants (KDE, kernel density estimate; ECDF, empirical cumulative distribution function; KDE in Nature style); the last two are the ones saved | `fov_drift.csv`, layer `none`: `slope_intercept_vs_index` and `bias_shift_pct` | `figure2/fov_bias_step.svg`, `figure2/fov_bias_kde.svg` |
| FOV map diagnostic | FOV centres coloured by random intercept, not saved | `random_intercepts.csv`, `fov_summary.csv` | |
| Figure 2L to 2N | simulation panels, named Q, R and S in the code: tissue layout of one simulation, recovery of the 15 percent degradation, detection rate per normalization | the simulation runs `*_sim_*_degraded` and `*_sim_*_raw` under `SIM_OUTPUT_ROOT` (their batch effect summaries and intercepts) and `sim_0000/sim_0000_degraded.zarr` under `SIM_ZARR_ROOT/PRODUCTION_RUN_CosMx` | `figure2/panel_QRS.svg` |

The last cell also carries the configuration of the Figure 3F simulation panel
(`figure3/sims_new.svg`) but only `generate_figure2()` runs; the code of Figure 3F
(`generate_figure3()`) is still in the TMA analysis repository (task list).

### figure3.ipynb: mean and variance

| Cell | Panel | Reads | Writes |
|---|---|---|---|
| `datasets` dictionary | as in figure2 | | |
| Figure 3E | dynamic range of mean expression per dataset, iST (imaging-based spatial transcriptomics) slides against the scRNA-seq reference | `gene_mean_variance.csv` (layer `none`), the `*_counts_stats.csv` files under `SCRNASEQ_STATS_DIR` | `figure3/dynamic_range_comparison.svg` |
| Figure 3G, 3H and Supplementary Figure 10 | heatmap, strip, Cleveland and ridgeline plots of the Spearman correlation between mean and absolute PC1 loading; ridgelines of the binned CV (coefficient of variation) for three transformations (main) and all transformations (supplementary) | `pc1_mean_correlation.csv`, `binned_cv.csv` (column `cv_capped5`), the scRNA-seq counts and logcounts statistics | `figure3/pc1_correlation_heatmap.svg`, `pc1_correlation_strip.svg`, `pc1_correlation_cleveland.svg`, `pc1_correlation_ridge_main.svg` (and `_legend`), `pc1_correlation_ridge_supp.svg`, `cv_ridge_main.svg` (and `_legend`), `cv_ridge_supp.svg` |

The functions `compute_correlations` and `compute_cv` stay in the cell as the written
recipe of the two derived tables (the aggregation script implements the same steps) but
are no longer called on the spatial data; their scRNA-seq counterparts still run.
Figure 3A to 3D and 3F are not in these notebooks (task list).

### figure4.ipynb: HVG (highly variable gene) selection and annotation agreement

| Cell | Panel | Reads | Writes |
|---|---|---|---|
| `datasets` dictionary | as in figure2, with `panel_size` | | |
| Figure 4A | UpSet style intersections of the HVG sets across methods at 25, 50 and 75 percent, genes pooled over slides | `hvg_selection_patterns.csv` | `figure4/upset_hvg_selection.svg` and `.png` |
| Figure 4B, numbers for the text | fold change of pathway retention across methods at 25 percent, Hallmarks and 3CA (Curated Cancer Cell Atlas) metaprograms; printed only | `pathway_overlap.csv` | |
| Figure 4C, three variants | HVG against random gene sets (clustering ARI, adjusted Rand index), marker AUROC (area under the receiver operating characteristic curve) per fraction, and the three row multi metric figure | `hvg_benchmark.csv` | `figure4/hvg_vs_random.svg`, `figure4/hvg_marker_auroc.svg`, `figure4/hvg_multi_metric.svg` |
| Figure 4D | pairwise annotation agreement averaged over the slides, clustered heatmap | `annotation_agreement.csv` at HVG threshold 0.75 (the threshold the pipeline wrote; the function default of 0.5 has no data) | `figure4/ARI_Global_Average_HVG0.75_Clustered.svg` |

The radar plots of Figure 4B and Supplementary Figure 11 are not in these notebooks
(task list); their numbers are the `percentage_overlap` column of `pathway_overlap.csv`.

### figure5.ipynb: the in-house CRC (colorectal cancer) TMA

| Cell | Panel | Reads | Writes |
|---|---|---|---|
| `datasets` dictionary | the TMA entry only, from `BISTRO_TMA_ZARR` and `BISTRO_TMA_RUN` | | |
| Figure 5B, three cells | FOV bias against acquisition order of the TMA, raw counts (the second, Nature style cell overwrites the file of the first), and, in the third cell, a three panel dashboard per layer | the TMA run's `random_intercepts.csv` and `fov_summary.csv` | `figure5/fovBias_vs_FOV.svg`, `figure5/Artifact_Dashboard.svg` |
| Figure 5C, two cells | normalization trade off: public benchmark on the left (binned CV against the mean ARI with the other methods in the first cell, against spatial coherence in the second, which is the manuscript version), the TMA against H and E on the right | `transformation_summary.csv` with `annotation_agreement.csv` or `hvg_benchmark.csv` (public); the TMA run folder and `BISTRO_TMA_HE_PROPS` (TMA) | `figure5/tradeoff_pareto.svg`; `tma_celltype_metrics.csv` in `TABLES_DIR` |
| Figure 5D, three cells | H and E against iST cell type proportions per core: Pearson r version at 10 percent HVG, Lin's CCC (concordance correlation coefficient) version for two methods, and the all methods CCC dot plot with cluster bootstrap intervals (the manuscript panel) | the TMA run's annotation files and metadata, `BISTRO_TMA_HE_PROPS` | `figure5/celltype_agreement_HE_vs_iST.svg`, `figure5/celltype_coherence_HE_vs_iST_ccc.svg`, `figure5/celltype_coherence_all_methods.svg` and `.pdf` |

Figure 5A, 5E, 5F and 5G are not in these notebooks (TMA analysis repository; task list
and `application/`).

### figure_supplementary.ipynb

| Cell | Panel | Reads | Writes |
|---|---|---|---|
| `datasets` dictionary | as in figure4 | | |
| Supplementary Figure 1 | signal to noise ratio before and after QC per slide; also prints the QC summary (percent of cells and genes kept, cell totals before and after QC) | the zarr archives (`table` and `filtered`) | `supp-figure1/Parallel_Raw_SNR_Boxplots_A4.svg` |
| Supplementary Figures 2 to 4 | composite (fluorescence or H and E) next to the annotated cells, per slide; `SELECT` chooses the slides (one slide as found) | zarr archives, images, annotations | `supp-figure2/composites/<slide>-paired.svg` |
| Supplementary Figure 5 | mean library size per tissue region per slide (standard error bars) | zarr archives and annotations | `supp-figure5/ls_per_domain.svg` |
| Supplementary Figure 6 | mean library size per FOV as rectangles at the FOV centres, per slide; since 2026-10-11 from the pipeline's FOV table, which also covers the Xenium slides (vendor or rasterised tiles) | `fov_summary.csv` | `supp-figure6/fov_ls_heatmap.svg` |
| Supplementary Figure 7 | recovery of the degradation trend under eight assumed acquisition orderings, 50 simulations per platform | the simulated archives' metadata under `SIM_ZARR_ROOT` | `supp-figure7/suppl_fig_degradation_fov_combined.svg` and `.pdf` |
| Supplementary Figure 8 | delta BIC per method, one panel per slide | `batch_effect_summary.csv` | `supp-figure8/figure2B_deltaBIC_all_datasets.svg` and `.pdf` |
| Supplementary Figure 9 | drift scatter per slide, raw counts | `random_intercepts.csv` | `supp-figure9/figure2C_drift_none_all_datasets.svg` and `.pdf` |
| HVG benchmark figures (heading "Supplementary 11" as found; these are the panels of Supplementary Figures 12 and 13) | HVG against random, spatial coherence and marker AUROC heatmaps with a shared dendrogram (13A, 13B), the HVG advantage per layer (12), overview and per technology composites, per dataset and panel size panels | `hvg_benchmark.csv` | `supp-figure11/hvg_benchmark_figures/panel_C1_hvg_vs_random`, `panel_C2_spatial_coherence`, `panel_C3_marker_auroc`, `fig_M1_overview`, `fig_M2_per_technology`, `fig_S1_per_dataset_auroc` to `fig_S8_hvg_advantage_per_layer` (each as pdf, svg and png) |
| Power analysis (Supplementary Figure 14 E to G) | detection rate against FOV count from the simulations, drift slope against FOV count across slides with the TMA, empirical power of the TMA test | legacy per simulation and per slide pickles of fitted models (`SIM_CHECKPOINT_DIR`, `LEGACY_PICKLE_DIR`), the TMA archive and clinical table (refitted live) | `supplementary/power_analysis/panel_a_power_curve`, `panel_b_slope_vs_nfov`, `panel_c_tma_power` (svg, png), `power_analysis_combined` (svg, png, pdf), `power_analysis_results.csv`, `benchmark_drift_stats.csv` |
| PC1 similarity | concordance of the PC1 loadings across normalizations, clustered heatmap | `pc1_loading_similarity.csv` | `supp-figure-pc1-similarity/pc1_loading_similarity.svg`, `.pdf`, `.png` |

## Found while moving the code, left as found

These are recorded so that the regeneration of the figures with 21 slides starts from a
known list; the changes made while moving are listed too.

- Platform colour maps are keyed `MERFISH` (in Figure 2J, 2K, 3E, Supplementary Figure 7
  and the HVG benchmark figures) while the pipeline writes `MERSCOPE` since 2026-07-25, so
  wherever the technology comes from the pipeline files the MERSCOPE slides are either
  drawn grey and sorted last (Figure 2J, Figure 3E) or dropped altogether because the
  technology order lists name CosMx, `MERFISH` and Xenium only (both saved Figure 2K
  variants and the per-technology HVG benchmark panels `fig_M1_overview`,
  `fig_M2_per_technology`, `fig_S2_hvg_vs_random_by_tech` and
  `fig_S5_spatial_coherence_by_tech`). The `datasets` dictionaries still tag those slides
  `MERFISH`, which the zarr-based cells rely on for their own branching.
- `BANKSY_DATASETS` in the HVG benchmark cell lists the old notebook labels, while the
  `dataset` column of the tables carries the pipeline's dataset names, so the "BANKSY
  excluded" spatial coherence panels are in fact not excluding anything (a comment marks it
  in the cell).
- The power analysis cell loads only the first ten simulation pickles (`files[0:10]`) and
  the first three slide pickles (`files[0:3]`), truncations left from debugging; its
  simulation checkpoint directory no longer exists at the recorded location, and the slide
  pickles live under the renamed `Figures-data/figure2V0`. Its benchmark panel should read
  `fov_drift.csv` instead (task list of `aggregate/README.md`).
- The Figure 2A annotated-cells cell references `normPipeline`, which is not defined; the
  first Figure 2K cell references `tech_colors` where it defines `TECH_COLORS`, and is
  superseded by the second definition of the same function in the next cells.
- The simulation panels of Figure 2 are lettered Q, R and S in the code and L, M and N in
  the manuscript. The Figure 4 cells were headed "Figure 3B, 3C, 3D" in the markdown; the
  headings now say Figure 4B, 4C, 4D.
- Figure 2K puts the slope of the log scale random intercept on the acquisition index
  (`slope_intercept_vs_index`) into the bias shift 100 (exp(n abs(slope)) minus 1), the
  formula of Supplementary Table 2, which does not name the slope's scale; the pipeline's
  `drift_slope`, which BISTRO's decision summary puts into the same formula, is the slope
  of the relative bias (`slope_bias_vs_index`). Both are in `fov_drift.csv`; on the raw
  counts layer they put 4 of the 20 slides in a different band of the table
  (`CosMx-Colon-18k-21`, `CosMx-Colon-18k-23`, `CosMx-PrefrontalCortex-6k`,
  `Xenium-BreastCancer-300-S2`; 2 of them, the first and the third, if the band takes the
  drift test p value, as the decision summary does, instead of the likelihood ratio test
  of the table). The figure keeps its original recipe.
- Figure 4D used to recompute the pairwise ARI from the annotation files at any threshold;
  it now reads the matrix the pipeline wrote at its own `hvgThreshold` (0.75 in every
  benchmark run).
- The `datasets` dictionaries carry 21 slides, but the raw-data supplementary figures were
  generated with 19; the two new entries have not been drawn.
- Figure 3E read the spatial statistics from a legacy folder that no longer exists and the
  scRNA-seq statistics from a folder of the former figure output tree, now empty; it reads
  `gene_mean_variance.csv` and `SCRNASEQ_STATS_DIR`, the folder the Figure 3G and 3H cell
  already read.
- Both Figure 5C cells found a slide's transformation summary by its run folder name,
  which today matches the file name only for `CosMx-LiverCancer-1k`; the refactored cells
  take all 20 completed runs from the tables, so the regenerated left panel shows 20
  slides.
- Figure 4D averages every slide of its `datasets` dictionary (20 with data), as the
  original cell did; the manuscript states 12 datasets with curated annotations.

## Task list

- [ ] Regenerate every panel with the 21 slides once the cohort relaunch completes
      colorectal slide 12 (`CosMx-Colon-18k-12`), with one platform palette (MERSCOPE key)
      across the series.
- [ ] Bring the remaining producers in: Figure 1C from `dataset_summary.csv`; Figure 3A to
      3D (the scRNA-seq R scripts and the transformation notebook) and 3F (the simulation
      script, whose Figure 2 half is already the last cell of `figure2.ipynb`); the radar
      plots of Figure 4B and Supplementary Figure 11 from `pathway_overlap.csv`; Figure 5A,
      5E to 5G and Supplementary Figures 14 A to D, 15, 16 and 17 from the TMA analysis
      repository into `application/`, scrubbed of every identifier.
- [ ] Decide the BANKSY exclusion of the spatial coherence panels and fix the names.
- [ ] Remove the two truncations of the power analysis cell and point its benchmark panel
      at `fov_drift.csv`.
- [ ] Switch Supplementary Figure 5 to `tissue_ls.csv` once the error bar (standard error
      in the figure, standard deviation in the pipeline) is decided.
