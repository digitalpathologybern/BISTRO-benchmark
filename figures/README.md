# figures: scripts that draw the data panels

This folder holds the scripts that draw the data panels of Figures 1 to 5 and Supplementary Figs. 1
to 23. The table below names, for every panel, the script, the command and the inputs.

- **Artwork has no script.** The schematics (Figure 1a, 1b, 1d and Figure 5a) and the photographs of
  Figure 5f are artwork.
- **The printed pages of Figures 1 to 5 are assembled outside the repository.** For these figures a
  script writes single panels (vector files with editable text, a PNG, and the plotted values as
  CSV); setting the panels side by side and lettering them is not part of this repository. The
  scripts of the supplementary figures write each figure whole (Supplementary Fig. 11 as two files,
  see its row).
- **The inputs are not part of this repository.** The panels are drawn from the outputs of BISTRO runs on the 21
  benchmark slides (aggregated by `aggregate/aggregate_runs.py`), from the slide archives, from the
  simulated slides and their BISTRO runs, from the scRNA-seq (single-cell RNA sequencing) statistics
  written by `scrnaseq/`, and from the in-house TMA (tissue microarray). None of them is part of this
  repository; the exception is Figure 1c, whose per-slide summaries are in `figures/data/`. The run
  folders and the processed inputs of the public runs are not deposited; what is deposited of the
  in-house TMA is given in the Data availability statement of the manuscript.

## Setup

```bash
source env.local.sh                 # your filled-in copy of env.example.sh (repository root)
T="$BISTRO_TABLES_DIR"              # tables of aggregate/aggregate_runs.py
F="$BISTRO_FIGURES_DIR"             # figure files (default figures/output/, ignored by git)
P="$F/panels"                       # panels of Figures 2 to 5 at their printed size
```

Commands are run from the repository root. `bistro_benchmark_paths.py` resolves the `BISTRO_*`
variables; a name in angle brackets is a folder or file that the command needs and that another
script of this repository writes (column Inputs). The scripts run in the Python environment of BISTRO
(Python 3.11) with the packages of `envs/requirements-analysis.txt` added. Most panels need only
pandas, numpy, scipy, matplotlib, seaborn and statsmodels; the scripts that read slide or simulation
archives also need zarr, anndata and pyarrow, and `supp_figure_pairs.py prepare` needs scikit-image
and tifffile, all part of that environment, and pylibCZIrw of `envs/requirements-analysis.txt` for the
H&E (hematoxylin and eosin) scans of the six CosMx colon slides. The panels at their printed size need the font Arial
where matplotlib finds it. The in-house TMA is reached only through `BISTRO_TMA_RUN` and the other
`BISTRO_TMA_*` variables; no identifier of it is written here.

## Panels, scripts, commands and inputs

FOV: field of view. HVG: highly variable gene. iST: image-based spatial transcriptomics.

| Panel | Shows | Command | Inputs |
|---|---|---|---|
| 1a, 1b, 1d | schematics | artwork, no script | |
| 1c | the 14 public datasets (21 slides) before and after quality control | `python figures/figure1.py` | `figures/data/figure1c_slide_metrics.csv` with its checksum file and `figure1c_sources.csv` (bundled; `figures/figure1_qc.py` recomputes them from the slide archives under `BISTRO_DATA_ROOT`) |
| 2a, 2d, 2g | tissue image of a slide beside a magnified region with its cells | `python figures/figure2_tissue_panels.py --cache <pairs cache>` | cache of `python figures/supp_figure_pairs.py prepare` for the three slides (slide archives, images and annotations under `BISTRO_DATA_ROOT`) |
| 2b, 2e, 2h | delta BIC (difference in Bayesian information criterion) per normalization, three slides | `python figures/batch_effect_figures.py --tables "$T" --out "$P" --only panels --panels 2b 2e 2h` | `batch_effect_summary.csv` |
| 2c, 2f, 2i | FOV random intercept against the FOV index, three slides | `python figures/batch_effect_figures.py --tables "$T" --out "$P" --only panels --panels 2c 2f 2i` | `random_intercepts.csv`, `fov_drift.csv` |
| 2j | delta BIC on raw counts, every slide | `python figures/batch_effect_figures.py --tables "$T" --out "$P" --only panels --panels 2j` | `batch_effect_summary.csv` |
| 2k | distribution of the end-to-end FOV bias shift per platform | `python figures/batch_effect_figures.py --tables "$T" --out "$P" --only panels --panels 2k` | `fov_drift.csv` |
| 2l | cells of one simulated slide on the FOV grid | `python figures/simulation_panels.py 2l` | one simulated slide under `BISTRO_SIM_ZARR_ROOT` |
| 2m | estimated total degradation in the simulations | `python figures/figure2MN.py --source "$F/figure2" --out "$P" --m-size-mm 62 50` | `figure2M_source_data.csv`, written by `python figures/figure2_simulation_tables.py --refits <refits>` from the refits of `experiments/batch_effect_stage/sctransform_refit.py` (BISTRO runs of the simulated slides), one folder `<refits>/<layer>/` per normalization |
| 2n | detection rate of the FOV effect per normalization in the simulations | `python figures/figure2_detection_rate.py` | `figure2N_source_data.csv`, written by the same command as for 2m |
| 3a, 3b, 3c, 3d | mean-variance trends: scRNA-seq datasets (a, c) and iST slides by platform (b, d) | `python figures/figure3_mean_variance.py` | scRNA-seq statistics under `BISTRO_SCRNASEQ_STATS_DIR` (a, c); `gene_mean_variance.csv` (b, d) |
| 3e | per-gene mean expression, one box per slide and one for the scRNA-seq datasets | `python figures/figure3_cohort_panels.py --panels e` | `gene_mean_variance.csv`; scRNA-seq statistics |
| 3f | mean-variance trends of the simulated data | `python figures/simulation_panels.py moments` then `python figures/simulation_panels.py 3f` | the simulated slides under `BISTRO_SIM_ZARR_ROOT` |
| 3g | correlation of per-gene mean and loading on the first principal component | `python figures/figure3_cohort_panels.py --panels g` | `pc1_mean_correlation.csv`; scRNA-seq statistics |
| 3h | binned coefficient of variation of the per-gene variance | `python figures/figure3_cohort_panels.py --panels h` | `binned_cv.csv`; scRNA-seq statistics |
| 4a | overlap of the HVG sets across normalizations | `python figures/figure4.py --panels A --size-mm 200 60 --out "$P" --name figure4a` | `hvg_selection_patterns.csv` |
| 4b | clustering stability of HVG sets and random gene sets | `python figures/figure4_clustering_stability.py` | `hvg_benchmark.csv` |
| 4c | spatial coherence against the HVG threshold | `python figures/figure4.py --panels COH --size-mm 70 60 --out "$P" --name figure4c` | `hvg_benchmark.csv` |
| 4d | custom add-on targets selected at each HVG threshold | `python experiments/custom_genes/plot_custom_genes.py --tables <custom gene tables> --out "$P" --panel c --print-size --width-mm 200 --height-mm 48 --stem figure4d` | tables of `experiments/custom_genes/custom_genes.py` (run folders of the three Xenium Prime 5K slides) |
| 4e | pathologist regions and niches of one slide | `python figures/supp_figure_niches.py --tables <niche tables> --out <niche runs> --root "$BISTRO_OUTPUT_ROOT" --dest "$P" --stem figure4e --panel maps --panel_size 132 46 --svg_text figures/svg_text.py` | outputs of `experiments/spatial_niches/run_niches.py` and `aggregate_niches.py`; run folder of the slide |
| 4f | enrichment of the niches in the pathologist regions | the command of 4e with `--stem figure4f --panel enrichment --panel_size 65 46` | as 4e |
| 5a | design of the TMA study | artwork, no script | |
| 5b | core random intercept against the FOV index in the TMA | `python figures/batch_effect_figures.py --tables "$T" --tma-tables <TMA tables> --power <power> --out "$P" --only panels --panels 5b` | aggregated tables of a run list that also holds the TMA run |
| 5c | power of the drift test in the TMA | the command of 5b with `--panels 5c` | output of `experiments/tma_power/power_analysis_nested.py`; `fov_drift.csv` |
| 5d | binned coefficient of variation against spatial coherence and against the agreement with H&E (hematoxylin and eosin) | `python figures/figure_tma.py --root "$BISTRO_OUTPUT_ROOT" --composition <composition> --morphology <morphology> --umap <umap> --tables "$T" --out "$P" --panels 5d-tradeoff` | `transformation_summary.csv`, `hvg_benchmark.csv`; run folder of the TMA; output of `application/tma_morphology_ccc.py` |
| 5e | agreement with H&E per normalization and cell class | the command of 5d with `--panels 5e-ccc` | output of `application/tma_morphology_ccc.py` |
| 5f, photographs | H&E and fluorescence photographs of one core | artwork, no script | |
| 5f, annotation maps | cell-type annotation of the same core under two normalizations | the command of 5d with `--panels 5f-maps` | run folder of the TMA |
| 5f and 5g, cell-type key | key of the cell types | the command of 5d with `--panels 5-celltype-key` | as 5g |
| 5g | cell-type composition of the cores | the command of 5d with `--panels 5g-composition` | output of `application/tma_composition.py` |
| 5h | per-patient proportions of six cell types by group | the command of 5d with `--panels 5h-proportions` | output of `application/tma_composition.py` |
| 5i | spatial proximity of three pairs of cell types | `python figures/point_summaries.py --proximity <proximity table> --panels 5i --page-out "$P"` | per-patient proximity table of `application/tma_composition.py` |
| Supp. Fig. 1 | signal-to-noise ratio per cell before and after quality control | `python figures/supp_figure_snr.py compute --run <run> --out <values> --cohort "$BISTRO_OUTPUT_ROOT" --configs <configs> --runs <run table>` for each slide, then `python figures/supp_figure_snr.py plot --values <values> --out "$F"` | slide archives named by the run configurations (`<configs>`; `<run table>` is tab-separated with the columns run and config); run folders |
| Supp. Figs. 2, 3, 4 | tissue image and annotated cells of every slide, by platform | `python figures/supp_figure_pairs.py prepare --run <run> --cache <pairs cache>` for each slide, then `python figures/supp_figure_pairs.py draw --cache <pairs cache> --out "$F"` | slide archives, images and annotations under `BISTRO_DATA_ROOT` (the pathologist annotations of the Xenium slides in its folder `BISTRO_HE_ANNOTATION_DIR`); `BISTRO_PIPELINE_UTILS`, the `utils/` folder of BISTRO |
| Supp. Figs. 5, 6 | mean library size per tissue annotation and per FOV | `python figures/supp_figure_library.py --tables "$T" --out "$F"` | `tissue_ls.csv`, `fov_summary.csv` |
| Supp. Fig. 7 | recovery of a simulated degradation under eight FOV orderings | `python figures/supp_figure_ordering.py compute --sims "$BISTRO_SIM_ZARR_ROOT" --out <values>`, then `python figures/supp_figure_ordering.py plot --values <values> --out "$F"` | the simulated slides |
| Supp. Figs. 8, 9 | delta BIC per normalization and FOV random intercept against the FOV index, every slide | `python figures/batch_effect_figures.py --tables "$T" --out "$F" --only supp8 supp9` | `batch_effect_summary.csv`, `random_intercepts.csv`, `fov_drift.csv` |
| Supp. Fig. 10 | binned coefficient of variation for every transformation | `python figures/figure3_cohort.py --panels S10` | `binned_cv.csv`; scRNA-seq statistics |
| Supp. Fig. 11 | Hallmark gene sets (a) and Curated Cancer Cell Atlas metaprograms (b) in the HVG sets, relative to random gene sets | a: `python figures/figure4.py --pathway-ratio <pathway ratio> --panels PB`; b: `python figures/supp_hvg.py --pathway-ratio <pathway ratio> --panels PS11`. The two files are set one above the other outside the repository | output of `experiments/pathway_random/compute_pathway_ratio.py` |
| Supp. Fig. 12 | HVG sets against random gene sets, per normalization | `python figures/supp_hvg.py --panels S12` | `hvg_benchmark.csv` |
| Supp. Fig. 13 | spatial coherence and marker-gene discriminability | `python figures/supp_hvg.py --panels PS13` | `hvg_benchmark.csv` |
| Supp. Fig. 14 | TMA expression by tissue site (a to d) and power of the drift test (e to g) | a to d: the command of 5d with `--out "$F" --panels S14`; e to g: `python figures/batch_effect_figures.py --tables "$T" --tma-tables <TMA tables> --power <power> --simulations <refits>/none/none_refit_per_simulation.csv --out "$F" --only supp14`; then `python figures/supp_figure14_page.py --folder "$F/supp-figure14"` (needs pdflatex and pdftoppm) | run folder of the TMA; output of `experiments/tma_power/power_analysis_nested.py`; refits of the simulated slides; `fov_drift.csv` |
| Supp. Fig. 15 | FOV variance and drift slope of the 21 slides and the TMA | the command of 14 e to g with `--only supp15` | `batch_effect_summary.csv`, `fov_drift.csv` of both table folders |
| Supp. Figs. 16, 17 | cell-type composition of the TMA; expression of AGR2 and AREG | the command of 5d with `--out "$F" --panels S16 S17` | outputs of `application/tma_composition.py` and `application/tma_marker_umap.py` |
| Supp. Fig. 18 | computational cost | `python experiments/compute_cost/fit_and_plot.py --cohort-per-run <per_run.csv> --cohort-tasks <tasks.csv> --runs <compute_cost_runs.csv> --tasks <compute_cost_tasks.csv> --out "$F/compute_cost"` | tables of `experiments/compute_cost/account_cohort.py` and `collect.py` (task records of the runs) |
| Supp. Fig. 19 | per-FOV quality-control signals against the FOV index | `python figures/supp_figure_fov_signals.py --fits <signal fits> --fov-drift "$T/fov_drift.csv" --variant heatmap --stem supp_figure_fov_signals_heatmap --out "$F/supp-figure-fov-signals"` | output of `experiments/fov_signals/fit_signal_drift.py`; `fov_drift.csv` |
| Supp. Fig. 20 | custom add-on targets under quality control and HVG selection | `python experiments/custom_genes/plot_custom_genes.py --tables <custom gene tables> --out "$F/supp-figure-custom-genes" --stem supp_fig_custom_genes` | tables of `experiments/custom_genes/custom_genes.py` |
| Supp. Fig. 21 | spatial niches across normalizations | `python figures/supp_figure_niches.py --tables <niche tables> --out <niche runs> --root "$BISTRO_OUTPUT_ROOT" --dest "$F/supp-figure-niches" --stem supp_figure_niches --layout onepage --exclude_region_runs CosMx-Colon-18k-11 CosMx-Colon-18k-12 CosMx-Colon-18k-21 CosMx-Colon-18k-22 CosMx-Colon-18k-23 CosMx-Colon-18k-24 --svg_text figures/svg_text.py` | as 4e |
| Supp. Fig. 22 | correlation of mean and principal-component loading (a) and agreement of the cell-type annotations (b), as matrices | `python figures/point_summaries.py --panels MAT` | `pc1_mean_correlation.csv`, `annotation_agreement.csv`; scRNA-seq statistics |
| Supp. Fig. 23 | representation of each Hallmark gene set in the HVG sets | `python figures/supp_figure_pathway_matrix.py --pathway-ratio <pathway ratio>` | output of `experiments/pathway_random/compute_pathway_ratio.py` |

The scripts `figure2_tissue_panels.py`, `figure2_detection_rate.py`, `figure3_mean_variance.py`,
`figure3_cohort_panels.py`, `figure4_clustering_stability.py` and `simulation_panels.py` write into
`$P` unless `--out` names another folder. Every script prints its options with `--help`, except
`figure1.py`, which takes none and writes into `$F/figure1`.

## Figure 1c

`figure1.py` defines the layout; `figure1_icons.py` draws the organ vectors. The SVG is 205 × 115 mm
(width × height), with editable text and no raster images. CosMx, Xenium and MERSCOPE are named on
their colour bands. SVG text uses explicit Arial family, size and weight attributes for editing in
Illustrator; a local PNG preview uses a fallback font when Arial is unavailable. `figure1.ipynb`
draws the same panel.

The bundled per-slide summary is derived from the public archives listed in
`data/figure1c_sources.csv`, relative to `BISTRO_DATA_ROOT`. Before QC (quality control) uses
`tables/table/X`; after QC uses `tables/filtered/X`. Annotated control features are excluded.
Transcripts and detected genes per cell are recomputed from each count matrix; inherited cell
metadata can predate gene filtering. Panel size is the gene-feature count in the matrix, which may
differ from the nominal panel size in the dataset label. Cell counts are per slide.

For multi-slide datasets, all marks show the mean of the per-slide values; whiskers show ±1 sample
standard deviation (SD) across slides. The median columns therefore show the mean of the slide
medians. Single-slide datasets have no SD whisker. All four scales are linear. Exact values and the
full caption are exported beside the SVG.

To recalculate the summary, set `REBUILD_SUMMARY = True` in the notebook, or run:

```bash
python figures/figure1_qc.py --data-root "$BISTRO_DATA_ROOT"
```

Recalculation overwrites `data/figure1c_slide_metrics.csv` and its checksum file with the values of
the archives under `BISTRO_DATA_ROOT`. The extractor streams dense or sparse counts, reads archives
without modifying them, and checkpoints each slide. Source metadata signatures invalidate changed
inputs; `figure1.py` verifies the checksums of the saved summary and of the source mapping. The
checksums are taken over the bytes of the two tables, which `data/.gitattributes` keeps free of
line-end conversion. The default plotting path needs NumPy, pandas and Matplotlib; recalculation
additionally needs Zarr 2.

## scRNA-seq statistics and the mean-variance trends

The human comparison is generated by [the scRNA-seq workflow](../scrnaseq/README.md). The scripts
that read it require its completed `cohort.csv` and an exact match between the cohort and the
statistics files. The default input directory is `$BISTRO_DATA_ROOT/scRNAseq-comparison/2026-11-11`.
The logged reference uses library-size normalization followed by `log2(x + 1)`. Its statistics and
principal-component loadings are calculated on the same matrix.

Two scripts fit the per-dataset LOWESS (locally weighted scatterplot smoothing) curves of the
scRNA-seq datasets, with fraction 0.6, log-log fitting for raw counts and linear fitting for
log-normalized expression:

- `figure3_mean_variance.py` draws panels 3a and 3c: each curve is kept inside the range of means of
  its own dataset, the line is the pointwise median and the band the 2.5th to 97.5th percentiles.
- `figure3_scrnaseq.py` (and the cell "scRNA-seq mean-variance curves, mean over the shared range"
  of `figure3.ipynb`) draws no panel of the paper: it evaluates every curve on the full shared grid,
  including extrapolation beyond its observed range, and draws their arithmetic mean with the same
  percentile band; all datasets receive equal weight at every point. Its files are named
  `figure3a_scrnaseq.svg` and `figure3c_scrnaseq.svg`, in `$F/figure3`.
  The tables `figure3a_observed_ranges.csv` and `figure3c_observed_ranges.csv` record the observed
  range and the number of extrapolated grid points for each dataset.
  `python figures/figure3_scrnaseq.py --render-only` draws again from the saved curves.

## Simulated slides

`BISTRO_SIM_ZARR_ROOT` holds one folder per source of the simulation parameters (CosMx, Xenium,
MERSCOPE, scRNA-seq), each with the simulations `sim_XXXX/sim_XXXX_raw.zarr` and
`sim_XXXX/sim_XXXX_degraded.zarr`. Panels 2l and 3f and Supplementary Fig. 7 read them directly;
panels 2m and 2n and Supplementary Fig. 14 e read the refits of their BISTRO runs
(`experiments/batch_effect_stage/sctransform_refit.py`, run once per normalization with `--layer
<layer> --out <refits>/<layer>`). `figure2_simulation_tables.py` stops without writing a table when
`<refits>` holds no `detection_rates.csv` or no `none/none_refit_per_simulation.csv`.

## Notebooks

`figure1.ipynb` to `figure5.ipynb` and `figure_supplementary.ipynb` hold interactive versions of the
plotting code, with layouts of their own; they take their roots from `bistro_benchmark_paths.py` and
are stored without outputs. In `figure3.ipynb` the correlation heat map displays the arithmetic mean
across datasets on a signed -1 to 1 scale, with outlines on the value closest to zero in each column;
the other correlation summaries use medians and interquartile ranges. The panels of the paper are
drawn by the scripts of the table.

## Tests

```bash
python -m pytest -p no:cacheprovider figures
```

The tests run in process on synthetic inputs, without network. `figures/tests/test_figure1.py` also
reads the bundled summary of Figure 1c. The tests that write a panel at its printed size are skipped
where Arial is not installed.
