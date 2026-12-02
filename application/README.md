# application

The analysis of the in-house colorectal cancer tissue microarray (CRC TMA) that the
manuscript uses as the application case: the
morphology comparison against H and E (hematoxylin and eosin) cell proportions, the
power analysis of the field-of-view drift test and the cell type composition.

The parts of the paper notebooks that read the TMA run (figure5.ipynb and the power
analysis cell of figure_supplementary.ipynb) and the scripts below take the run folder,
the archive and the clinical tables from the environment variables BISTRO_TMA_RUN,
BISTRO_TMA_ZARR, BISTRO_TMA_HE_PROPS and BISTRO_TMA_CLINICAL. No identifier of the TMA
(block, patient, core, slide or file name) is recorded in this repository, and none may be
added: the dataset is patient derived. The scripts write pseudonyms for patients and cores
and never a block, core or FOV (field of view) number.

| Script | Panels (file names of the script) | Reads | Writes (under `--out`) |
|---|---|---|---|
| `tma_composition.py` | `figure5F` (composition of every core), `figure5G` (proximity between cell types), `supp_fig16` (Supplementary Figure 16), `supp_fig17B` (Supplementary Figure 17b) | the run's SpaNorm-pearson InSituType annotation at 75 and 50 percent HVG (highly variable genes), its cell metadata, its SpaNorm-pearson layer (AGR2 and AREG) and, as a cross-check, `BISTRO_TMA_CLINICAL` | per HVG fraction: per-core and per-patient proportions, `laterality_tests.csv`, `site_tests.csv`, the proximity tables, `agr2_areg_per_patient.csv`, the panels and their Source Data; `group_sizes.csv`, `threshold_agreement.csv` |
| `tma_morphology_ccc.py` | `figure5D` (concordance with the H and E proportions) | the run's annotation files of the eleven layers at 75 percent HVG, its metadata and `BISTRO_TMA_HE_PROPS` | `figure5D` with its Source Data, `class_winners.csv`, `paired_differences.csv`, `bootstrap_stability.csv` and `one_core_one_region.csv` |
| `tma_marker_umap.py` | `supp_fig17A` (Supplementary Figure 17a) | the annotation, the metadata and the whole SpaNorm-pearson layer (run it as a cluster job) | `supp_fig17A` with its Source Data |

The file names keep the panel letters of the scripts. In the manuscript the concordance panel is
Figure 5e, the composition of the cores Figure 5g, the proportions per patient Figure 5h and the
proximity Figure 5i; `figures/figure_tma.py` and `figures/point_summaries.py` draw these panels
at their printed size from the tables written here.

The statistical unit is the patient: proportions are pooled over a patient's cores at a
tissue site, right-sided against left-sided or rectal primary tumours are compared with a
two-sided exact Mann-Whitney U test, primary tumours against liver metastases with an exact
Wilcoxon signed-rank test paired within patients, each with Benjamini-Hochberg correction
across the cell types tested. A cell type is tested in a comparison when it is found in at
least half of the cores of each group compared; in the comparison of liver metastases with
primary tumours, hepatocytes and cholangiocytes are organ content, reported apart and not
tested. Liver metastases by the side of the primary tumour (three against four patients)
and the proximity heatmap are described without a test.

`figure5D` compares proportions per donor block (the H and E table has one row per annotated
region of a donor block and no key to the cores), with the percentile interval of the
cluster bootstrap over patients, enumerated exactly.

    export BISTRO_TMA_RUN=...  BISTRO_TMA_CLINICAL=...  BISTRO_TMA_HE_PROPS=...
    python application/tma_composition.py   --root "$BISTRO_OUTPUT_ROOT" --out application/output/tma_composition
    python application/tma_morphology_ccc.py --root "$BISTRO_OUTPUT_ROOT" --out application/output/tma_morphology

`application/output/` is ignored by git: the tables are per-patient summaries of a
patient-derived dataset.

## tma_glmm.R: hierarchical sensitivity analysis of the cell type composition

A sensitivity analysis of the patient-level composition analysis: it keeps the individual
cores and nests them within patients. For each cell type and HVG (highly variable gene)
threshold (0.75, and 0.5 as a check), the count of the type in a core against the remaining
cells of the core follows a beta-binomial mixed model fitted with glmmTMB,
`cbind(y, n - y) ~ site * side + (1 | patient)`, where site is liver metastasis against
primary tumour and side is right-sided against left-sided or rectal primary tumour. The
cohort is the one of the patient-level analysis: primary-tumour and liver-metastasis cores
after quality control, without patients who received pre-operative chemotherapy.

The script reports odds ratios for the laterality contrast within primary tumours, the
laterality contrast within liver metastases, and the site contrast averaged over the sides
of the patients with both sites (equal weight per patient). Each odds ratio carries four
95 percent intervals: the Wald interval, the profile-likelihood interval (the model is
refitted with the contrast held at a value, the patient variance estimated again), the
percentile interval of a parametric bootstrap (2000 draws from the fitted model, each
refitted) and an interval from the REML (restricted maximum likelihood) fit with a t quantile whose degrees of freedom are
those of the patient-level comparison (patients of the two groups minus 2 for laterality,
patients with both sites minus 1 for site). It reports no model p value. A cell type enters a contrast if it is present in
at least half of the cores of both groups compared. Each direction is compared with the
patient-level summary (pooled proportion per patient and site) at both thresholds.

    export BISTRO_TMA_RUN="<TMA run folder>"
    Rscript --vanilla application/tma_glmm.R --root "<cohort output root>" --out "<output folder>" \
        --cores 10 --patient-level "<output folder of tma_composition.py>"

`--patient-level` is optional: it compares the patient-level summaries computed here with
laterality_tests.csv and site_tests.csv of tma_composition.py, row by row, and the run ends
with an error if a row differs. `--expect-groups` does the same for group_sizes.csv of
another run. `--n-boot` sets the number of bootstrap draws (0 skips the bootstrap) and
`--cores` the number of models whose intervals are computed at the same time. The script
does not write into a folder that already holds its tables unless `--overwrite` is given.

Requires R with glmmTMB, data.table and jsonlite (tested with R 4.4.2, glmmTMB 1.1.10,
TMB 1.9.15). About 25 minutes on 10 cores; `tma_glmm_run.sh` runs the model and its check
as one batch job and loads the environment modules named in `BISTRO_R_MODULES`, if any.

| Output | Content |
|---|---|
| supp_table_tma_hierarchical.csv | Supplementary Table 6: cell type, threshold, contrast, odds ratio, the four intervals, the methods whose interval excludes 1, patients and cores per group, status, direction agreement |
| glmm_sensitivity.csv | its Source Data: every contrast with the estimate, the four intervals, the inclusion rule, the model diagnostics, the REML and leave-one-patient-out checks and the patient-level summary |
| summary_counts.csv | per threshold: fitted and singular models, estimable contrasts, contrasts with the direction of the patient-level summary, intervals excluding 1 under each method; and the contrasts with the same direction at both thresholds |
| model_fits.csv | one row per cell type and threshold: convergence, Hessian, log-likelihood, patient standard deviation, dispersion, optimizer checks |
| optimizer_checks.csv | every fit behind a row of model_fits.csv (default optimizer, BFGS, restarts) |
| patient_level_check.csv | the patient-level summaries the directions are compared with, per cell type and contrast |
| group_sizes.csv, cohort_flow.csv | patients, cores and cells per group, and what was excluded |
| run_info.json | arguments, seed, contrast vectors, input checksums, software versions |

No output holds a row per patient or per core, and the run folder is written as
`<in-house-TMA>`. `tma_glmm_check.R` takes the same arguments and refits every model with
a hand-written likelihood integrated numerically over the patient effect, as a check of the
Laplace approximation (quadrature_check.csv).
