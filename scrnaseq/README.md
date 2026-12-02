# Human single-cell comparison

`datasets.csv` specifies the human dataset entries and source versions used for the
comparison. `process_dataset.R` retrieves each entry with scRNAseq and writes per-gene
raw-count and log-normalized statistics, principal-component loadings, and per-cell
quality-control records. Cells without source identifiers receive positional identifiers
for these records. Counts are materialized as a sparse matrix for repeated calculations.

Mitochondrial features are identified from chromosome annotations when available and
otherwise from gene symbols beginning with `MT-`. Cell filtering uses three median
absolute deviations for low log library sizes, low log detected-gene counts and available
mitochondrial percentages. Cells with at most 20 total counts and then genes with at most
20 total counts are excluded. A dataset must retain at least 1,000 genes. Normalization
divides counts by library-size factors and applies `log2(x + 1)`; means and variances
are calculated directly on that matrix.

Negative-binomial mean and dispersion parameters are estimated with glmGamPoi, using
an intercept-only design, no size factors and no dispersion shrinkage. Genes are fit in
independent blocks. The first principal component is calculated separately on raw and
log-normalized counts, using up to 5,000 variable genes and scaled features.

Required R packages: scRNAseq 2.20.0, scuttle 1.16.0, scater 1.34.1, glmGamPoi 1.18.0,
SingleCellExperiment 1.28.1, MatrixGenerics and BiocParallel. The recorded environment
uses R 4.4.2. Dataset downloads use the scRNAseq cache.

Set `BISTRO_SCRNASEQ_STATS_DIR` to a dedicated output directory and run one manifest
row per task:

```bash
Rscript process_dataset.R 1
```

Without a positional argument, the script reads `SLURM_ARRAY_TASK_ID`. Completion
records include source and output checksums. A restart accepts only matching completed
outputs.

After all selected entries complete, validate the output with:

```bash
python finalize.py --stats-dir "$BISTRO_SCRNASEQ_STATS_DIR"
```

An exclusions file, when supplied, contains `dataset` and `reason` columns. It must
identify exclusions explicitly; missing or incomplete tasks are errors. The resulting
`cohort.csv` defines the input set for Figure 3. The figure notebook verifies that its
statistics files match this table and contain only human datasets.

Run the offline checks with:

```bash
Rscript test_comparison_qc.R .
```
