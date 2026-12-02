#!/usr/bin/env Rscript
# Per-dataset quality control and expression statistics for the human comparison.
suppressPackageStartupMessages({
    library(scRNAseq)
    library(SingleCellExperiment)
    library(scuttle)
    library(scater)
    library(glmGamPoi)
    library(MatrixGenerics)
    library(BiocParallel)
})
args <- commandArgs(trailingOnly = TRUE)
script_arg <- grep("^--file=", commandArgs(), value = TRUE)[1]
script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg)))
if (nzchar(Sys.getenv("BISTRO_SCRNA_SCRIPT_DIR"))) script_dir <- Sys.getenv("BISTRO_SCRNA_SCRIPT_DIR")
source(file.path(script_dir, "comparison_qc.R"))
task <- as.integer(if (length(args)) args[1] else Sys.getenv("SLURM_ARRAY_TASK_ID"))
manifest_path <- Sys.getenv("BISTRO_SCRNA_MANIFEST", file.path(script_dir, "datasets.csv"))
output <- Sys.getenv("BISTRO_SCRNASEQ_STATS_DIR")
if (!nzchar(output)) stop("Set BISTRO_SCRNASEQ_STATS_DIR to the comparison output directory.")
manifest <- read.csv(manifest_path, stringsAsFactors = FALSE)
stopifnot(!is.na(task), task >= 1L, task <= nrow(manifest))
row <- manifest[task, ]
if (row$organism != "Homo sapiens" || grepl("mouse", row$path)) stop("The comparison requires human datasets.")
key <- row$dataset
dir.create(output, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(output, "qc"), showWarnings = FALSE)
register(SerialParam())
set.seed(0)
source_hash <- paste(tools::md5sum(c(file.path(script_dir, "process_dataset.R"),
                                   file.path(script_dir, "comparison_qc.R"), manifest_path)), collapse = ":")
counts_file <- file.path(output, paste0(key, "_counts_stats.csv"))
log_file <- file.path(output, paste0(key, "_logcounts_stats.csv"))
done_file <- file.path(output, "qc", paste0(key, "_complete.rds"))
if (file.exists(done_file)) {
    prior <- readRDS(done_file)
    if (identical(prior$source_hash, source_hash) &&
        (prior$status != "included" ||
         (file.exists(counts_file) && file.exists(log_file) &&
          identical(unname(tools::md5sum(c(counts_file, log_file))), prior$output_md5)))) {
        cat("Complete:", key, "\n"); quit(save = "no")
    }
    stop("Existing completion record differs from the requested inputs: ", key)
}
atomic_csv <- function(x, path, row.names = TRUE) {
    temporary <- paste0(path, ".tmp-", Sys.getpid())
    write.csv(x, temporary, row.names = row.names)
    if (!file.rename(temporary, path)) stop("Could not write ", path)
}
cat("Fetching", key, "\n")
sce <- fetchDataset(row$name, row$version, row$path)
if (is.null(colnames(sce))) colnames(sce) <- paste0("cell_", seq_len(ncol(sce)))
# Materialize sparse counts once for repeated gene-wise calculations.
cat("Materializing sparse counts\n")
counts(sce) <- as(counts(sce), "dgCMatrix")
cat("Calculating quality-control metrics\n")
qc <- filter_comparison(sce)
cell_table <- data.frame(cell = colnames(sce), as.data.frame(qc$metrics),
                         as.data.frame(qc$flags), retained = qc$cell_keep)
atomic_csv(cell_table, file.path(output, "qc", paste0(key, "_cells.csv")), row.names = FALSE)
summary <- data.frame(dataset = key, organism = row$organism, source_version = row$version,
    genes_before = nrow(sce), cells_before = ncol(sce),
    genes_after = nrow(qc$sce), cells_after = ncol(qc$sce),
    mitochondrial_genes = sum(qc$mito$mask), mitochondrial_annotation = qc$mito$source,
    mitochondrial_outliers = sum(qc$flags$high_subsets_Mito_percent, na.rm = TRUE),
    low_library_outliers = sum(qc$flags$low_lib_size),
    low_detected_gene_outliers = sum(qc$flags$low_n_features),
    gene_cutoff = 1000, status = if (nrow(qc$sce) >= 1000 && ncol(qc$sce) >= 3) "included" else "excluded")
atomic_csv(summary, file.path(output, "qc", paste0(key, "_summary.csv")), row.names = FALSE)

# Compare stored statistics with the same count inputs and filtering order.
legacy <- Sys.getenv("BISTRO_SCRNA_PREVIOUS_STATS")
if (nzchar(legacy) && file.exists(file.path(legacy, paste0(key, "_logcounts_stats.csv")))) {
    previous <- read.csv(file.path(legacy, paste0(key, "_logcounts_stats.csv")), row.names = 1,
                         check.names = FALSE)
    keep <- !qc$flags$low_lib_size & !qc$flags$low_n_features & qc$metrics$sum > 20
    old <- sce[, keep]
    old <- old[MatrixGenerics::rowSums2(counts(old)) > 20, ]
    old <- logNormCounts(old)
    single <- expression_statistics(logcounts(old))
    double <- expression_statistics(log1p(logcounts(old)))
    overlap <- intersect(rownames(single), rownames(previous))
    check <- data.frame(dataset = key, genes_compared = length(overlap),
        same_gene_set = setequal(rownames(single), rownames(previous)),
        single_log_mean_max_error = max(abs(single[overlap, "mean"] - previous[overlap, "mean"])),
        double_log_mean_max_error = max(abs(double[overlap, "mean"] - previous[overlap, "mean"])),
        double_log_variance_max_error = max(abs(double[overlap, "variance"] - previous[overlap, "variance"])))
    atomic_csv(check, file.path(output, "qc", paste0(key, "_previous_scale.csv")), row.names = FALSE)
    rm(old, single, double, previous); gc()
}
sce <- qc$sce
rm(qc, cell_table); gc()
if (summary$status == "included") {
    cat("Retained", nrow(sce), "genes and", ncol(sce), "cells\n")
    raw <- expression_statistics(counts(sce))
    raw$mu_fitted <- raw$overdispersion <- NA_real_
    for (start in seq.int(1L, nrow(sce), by = 500L)) {
        selected <- seq.int(start, min(start + 499L, nrow(sce)))
        fit <- glm_gp(as.matrix(counts(sce)[selected, , drop = FALSE]),
                      design = ~1, size_factors = FALSE, on_disk = FALSE,
                      overdispersion = TRUE, overdispersion_shrinkage = FALSE)
        raw$mu_fitted[selected] <- as.numeric(exp(fit$Beta[, 1]))
        raw$overdispersion[selected] <- as.numeric(fit$overdispersions)
        rm(fit); gc()
    }
    add_pc1 <- function(sce, assay_name) {
        set.seed(0)
        pca <- scater::runPCA(sce, ntop = min(5000L, nrow(sce)), assay.type = assay_name,
                             scale = TRUE, ncomponents = 1, BPPARAM = SerialParam())
        loadings <- attr(reducedDim(pca, "PCA"), "rotation")
        answer <- rep(NA_real_, nrow(sce)); names(answer) <- rownames(sce)
        answer[rownames(loadings)] <- loadings[, 1]
        answer
    }
    raw$pc1 <- add_pc1(sce, "counts")
    atomic_csv(raw, counts_file)
    sce <- scuttle::logNormCounts(sce, transform = "log")
    log_stats <- expression_statistics(logcounts(sce))
    log_stats$pc1 <- add_pc1(sce, "logcounts")
    atomic_csv(log_stats, log_file)
}
record <- list(dataset = key, status = summary$status, source_hash = source_hash,
               output_md5 = if (summary$status == "included") unname(tools::md5sum(c(counts_file, log_file))) else NULL,
               normalization = "library-size normalization followed by log2(x+1)",
               session = sessionInfo())
temporary <- paste0(done_file, ".tmp-", Sys.getpid())
saveRDS(record, temporary)
stopifnot(file.rename(temporary, done_file))
cat("Complete:", key, "\n")
