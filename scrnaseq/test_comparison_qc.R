suppressPackageStartupMessages({
    library(SingleCellExperiment)
    library(GenomicRanges)
    library(scuttle)
    library(MatrixGenerics)
})
args <- commandArgs(trailingOnly = TRUE)
source(file.path(args[1], "comparison_qc.R"))
x <- rbind(c(rep(1, 9), 90), c(rep(99, 9), 10))
rownames(x) <- c("MT-CO1", "ACTB"); colnames(x) <- paste0("cell", 1:10)
sce <- SingleCellExperiment(list(counts = x),
    rowRanges = GRanges(c("MT", "1"), IRanges(1, 1)))
qc <- filter_comparison(sce)
stopifnot(identical(qc$mito$mask, c(TRUE, FALSE)),
          identical(as.numeric(qc$metrics$subsets_Mito_percent), c(rep(1, 9), 90)),
          identical(which(qc$flags$high_subsets_Mito_percent), 10L), ncol(qc$sce) == 9L)
sce <- SingleCellExperiment(list(counts = x))
stopifnot(identical(mitochondrial_genes(sce)$mask, c(TRUE, FALSE)))
rownames(sce) <- c("gene1", "gene2")
stopifnot(inherits(try(mitochondrial_genes(sce), silent = TRUE), "try-error"))
missing <- filter_comparison(sce)
stopifnot(all(is.na(missing$metrics$subsets_Mito_percent)),
          !any(missing$flags$high_subsets_Mito_percent), ncol(missing$sce) == 10L)
logged <- logNormCounts(SingleCellExperiment(list(counts = x)))
stats <- expression_statistics(logcounts(logged))
stopifnot(isTRUE(all.equal(stats$mean, unname(rowMeans(logcounts(logged))))),
          max(abs(stats$mean - rowMeans(log1p(logcounts(logged))))) > 0.1)
cat("Mitochondrial subset and expression-scale checks passed.\n")

zero <- SingleCellExperiment(list(counts = cbind(x, zero = 0)))
rownames(zero) <- c("MT-CO1", "ACTB")
zero_qc <- suppressWarnings(filter_comparison(zero))
stopifnot(!anyNA(zero_qc$cell_keep), !tail(zero_qc$cell_keep, 1))
delayed <- DelayedArray::DelayedArray(x)
stopifnot(isTRUE(all.equal(expression_statistics(delayed),
                          expression_statistics(as(delayed, "dgCMatrix")))))
cat("Zero-count cell and sparse count checks passed.\n")
