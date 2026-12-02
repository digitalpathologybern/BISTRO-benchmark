mitochondrial_genes <- function(sce) {
    chromosome <- tryCatch(as.character(GenomicRanges::seqnames(
        SummarizedExperiment::rowRanges(sce))), error = function(e) character())
    if (length(chromosome) == nrow(sce)) {
        mask <- toupper(sub("^chr", "", chromosome, ignore.case = TRUE)) %in% c("M", "MT")
        if (any(mask)) return(list(mask = mask, source = "chromosome"))
    }
    rd <- SummarizedExperiment::rowData(sce)
    fields <- intersect(c("Symbol", "symbol", "gene_symbol", "gene_name", "Gene", "feature_name"),
                        colnames(rd))
    for (field in fields) {
        symbols <- as.character(rd[[field]])
        mask <- !is.na(symbols) & grepl("^MT-", symbols)
        if (length(mask) == nrow(sce) && any(mask))
            return(list(mask = mask, source = paste0("rowData:", field)))
    }
    mask <- grepl("^MT-", rownames(sce))
    if (length(mask) == nrow(sce) && any(mask))
        return(list(mask = mask, source = "row_names"))
    stop(structure(list(message = "No mitochondrial genes identified in feature annotations.",
                        call = NULL),
                   class = c("missing_mitochondrial_features", "error", "condition")))
}

filter_comparison <- function(sce) {
    mito <- tryCatch(mitochondrial_genes(sce),
                     missing_mitochondrial_features = function(e)
                         list(mask = rep(FALSE, nrow(sce)), source = "unavailable"))
    available <- any(mito$mask)
    qc <- scuttle::perCellQCMetrics(sce, subsets = if (available) list(Mito = mito$mask) else list(),
                                  BPPARAM = BiocParallel::SerialParam())
    flags <- scuttle::perCellQCFilters(qc, sub.fields = if (available) "subsets_Mito_percent" else NULL,
                                     nmads = 3)
    if (!available) {
        qc$subsets_Mito_percent <- rep(NA_real_, ncol(sce))
        flags$high_subsets_Mito_percent <- rep(FALSE, ncol(sce))
    }
    cell_keep <- !flags$discard & qc$sum > 20
    filtered <- sce[, cell_keep]
    gene_totals <- MatrixGenerics::rowSums2(SummarizedExperiment::assay(filtered, "counts"))
    gene_keep <- gene_totals > 20
    filtered <- filtered[gene_keep, ]
    list(sce = filtered, metrics = qc, flags = flags, mito = mito,
         cell_keep = cell_keep, gene_keep = gene_keep)
}

expression_statistics <- function(expression) {
    data.frame(mean = MatrixGenerics::rowMeans2(expression),
               variance = MatrixGenerics::rowVars(expression),
               row.names = rownames(expression))
}
