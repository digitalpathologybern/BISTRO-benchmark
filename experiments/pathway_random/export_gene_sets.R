#!/usr/bin/env Rscript
# Export the gene-set membership that the pipeline's pathway step uses, as one CSV, so that
# compute_pathway_ratio.py can recompute every overlap count from the HVG masks (--gene-sets).
#
# The pathway step (bin/plotters/pathway_analysis_HVG.R of BISTRO) calls
#   msigdbr(species = "Homo sapiens", collection = "H")                        -> Hallmarks
#   msigdbr(species = "Homo sapiens", collection = "C4", subcollection = "3CA") -> CellAtlas
# msigdbr (26.1.0) reads these tables from its local cache. This script reads the same cached
# tables directly with readRDS, so it never opens a network connection.
#
# Usage:
#   Rscript export_gene_sets.R --cache <folder with msigdb.<version>.Hs.H.rds and .C4.rds> \
#                              --version 2026.1 --out <gene_sets.csv>
#
# Output columns: collection (Hallmarks | CellAtlas), gs_name, gene_symbol, total_n_genes
# (rows of the set in the MSigDB table, the denominator the pipeline writes), db_version.

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i)) return(default)
  args[i + 1]
}
cache <- get_arg("--cache", file.path(tools::R_user_dir("msigdbr", which = "cache")))
version <- get_arg("--version", "2026.1")
out <- get_arg("--out")
if (is.null(out)) stop("--out is required")

read_tab <- function(code) {
  p <- file.path(cache, sprintf("msigdb.%s.Hs.%s.rds", version, code))
  if (!file.exists(p)) stop("cached MSigDB table not found: ", p)
  readRDS(p)
}

one <- function(tab, label) {
  # the pipeline counts total_n_genes as the rows of the set before removing duplicated symbols
  total <- table(tab$gs_name)
  d <- unique(tab[, c("gs_name", "db_gene_symbol", "db_version")])
  data.frame(collection = label, gs_name = d$gs_name, gene_symbol = d$db_gene_symbol,
             total_n_genes = as.integer(total[d$gs_name]), db_version = d$db_version,
             stringsAsFactors = FALSE)
}

h <- read_tab("H")
h <- h[h$gs_collection == "H", ]
c4 <- read_tab("C4")
c4 <- c4[c4$gs_collection == "C4" & c4$gs_subcollection == "3CA", ]

res <- rbind(one(h, "Hallmarks"), one(c4, "CellAtlas"))
res <- res[order(res$collection, res$gs_name, res$gene_symbol), ]
write.csv(res, out, row.names = FALSE)
cat(sprintf("wrote %s: %d rows, %d Hallmark sets, %d 3CA sets, version %s\n", out, nrow(res),
            length(unique(res$gs_name[res$collection == "Hallmarks"])),
            length(unique(res$gs_name[res$collection == "CellAtlas"])),
            paste(unique(res$db_version), collapse = ",")))
