#!/usr/bin/env Rscript
# Export the MSigDB gene sets that the pathway analysis of BISTRO uses, once, as a flat table.
#
# The two calls are those of bin/plotters/pathway_analysis_HVG.R of BISTRO (lines 97 and 159 at commit
# 9a3d22e): the Hallmark gene sets (collection H) and the 3CA metaprograms (collection C4,
# subcollection 3CA) for Homo sapiens. msigdbr reads its data from the cache it downloaded when it was
# first used (tools::R_user_dir("msigdbr", "cache")); when the cache holds the release archive, this
# script opens no network connection. The msigdbr version pins the MSigDB release, so it is part of
# the file name and of the table.
#
# Usage:
#   Rscript export_msigdb_sets.R <output folder>
# Output:
#   <output folder>/msigdb_sets_msigdbr-<version>.csv   collection, gs_name, gene_symbol, ensembl_gene,
#                                                       msigdbr_version, msigdb_release, r_version
suppressPackageStartupMessages({
  library(msigdbr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript export_msigdb_sets.R <output folder>")
out_dir <- args[1]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cache_dir <- tools::R_user_dir("msigdbr", which = "cache")
zips <- list.files(cache_dir, pattern = "^msigdb\\..*\\.zip$")
if (length(zips) == 0) {
  stop("the msigdbr cache at ", cache_dir, " holds no release archive: msigdbr would download it. ",
       "Run the pathway analysis of BISTRO once (it fills the cache) or call msigdbr() by hand first.")
}
release <- sub("^msigdb\\.(.*)\\.zip$", "\\1", zips[1])

hallmarks <- msigdbr(species = "Homo sapiens", collection = "H")
cca3 <- msigdbr(species = "Homo sapiens", collection = "C4", subcollection = "3CA")

flat <- function(df, label) {
  unique(data.frame(collection = label,
                    gs_name = df$gs_name,
                    gene_symbol = df$gene_symbol,
                    ensembl_gene = df$ensembl_gene,
                    stringsAsFactors = FALSE))
}
sets <- rbind(flat(hallmarks, "H"), flat(cca3, "C4:3CA"))
sets$msigdbr_version <- as.character(packageVersion("msigdbr"))
sets$msigdb_release <- release
sets$r_version <- paste(R.version$major, R.version$minor, sep = ".")
sets <- sets[order(sets$collection, sets$gs_name, sets$gene_symbol, sets$ensembl_gene), ]

out <- file.path(out_dir, paste0("msigdb_sets_msigdbr-", as.character(packageVersion("msigdbr")), ".csv"))
write.csv(sets, out, row.names = FALSE)
cat("R", paste(R.version$major, R.version$minor, sep = "."), "msigdbr", as.character(packageVersion("msigdbr")),
    "MSigDB release", release, "\n")
cat("Hallmark gene sets:", length(unique(hallmarks$gs_name)), " 3CA metaprograms:", length(unique(cca3$gs_name)), "\n")
cat("rows written:", nrow(sets), "to", out, "\n")
