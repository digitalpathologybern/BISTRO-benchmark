# Experiments

Experiments of the manuscript that go beyond the benchmark aggregation: each folder holds
the code that generates its inputs, launches its runs, collects the measurements and draws
its figure, with a README that states the design and how to reproduce it.

| Folder | What it measures |
|---|---|
| `compute_cost/` | Computational cost experiments of the manuscript: the cost of the full and of the lightweight configuration of BISTRO as a function of the number of cells and genes, on blocks of consecutive fields of view of one benchmark slide, plus the cross-slide cost profile of the benchmark runs. |
| `pathway_random/` | Pathway representation of the HVG (highly variable gene) sets relative to random gene selection: for each slide, normalization method and HVG threshold, the ratio between the selected genes of each Hallmark set or 3CA (Curated Cancer Cell Atlas) metaprogram and the number a random gene set of the same size would contain, from the pathway tables and HVG masks of the benchmark runs. |
| `cohort_design_table/` | The design of the public benchmark cohort as one table (the design that Supplementary Tables 2 to 4 give per platform): one row per slide with its source study, platform, instrument and software, panel, tissue, specimens, relations to other slides, FOV definition, tissue annotation and cell counts, built from the run folders, the vendor metadata and a curated provenance file in which each value names its source and, where that source is a file, a check on it. |
| `custom_genes/` | The 100-target custom add-on of the three Xenium Prime 5K slides under quality control and HVG selection: which targets are retained and why, where they sit in the mean-variance relation of the raw counts, how many each normalization selects at each HVG threshold against the random expectation, and the marker readout on the ovarian slide. |
| `batch_effect_stage/` | The FOV batch-effect stage of BISTRO recomputed on existing runs, read-only, with its outputs elsewhere (a preview of every layer without bootstrap, or the full stage), and the scTransform layer of the simulation study refitted on the per-cell mean residual. |
| `tma_power/` | Power of the drift test on the in-house TMA (tissue microarray) under the hierarchical model: full nested refits on the observed design, the false-positive rate and the minimum detectable slope at 80 percent power (Supplementary Figure 14F and G). |
| `fov_provenance/` | Two FOV (field of view) assignments of the Xenium and MERSCOPE slides compared on the seven slides that have both: pseudo-FOVs by rasterized cell centroid against the FOVs the vendor reports (adjusted Rand index, purity, FOV variance component), and the recount of the Xenium cells whose transcripts lie in more than one tile. |
| `fov_signals/` | Per-FOV quality-control signals of the benchmark slides (among them the fraction of transcripts assigned to cells and the nuclear stain intensity) and their drift along the FOV index, fitted with the mixed model of the batch-effect stage (Supplementary Figure 19). |
| `spatial_niches/` | Spatial niches identified with BANKSY on every normalization layer of the 21 benchmark slides, and their agreement with the pathologist regions and between layers (Supplementary Figure 21). |
