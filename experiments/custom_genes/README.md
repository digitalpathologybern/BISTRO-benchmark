# Custom add-on genes under quality control and HVG selection

Three slides of the benchmark (Xenium Prime 5K breast, ovarian and cervical cancer, 10x Genomics)
carry the same 100-target custom add-on to the 5,000-plex panel: 85 human genes, four HPV16 and
HPV18 probes and 11 single-nucleotide variant (SNV) allele probes. This folder asks what quality
control (QC) and the selection of highly variable genes (HVG) do to those targets:

- **QC fate.** Which targets the QC of the panel retains on each slide, and why the others are
  removed.
- **Mean-variance position.** Where the retained add-on genes sit in the mean-variance relation of
  the raw counts.
- **Recovery.** How many retained add-on genes each normalization selects at the 10, 25, 50 and 75
  percent HVG thresholds, against the number a random gene set of the same size contains on average.
- **Marker readout (ovarian slide).** Whether the selected add-on genes are those that mark the cell
  types of the section, using the cell-type marker table that 10x Genomics ships with the dataset.

Nothing needs a batch job and no BISTRO process is run again: every number comes from files a BISTRO
run already wrote and from the vendor files of each slide. The whole analysis takes about a minute
on one core.

## Files

| File | What it does |
|---|---|
| `export_msigdb_sets.R` | Writes the MSigDB Hallmark gene sets and 3CA (Curated Cancer Cell Atlas) metaprograms once, with the two `msigdbr` calls of the pathway analysis of BISTRO (`bin/plotters/pathway_analysis_HVG.R`). |
| `custom_genes.py` | Every table and the Source Data workbook. |
| `plot_custom_genes.py` | The three-panel figure, its Source Data per panel and its caption, from the tables. |
| `run_all.sh` | The three steps in one command, with the guard on the ranking of the masks (`--expect-masks`). |
| `compare_outputs.py` | Compares the tables of two output folders (for example two cohorts). |
| `check_palette.py` | Checks the colours of the figure with normal vision and under simulated colour-vision deficiency. |
| `test_plot_custom_genes.py` | Tests of `plot_custom_genes.py` on small synthetic tables (`python -m pytest -p no:cacheprovider test_plot_custom_genes.py`). |
| `make_supp_table.py` | The LaTeX of the supplementary table of the 100 add-on targets from `supp_table_custom_genes.csv`: one row per target over five pages of identical columns, for the preamble of the Supplementary Information (`--table <output folder> --out <file.tex>`). |

## Inputs

Per slide, under `--data-root` (the vendor folder) and `--root` (the BISTRO run folder):

| Input | Path | Used for |
|---|---|---|
| Panel file | `<data-root>/<vendor outs>/gene_panel.json` | The add-on targets: `source.category == "current"` and `type.descriptor == "gene"` (100 targets; three deprecated codewords also carry `current` and are excluded by the type condition). The script stops unless the three files give the same 100 targets (85, 4 and 11 by type). |
| Vendor count matrix | `<data-root>/<vendor outs>/cell_feature_matrix.h5` | Total count of every feature over all cells; the 40 negative control probes give the QC threshold. |
| Vendor metrics | `<data-root>/<vendor outs>/metrics_summary.csv` | Median custom and predesigned genes and transcripts per cell. |
| Per-layer HVG tables | `<root>/<run>/hvg/*_filtered_counts_<layer>_hvg.csv` | The post-QC gene list (row index) and the dispersion columns. |
| HVG masks | `<root>/<run>/hvg/top_<fraction>_selected_hvg_per_method.csv` | The genes each layer selects at each fraction (columns read by name). |
| Mean-variance table | `<root>/<run>/evaluation/transformation/*_mean_variance_stats.csv` | The rows of layer label `none` (the raw counts). |
| Marker table, ovarian slide | `<data-root>/Xenium-OvarianCancer-5K/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_gene_groups.csv` | Columns `gene`, `group`: the cell group each marker gene is assigned to. |
| Gene sets | `<out>/msigdb_sets_msigdbr-<version>.csv` | Written by `export_msigdb_sets.R`. |

The vendor folders (`<vendor outs>`) and run folders are listed at the top of `custom_genes.py`
(`SLIDES`).

**Gene names differ between the tables.** The masks write `-`, `/`, a space, `:` and `_` as `.`, and
the scTransform table writes `_` as `-`; a plain match loses the HPV, SNV and `ERVMER34-1` names.
Every table is therefore keyed by the mask form of the name (`mask_name()`), and the script stops if
two genes share a key or if any table holds a different gene set.

## Definitions

- **QC rule.** A gene is retained when its total count over all cells of the vendor matrix is at
  least the mean plus two standard deviations (population formula) of the totals of the 40 negative
  control probes. `qc_thresholds.csv` records whether the set below the threshold is exactly the set
  missing from the run (`rule_reproduces_run`), also with the sample standard deviation.
- **Random expectation.** For selection fraction f, `f x n_ret`: the number of add-on genes that a
  random gene set of the same size contains on average, with `n_ret` the add-on genes retained by QC.
  **Recovery ratio** `R(l, f) = n_sel(l, f) / (f x n_ret)`, 1 when layer l selects the add-on genes
  at the rate of a random set. The masks select `int(G x f)` of G genes, so the exact mean of the
  random count (`hypergeom_mean`) differs from `f x n_ret` in the third digit; `hypergeom_sd` and the
  two tail probabilities are descriptive extras and are not corrected for multiplicity.
- **Three selections (column `ranking`).** `masks`: the masks the run wrote, whatever rule that run
  applied. `normalized_dispersion` and `raw_dispersion` are recomputed from the per-layer HVG tables
  with the selection of `hvg_upset_plot.py` of BISTRO (sort in decreasing order, take the first
  `int(G x f)` genes): the first sorts the bin-normalized dispersion of scanpy's Seurat flavour where
  the table has one (nine layers; scTransform and SpaNorm-pearson are ranked by the variance of their
  residuals, which is all they have), the second the raw dispersion of every layer. The Methods of
  the paper rank by the normalized dispersion. `mask_reproduction.csv` and the manifest
  (`masks_follow`) say which of the two the masks of each run follow.
- **Selection reported (`selection_reported` in the manifest).** `masks` when the masks of the three
  runs follow the normalized dispersion: the figure and the per-target columns of the supplementary
  table then show what the pipeline selected. Otherwise `normalized_dispersion`: the recomputed
  selection, what a run that ranks by the normalized dispersion selects; the caption then says that
  panel C is recomputed and on which ranking. `--selection-reported` names another selection explicitly
  (for example `masks` for a cohort whose ranking by the raw dispersion is the one to report).
  `output_status.csv` lists, for every output, whether it depends on HVG selection.
- **Guards.** `custom_genes.py` exits with an error, after writing the tables, when the QC rule does
  not reproduce the genes of a run (exit code 4) or when `--expect-masks` names a ranking the masks of
  a run do not follow (exit code 3). `run_all.sh` requires `--root` and `--expect-masks` and draws no
  figure after such an error.
- **Human genes and probes.** `n_ret` counts every retained add-on target, as the Methods define it:
  the 85 human genes and the retained HPV and SNV allele probes (10, 9 and 12 on the three slides).
  The two classes differ (most retained probes have a few hundred counts per slide), so
  `recovery_by_type.csv` gives `n_sel`, the random expectation and the ratio per target type, and
  `plot_custom_genes.py --targets human_genes` draws panel C for the 85 human genes alone.
- **Trend of the mean-variance relation.** Running median of log10(variance / mean) over the
  predesigned genes ranked by mean (centred window of 201 genes), interpolated in log10 mean; about
  half of the predesigned genes lie above it by construction. `log10_variance_minus_trend` is the
  distance of a gene from that trend.
- **Marker readout.** For every fraction, layer and ranking, per cell group of the marker table: the
  add-on markers listed for the group and retained by QC (`n_listed`), those selected
  (`n_selected`), and `status` (`all`, `some`, `none`). `marker_readout_all_markers.csv` is an extra:
  the same readout on every marker of the table, add-on or predesigned.

## Outputs (in `--out`)

| File | Rows and columns |
|---|---|
| `supp_table_custom_genes.csv` | 100 targets: `target`, `type`, `ensembl_id`, `codewords`; per slide `total_`, `cells_with_count_`, `threshold_`, `retained_`, `reason_`; `ovarian_cell_group`; `hallmark_sets`, `cca3_sets`, `gene_sets_matched_by` (three genes are found through their Ensembl identifier only, because MSigDB lists them under a newer symbol; the pathway analysis of BISTRO, which matches by symbol, does not count them); per slide `not_selected_at_50pct_`, `not_selected_at_75pct_` (the normalizations that do not select the target at that threshold, in the selection reported; `selection_of_the_not_selected_columns` names it). |
| `qc_thresholds.csv` | One row per slide: the negative-probe statistics, the threshold, the genes below it, the genes missing from the run, whether the two sets agree, the removed add-on targets and predesigned genes with their totals. |
| `qc_fate_all_genes.csv` | Every gene feature of every slide: `total`, `cells_with_count`, `addon`, `retained_by_run`, `at_or_above_threshold`. |
| `recovery.csv` | `slide`, `layer`, `fraction`, `ranking`, `n_genes`, `n_genes_selected`, `n_ret`, `n_sel`, `random_expectation`, `ratio`, and the hypergeometric extras. |
| `recovery_by_type.csv` | The same counts split by target type (`n_ret_type`, `n_sel_type`, `random_expectation_type`, `ratio_type`, `fraction_of_type_selected`). |
| `addon_selection_long.csv`, `addon_selection_by_target.csv` | The selection flag of every retained add-on target per layer, fraction and ranking; per target, the number of layers that select it. |
| `mask_reproduction.csv` | Per slide, layer and fraction: genes in the mask and genes differing from each recomputed selection. |
| `mean_variance_raw.csv`, `mean_variance_summary.csv` | Mean and variance of the raw counts of every retained gene with the add-on flag, the trend at its mean (`trend_variance`) and the distance from it; per slide, the medians of the add-on genes (all, and the 85 human genes alone) and of the predesigned genes, and the counts above the trend. |
| `marker_readout.csv`, `marker_readout_summary.csv`, `marker_readout_by_group.csv`, `marker_groups.csv` | The marker readout of the ovarian slide, its two summaries (per layer, per cell group) and the marker table with the add-on flag. |
| `marker_readout_all_markers.csv` | Extra: the readout on every marker of the table (`n_listed`, `n_selected`, and the add-on part `n_addon_listed`, `n_addon_selected`). |
| `output_status.csv` | Every output with whether it depends on HVG selection, and what its HVG-dependent rows are in this folder (the selection of the run, or a recomputed one). |
| `pathway_membership.csv` | Per target: the Hallmark and 3CA sets that contain it, matched by symbol (as the pathway analysis of BISTRO matches) and by Ensembl identifier (which also finds the three genes that MSigDB lists under another symbol than the panel). |
| `vendor_metrics.csv` | The vendor's medians of custom and predesigned genes and transcripts per cell. |
| `source_data_custom_genes.xlsx` | One sheet per panel of the figure, plus the supplementary table, the thresholds, the marker readout and the pathway membership. |
| `manifest_custom_genes.json` | Roots, commit, versions (Python packages, R, msigdbr, MSigDB), `masks_follow`, `selection_reported`, the two guards, and every input file with size, date and SHA-256. |
| `fig_custom_genes.svg`, `.pdf`, `.png` | The figure with panel C on the selection reported; `fig_custom_genes_human_genes.*` the same with panel C on the 85 human genes alone; `fig_custom_genes_raw_dispersion.*` with panel C on the raw dispersion (the comparison). Each comes with the plotted values of its three rows (`_source_data_A.csv`, `_B.csv`, `_C.csv`), its legend (`_caption.txt`) and a `_metadata.json` that says which selection panel C shows, whether it is the selection of the run, where each key sits and the result of the layout checks. |

## Run

```bash
bash run_all.sh --root <cohort output root> --out <output folder> \
     --expect-masks normalized_dispersion|raw_dispersion [--data-root <vendor folders>] \
     [--figures-dir <folder of svg_text.py>]
```

`--expect-masks` names the ranking the masks under `--root` must follow: `normalized_dispersion` for
a run whose HVG selection ranks by the normalized dispersion, `raw_dispersion` for a run that ranks
by the raw dispersion. Step by step:

```bash
Rscript export_msigdb_sets.R <output folder>          # once per output folder
python custom_genes.py --root <cohort output root> --out <output folder> --expect-masks <ranking>
python plot_custom_genes.py --tables <output folder> --out <output folder>
python plot_custom_genes.py --tables <output folder> --out <output folder> --targets human_genes
python plot_custom_genes.py --tables <output folder> --out <output folder> --ranking raw_dispersion
python plot_custom_genes.py --tables <output folder> --out <folder> --panel c [--height-mm 52] [--stem <name>]
```

`custom_genes.py` alone accepts a missing `--root` when the environment variable
`BISTRO_OUTPUT_ROOT` is set (it reads that root and says so in a warning and in the manifest);
`--data-root` defaults to `BISTRO_DATA_ROOT`, the folder that holds the vendor folders of the
slides. Both variables are described in `env.example.sh` at the repository root.
`plot_custom_genes.py` saves through `save_figure` of `figures/svg_text.py` (text kept as text in the
SVG, with explicit Arial attributes); `--figures-dir` names the folder of that file when it is not
`figures/` of this repository (the same folder must hold `display_names.py`). `--stem`,
`--caption-label`, `--caption-percent` and `--caption-style` set the file name and the opening, the
percentages and the wording (`si`, the legend of the Supplementary Information with the numbers of
targets and genes, or `short`, the same legend without those numbers) of the caption file, for
example `--stem fig_custom_genes_short --caption-label "Figure." --caption-percent word --caption-style short`.
`export_msigdb_sets.R` needs `msigdbr` with its cache already filled (the pathway analysis of BISTRO
fills it; the script stops instead of downloading). Python needs numpy, pandas, scipy, h5py,
openpyxl and matplotlib. No random number is drawn anywhere; the manifest records `"seed": null`.

With other interpreters than `python` and `Rscript` on `PATH` (the runs of the manuscript used
R 4.4.2 and Python 3.11; a login node is enough):

```bash
PYTHON=<python> RSCRIPT=<Rscript> bash run_all.sh \
    --root <cohort output root> --out <output folder> --expect-masks <ranking>
```

## Figure

Three rows (panels a, b and c), one column per slide, on a canvas 180 mm wide; the slides are named
by `figures/display_names.py` (BreastCancer-5k, CancerOvarian-5k, CancerCervical-5k) and the
normalizations by its `method_name`. **a**: total count of each add-on target over all cells before
QC (one point per target, ranked; logarithmic axis with a linear segment between zero and one count)
against the QC threshold (dashed); the range below the threshold is shaded, and the removed targets
are drawn larger in one dark red, with the marker of their type, and named. The removed targets are
drawn first, then the threshold line, then the retained targets, so that the line stays continuous
and the retained targets next to it stay whole; the drawing order among overlapping removed targets
and the end of each name leader are chosen on a map of the visible markers, so that every removed
marker keeps a visible part and every leader ends on its own marker (`name_layout`; the metadata
file records the visible fraction of each removed marker). In a and b the target types are drawn
from the most to the least numerous (human genes, SNV probes, HPV probes). **b**: mean-variance
relation of the raw counts of every retained gene (one point per gene, the same limits on the three
slides; the cloud of predesigned genes is rasterized in the SVG and the PDF) with the add-on targets
drawn over the predesigned genes and the trend of the predesigned genes as a line. **c**: number of
retained add-on targets selected at each HVG threshold by each normalization (one point per
normalization and threshold, joined per normalization) against the random expectation (one dashed
segment per threshold). Layers that select the same number would hide each other, so the points of a
threshold are spread sideways in the order of the key.

The panels carry no title and no count, threshold value or ratio: those are in the Source Data files
and in the caption file. Each row has one complete key, centred above its three sub-panels (the key
of c holds the eleven normalizations and the random expectation in two lines). After drawing, the
script checks that no key touches an axes or its labels, counts the pairs of overlapping texts and
the texts that leave the canvas, prints the result and writes it to the metadata file.

Panel c alone. `--panel c` draws row c by itself, for a figure that is assembled from single
panels: the same three sub-panels (widths, limits, colours, markers and sideways spread) under their
slide names and the same key centred above them, without a panel letter, on a canvas 180 mm wide and
52 mm tall (`--height-mm` sets another height). Only the axes are lower than in the figure (32.7 mm
at 52 mm, against 46 mm). It reads `recovery.csv` (`recovery_by_type.csv` with `--targets
human_genes`) and the manifest, and writes `<stem>.svg`, `.pdf` and `.png`, `<stem>_source_data.csv`
(the table of `_source_data_C.csv` of the figure) and `<stem>_metadata.json`; the default stem ends
in `_c`. Besides the layout checks of the figure, the metadata file records the entries of the key,
the lines that have none, and the visible fraction of every marker: the markers are painted in
drawing order on a map of each sub-panel (`marker_visibility`), so that a marker hidden by its
neighbours at this height is reported.

Colours. The three target types of a and b have one colour and one marker each. In c every
normalization keeps the colour it has in the HVG figures of the paper (`METHOD_COLORS` of
`figures/figure4.ipynb`) and has its own marker and fill, because eleven hues cannot be told apart
pairwise by colour. `python check_palette.py` computes the OKLab distance of every pair of colours
with normal vision and under simulated protanopia, deuteranopia and tritanopia; it fails when a pair
of a and b (the target types, the cloud, the colour of the removed targets and, for the removed
targets, the shading they lie on) is below the targets (15 and 8), or when two normalizations whose
colours are below them share marker and fill.
