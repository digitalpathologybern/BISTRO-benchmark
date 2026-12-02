# FOV provenance: pseudo-FOVs against vendor FOVs

A Xenium or MERSCOPE cell can be given a field of view (FOV) in two ways: a pseudo-FOV, by
rasterizing cell centroids on a regular grid, or the FOV identity the vendor reports, which is
the assignment of the benchmark. This folder measures how the two assignments agree on the seven
slides that have both, recounts the Xenium cells whose transcripts lie in more than one tile
(the count the Supplementary Information gives in its section on FOV assignment), and draws the
comparison as a figure. That figure is not a figure of the manuscript.

## Slides

Xenium-BreastCancer-300-S2, Xenium-Colon-300, Xenium-BreastCancer-5K, MERFISH-Brain-1K,
MERFISH-ColonCancer-500-P1, MERFISH-LiverCancer-500-P1, MERFISH-LungCancer-500-P1 (run folder
names; the platform of the last four is MERSCOPE). The two Xenium slides without tile labels
(S1R1, S1R2) have no vendor reference, and the ovarian and cervical Xenium Prime 5K slides have
no pseudo-FOV run. The recount of the multiple-tile cells covers the five Xenium slides with a
tile map: the three above, Xenium-OvarianCancer-5K and Xenium-CervicalCancer-5K.

## Scripts

| Script | What it does | Output |
|---|---|---|
| `agreement.py` | Joins the metadata of the pseudo-FOV runs and the metadata of the vendor-FOV runs on `cell_id` and computes the adjusted Rand index, the purity in both directions, the number of vendor FOVs per pseudo-FOV and, on Xenium, the offset between the two grids | `agreement.csv`, `contingency/<run>.csv.gz`, `manifest.json` |
| `straddle_recount.py` | For the five runs whose `norm/fov_info.json` names a tile map: recounts from the vendor `transcripts.parquet` the cells with transcripts in more than one tile and the tile holding most transcripts of each cell, and writes the extent of every tile | `straddle_per_slide.csv`, `straddle_pooled.csv`, `tile_geometry.csv`, `manifest.json` |
| `plot_fov_provenance.py` | The figure: (a) vendor FOVs over the pseudo-FOV grid on one Xenium and one MERSCOPE slide, (b) the adjusted Rand index of the two assignments per slide with the number of FOVs of each, (c) the FOV variance component on vendor FOVs against the one on pseudo-FOVs, for raw counts with slide labels (`--panel-c raw`) or as four plots for raw counts, Area, DESeq2 and SpaNorm-logpac (`--panel-c layers`) | `fov_provenance_<tag>.svg`, `.pdf`, `.png`, `source_data_panel_{a,b,c}_<tag>.csv`, `manifest_<tag>.json` (with `--stem`: `<stem>.svg`, `.pdf`, `.png`, `<stem>_source_data_{a,b,c}.csv`, `<stem>_manifest.json`) |
| `check_assignment_unchanged.py` | Checks that the FOV partition is the same for two commits of the tool repository: the two assignment scripts of the tool repository and the assignment parameters of the seven configs are identical at two commits, and the vendor FOV of the four MERSCOPE stores equals the metadata on every analysed cell | `assignment_code.csv`, `assignment_configs.csv`, `merscope_store_fov.csv`, `manifest_check.json` |
| `common.py` | The runs, file lookup, the tile lattice, the manifest | |
| `test_plot_fov_provenance_guard.py` | Tests of the guard of `plot_fov_provenance.py` on synthetic files (`python -m pytest -p no:cacheprovider test_plot_fov_provenance_guard.py`) | |
| `test_plot_fov_provenance_panels.py` | Tests of panels b and c of `plot_fov_provenance.py` on synthetic tables: printed numbers, slide labels without overlap, open marker (`python -m pytest -p no:cacheprovider test_plot_fov_provenance_panels.py`) | |

No script draws a random number. Each manifest records the command, the commit read when the
script started, the package versions and the size, date and SHA-256 of every input, the
`transcripts.parquet` files included. `agreement.csv` is an internal table and names its input
files; the Source Data files of the figure hold no path.

## Roots

`--root` is the cohort output root with the vendor FOV assignment. In the scripts it defaults to
the environment variable `BISTRO_OUTPUT_ROOT` (`env.example.sh`), and a script stops when neither
names a root; the four launchers have no default and stop without `ROOT`. `--pseudo-root` is the
root that holds the pseudo-FOV runs: their metadata,
`<run>/archive-prefov-2026-09-17/norm/*_metadata.csv`, and their batch-effect outputs,
`<run>/batch_effectV0/`. It also defaults to `BISTRO_OUTPUT_ROOT`, so it is given when `--root`
points to a cohort root without these folders. `--model-root` (`plot_fov_provenance.py`) is a
folder with `<run>/*_batch_effect_summary.csv` of the batch-effect model with layer classes;
without it panel C reads `<root>/<run>/evaluation/batch_effect/`.

## Measures

- Adjusted Rand index between the two partitions of the shared cells
  (`sklearn.metrics.adjusted_rand_score`).
- `purity_vendor_in_pseudo`: fraction of cells in the majority pseudo-FOV of their vendor FOV.
  `purity_pseudo_in_vendor`: fraction of cells in the majority vendor FOV of their pseudo-FOV.
  These define "assigned to the same FOV", which has no meaning across two label sets.
- `vendor_per_pseudo_*`: vendor FOVs that share at least one cell with a pseudo-FOV. A vendor FOV
  on a border of the pseudo grid is counted in every pseudo-FOV it touches (up to four), so these
  counts do not partition the vendor FOVs: the number of vendor FOVs per pseudo-FOV of a slide is
  `n_vendor / n_pseudo`.
- `offset_x_um`, `offset_y_um` (Xenium): origin of the vendor tiles minus origin of the pseudo
  grid. With `--tile-geometry` the vendor origin is the median left edge of the first tile column
  and the median top edge of the first tile row over all transcripts; without it, the smallest x
  and y of the cells of that column and row. `edge_shift_*` is the distance of each tile edge from
  the nearest line of the pseudo grid.
- Tile pitch (`vendor_pitch_*`, `tile_pitch_*`): the median step between the left (top) edges of
  two adjacent tiles of a tile row (column), over all tiles of the slide; the same function and
  the same tiles in `agreement.py` and `straddle_recount.py`.
- Checks: `total_counts_identical` and `coord_ratio_*` show that the join pairs the same cells;
  `map_tile_differs` counts the cells whose tile differs from the tile map that
  `norm/fov_info.json` names (the partition would move); `map_fov_integer_differs` and
  `map_tiles_fov_integer_differs` count the cells and tiles whose integer FOV index differs from
  the map (the labels differ, the partition does not: a run and a map can number the tiles in
  another order).
- Multiple-tile cells: `cells_multi_tile` of `cells` counts every decoded transcript assigned to a
  cell, as the tile maps were built, over every cell of the vendor export; `*_q20` restricts the
  transcripts to a quality value of 20 or more; `cells_after_qc_*` restricts the cells to those
  analysed; `cells_tied_top_tile` counts the cells whose two largest tiles hold the same number of
  transcripts. The pooled table is written only for the five slides, unless `--allow-partial`.

## The figure: final and preview

Two versions of the batch-effect model write a summary: the model with layer classes, whose
summary has the columns `response_class`, `fit_status`, `code_version` and `n_boot_ci`, and the
model without layer classes, whose summary lacks them.

Without `--preview`, `plot_fov_provenance.py` draws the final figure and stops, writing nothing,
unless `--root` is given, each of the seven slides has one vendor-side summary written by the
model with layer classes, raw counts are a fitted layer on every slide and every estimate drawn
has a bootstrap interval (`n_boot_ci` above 0). A summary of the model without layer classes is
refused, never drawn as the other model.

With `--preview` any vendor-side summary is drawn. The legend of panel C names the model the
files were written by ("model with layer classes" or "model without layer classes") and the interval method
(`ci_method`), a note under the figure says that it is a preview, and the tag cannot start with
`final`. The two models are never drawn together. The manifest records the mode and, per slide,
the file, the model, the code version and the number of bootstrap draws of the vendor side.

Panel C draws a layer for a slide when the vendor-side summary marks it as a fitted library-size
response (`response_class`, `fit_status`); a summary of the model without layer classes draws raw
counts, areaNorm, deseq2 and spanorm-logpac. tmm and the Pearson-residual layers are never drawn.
A pair is marked with a dagger when the model without the FOV term does not fit the same data on
both sides (another number of cells, or `aic_no_fov` differing by more than 5; the model with
layer classes counts one parameter more, a difference of 2): the normalized layer itself then differs. This is
the case of Xenium-BreastCancer-5K with SpaNorm, the only one of the seven slides whose SpaNorm
is fitted per FOV. The Source Data of panel C holds `pseudo_aic_no_fov`, `vendor_aic_no_fov`,
the cells of both sides and `layer_check`.

Outputs of a tag are not replaced unless `--overwrite` is given.

## Run

```bash
PY=python
ROOT=<cohort output root>
OUT=<output folder>
$PY straddle_recount.py --root "$ROOT" --out $OUT/straddle
$PY agreement.py --root "$ROOT" --out $OUT/agreement --tile-geometry $OUT/straddle/tile_geometry.csv
$PY plot_fov_provenance.py --root "$ROOT" --agreement $OUT/agreement/agreement.csv \
    --tile-geometry $OUT/straddle/tile_geometry.csv --out $OUT/fov_provenance --tag final
$PY check_assignment_unchanged.py --root "$ROOT" --out $OUT/assignment_check \
    --tool-repo <BISTRO repository> --ref-a main --ref-b <commit the runs under ROOT were made from>
```

The four `run_*.sbatch` files wrap the same commands for SLURM (variables in their headers;
account, partition and QOS (quality of service) are given on the `sbatch` command line or as `SBATCH_ACCOUNT`,
`SBATCH_PARTITION` and `SBATCH_QOS`). Measured: 44 s and 0.4 GB for the agreement, 107 s and
0.5 GB for the recount without the count at a quality value of 20 or more, 16 s for the figure.
