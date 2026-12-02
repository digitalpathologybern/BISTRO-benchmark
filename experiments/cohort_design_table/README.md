# Cohort design table

The design of the public benchmark cohort as one table, one row per slide of
`datasets.csv`: source study, platform, instrument and software, panel, tissue, specimen and
section, shared runs or blocks, definition and ordering of the fields of view (FOVs), tissue
annotation, cells before and after quality control (QC), the per-FOV signals each release
holds and the SpaNorm fitting mode. The manuscript gives this design in Supplementary Tables 2
to 4, one table per platform.

The in-house tissue microarray is not part of the table and no file of it is read.

## Files

| File | What it is |
|---|---|
| `build_design_table.py` | Builds the table and its checks from the run folders, the pipeline configs, the stores the configs name and the vendor exports. |
| `provenance_curated.csv` | What cannot be computed: names, source studies, instrument and software, panel names, tissue, relations between slides. One row per slide and field, with the source of the value and a check on that source. |
| `quoted_counts.csv` | Counts of the cohort, each compared with the build. |
| `batch_effect_values.py` | Summary values of the FOV batch-effect model across the public slides: the number of slides with a trend along the FOV index, the values of two pairs of related slides, and the layers by response class and fit status. |
| `run_final.sh` | Runs the two scripts on a cohort of runs, as cluster jobs chained on the jobs that wait for the runs. |
| `test_cohort_design_table.py` | Tests of the helpers, in process (`python -m pytest`). |
| `output/supp_table_cohort_design.csv` | The table. |
| `output/supp_table_cohort_design.tex` | The same table as two LaTeX longtables on landscape pages, with its caption and notes. |

## Build

```bash
python build_design_table.py \
    --root "$BISTRO_OUTPUT_ROOT" \
    --configs-dir /path/to/BISTRO/sample_configs \
    --bib /path/to/sn-bibliography.bib \
    --out output/
```

`--root` is the BISTRO output root, one folder per run; the folder of run `<r>` is
`<root>/<r>`. The same command with another root rebuilds the table from another cohort of runs.
`--run-override RUN=ROOT[,CONFIGS_DIR]` reads one run from another root and config folder, for
a slide that was run on its own. `--preview-run RUN=reason` marks the cells of a run
that depend on its store or its run folder as previews. `--strict-files` replaces every
curated value whose source is not a file on disk (a web page, a publication, a dataset name)
by the fallback of `provenance_curated.csv`, "not reported" where none is given.

The build takes about one minute. The first build also measures the tile pitch of the Xenium
releases that carry tile labels and caches it in `<out>/cache/`: from
`morphology_fov_locations.json` where the release ships it, otherwise in one pass over
`transcripts.parquet`. No random number is drawn.

It writes, in `--out`:

| File | Content |
|---|---|
| `supp_table_cohort_design.csv`, `.tex` | The table: the 14 columns its caption names. |
| `cohort_design_values.csv` | One row per slide with the numbers behind the cells: panel targets (base, add-on), antisense probes, features of the released matrix, genes after QC, cells before and after QC, FOVs analysed, FOV pitch, control-probe counts, the dataset of the slide, the status of the row (final or preview). |
| `cohort_design_cell_sources.csv` | One row per cell: value, basis (file, file name, publication, web page, dataset name), source, result of the check (`computed`, `verified`, `partly verified` when the check covers only the part of the value that a file holds, `no check`), status. |
| `cohort_counts_check.csv` | Each count of `quoted_counts.csv` with the value of this build and whether they agree. |
| `build_manifest.json` | Options, commits (with `+modified` when the tracked files differ from the commit), package versions, totals. |

The build stops without writing anything when a curated value fails its check.

## What each column is and where it comes from

| Column | Rule |
|---|---|
| Slide | Display name (`provenance_curated.csv`). |
| Source study | Curated; the source file of the dataset folder where one exists. The `.tex` adds the citation keys. |
| Platform | `technology` of the config, checked against `norm/fov_info.json` and `datasets.csv`. |
| Instrument and software | Curated from the vendor metadata (CosMx: the columns `Dash`, `version` and `ISH.concentration` of the cell metadata, the experiment configuration file or the run summary file names; Xenium: `experiment.xenium`; MERSCOPE: the release file name), each value checked against that file. |
| Panel | Curated name, then the gene targets computed with one definition for every slide (below). |
| Tissue | Organ; disease state; preservation. Curated. |
| Specimen and section | Counted from the section table of the CosMx colorectal release; curated elsewhere. |
| Shared runs or blocks | Curated, with checks on the shared identifiers (run name, run identifier in file names, `experiment_uuid`, `cassette_uuid`, identical feature lists). |
| FOV definition and ordering | `fov_source` of `norm/fov_info.json`; the pitch of the FOV grid, measured per slide; the identifier whose rank is the FOV index; whether the release records a visit order. |
| Tissue annotation | Curated label, checked against `tissueAnnotation` of the config. |
| Cells before QC | Rows of `tables/table` of the store the config names. |
| Cells after QC | Rows of `norm/*_filtered_filtered_metadata.csv` of the run, asserted equal to `tables/filtered` of the store. |
| Per-FOV signals | From the columns of the run's cell metadata and the files of the release (legend in the table notes). |
| SpaNorm fitting mode | `separate_fovs` of the config and the constants of `bin/normalization/spanorm.R` of the tool. |

### Gene targets of a panel

Three counts coexist for some slides (for the three Xenium breast slides of the 2022 preview:
341, 341 and 308 entries in the panel file; 313, 313 and 280 gene targets; 308, 312 and 280
genes after QC). The table reports one quantity for every slide: the **gene targets of the
released panel, base plus add-on, without negative-control features, system-control features
and antisense probes**.

- Xenium: the entries of type `gene` of `gene_panel.json` other than antisense probes (names
  that begin with `antisense`). The build asserts that the entries of type `gene` equal
  `panel_num_targets_predesigned + panel_num_targets_custom` of `experiment.xenium`. One
  release types its eight antisense probes as genes and another lists the same eight as
  negative-control probes; the cell of the first names them next to its count.
- CosMx and MERSCOPE: the features of the released count matrix (`tables/table/var` of the
  store) that are neither negative nor system controls nor antisense probes. Features named
  `Custom<n>` are the add-on.

### Datasets

A dataset is the slides of one source study that share the organ and the disease state
(columns Source study and Tissue). The count check compares this number with the distinct
labels of the `dataset` column of `datasets.csv` and tests that both group the slides alike.

Genes after QC are in `cohort_design_values.csv`, not in the table.

### Pitch of the FOV grid

- CosMx: nearest-neighbour distance between the FOV positions of the release.
- Xenium with tile labels: the step between adjacent tiles (median over the adjacent pairs of
  the labelled grid), from the tile origins of `morphology_fov_locations.json` or, where the
  release has no such file, from the smallest transcript coordinates of each tile.
- Xenium without tile labels: the raster the config sets (`fovTileUm`).
- MERSCOPE: nearest-neighbour distance between the centres of the cell bounding boxes of the
  FOVs that hold at least 50 cells; printed as "about" in the table.

### Checks of `provenance_curated.csv`

The `check` column holds one or more checks joined by `&&`. `{data}` is the folder of the
public datasets, `{bib}` the bibliography, `{datasets}` the run list.

| Check | Passes when |
|---|---|
| `json\|file\|key\|value` | the key of the JSON file equals the value (`jsonci`: ignoring case; `jsonstarts`: starts with it) |
| `jsoneq\|fileA\|fileB\|key`, `jsonne` | the key is set in both files and equal (different) |
| `text\|file\|string` | the file contains the string |
| `glob\|pattern`, `noglob\|pattern` | the pattern matches at least one path (no path) |
| `csvuniq\|file\|column\|a;b` | the distinct values of the column are exactly these |
| `config\|param\|suffix` | the parameter of the slide's config ends with the suffix |
| `special:...` | the value is computed by the build |

## Batch-effect values

```bash
python batch_effect_values.py --root /path/to/nextflow_output --out output/          # run folders
python batch_effect_values.py --stage-root /path/to/stage_outputs --out output/      # a stage run
```

From the batch-effect summary of each public slide (one row per normalization layer):

- **Slides with a trend along the FOV index**, layer `none` (raw counts): Benjamini-Hochberg q
  below 0.05 across the public slides of `datasets.csv`, on `drift_pearson_p`, the two-sided p
  value of the Pearson correlation between the per-FOV random intercept and the rank of the
  FOV index. The unadjusted count is written next to it.
- **Values of two pairs of slides**, Xenium breast cancer S1R1 and S1R2 (serial sections of one
  block) and the CosMx liver cancer and normal liver slides (one instrument run): per slide,
  the FOV variance share `icc_reml` with its interval when the stage ran with the bootstrap,
  and `drift_pearson_r` with `drift_pearson_p` (the p of the slide, not adjusted).
- **Slides with a FOV effect**, layer `none`: `lrt_pvalue` below 0.05.
- **Layers**: per normalization layer other than the raw counts, the slides by response class
  and by fit status, the slides fitted and the slides with `lrt_pvalue` below 0.05.

A count over the slides is written only when every public slide has one summary with one row
per layer, whose raw-count row is fitted, has finite p values and holds the trend of the
random intercept along the FOV rank (`drift_response = random_intercept`, `drift_axis = rank`).
Otherwise the quantity reads "not computable", its status names the slides and the reason,
and the script exits with status 1. `--label` is written next to every value.

## Run on a cohort

`run_final.sh MODE SETTINGS` runs the builds with the paths of a settings file (the variables
are listed at the top of the script): `table` reads the slides of `COHORT_SLIDES` from the
cohort root and the other slides from a second root (`PUBLISHED_ROOT`); `table_cohort` reads
every slide from the cohort root and compares the result with `table`; `values` writes the
batch-effect values; `submit` submits `table` and `table_cohort` as jobs that start when the
jobs waiting for their runs have ended.
