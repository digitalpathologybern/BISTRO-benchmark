# Pathway representation relative to random gene selection

Does the set of highly variable genes (HVG) that a normalization method selects carry the genes of a
pathway more or less often than a random gene set of the same size? The calculation uses only tables
that every BISTRO run already writes; no pipeline step is rerun.

## Design

For each slide of the run list (`datasets.csv`, the 21 public slides), gene-set collection (the 50 MSigDB
Hallmark sets; the 148 Curated Cancer Cell Atlas metaprograms, 3CA, named `CellAtlas` in the pipeline's
files), gene set, normalization method (11) and HVG fraction (0.1, 0.25, 0.5, 0.75, 1.0):

| Quantity | Definition | Source |
|---|---|---|
| `G` | genes after quality control | rows of `hvg/top_<fraction>_selected_hvg_per_method.csv` |
| `n_selected` | genes the method selects at the fraction | column sum of that mask, not the nominal fraction times `G` |
| `K` | genes of the set in the post-QC panel | the set's genes among the rows of the mask (the overlap at fraction 1.0) |
| `observed` | genes of the set selected | the set's genes among the selected rows; none selected is 0 |
| `expected` | random expectation | `n_selected / G * K` |
| `ratio` | representation relative to random | `observed / expected` |

**Gene names.** The pipeline writes the mask tables with `-`, `/`, space, `:` and `_` replaced by `.`
(`HLA-DRA` is `HLA.DRA` there). `K` and `observed` are therefore counted from the masks and the gene-set
membership (`--gene-sets`) after the same replacement on both sides (HLA genes, H1 histones and NKX genes
are the symbols it concerns). The pathway tables of the run
(`pathway/pathway_analysis_top_<fraction>_HVG_<collection>.csv`) hold the same counts and are compared
with them (`--pathway-tables check`, the default): for each run the script records whether its tables
equal the name-matched counts (`names_matched`), the counts of the symbols as MSigDB spells them
(`exact_names`), both or neither, and a run whose tables differ from the name-matched counts stops the
script (`--tables-check report` continues with the counts of the masks). `K_table` and `observed_table`
keep the table's counts beside `K` and `observed`. `--pathway-tables skip` reads the masks and the
membership only, and `--pathway-tables only` writes the comparison and nothing else, so the tables can be
computed as soon as the masks of a cohort exist and compared once its pathway tables are written.

A set with `K = 0` on a slide keeps its counts and has no ratio. Per set, the script records the central
95 percent interval of `observed` under random selection (hypergeometric quantiles 0.025 and 0.975 for a
population of `G` genes, `K` of the set and `n_selected` draws), as counts and divided by `expected`.
Genes of one set are co-expressed, so this interval is recorded per set and no test is derived from it.

Per slide, method and fraction: the median ratio and the quartiles over the sets with `K >= 10`
(`--min-k`), zero overlaps included. Across slides (the slide is the unit): the median of the per-slide
medians with a 95 percent percentile bootstrap interval over slides (1,000 resamples, seed 20261105; the
same resamples for every method and fraction). The spread across methods is the range (maximum minus
minimum) of the per-slide median over the methods, per slide and fraction.

**Random reference.** A random gene set has a mean ratio of 1 for every set, but the reported statistic is
a median over sets, and with few expected genes per set (small panels, the 10 percent threshold) the
median of a random gene set lies below 1. The random level of the per-slide median is therefore taken
from random gene sets, not set to 1, and the number of slides above 1 is read against the number a random
gene set gives. The script draws, per slide,
`--n-random` (100,000) random orders of the `G` genes (seed 20261110); the first `n_selected` genes of an
order are the random gene set at each fraction, so the random sets nest across fractions as the HVG sets
do (about four minutes of one core for the 21 slides). From these draws:

- per slide and fraction, the median and the central 95 percent range of the per-slide median
  (`pathway_ratio_random_slides.csv`), and whether each method lies above, within or below that range
  (`vs_random`);
- across slides, the median and the central 95 percent range of the median across slides, the number of
  slides outside their own range, and the number of slides a random gene set puts above and below 1;
- for the spread, the range across `d` random gene sets, `d` being the number of distinct HVG selections
  on the slide (methods whose masks are identical at the four thresholds count once): the draws are taken
  `d` at a time. `range_over_random` is the observed range divided by the median random range. The range
  shrinks towards 0 at fraction 1.0 for any selection rule (every ratio is 1 there), so a narrower spread
  at 75 than at 10 percent is expected of random gene sets too; the tables give how often.

No test and no p-value is computed.

## Commands

Python is the environment of BISTRO (`envs/requirements-lock.txt` of the BISTRO repository, Python 3.11);
clear `PYTHONPATH` as for every Python call outside a pipeline process.

```bash
EXP=experiments/pathway_random
OUT=<output folder, outside the cohort root>

# 1. Gene-set membership, read from the tables msigdbr cached on disk (no network).
Rscript --vanilla $EXP/export_gene_sets.R --cache ~/.cache/R/msigdbr --version 2026.1 \
    --out $OUT/gene_sets_msigdb_2026.1.csv

# 2. The ratio tables. --status stamps every row and the manifest; final needs every run of the
#    run list.
env -u PYTHONPATH python $EXP/compute_pathway_ratio.py --root <cohort root> --out $OUT \
    --gene-sets $OUT/gene_sets_msigdb_2026.1.csv --status final

# 3. Summary figure (Hallmarks) and its Source Data.
env -u PYTHONPATH python $EXP/plot_pathway_ratio.py --tables $OUT

# 4. The values quoted in the text, printed from the tables of step 2 (status, root and commit first).
env -u PYTHONPATH python $EXP/text_values.py --tables $OUT

# 5. Optional checks.
env -u PYTHONPATH python $EXP/check_aggregate.py --root <cohort root> \
    --aggregate aggregate/output/pathway_overlap.csv --out $OUT
env -u PYTHONPATH python $EXP/compare_outputs.py --a <OUT of one cohort> --b <OUT of another> --out <folder>
env -u PYTHONPATH python -m pytest -p no:cacheprovider $EXP/test_pathway_ratio.py
```

`--status preview --note "<why>"` marks tables computed on inputs that will be regenerated; the figure
then carries a preview mark. `--leave-out-runs` adds the across-slide tables without the named runs
(`slide_set`).

On a cohort whose runs are still being written, `run_cohort.sh` runs steps 2 and 4 as two cluster jobs
chained on the jobs of the runs: the ratio stage (masks and membership only) after the jobs that end when
the HVG masks of every run exist, the check stage (the comparison with the pathway tables) after the jobs
that end with the runs.

```bash
PYTHON=<python> JOB_PREFIX=<prefix of the job names> \
SBATCH_LANE="--account=<account> --partition=<partition> --qos=<qos>" \
    $EXP/run_cohort.sh submit <cohort root> $OUT $OUT/gene_sets_msigdb_2026.1.csv <chain table>
```

The chain table is tab-separated with the columns `run`, `driver_jobid` and `waiter_jobid`.

## Outputs

| File | One row per | Main columns |
|---|---|---|
| `pathway_ratio_sets.csv` | slide, collection, set, method, fraction | `G`, `n_selected`, `fraction_actual`, `K`, `observed`, `expected`, `ratio`, `hyper_lo`, `hyper_hi`, `ratio_hyper_lo`, `ratio_hyper_hi`, `in_summary`, `K_table`, `observed_table`, `row_in_table` |
| `pathway_ratio_slides.csv` | slide, collection, method, fraction | `n_sets`, `n_sets_zero_overlap`, `ratio_median`, `ratio_q1`, `ratio_q3`, `ratio_iqr`, `random_median`, `random_lo`, `random_hi`, `vs_random` |
| `pathway_ratio_summary.csv` | collection, slide set, method, fraction | `n_slides`, `median_of_slide_medians`, `boot_lo`, `boot_hi`, `random_median_of_slide_medians`, `random_lo`, `random_hi`, `n_slides_above_random_range`, `n_slides_within_random_range`, `n_slides_below_random_range`, the counts against 1 with their random reference, `n_boot`, `seed` |
| `pathway_ratio_random_slides.csv` | slide, collection, fraction | the per-slide median of random gene sets: mean, median, central 95 percent range, share of draws above and below 1 |
| `pathway_ratio_random_draws.npz` | | the per-slide median of every random draw (key `run|collection|fraction|n_selected`) |
| `pathway_ratio_spread_slides.csv` | slide, collection, fraction | `range`, `n_distinct_selections`, `identical_selections`, `random_range_median`, `random_range_lo`, `random_range_hi`, `range_over_random`, `range_vs_random` |
| `pathway_ratio_spread_summary.csv` | collection, slide set, fraction | `median_range`, its bootstrap interval, `median_random_range`, `median_range_over_random` with its bootstrap interval |
| `pathway_ratio_spread_pairs.csv` | collection, slide set, pair of fractions | slides on which the spread at `fraction_a` is narrower than at `fraction_b`, the same count for random gene sets, and the comparison of `range_over_random` |
| `pathway_table_check.csv`, `pathway_table_check_runs.csv` | run, collection, fraction; run | the pathway tables against the masks: counts equal to the name-matched count, to the exact-name count, to neither; sets whose `K` differs from the table; what the tables of the run hold; which denominator `total_n_genes` follows |
| `pathway_names_matched_after_replacement.csv` | run, gene | the mask names that match an MSigDB symbol only after the replacement |
| `pathway_ratio_manifest.json` | | status, root, run list, parameters, seeds, code commit, every input file with size, modification time and MD5 |
| `fig_pathway_ratio_hallmarks.pdf`, `.png`, `_source_data_points.csv`, `_source_data_summary.csv` | | the summary figure and its Source Data |

Every table carries the column `status` (`preview` or `final`).

## Notes

- The masks of CPM, CP10K and CP100 (counts per million, per 10,000 and per 100) are identical on every slide and threshold (a constant scale factor
  does not change the ranking), so these three methods always give the same ratio; scran equals them on
  most slides. They are one selection, not three or four replicates.
- The fraction 1.0 rows are a control: every ratio is 1.
- Small panels carry few genes of most sets, so few sets have `K >= 10` (`n_sets`) and, at the 10 percent
  threshold, the central 95 percent range of the per-slide median of random gene sets is wide
  (`pathway_ratio_random_slides.csv`): on a panel of about 300 genes it can start at 0, and no method can
  fall below it there.
- The ratio describes which genes enter the HVG set. It is not a measure of biological correctness.
- `total_n_genes` of the pathway tables is not used; `pathway_table_check_runs.csv` records whether it
  counts the rows of the set in the MSigDB table or its distinct symbols.
- The figure scripts that draw this ratio read the tables of step 2 through `--pathway-ratio`:
  `figures/figure4.py` and `figures/pathway_ratio_per_slide.py` read `pathway_ratio_slides.csv` and
  `pathway_ratio_summary.csv`, `figures/supp_figure_pathway_matrix.py` reads `pathway_ratio_sets.csv`.
