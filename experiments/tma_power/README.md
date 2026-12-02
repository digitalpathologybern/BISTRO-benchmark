# tma_power: power of the drift test on the in-house TMA

The drift test of BISTRO regresses the per-FOV (field of view) random intercepts u_j of the
mixed model on the FOV index, the rank of the FOV in the acquisition order. On the in-house
colorectal TMA (tissue microarray: 107 patient-labelled cores from 13 patients, one core
per FOV) the model is hierarchical, cores nested in patients with the tissue site as the
fixed effect, and the test returned a non-significant trend. This experiment measures what
that result can exclude: the detection rate of the test as a function of the true slope, on
the TMA as it was acquired (Supplementary Figure 14F and G; Methods, "Power analysis of the
TMA drift test").

## Method

`power_analysis_nested.py`:

1. reads the raw counts and the cell metadata of the TMA run and fits the hierarchical
   model exactly as the pipeline does (`bin/evaluation/batch_effect.py`: log(1 + L) with L
   the per-cell total, site as the fixed effect, patient as the group, the core as a
   variance component inside it, REML (restricted maximum likelihood), Powell);
2. for each slope simulates 1,000 datasets on the observed design, the same cells in the
   same cores, patients and sites: fitted fixed part + slope times the rank of the core +
   a patient intercept from N(0, tau2_patient) + a core intercept from N(0, tau2_fov) +
   residual noise from N(0, sigma2), with the three fitted variances;
3. refits the hierarchical model on every dataset, extracts the core intercepts with the
   pipeline's own `_fov_random_effects` (imported from the BISTRO checkout `BISTRO_DIR`)
   and applies the slope test as on the real data (ordinary least squares of u_j on the
   FOV index, detection at p below 0.05);
4. writes the detection rate per slope with its Wilson 95 percent interval, the rejection
   rate at a slope of zero (the false-positive rate) and the minimum detectable slope at 80
   percent power, read from the curve by linear interpolation between the two slopes that
   bracket 80 percent.

The twelve slopes are 0, the median and the largest absolute slope of the 21 benchmark
slides (raw counts, u_j on the FOV index) and nine multiples of the largest: 1.5, 2, 2.5, 3,
4, 6, 7, 8 and 10 times. Dataset i of slope k uses `numpy.random.default_rng(20261104 + 1000 k + i)`; the
seed of every dataset is in `power_draws.csv`. A refit that fails or does not converge is
counted as failed, never as a non-detection, and the counts are in `power_curve.csv`.

The simulation keeps the design because the design decides the power: the cores were
acquired grouped by tissue site, so the site term of the model absorbs part of any trend
along the acquisition order, and the variance between cores of one patient is large.

## Run

```
sbatch --output=<logs>/tma_power_%j.out \
    --export=ALL,BISTRO_DIR=<BISTRO checkout>,BISTRO_BENCHMARK_REPO=<this repository>,BISTRO_OUTPUT_ROOT=<cohort root>,BISTRO_TMA_RUN=<TMA run folder>,TMA_POWER_OUT=<output folder>,BISTRO_PYTHON=<python>,TMA_POWER_ARGS="--multipliers 1.5;2;2.5;3;4;6;7;8;10" \
    experiments/tma_power/run_power.sbatch
python experiments/tma_power/plot_power.py --in <output folder>
```

Account, partition and QOS (quality of service) are given on the `sbatch` command line or as `SBATCH_ACCOUNT`,
`SBATCH_PARTITION` and `SBATCH_QOS`.

One job of 8 CPUs with one linear-algebra thread per process (a refit takes 1 to 2 s with
one thread and 34 s with the default 64), under an hour. `TMA_POWER_ARGS="--n-sim 40"`
is the gate: the whole path on 40 datasets per slope in under three minutes. The draws of
every finished slope are kept, so a requeued job resumes at the interrupted slope; a later
run into the same folder reuses them only when the raw counts (by checksum), the design
(the modelled cells with their FOV, patient and site), the fitted variances, the seeds and
the settings are the same (`run_meta.json`), and otherwise stops without overwriting
anything. The cohort root has no default (`--root` or `BISTRO_OUTPUT_ROOT`). The run
folder of the TMA is never recorded in this repository (`BISTRO_TMA_RUN`) nor in the
outputs, which carry the label of `--tma-label` in its place. The script stops unless every
run of `datasets.csv` except the TMA has one finite slope in the benchmark table.

The regression of the test treats the core intercepts as independent. On a design with
the sites in blocks along the acquisition order they are not, and the test as applied
(p < 0.05) does not reject at 5 percent when the slope is zero. Every table therefore
holds a second curve for a size-corrected threshold: detection when |t| of the slope
exceeds the 95th percentile of |t| over the datasets simulated at slope 0 (5 percent
rejections at slope 0 by construction). `power_summary.json` gives, under
`size_corrected`, that threshold beside the nominal one, the power at the benchmark
median and largest slope, the minimum detectable slope at 80 percent power, and the
empirical p of the observed trend against the datasets simulated at slope 0.

Inputs, read only: `<root>/<TMA run>/norm/*_counts_none.csv` and `*_metadata.csv` (columns
`fov`, `patient`, `location`); for the benchmark slopes either the
`evaluation/batch_effect/*_random_intercepts.csv` of the runs of `datasets.csv` or, with
`--benchmark-drift`, the `fov_drift.csv` of `aggregate/aggregate_runs.py`, whose
`drift_q_bh` then marks the slides with a significant drift in panel F.

### Checking a curve against another cohort root

The curve depends on the two TMA files, on the three variances fitted from them and on the
median and the largest benchmark slope, which set the simulated slopes. To check an
existing curve against another cohort root without simulating again:

```
python aggregate/aggregate_runs.py --output-root <other root> --runs datasets.csv --out <tables>
python experiments/tma_power/power_analysis_nested.py --root <other root> --tma-run <TMA run folder> \
    --bistro-dir <BISTRO checkout> --benchmark-drift <tables>/fov_drift.csv \
    --benchmark-only --reference <folder of the finished run> --out <new folder>
```

`--benchmark-only` stops after the fit on the real data and writes `tma_fit.json`,
`tma_core_intercepts.csv` and `benchmark_drift_stats.csv` (the 21 slides from the
aggregate, with its `drift_q_bh`, and the row of the TMA); `reference_check.json` says
whether the checksums, the variances and the two benchmark slopes equal those of the
finished run, and how many slides the benchmark table holds. If they do, the
panels are redrawn with the new table,
`python experiments/tma_power/plot_power.py --in <finished run> --benchmark <new folder>/benchmark_drift_stats.csv --out <figures>`;
if they do not, the job is run again into a new folder with `--benchmark-drift` added to
`TMA_POWER_ARGS`.

## Outputs

| File | Content |
|---|---|
| `tma_fit.json` | the fit on the real data: the three variances, the fixed effects, the design counts, the slope test on u_j (FOV index and identifier) and on the relative bias |
| `tma_core_intercepts.csv` | one row per core: fov, FOV index, site, cells, u_j |
| `benchmark_drift_stats.csv` | one row per benchmark slide (`group` = benchmark slide): FOVs, slope of u_j on the FOV index with its standard error, r, p and the Benjamini-Hochberg q; one row for the TMA (within-patient core intercepts, no q) |
| `power_draws.csv` | one row per simulated dataset: slope, seed, the refitted variances, convergence, slope and p of the test |
| `power_curve.csv` | per slope: datasets, failed refits, detections, detection rate, Wilson interval, and the same four for the size-corrected threshold (`null_critical_abs_t`, `*_size_corrected`); one block for the test (u_j on the FOV index) and one for each of two other regressions (u_j on the FOV identifier; the relative bias on the FOV index) |
| `run_meta.json` | what the draws were simulated from: the checksums of the raw counts and of the design, the three variances, the seed base and the settings |
| `reference_check.json` | with `--benchmark-only --reference`: the inputs read now against those of a finished run |
| `power_summary.json` | the false-positive rate, the power at the benchmark median and largest slope, the minimum detectable slope, the same under `size_corrected`, the input checksums, the code commits (read when the run starts) and the package versions |
| `figures/` | `plot_power.py`: Supplementary Figure 14F and 14G as PDF, SVG and PNG with their Source Data |

## Design in short

The model is the hierarchical one of the pipeline, the simulation uses its three fitted
variances and the observed design, every dataset is refitted in full, and the minimum
detectable slope is read from the curve. Panel F shows the benchmark slides of
`datasets.csv`. Panel E of the figure (the detection rate in the simulation study) is not
produced here.

## Record

`power_summary.json` records the commits of this repository and of BISTRO, the package
versions, the node, the job and the SHA-256 checksums of the inputs. The slopes above the
largest benchmark slope are multiples of it (`--multipliers`), chosen so that they bracket
the 80 percent point of both curves.
