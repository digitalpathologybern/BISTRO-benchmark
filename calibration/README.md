# calibration: the simulations behind the Supplementary Methods calibration section

The Supplementary Methods section "Calibration of the FOV-effect test, the bootstrap
interval and the drift test" states simulated properties of the batch-effect tests of
BISTRO: the size and the power of the FOV (field of view) effect test, the bias of the
variance estimate, the coverage of the bootstrap interval, the false-positive rate and the
attenuation of the drift test, and the same properties for the hierarchical design of the
in-house TMA (tissue microarray). This folder holds the scripts that produce every one of
those numbers, with their seeds.

The simulations call the pipeline's own functions: `lrt_pvalue`, `bootstrap_var_ci` and
`_bootstrap_refit_worker` are imported from `utils/helpers.py` of a BISTRO checkout
(`BISTRO_DIR`), and the model calls of `C_lib.py` are those of
`bin/evaluation/batch_effect.py` (statsmodels MixedLM, Powell optimizer). The tables of the
paper were produced with BISTRO commit 9a3d22e.

## Run

```
sbatch --output=<logs>/calibration_%j.out \
    --export=ALL,BISTRO_DIR=<BISTRO checkout>,BISTRO_BENCHMARK_REPO=<this repository>,BISTRO_CALIBRATION_OUT=<output folder>,BISTRO_CALIBRATION_DATA=<folder of the core sequence file>,BISTRO_PYTHON=<python> \
    calibration/run_calibration.sbatch
```

One job, 8 CPUs, 8 GB; the steps run in sequence, each on 8 single-threaded workers (C6c
on 4). Before the job, `C_gate.py` runs one dataset per script in process in under a
minute. After it, `C_numbers.py` writes every quoted number with its source
(`supplementary_methods_numbers.csv`) and `C_compare.py <folder A> <folder B>` compares two
runs table by table. Every script takes `--out DIR`; without it the tables go to
`calibration/out/` (ignored by git).

Environment: Python 3.11, statsmodels 0.14.2, numpy 1.26.4, pandas 2.0.0, scipy 1.13.1.

## Seeds

Every simulated dataset has its own seed, `BASE_SEED + OFFSET + 1000 k + i`, with
`BASE_SEED = 20261029` (`C_lib.py`), `OFFSET` the constant of the script, k the index of
the setting and i the index of the dataset. A bootstrap draw b of a dataset uses the
dataset's seed plus b, the rule of `bootstrap_var_ci`.

| Script | OFFSET | Settings (datasets each) |
|---|---|---|
| `C2_null_lrt.py` | 100000 | tau2 = 0: J = 100 FOVs of about 100 cells, sigma2 0.36 (500); J = 100 of about 50 cells, sigma2 1 (500); J = 400 of about 100 cells, sigma2 0.36 (300) |
| `C3_power_reml_drift.py` | 200000 | tau2 0.005, 0.01, 0.03 by J = 100, 400 at FOVs of about 50 cells, sigma2 1 (200); tau2 0.005 by J = 100, 400 at about 100 cells, sigma2 0.36 (100) |
| `C5_bootstrap_coverage.py cluster 80` | 300000 | J = 100 FOVs of 25 to 75 cells, sigma2 1, tau2 0.03 and 0.005, 100 bootstrap draws (80) |
| `C5_bootstrap_coverage.py within 40` | 350000 | the same with cells resampled within each FOV (40) |
| `C6_nested_tma.py` | 400000 | 13 patients of 4 to 13 cores, cores of about 900 cells, sigma2 0.64; core and patient variance (0, 0.30), (0.03, 0.30), (0.36, 0.006) (200) |
| `C6b_nested_bootstrap.py` | 500000 | the same design with cores of about 300 cells, 100 bootstrap draws over the patients; (0.03, 0.30) (30), (0.36, 0.006) (30), (0, 0.30) (10) |
| `C6c_nested_drift_ordering.py` | 550000 | the TMA's cores per patient in three orders along the FOV index (blocked by patient, as acquired, scattered), for (0.03, 0.30) and (0.36, 0.006) (150) |
| `C9_drift_null.py` | 800000 | seven variants of the single design at sigma2 1: five without drift (unequal FOV sizes, a tissue composition changing along the rank, J = 100 to 400) and two with a drift of 0.002 per rank (100 to 300) |

Simulated slides have J FOVs of unequal size, a four-level tissue factor whose composition
varies by FOV, residual variance sigma2 and FOV intercepts drawn from N(0, tau2).
`C6c_tma_fov_patient_sequence.csv` (columns fov, patient) gives, for the 107
patient-labelled cores of the TMA in FOV order, which cores share a patient, the patient
recoded to the rank 1 to 13 of its code. The file is not part of the repository:
`BISTRO_CALIBRATION_DATA` names the folder that holds it (C6c and the gate read it).

## Which script gives which number

`C_numbers.py` computes each of them from the per-simulation tables; the columns below are
those of the `*_sims.csv` tables.

| Paragraph | Number | Table, rule |
|---|---|---|
| Size of the FOV-effect test | rejections at alpha 0.05 and 0.01 per design and pooled; share of zero statistics | `C2_null_lrt_sims.csv`: `lrt_p < 0.05`, `lrt_p < 0.01`, `lrt_stat_raw <= 0` |
| Power | power at alpha 0.05 per setting | `C3_power_sims.csv`: `lrt_p < 0.05` |
| Estimation | REML (restricted maximum likelihood) and ML (maximum likelihood) estimates over the true tau2 | `C3_power_sims.csv`: mean of `tau2_reml`, of `tau2_ml`, over `tau2_true` |
| Interval | share of intervals that contain the true tau2, FOVs resampled and cells resampled | `C5_bootstrap_cluster_sims.csv`, `C5_bootstrap_within_sims.csv`: `covers_pop`; the shift of the within-FOV scheme is `boot_mean - tau2_reml` |
| Drift test | rejections without drift; slope of u_j over the true slope; power | `C9_drift_null_sims.csv`: `drift_p_u < 0.05` and `< 0.01` where `true_slope == 0`; `drift_slope_u / truth_drift_slope`, `drift_p_u`, `truth_drift_p` in variant g |
| Hierarchical TMA design | size and detection of the core-variance test; recovery of both variances; patient variance at the boundary; the FOV-only model | `C6_nested_sims.csv`: `lrt_p`, `tau2_fov_reml`, `pat_reml`, `pat_reml < 1e-6`, `single_tau2_ml` |
| Hierarchical TMA design | coverage of the bootstrap over the patients | `C6b_nested_bootstrap_sims.csv`: `covers_pop` |
| Hierarchical TMA design | rejections of the drift test on the within-patient core intercepts | `C6c_nested_drift_sims.csv`: `drift_p_u < 0.05`, ordering `real` |

The drift columns without suffix (`drift_p`, `drift_slope`) regress the relative bias
exp(u_j) minus 1, the response of the pipeline at commit 9a3d22e; the columns with `_u`
regress u_j itself, the response of the drift test the paper describes.

## Reproducibility

Rerun on the same processor model, the scripts reproduce every simulation to the last
printed digit (`C_gate.py --reference <folder>`): the rows of a per-simulation table can
come in another order, because the workers finish in another order, and a mean in a
summary table can then differ in its sixteenth digit. On another processor model the linear algebra
library takes other code paths and the Powell optimizer stops at a slightly different
point of a flat likelihood: single estimates then agree to about three significant digits
(less for the patient variance, which 13 patients barely identify), means over simulations
to four, and a rate changes only if a p-value lies that close to its threshold.
`C_compare.py` reports these differences table by table and `C_numbers.py` recomputes every
quoted number.

Both cases were measured with BISTRO commit 9a3d22e on UBELIX, the cluster of the University
of Bern: a second run on the processor model of the tables of the paper (AMD EPYC 7742)
returned every simulation unchanged, and a run on an AMD EPYC 9654 returned every rate and
count unchanged, with the quoted means and ratios equal to four significant digits or
better. Each job's `provenance.txt` records the commits and the package versions.
