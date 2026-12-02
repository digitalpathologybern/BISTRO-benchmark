#!/bin/bash
#SBATCH --job-name=bistro-tma-power
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:30:00
# The power of the TMA (tissue microarray) drift test under the hierarchical model: twelve
# slopes times 1,000 nested REML (restricted maximum likelihood) refits on the observed
# design, 8 single-threaded workers, about 2 s per refit, under an hour of wall time. See
# README.md of this folder.
#
#   sbatch --output=<logs>/tma_power_%j.out \
#       --export=ALL,BISTRO_DIR=<BISTRO checkout>,BISTRO_BENCHMARK_REPO=<this repository>,BISTRO_OUTPUT_ROOT=<cohort root>,BISTRO_TMA_RUN=<TMA run folder>,TMA_POWER_OUT=<output folder>,BISTRO_PYTHON=<python>,TMA_POWER_ARGS="--multipliers 1.5;2;2.5;3;4;6;7;8;10" \
#       experiments/tma_power/run_power.sbatch
#
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch
# command or set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS.
#
# TMA_POWER_ARGS  extra arguments of power_analysis_nested.py (for the gate: "--n-sim 40").
# The script keeps the draws of every finished slope (power_draws_slope<k>.csv), so a
# requeued job (for example after a preemption) resumes at the interrupted slope.
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
: "${BISTRO_DIR:?BISTRO_DIR: the BISTRO checkout}"
: "${BISTRO_BENCHMARK_REPO:?BISTRO_BENCHMARK_REPO: this repository}"
: "${BISTRO_OUTPUT_ROOT:?BISTRO_OUTPUT_ROOT: the cohort output root}"
: "${BISTRO_TMA_RUN:?BISTRO_TMA_RUN: the run folder of the TMA}"
: "${TMA_POWER_OUT:?TMA_POWER_OUT: the output folder}"
PY="${BISTRO_PYTHON:-python}"
S="$BISTRO_BENCHMARK_REPO/experiments/tma_power"
mkdir -p "$TMA_POWER_OUT"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), $(date '+%Y-%m-%d %H:%M:%S'), cpu: $(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
echo "code $S (commit $(git -C "$S" rev-parse HEAD 2>/dev/null || echo unknown)); BISTRO_DIR $BISTRO_DIR (commit $(git -C "$BISTRO_DIR" rev-parse HEAD 2>/dev/null || echo unknown))"
# shellcheck disable=SC2086
/usr/bin/time -f "wall %e s maxrss %M KB" env -u PYTHONPATH "$PY" "$S/power_analysis_nested.py" \
    --root "$BISTRO_OUTPUT_ROOT" --tma-run "$BISTRO_TMA_RUN" --runs "$BISTRO_BENCHMARK_REPO/datasets.csv" \
    --bistro-dir "$BISTRO_DIR" --out "$TMA_POWER_OUT" --workers "${SLURM_CPUS_PER_TASK:-8}" ${TMA_POWER_ARGS:-}
rc=$?
echo "exit $rc, $(date '+%Y-%m-%d %H:%M:%S')"
exit $rc
