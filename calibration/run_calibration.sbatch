#!/bin/bash
#SBATCH --job-name=bistro-calibration
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=03:00:00
# One job that runs the calibration simulations of the Supplementary Methods section
# "Calibration of the FOV-effect test, the bootstrap interval and the drift test": eight
# steps in sequence on 8 single-threaded workers (C6c on 4), then the pooled quantities.
# About 1 hour 50 minutes of wall time; the largest resident set is about 300 MB per
# process, so 8 GB is ample.
#
#   sbatch --output=<logs>/calibration_%j.out \
#       --export=ALL,BISTRO_DIR=<BISTRO checkout>,BISTRO_BENCHMARK_REPO=<this repository>,BISTRO_CALIBRATION_OUT=<output folder>,BISTRO_CALIBRATION_DATA=<folder of the core sequence file>,BISTRO_PYTHON=<python of the environment> \
#       calibration/run_calibration.sbatch
#
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch
# command or set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS.
#
# BISTRO_DIR             required: the BISTRO checkout whose utils/helpers.py is calibrated.
# BISTRO_BENCHMARK_REPO  this repository (default: found from the submitted path).
# BISTRO_CALIBRATION_OUT output folder (default: calibration/out, ignored by git).
# BISTRO_PYTHON          interpreter (default: python on PATH); statsmodels 0.14.2,
#                        numpy 1.26.4, pandas 2.0.0 and scipy 1.13.1 produced the tables.
# A step that finished leaves <out>/.done_<step>; a requeued job (for example after a
# preemption) skips the finished steps and restarts the interrupted one from zero, which
# gives the same table because every simulation has its own seed.
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

locate_code() {
    if [ -n "${BISTRO_BENCHMARK_REPO:-}" ]; then echo "$BISTRO_BENCHMARK_REPO/calibration"; return; fi
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        local cmd wd
        cmd="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^[[:space:]]*Command=//p' | head -1)"
        wd="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^[[:space:]]*WorkDir=//p' | head -1)"
        if [ -n "$cmd" ]; then
            case "$cmd" in /*) ;; *) cmd="$wd/$cmd" ;; esac
            if [ -f "$cmd" ]; then echo "$(cd "$(dirname "$cmd")" && pwd)"; return; fi
        fi
    fi
    echo "$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
}
S="$(locate_code)"
[ -f "$S/C_lib.py" ] || { echo "C_lib.py not found under $S (set BISTRO_BENCHMARK_REPO)" >&2; exit 2; }
[ -f "${BISTRO_DIR:-}/utils/helpers.py" ] || { echo "BISTRO_DIR is not a BISTRO checkout: ${BISTRO_DIR:-unset}" >&2; exit 2; }
PY="${BISTRO_PYTHON:-python}"
O="${BISTRO_CALIBRATION_OUT:-$S/out}"
export BISTRO_DIR BISTRO_CALIBRATION_OUT="$O"
mkdir -p "$O"
cd "$S" || exit 2

{
    echo "job ${SLURM_JOB_ID:-none} on $(hostname), $(date '+%Y-%m-%d %H:%M:%S')"
    echo "cpu: $(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
    echo "calibration code: $S (commit $(git -C "$S" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "BISTRO_DIR: $BISTRO_DIR (commit $(git -C "$BISTRO_DIR" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "python: $(env -u PYTHONPATH "$PY" -c 'import sys, numpy, scipy, pandas, statsmodels; print(sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "pandas", pandas.__version__, "statsmodels", statsmodels.__version__)')"
    echo "BASE_SEED: $(sed -n 's/^BASE_SEED = //p' "$S/C_lib.py")"
} | tee -a "$O/provenance.txt"

status=0
run() {
    local name=$1; shift
    if [ -f "$O/.done_$name" ]; then
        echo "=== $name already done, skipped $(date +%H:%M:%S)" >> "$O/run_calibration.log"
        return
    fi
    echo "=== $name start $(date +%H:%M:%S)" >> "$O/run_calibration.log"
    /usr/bin/time -f "$name wall %e s maxrss %M KB" env -u PYTHONPATH "$PY" "$@" > "$O/${name}.log" 2>&1
    local rc=$?
    echo "=== $name end $(date +%H:%M:%S) exit $rc" >> "$O/run_calibration.log"
    if [ $rc -eq 0 ]; then touch "$O/.done_$name"; else status=1; fi
}
run C2 C2_null_lrt.py
run C3 C3_power_reml_drift.py
run C9 C9_drift_null.py
run C6 C6_nested_tma.py
run C5cluster C5_bootstrap_coverage.py cluster 80
run C6b C6b_nested_bootstrap.py
run C5within C5_bootstrap_coverage.py within 40
run C6c C6c_nested_drift_ordering.py
run Cpost C_post.py
echo "=== ALL DONE $(date +%H:%M:%S) status $status" >> "$O/run_calibration.log"
exit $status
