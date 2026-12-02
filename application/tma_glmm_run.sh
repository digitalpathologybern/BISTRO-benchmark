#!/bin/bash
# Runs tma_glmm.R and tma_glmm_check.R on one cohort output root, as a batch job or in a shell.
#
#     export BISTRO_TMA_RUN="<TMA run folder>"
#     sbatch --cpus-per-task=10 --mem=8G --time=02:00:00 application/tma_glmm_run.sh \
#         "<cohort output root>" "<output folder>" \
#         ["<output folder of tma_composition.py>"] ["<group_sizes.csv of another run>"]
#
# The R scripts are read from TMA_GLMM_CODE, by default the folder the job is submitted from.
# The number of bootstrap draws is TMA_GLMM_N_BOOT (default 2000). A restarted job writes over
# its own partial output; a folder that holds complete.txt is left as it is.
# BISTRO_R_MODULES names the environment modules that provide R with glmmTMB, data.table and
# jsonlite, separated by spaces (default: none, Rscript is taken from PATH). Account, partition
# and QOS are given to sbatch or set as SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS.
set -euo pipefail

root="${1:?give the cohort output root}"
out="${2:?give the output folder}"
patient_level="${3:-}"
expect_groups="${4:-}"
code="${TMA_GLMM_CODE:-${SLURM_SUBMIT_DIR:-$PWD}}"
cores="${SLURM_CPUS_PER_TASK:-1}"
n_boot="${TMA_GLMM_N_BOOT:-2000}"
: "${BISTRO_TMA_RUN:?set BISTRO_TMA_RUN to the run folder of the TMA}"

for f in tma_glmm.R tma_glmm_check.R; do
    [ -f "$code/$f" ] || { echo "$f not found in $code" >&2; exit 2; }
done
if [ -e "$out/complete.txt" ]; then
    echo "already complete: $out"
    exit 0
fi

if [ -n "$expect_groups" ] && [ ! -s "$expect_groups" ]; then
    echo "missing: $expect_groups" >&2
    exit 3
fi

if [ -n "${BISTRO_R_MODULES:-}" ]; then
    set +u
    type module >/dev/null 2>&1 || source /etc/profile
    for m in $BISTRO_R_MODULES; do module load "$m"; done
    set -u
fi
unset R_LIBS_USER
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

mkdir -p "$out"
{
    echo "started: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "job: ${SLURM_JOB_ID:-none}, restart ${SLURM_RESTART_COUNT:-0}, cores $cores, bootstrap draws $n_boot"
    echo "code: $code"
    (cd "$code" && md5sum tma_glmm.R tma_glmm_check.R)
} > "$out/job_record.txt"

common=(--root "$root" --out "$out")
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then common+=(--overwrite); fi
model=(--cores "$cores" --n-boot "$n_boot")
if [ -n "$patient_level" ]; then model+=(--patient-level "$patient_level"); fi
if [ -n "$expect_groups" ]; then model+=(--expect-groups "$expect_groups"); fi

status=0
Rscript --vanilla "$code/tma_glmm.R" "${common[@]}" "${model[@]}" || status=$?
Rscript --vanilla "$code/tma_glmm_check.R" "${common[@]}" || status=$?

echo "finished: $(date '+%Y-%m-%d %H:%M:%S'), status $status" >> "$out/job_record.txt"
if [ "$status" -eq 0 ]; then date '+%Y-%m-%d %H:%M:%S' > "$out/complete.txt"; fi
exit "$status"
