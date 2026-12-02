#!/bin/bash
# Pathway ratio tables of a cohort whose runs are still being written, as two cluster jobs.
#
#   run_cohort.sh submit <cohort root> <output folder> <gene sets csv> <chain table>
#       Submits the two stages. The chain table is tab-separated with the columns run,
#       driver_jobid and waiter_jobid: the waiter job of a run ends well when its HVG masks
#       are written, the driver job when the whole run is. The ratio stage starts after the
#       waiter jobs of every run of the run list, the check stage after their driver jobs.
#   run_cohort.sh ratio <cohort root> <output folder> <gene sets csv>
#       Ratio tables, random reference and text values, from the HVG masks and the gene-set
#       membership (status final).
#   run_cohort.sh check <cohort root> <output folder> <gene sets csv>
#       K and the overlap counts of the masks compared with the pathway tables of the runs;
#       ends with an error when a run differs.
#
# Environment: PYTHON (interpreter, default python), DATASETS (run list, default datasets.csv
# of the repository), SBATCH_LANE (the sbatch options of the site, for example
# "--account=<account> --partition=<partition> --qos=<qos>"; default: none), JOB_PREFIX (prefix
# of the job names).
set -euo pipefail

stage="${1:?stage: submit, ratio or check}"
root="${2:?cohort root}"
out="${3:?output folder}"
sets="${4:?gene sets csv}"

HERE="${PATHWAY_RANDOM_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON="${PYTHON:-python}"
DATASETS="${DATASETS:-$HERE/../../datasets.csv}"
LANE="${SBATCH_LANE:-}"
JOB_PREFIX="${JOB_PREFIX:-pathway_random_}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

py() { env -u PYTHONPATH "$PYTHON" "$@"; }

case "$stage" in
submit)
    chain="${5:?chain table}"
    [ -f "$sets" ] || { echo "gene sets not found: $sets" >&2; exit 1; }
    # job ids of the runs of the run list, in the order of the list
    waiters="" drivers=""
    while read -r run; do
        ids=$(awk -F'\t' -v r="$run" '$1 == r {print $2 ":" $3}' "$chain")
        [ -n "$ids" ] || { echo "no row for $run in $chain" >&2; exit 1; }
        drivers="$drivers:${ids%%:*}"
        waiters="$waiters:${ids##*:}"
    done < <(py -c "import sys, pandas as pd; print('\n'.join(pd.read_csv(sys.argv[1])['run']))" "$DATASETS")
    mkdir -p "$out/logs"
    common=(--parsable $LANE --nodes=1 --cpus-per-task=1
            --export="ALL,PYTHON=$PYTHON,DATASETS=$DATASETS,PATHWAY_RANDOM_DIR=$HERE")
    ratio=$(sbatch "${common[@]}" --job-name="${JOB_PREFIX}ratio" --time=00:45:00 --mem=6G \
            --dependency="afterok$waiters" --output="$out/logs/ratio_%j.out" \
            "$HERE/run_cohort.sh" ratio "$root" "$out" "$sets")
    check=$(sbatch "${common[@]}" --job-name="${JOB_PREFIX}check" --time=00:20:00 --mem=6G \
            --dependency="afterok$drivers" --output="$out/logs/check_%j.out" \
            "$HERE/run_cohort.sh" check "$root" "$out" "$sets")
    echo "ratio stage: job ${ratio%%;*} (after the waiter jobs$waiters)"
    echo "check stage: job ${check%%;*} (after the driver jobs$drivers)"
    ;;
ratio)
    mkdir -p "$out/logs"
    py "$HERE/compute_pathway_ratio.py" --root "$root" --out "$out" --gene-sets "$sets" --datasets "$DATASETS" \
        --status final --pathway-tables skip
    py "$HERE/text_values.py" --tables "$out" > "$out/logs/text_values.log"
    echo "text values: $out/logs/text_values.log"
    ;;
check)
    mkdir -p "$out/logs"
    py "$HERE/compute_pathway_ratio.py" --root "$root" --out "$out" --gene-sets "$sets" --datasets "$DATASETS" \
        --status final --pathway-tables only
    ;;
*)
    echo "unknown stage: $stage" >&2
    exit 1
    ;;
esac
