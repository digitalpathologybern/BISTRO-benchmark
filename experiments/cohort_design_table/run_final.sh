#!/bin/bash
# Builds the cohort design table and the batch-effect summary values of a cohort of runs.
#
#   run_final.sh submit SETTINGS               submits the two table builds as jobs, each chained on the
#                                              waiter jobs of the runs it reads
#   run_final.sh table SETTINGS                the table: the slides of COHORT_SLIDES are read from
#                                              COHORT_ROOT, the other slides from PUBLISHED_ROOT
#   run_final.sh table_cohort SETTINGS         the table with every slide read from COHORT_ROOT, then
#                                              compared with the output of `table`
#   run_final.sh values SETTINGS [STAGE_ROOT]  the batch-effect values, from a stage run (one folder per
#                                              run) or, without STAGE_ROOT, from the run folders of COHORT_ROOT
#
# SETTINGS is a shell file that sets:
#   PYTHON          python of the environment
#   PUBLISHED_ROOT  BISTRO output root of the slides that are not in COHORT_SLIDES
#   COHORT_ROOT     BISTRO output root of the cohort
#   CONFIGS_DIR     folder of the pipeline configs of the cohort
#   TOOL_REPO       BISTRO checkout the cohort ran
#   BIB             bibliography of the manuscript
#   QUOTED_COUNTS   counts to check against the build (the columns of quoted_counts.csv, more are copied)
#   OUT             output folder: table/, table_cohort/, batch_effect_values/
#   LOGS            existing folder for the job logs
#   WAITERS         tab-separated table with the columns run, driver_jobid, waiter_jobid
#   COHORT_SLIDES   runs that `table` reads from COHORT_ROOT, separated by spaces
#   JOB_PREFIX      prefix of the job names
#   SBATCH_OPTS     account, partition, qos, time, memory and cpus of the jobs
#
# Each mode writes the file COMPLETE in its output folder when it ends; a mode whose folder holds
# that file does nothing, so a requeued job never rewrites a finished build.
set -euo pipefail

mode=${1:?mode: submit, table, table_cohort or values}
settings=${2:?settings file}
stage_root=${3:-}
code=${COHORT_TABLE_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
# shellcheck disable=SC1090
source "$settings"
py() { env -u PYTHONPATH "$PYTHON" "$@"; }

public_runs() {
    py -c "import csv, sys; print('\n'.join(r['run'] for r in csv.DictReader(open(sys.argv[1]))))" "$code/../../datasets.csv"
}

waiter_of() {
    local id
    id=$(awk -F'\t' -v r="$1" 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "waiter_jobid") c = i; next}
                               $1 == r {print $c}' "$WAITERS")
    [ -n "$id" ] || { echo "no waiter job for $1 in $WAITERS" >&2; exit 1; }
    echo "$id"
}

build_table() {
    local out=$1
    shift
    if [ -e "$out/COMPLETE" ]; then
        echo "$out is complete, nothing to do"
        return 0
    fi
    mkdir -p "$out"
    py "$code/build_design_table.py" "$@" --configs-dir "$CONFIGS_DIR" --tool-repo "$TOOL_REPO" --bib "$BIB" \
        --quoted-counts "$QUOTED_COUNTS" --out "$out"
    date -u +%Y-%m-%dT%H:%M:%SZ > "$out/COMPLETE"
}

case "$mode" in
submit)
    mkdir -p "$OUT"
    [ -d "$LOGS" ] || { echo "$LOGS does not exist" >&2; exit 1; }
    self="$code/run_final.sh"
    dep_table=$(for r in $COHORT_SLIDES; do waiter_of "$r"; done | paste -sd:)
    dep_cohort=$(for r in $(public_runs); do waiter_of "$r"; done | paste -sd:)
    # shellcheck disable=SC2086
    job_table=$(sbatch --parsable $SBATCH_OPTS --job-name="${JOB_PREFIX}_table" --output="$LOGS/%x_%j.out" \
        --export=ALL,COHORT_TABLE_CODE="$code" --dependency="afterok:$dep_table" "$self" table "$settings")
    # shellcheck disable=SC2086
    job_cohort=$(sbatch --parsable $SBATCH_OPTS --job-name="${JOB_PREFIX}_table_cohort" --output="$LOGS/%x_%j.out" \
        --export=ALL,COHORT_TABLE_CODE="$code" --dependency="afterok:$dep_cohort,afterany:$job_table" \
        "$self" table_cohort "$settings")
    {
        printf 'job_id\tname\tmode\tdependency\toutput\tlog\n'
        printf '%s\t%s\ttable\tafterok:%s\t%s\t%s\n' "$job_table" "${JOB_PREFIX}_table" "$dep_table" "$OUT/table" \
            "$LOGS/${JOB_PREFIX}_table_${job_table}.out"
        printf '%s\t%s\ttable_cohort\tafterok:%s,afterany:%s\t%s\t%s\n' "$job_cohort" "${JOB_PREFIX}_table_cohort" \
            "$dep_cohort" "$job_table" "$OUT/table_cohort" "$LOGS/${JOB_PREFIX}_table_cohort_${job_cohort}.out"
    } | tee -a "$OUT/submitted.tsv"
    ;;
table)
    overrides=()
    for r in $COHORT_SLIDES; do overrides+=(--run-override "$r=$COHORT_ROOT"); done
    build_table "$OUT/table" --root "$PUBLISHED_ROOT" "${overrides[@]}"
    ;;
table_cohort)
    build_table "$OUT/table_cohort" --root "$COHORT_ROOT"
    # the two builds must give the same table and the same numbers behind it
    py - "$OUT/table" "$OUT/table_cohort" <<'EOF'
import sys
import pandas as pd

a_dir, b_dir = sys.argv[1:3]
lines, same = [], True
for name, drop in (("supp_table_cohort_design.csv", []), ("cohort_design_values.csv", ["run_folder", "status"])):
    a, b = (pd.read_csv(f"{d}/{name}", dtype=str, keep_default_na=False).drop(columns=drop) for d in (a_dir, b_dir))
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        same = False
        lines.append(f"{name}: shapes or columns differ ({a.shape} against {b.shape})")
        continue
    diff = a.compare(b, result_names=("table", "table_cohort"))
    same &= diff.empty
    lines.append(f"{name}: " + ("identical" if diff.empty else f"{len(diff)} row(s) differ"))
    if not diff.empty:
        diff.insert(0, "row", a.iloc[diff.index, 0].to_numpy())
        lines.append(diff.to_string())
with open(f"{b_dir}/comparison_with_table.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if same else 3)
EOF
    ;;
values)
    out="$OUT/batch_effect_values"
    if [ -e "$out/COMPLETE" ]; then
        echo "$out is complete, nothing to do"
        exit 0
    fi
    if [ -n "$stage_root" ]; then source_args=(--stage-root "$stage_root"); else source_args=(--root "$COHORT_ROOT"); fi
    py "$code/batch_effect_values.py" "${source_args[@]}" --out "$out" --label final
    date -u +%Y-%m-%dT%H:%M:%SZ > "$out/COMPLETE"
    ;;
*)
    echo "unknown mode $mode" >&2
    exit 1
    ;;
esac
