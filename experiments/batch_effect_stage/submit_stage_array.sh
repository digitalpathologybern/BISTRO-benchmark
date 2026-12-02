#!/bin/bash
# Submit the batch-effect stage as one SLURM array, one task per run of the run table,
# each task with its own memory request.
#
#   submit_stage_array.sh --runs <runs.tsv> --out <output root> --bistro <frozen checkout> \
#       --logs <existing log folder> --name <job name> --root <cohort root> \
#       [--n-boot-ci <n>] [--save-models light|full] [--time <hh:mm:ss>] [--cpus <n>] \
#       [--tasks <array spec, default every task of the table>] [--exclude <node list>]
#       [--expect-layers <n>] [--waiters <table>] [--fov-order <folder>] [--max-time <hh:mm:ss>]
#       [--dry-run]
#
# Every task is submitted as its own array job holding that one task index, with the
# memory of its line of the table (see the note above the loop) and, when the table has a
# column time_limit (make_run_table.py --time-margin), with that time limit; --time is the
# limit of the tasks without one. The job ids are printed
# and appended to <logs>/<name>_submitted.tsv. Nothing is detached: the tasks are ordinary
# queued jobs.
#
# --max-time is the longest time limit of the lane: a task whose limit in the table is longer is
# submitted as consecutive jobs of that limit, each after the previous one has ended in any state
# (afterany); a later job reuses the layers the earlier ones checkpointed. The job id printed for
# the task is the last job's.
#
# --fov-order names a folder of FOV order files: the task of a run with a file
# <run>_fov_order.csv there passes it to the stage.
#
# --waiters names a tab-separated table with the columns run and waiter_jobid: the task of
# a run then starts only after that job has ended with exit code 0 (afterok). A waiter that
# has already completed adds no dependency; one that ended in another state stops the
# submission before any task is queued.
#
# STAGE_LANE (environment) holds the scheduler options of every task that depend on the site, for
# example "--account=<account> --partition=<partition> --qos=<qos>"; empty by default.
set -euo pipefail

ROOT=""; RUNS=""; OUT=""; BISTRO=""; LOGS=""; NAME="bistro_be_stage"; NBOOT=""; MODELS="light"
TIME="10:00:00"; CPUS=2; TASKS=""; DRY=0; EXCLUDE=""; EXPECT=""; WAITERS=""; ORDER=""; MAXTIME=""
while [ $# -gt 0 ]; do
    case "$1" in
        --runs) RUNS="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --bistro) BISTRO="$2"; shift 2 ;;
        --logs) LOGS="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --root) ROOT="$2"; shift 2 ;;
        --n-boot-ci) NBOOT="$2"; shift 2 ;;
        --save-models) MODELS="$2"; shift 2 ;;
        --time) TIME="$2"; shift 2 ;;
        --cpus) CPUS="$2"; shift 2 ;;
        --tasks) TASKS="$2"; shift 2 ;;
        --exclude) EXCLUDE="$2"; shift 2 ;;
        --expect-layers) EXPECT="$2"; shift 2 ;;
        --waiters) WAITERS="$2"; shift 2 ;;
        --fov-order) ORDER="$2"; shift 2 ;;
        --max-time) MAXTIME="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[ -f "$RUNS" ] || { echo "--runs: no such table: $RUNS" >&2; exit 2; }
[ -n "$OUT" ] && [ -d "$LOGS" ] || { echo "--out and an existing --logs folder are required" >&2; exit 2; }
[ -n "$ROOT" ] || { echo "--root is required" >&2; exit 2; }
[ -z "$WAITERS" ] || [ -f "$WAITERS" ] || { echo "--waiters: no such table: $WAITERS" >&2; exit 2; }
[ -z "$ORDER" ] || [ -d "$ORDER" ] || { echo "--fov-order: no such folder: $ORDER" >&2; exit 2; }
[ -f "$BISTRO/bin/evaluation/batch_effect.py" ] || { echo "--bistro: no batch_effect.py under $BISTRO" >&2; exit 2; }
CODE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"

N="$(awk -F'\t' 'NR > 1' "$RUNS" | wc -l)"
MAXMEM="$(awk -F'\t' 'NR > 1 && $7 > m {m = $7} END {print m}' "$RUNS")"
[ -n "$TASKS" ] || TASKS="1-$N"
echo "stage $NAME: tasks $TASKS of $N, memory per task from the table (largest ${MAXMEM} GB), $CPUS CPUs, time from the table or $TIME"
echo "  cohort root : $ROOT"
echo "  output root : $OUT"
echo "  checkout    : $BISTRO (commit $(git -C "$BISTRO" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "  bootstrap   : ${NBOOT:-the config value}   models: $MODELS"
[ -n "$ORDER" ] && echo "  FOV order   : $ORDER ($(awk -F'\t' 'NR > 1 {print $3}' "$RUNS" | while read -r r; do [ -f "$ORDER/${r}_fov_order.csv" ] && echo "$r"; done | tr '\n' ' '))"
[ "$DRY" = "1" ] && { echo "dry run: nothing submitted"; exit 0; }
mkdir -p "$OUT"

RECORD="$LOGS/${NAME}_submitted.tsv"
[ -f "$RECORD" ] || printf 'job_id\ttask\tlabel\tmem_gb\tname\tsubmitted\n' > "$RECORD"

# One array job per task, each holding that single task index with its own memory. SLURM
# may refuse to change the memory of a pending array task ("Updating minmemory[node|cpu] not
# supported"), and a single array would then book the memory of the largest slide for every run.
in_tasks() {   # is task $1 in the array spec $TASKS (ranges and comma lists)?
    local t="$1" part lo hi
    IFS=',' read -ra parts <<< "$TASKS"
    for part in "${parts[@]}"; do
        lo="${part%%-*}"; hi="${part##*-}"
        [ "$t" -ge "$lo" ] && [ "$t" -le "$hi" ] && return 0
    done
    return 1
}
# --exclude: nodes the tasks must not run on.
EXTRA=()
# shellcheck disable=SC2206
LANE=(${STAGE_LANE:-})
[ -n "$EXCLUDE" ] && EXTRA+=(--exclude="$EXCLUDE")

# The dependency of a run: afterok on its waiter while that job is queued or running,
# nothing when it has completed.
dependency_of() {
    local run="$1" id state
    id="$(awk -F'\t' -v r="$run" 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "waiter_jobid") c = i; next}
                                  $1 == r {print $c}' "$WAITERS")"
    [ -n "$id" ] || { echo "no waiter for $run in $WAITERS" >&2; return 1; }
    state="$(squeue -h -j "$id" -o %T 2>/dev/null | head -1)"
    if [ -z "$state" ]; then
        state="$(sacct -n -X -j "$id" -o State 2>/dev/null | head -1 | tr -d ' ')"
        [ "$state" = "COMPLETED" ] || { echo "waiter $id of $run is $state" >&2; return 1; }
        echo ""
    else
        echo "--dependency=afterok:$id"
    fi
}
declare -A DEP
if [ -n "$WAITERS" ]; then
    while IFS=$'\t' read -r task label run rest; do
        [ "$task" = "task" ] && continue
        in_tasks "$task" || continue
        DEP["$task"]="$(dependency_of "$run")" || exit 2
    done < "$RUNS"
fi
seconds_of() {   # hh:mm:ss as seconds
    local h m s
    IFS=: read -r h m s <<< "$1"
    echo $(( 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}
IDS=()
while IFS=$'\t' read -r task label run config peak wall mem tlimit; do
    [ "$task" = "task" ] && continue
    in_tasks "$task" || continue
    tlimit="${tlimit:-$TIME}"
    # consecutive jobs when the limit of the task is longer than the lane allows
    jobs=1
    if [ -n "$MAXTIME" ] && [ "$(seconds_of "$tlimit")" -gt "$(seconds_of "$MAXTIME")" ]; then
        jobs=$(( ($(seconds_of "$tlimit") + $(seconds_of "$MAXTIME") - 1) / $(seconds_of "$MAXTIME") ))
        tlimit="$MAXTIME"
    fi
    JOB=""
    for n in $(seq 1 "$jobs"); do
        DEPEND=()
        if [ -n "$JOB" ]; then
            DEPEND+=("--dependency=afterany:$JOB")
        elif [ -n "${DEP[$task]:-}" ]; then
            DEPEND+=("${DEP[$task]}")
        fi
        JOB="$(sbatch --parsable --array="$task" --job-name="$NAME" "${DEPEND[@]}" \
            "${LANE[@]}" \
            --cpus-per-task="$CPUS" --mem="${mem}G" --time="$tlimit" "${EXTRA[@]}" \
            --output="$LOGS/${NAME}_%A_%a.out" --error="$LOGS/${NAME}_%A_%a.err" \
            --export=ALL,STAGE_RUNS="$RUNS",STAGE_OUT="$OUT",STAGE_ROOT="$ROOT",STAGE_BISTRO="$BISTRO",STAGE_CODE="$CODE",STAGE_NBOOT="$NBOOT",STAGE_MODELS="$MODELS",STAGE_EXPECT_LAYERS="$EXPECT",STAGE_FOV_ORDER="$ORDER" \
            "$CODE/run_stage_array.sbatch")"
        JOB="${JOB%%;*}"
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$JOB" "$task" "$label" "$mem" "$NAME" "$(date '+%Y-%m-%d %H:%M:%S')" >> "$RECORD"
        echo "  task $task ($label): job ${JOB}_${task} ($n of $jobs), ${mem} GB, limit $tlimit, ${DEPEND[*]:-no dependency}"
    done
    IDS+=("$JOB")
done < "$RUNS"
echo "submitted ${#IDS[@]} tasks; record: $RECORD"
echo "${IDS[*]}"
