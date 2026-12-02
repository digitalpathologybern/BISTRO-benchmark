#!/bin/bash
# The batch-effect stage on the existing run folders of a cohort (run_stage.py),
# then the cohort-level tables, as chained SLURM jobs.
#
#   run_cohort.sh submit    submits one stage job per run of the run table, each after the
#                            job that signals that the normalized layers of the run are
#                            published (afterok), the collection job after all of them and
#                            the power job of the nested run after the collection
#   run_cohort.sh collect   the collection: status and summaries of the stage, the check of
#                            every run, the aggregate, the summary numbers, the benchmark table
#   run_cohort.sh power     power of the drift test on the nested run, and its panels
#
# collect and power are what the submitted jobs execute; both can be run by hand with the
# same environment. Nothing is detached and nothing is written into the cohort root.
#
# Environment:
#   FINAL_RUNS        run table of make_run_table.py (one line per run, with memory and time)
#   FINAL_WAITERS     submit only: tab-separated table with the columns run and waiter_jobid
#   FINAL_ROOT        cohort output root (one folder per run)
#   FINAL_STAGE_OUT   output root of the stage jobs (<FINAL_STAGE_OUT>/<run>/)
#   FINAL_OUT         folder of the cohort-level tables
#   FINAL_LOGS        existing folder of the job logs
#   FINAL_BISTRO      frozen BISTRO checkout (the stage and its helpers)
#   FINAL_BENCH       frozen checkout of this repository with aggregate/ and experiments/tma_power/
#   FINAL_CODE        folder of this script in a frozen checkout
#   FINAL_PYTHON      python of the pipeline's environment (also exported as BISTRO_PYTHON to the stage jobs)
#   FINAL_NAME        prefix of the job names (default bistro_be)
#   FINAL_NESTED      label of the nested run in the run table (default in-house-tma)
#   FINAL_NESTED_NAME name of the nested run in the summary numbers (default in-house-TMA)
#   FINAL_NBOOT       bootstrap draws of the stage (default 200)
#   FINAL_LAYERS      layers a run must hold in norm/ (default 11)
#   FINAL_EXCLUDE     optional: nodes the stage jobs must not run on
#   FINAL_FOV_ORDER   optional: folder of FOV order files (<run>_fov_order.csv), passed to the stage of that run
#   FINAL_MAX_TIME    optional: longest time limit of the lane; a stage task with a longer limit runs as consecutive jobs
#   FINAL_LANE        scheduler options of every job that depend on the site, for example
#                     "--account=<account> --partition=<partition> --qos=<qos>" (default: none)
#   FINAL_POWER_ARGS  arguments of the power simulation (default below)
set -uo pipefail

STEP="${1:?submit, collect or power}"
for v in FINAL_RUNS FINAL_ROOT FINAL_STAGE_OUT FINAL_OUT FINAL_LOGS FINAL_BISTRO FINAL_BENCH FINAL_CODE FINAL_PYTHON; do
    [ -n "${!v:-}" ] || { echo "$v is not set" >&2; exit 2; }
done
NAME="${FINAL_NAME:-bistro_be}"
NESTED="${FINAL_NESTED:-in-house-tma}"
NESTED_NAME="${FINAL_NESTED_NAME:-in-house-TMA}"
NBOOT="${FINAL_NBOOT:-200}"
LAYERS="${FINAL_LAYERS:-11}"
LANE="${FINAL_LANE:-}"
POWER_ARGS="${FINAL_POWER_ARGS:---n-sim 1000 --multipliers 1.5;2;2.5;3;4;6;7;8;10}"
[ -f "$FINAL_RUNS" ] || { echo "no run table: $FINAL_RUNS" >&2; exit 2; }
NESTED_RUN="$(awk -F'\t' -v l="$NESTED" 'NR > 1 && $2 == l {print $3}' "$FINAL_RUNS")"
N_RUNS="$(awk -F'\t' 'NR > 1' "$FINAL_RUNS" | wc -l)"
N_PUBLIC="$(awk -F'\t' -v l="$NESTED" 'NR > 1 && $2 != l' "$FINAL_RUNS" | wc -l)"
PY=(env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLCONFIGDIR="$FINAL_OUT/.mplconfig" "$FINAL_PYTHON")
POWER_CODE="$FINAL_BENCH/experiments/tma_power"

header() {
    echo "$1: job ${SLURM_JOB_ID:-none} on $(hostname), $(date '+%Y-%m-%d %H:%M:%S')"
    echo "  cohort root  : $FINAL_ROOT"
    echo "  stage outputs: $FINAL_STAGE_OUT"
    echo "  tables       : $FINAL_OUT"
    echo "  BISTRO       : $FINAL_BISTRO (commit $(git -C "$FINAL_BISTRO" rev-parse --short HEAD 2>/dev/null || echo unknown))"
    echo "  aggregate    : $FINAL_BENCH (commit $(git -C "$FINAL_BENCH" rev-parse --short HEAD 2>/dev/null || echo unknown))"
    echo "  this folder  : $FINAL_CODE (commit $(git -C "$FINAL_CODE" rev-parse --short HEAD 2>/dev/null || echo unknown))"
    echo "  runs         : $N_RUNS in $FINAL_RUNS ($N_PUBLIC without the nested run)"
}

# The run folder name of the nested run is replaced by its name in what is written to the tables folder.
mask() {
    if [ -n "$NESTED_RUN" ]; then sed "s/$NESTED_RUN/$NESTED_NAME/g"; else cat; fi
}

nested_summary() {
    local found
    found="$(ls "$FINAL_STAGE_OUT/$NESTED_RUN"/*_batch_effect_summary.csv 2>/dev/null | head -1)"
    [ -n "$found" ] || { echo "no batch-effect summary of the nested run under $FINAL_STAGE_OUT" >&2; return 1; }
    echo "$found"
}

# ---------------------------------------------------------------------------
# submit: the stage jobs, the collection job and the power job
# ---------------------------------------------------------------------------
submit() {
    [ -n "${FINAL_WAITERS:-}" ] || { echo "FINAL_WAITERS is not set" >&2; exit 2; }
    [ -d "$FINAL_LOGS" ] || { echo "no log folder: $FINAL_LOGS" >&2; exit 2; }
    [ -f "$FINAL_BENCH/aggregate/aggregate_runs.py" ] && [ -f "$POWER_CODE/power_analysis_nested.py" ] \
        || { echo "FINAL_BENCH holds no aggregate/ or experiments/tma_power/: $FINAL_BENCH" >&2; exit 2; }
    mkdir -p "$FINAL_STAGE_OUT" "$FINAL_OUT"
    export FINAL_RUNS FINAL_ROOT FINAL_STAGE_OUT FINAL_OUT FINAL_LOGS FINAL_BISTRO FINAL_BENCH FINAL_CODE FINAL_PYTHON
    export FINAL_NAME="$NAME" FINAL_NESTED="$NESTED" FINAL_NESTED_NAME="$NESTED_NAME" FINAL_NBOOT="$NBOOT"
    export FINAL_LAYERS="$LAYERS" FINAL_LANE="$LANE" FINAL_POWER_ARGS="$POWER_ARGS"

    local args=(--runs "$FINAL_RUNS" --out "$FINAL_STAGE_OUT" --bistro "$FINAL_BISTRO" --logs "$FINAL_LOGS"
                --name "${NAME}_stage" --root "$FINAL_ROOT" --expect-layers "$LAYERS" --n-boot-ci "$NBOOT"
                --waiters "$FINAL_WAITERS")
    [ -n "${FINAL_EXCLUDE:-}" ] && args+=(--exclude "$FINAL_EXCLUDE")
    [ -n "${FINAL_FOV_ORDER:-}" ] && args+=(--fov-order "$FINAL_FOV_ORDER")
    [ -n "${FINAL_MAX_TIME:-}" ] && args+=(--max-time "$FINAL_MAX_TIME")
    local output ids n
    output="$(STAGE_LANE="$LANE" BISTRO_PYTHON="$FINAL_PYTHON" bash "$FINAL_CODE/submit_stage_array.sh" "${args[@]}")" || { echo "$output"; exit 1; }
    echo "$output"
    ids="$(printf '%s\n' "$output" | tail -1)"
    n="$(printf '%s\n' "$ids" | wc -w)"
    [ "$n" = "$N_RUNS" ] || { echo "$n stage jobs submitted for $N_RUNS runs: the collection is not submitted" >&2; exit 1; }

    local record="$FINAL_LOGS/${NAME}_final_submitted.tsv" collect power
    [ -f "$record" ] || printf 'job_id\tstep\tdependency\tsubmitted\n' > "$record"
    # shellcheck disable=SC2086
    collect="$(sbatch --parsable $LANE --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=8G --time=00:45:00 \
        --job-name="${NAME}_collect" --dependency="afterok:${ids// /:}" --export=ALL \
        --output="$FINAL_LOGS/${NAME}_collect_%j.out" "$FINAL_CODE/run_cohort.sh" collect)" || exit 1
    collect="${collect%%;*}"
    printf '%s\t%s\t%s\t%s\n' "$collect" collect "afterok:${ids// /:}" "$(date '+%Y-%m-%d %H:%M:%S')" >> "$record"
    echo "collection: job $collect, after the $n stage jobs"
    if [ -n "$NESTED_RUN" ]; then
        # shellcheck disable=SC2086
        power="$(sbatch --parsable $LANE --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=8G --time=02:00:00 \
            --job-name="${NAME}_power" --dependency="afterok:$collect" --export=ALL \
            --output="$FINAL_LOGS/${NAME}_power_%j.out" "$FINAL_CODE/run_cohort.sh" power)" || exit 1
        power="${power%%;*}"
        printf '%s\t%s\t%s\t%s\n' "$power" power "afterok:$collect" "$(date '+%Y-%m-%d %H:%M:%S')" >> "$record"
        echo "power: job $power, after the collection"
    fi
    echo "record: $record"
}

# ---------------------------------------------------------------------------
# collect: the cohort-level tables
# ---------------------------------------------------------------------------
collect() {
    header "collection"
    mkdir -p "$FINAL_OUT/.mplconfig"

    echo; echo "== status and summaries of the stage"
    "${PY[@]}" "$FINAL_CODE/collect_stage.py" --out "$FINAL_STAGE_OUT" --runs "$FINAL_RUNS" || exit 1

    echo; echo "== check of every run (exit 0 on this cohort root, one row per layer, $NBOOT draws)"
    "${PY[@]}" "$FINAL_CODE/publish_stage.py" --out "$FINAL_STAGE_OUT" --root "$FINAL_ROOT" --runs "$FINAL_RUNS" \
        --expect-n-boot "$NBOOT" --source-only | mask | tee "$FINAL_OUT/stage_check.txt"
    [ "${PIPESTATUS[0]}" = "0" ] || { echo "not every run is complete: no table is written" >&2; exit 1; }

    echo; echo "== aggregate"
    local view="$FINAL_OUT/view" task label run rest
    mkdir -p "$view"
    : > "$FINAL_OUT/runs.txt"
    while IFS=$'\t' read -r task label run rest; do
        [ "$task" = "task" ] && continue
        mkdir -p "$view/$run/evaluation"
        ln -sfn "$FINAL_STAGE_OUT/$run" "$view/$run/evaluation/batch_effect"
        echo "$run" >> "$FINAL_OUT/runs.txt"
    done < "$FINAL_RUNS"
    BISTRO_TMA_RUN="$NESTED_RUN" "${PY[@]}" "$FINAL_BENCH/aggregate/aggregate_runs.py" --output-root "$view" \
        --runs "$FINAL_OUT/runs.txt" --out "$FINAL_OUT/aggregate" \
        --tables batch_effect_summary,random_intercepts,fov_drift,fov_summary,tissue_ls,drift_comparison || exit 1

    echo; echo "== summary numbers"
    "${PY[@]}" "$FINAL_CODE/preview_numbers.py" --out "$FINAL_STAGE_OUT" --report "$FINAL_OUT/numbers" \
        --nested-label "$NESTED_NAME" || exit 1

    echo; echo "== the aggregate against the stage"
    "${PY[@]}" - "$FINAL_OUT" "$N_PUBLIC" <<'PYEOF' || exit 1
import json
import sys

import pandas as pd

out, n_public = sys.argv[1], int(sys.argv[2])
manifest = json.load(open(f"{out}/aggregate/aggregation_manifest.json"))
family, shift = manifest["drift_family"], manifest["bias_shift_check"]
quoted = pd.read_csv(f"{out}/numbers/numbers_quoted.csv").set_index("quantity")["value"]
n_q = int(float(quoted["slides with drift, Benjamini-Hochberg q below 0.05"]))
n_p = int(float(quoted["slides with drift, unadjusted p below 0.05"]))
print(f"slides in the family: {family['n']} (expected {n_public})")
print(f"slides with drift: {n_p} at p < 0.05, {n_q} at q < 0.05 (stage tables); "
      f"{family['n_p_below_alpha']} and {family['n_q_below_alpha']} (aggregate)")
print(f"bias shift, aggregate against the stage: {shift}")
problems = []
if family["n"] != n_public:
    problems.append("the family does not hold every public run")
if (family["n_q_below_alpha"], family["n_p_below_alpha"]) != (n_q, n_p):
    problems.append("the counts of slides with drift differ between the aggregate and the stage tables")
if shift["n_only_aggregate"] or shift["n_only_pipeline"] or not shift["max_relative_difference"] < 1e-9:
    problems.append("the bias shift of the aggregate differs from the stage's")
if problems:
    sys.exit("; ".join(problems))
PYEOF

    if [ -n "$NESTED_RUN" ]; then
        echo; echo "== benchmark table of the power figure, and the fit of the nested run"
        local summary
        summary="$(nested_summary)" || exit 1
        "${PY[@]}" "$POWER_CODE/power_analysis_nested.py" --root "$FINAL_ROOT" --tma-run "$NESTED_RUN" \
            --tma-label "$NESTED_NAME" --runs "$FINAL_BENCH/datasets.csv" --bistro-dir "$FINAL_BISTRO" \
            --benchmark-drift "$FINAL_OUT/aggregate/fov_drift.csv" --tma-summary "$summary" \
            --benchmark-only --out "$FINAL_OUT/benchmark" || exit 1
    fi
    echo; echo "collection finished, $(date '+%Y-%m-%d %H:%M:%S')"
}

# ---------------------------------------------------------------------------
# power: the simulation on the nested run and its panels
# ---------------------------------------------------------------------------
power() {
    header "power"
    [ -n "$NESTED_RUN" ] || { echo "the run table has no nested run ($NESTED)" >&2; exit 2; }
    mkdir -p "$FINAL_OUT/.mplconfig"
    local summary
    summary="$(nested_summary)" || exit 1
    # shellcheck disable=SC2086
    "${PY[@]}" "$POWER_CODE/power_analysis_nested.py" --root "$FINAL_ROOT" --tma-run "$NESTED_RUN" \
        --tma-label "$NESTED_NAME" --runs "$FINAL_BENCH/datasets.csv" --bistro-dir "$FINAL_BISTRO" \
        --benchmark-drift "$FINAL_OUT/aggregate/fov_drift.csv" --tma-summary "$summary" \
        --out "$FINAL_OUT/power" --workers "${SLURM_CPUS_PER_TASK:-8}" $POWER_ARGS || exit 1
    "${PY[@]}" "$POWER_CODE/plot_power.py" --in "$FINAL_OUT/power" --datasets "$FINAL_BENCH/datasets.csv" || exit 1
    echo; echo "power finished, $(date '+%Y-%m-%d %H:%M:%S')"
}

case "$STEP" in
    submit) submit ;;
    collect) collect ;;
    power) power ;;
    *) echo "unknown step $STEP: submit, collect or power" >&2; exit 2 ;;
esac
