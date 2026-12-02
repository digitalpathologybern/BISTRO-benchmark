#!/bin/bash
#SBATCH --job-name=bistro_be_stage
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=320G
#SBATCH --time=10:00:00
# One array task per run: the batch-effect stage of BISTRO on that run folder, read-only,
# outputs under $STAGE_OUT/<run>/ (run_stage.py). submit_stage_array.sh submits every task
# with the memory of its line of the run table (--mem on its command line overrides the
# value below), so that the tasks do not all book the memory of the largest slide.
#
# Environment (exported by submit_stage_array.sh):
#   STAGE_RUNS    the run table of make_run_table.py (task, label, run, config, ..., mem_gb)
#   STAGE_OUT     output root
#   STAGE_ROOT    cohort output root (one folder per run)
#   STAGE_BISTRO  frozen BISTRO checkout
#   STAGE_CODE    folder of run_stage.py
#   STAGE_NBOOT   bootstrap draws (0 = preview; empty = the config's n_boot_ci)
#   STAGE_MODELS  light | full
#   STAGE_EXPECT_LAYERS  optional: the number of layers norm/ must hold for the task to start
#   STAGE_FOV_ORDER      optional: folder of FOV order files; <run>_fov_order.csv there is passed to the stage
#   BISTRO_PYTHON        optional: the interpreter of the pipeline's Python environment (default: python on PATH)
#
# Account, partition and QOS are site settings: submit_stage_array.sh passes the options of STAGE_LANE.
#
# A preempted task is requeued by the scheduler and restarts; the stage then reuses the
# per-layer checkpoints of the same code version in $STAGE_OUT/<run>/checkpoints/.
set -uo pipefail

: "${STAGE_RUNS:?}" "${STAGE_OUT:?}" "${STAGE_ROOT:?}" "${STAGE_BISTRO:?}" "${STAGE_CODE:?}"
TASK="${SLURM_ARRAY_TASK_ID:?this script runs as an array task}"
LINE="$(awk -F'\t' -v t="$TASK" 'NR > 1 && $1 == t' "$STAGE_RUNS")"
[ -n "$LINE" ] || { echo "task $TASK is not in $STAGE_RUNS" >&2; exit 2; }
RUN="$(printf '%s' "$LINE" | cut -f3)"
CONFIG="$(printf '%s' "$LINE" | cut -f4)"

echo "batch-effect stage: array job ${SLURM_ARRAY_JOB_ID:-none} task $TASK (job ${SLURM_JOB_ID:-none}) on $(hostname), $(date '+%Y-%m-%d %H:%M:%S')"
echo "  cohort root : $STAGE_ROOT"
echo "  output root : $STAGE_OUT"
echo "  checkout    : $STAGE_BISTRO (commit $(git -C "$STAGE_BISTRO" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "  memory      : ${SLURM_MEM_PER_NODE:-?} MB, ${SLURM_CPUS_PER_TASK:-?} CPUs"

PY="${BISTRO_PYTHON:-python}"

ARGS=(--run "$RUN" --root "$STAGE_ROOT" --out "$STAGE_OUT" --bistro "$STAGE_BISTRO"
      --config "$CONFIG" --save-models "${STAGE_MODELS:-light}"
      --cpus "${SLURM_CPUS_PER_TASK:-2}")
[ -n "${STAGE_NBOOT:-}" ] && ARGS+=(--n-boot-ci "$STAGE_NBOOT")
[ -n "${STAGE_EXPECT_LAYERS:-}" ] && ARGS+=(--expect-layers "$STAGE_EXPECT_LAYERS")
if [ -n "${STAGE_FOV_ORDER:-}" ] && [ -f "$STAGE_FOV_ORDER/${RUN}_fov_order.csv" ]; then
    ARGS+=(--fov-order "$STAGE_FOV_ORDER/${RUN}_fov_order.csv")
    echo "  FOV order   : $STAGE_FOV_ORDER/${RUN}_fov_order.csv"
fi

"$PY" "$STAGE_CODE/run_stage.py" "${ARGS[@]}"
rc=$?
echo "finished task $TASK with exit code $rc, $(date '+%Y-%m-%d %H:%M:%S')"
exit $rc
