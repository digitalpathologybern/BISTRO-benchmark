#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
# Cleanup of one run of the computational cost experiment. Submitted by launch_grid.sh with
# --dependency=afterany:<driver job>, so it runs when the driver ends, however it ended.
#
#   cleanup_run.sh [--prune-models] <run folder>
#
# Account, partition and QOS are site settings: sbatch reads them from its command line or from
# SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS.
#
# Deletes <run>/work (the Nextflow work directory, with the copies of every published file)
# and <run>/norm/*.csv (the normalized matrices, the counts and the metadata CSV), and keeps
# everything else: evaluation/, the report, hvg/, annotation/, pathway/, plots/, trace.txt,
# nextflow_report.html, timeline.html, run.config, run.json and provenance.json.
#
# --prune-models also deletes the pickled batch-effect model objects
# (evaluation/batch_effect/*_batch_effect_models.pkl and checkpoints/*_model.pkl): about
# 160 GB for a run of the whole slide (they grow with cells x FOVs) and of no use to the cost
# tables, which read the trace and the scheduler accounting. The summary CSVs of the batch
# effect evaluation are kept in every case.
set -uo pipefail

PRUNE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --prune-models) PRUNE=1; shift ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        --) shift; break ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) break ;;
    esac
done
[ $# -eq 1 ] || { echo "usage: $0 [--prune-models] <run folder>" >&2; exit 2; }
RUN="${1%/}"

echo "cleanup of ${RUN}"
echo "started : $(date '+%Y-%m-%d %H:%M:%S') on $(hostname), job ${SLURM_JOB_ID:-none}"
if [ ! -d "$RUN" ]; then
    echo "no such folder; nothing to do"
    exit 0
fi
# Guard: only a run folder of the experiment (its path carries /compute_cost/) or a folder
# that holds a run.config written by launch_grid.sh is cleaned, never a benchmark run folder.
case "$RUN" in
    */compute_cost/*) ;;
    *) [ -f "$RUN/run.config" ] || { echo "refusing: ${RUN} is not a run folder of the experiment" >&2; exit 2; } ;;
esac
[ -n "$(basename "$RUN")" ] && [ "$(basename "$RUN")" != "compute_cost" ] || { echo "refusing: ${RUN} is the experiment root" >&2; exit 2; }

echo "before  : $(du -sh "$RUN" 2>/dev/null | cut -f1)"
deleted=""
if [ -d "$RUN/work" ]; then
    echo "work    : $(du -sh "$RUN/work" 2>/dev/null | cut -f1), deleting"
    rm -rf "$RUN/work" && deleted="${deleted} work/"
fi
if ls "$RUN"/norm/*.csv >/dev/null 2>&1; then
    echo "norm    : $(du -ch "$RUN"/norm/*.csv 2>/dev/null | tail -1 | cut -f1) of CSV, deleting"
    rm -f "$RUN"/norm/*.csv && deleted="${deleted} norm/*.csv"
fi
if [ "$PRUNE" = "1" ]; then
    for f in "$RUN"/evaluation/batch_effect/*_batch_effect_models.pkl "$RUN"/evaluation/batch_effect/checkpoints/*_model.pkl; do
        [ -e "$f" ] || continue
        echo "models  : $(du -sh "$f" 2>/dev/null | cut -f1) $(basename "$f"), deleting"
        rm -f "$f" && deleted="${deleted} $(basename "$f")"
    done
fi
echo "after   : $(du -sh "$RUN" 2>/dev/null | cut -f1)"
echo "kept    : $(ls "$RUN" 2>/dev/null | tr '\n' ' ')"
{
    echo "cleaned_at: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "job: ${SLURM_JOB_ID:-none}"
    echo "prune_models: ${PRUNE}"
    echo "deleted:${deleted:- nothing}"
} > "$RUN/cleanup.done"
echo "finished: $(date '+%Y-%m-%d %H:%M:%S')"
exit 0
