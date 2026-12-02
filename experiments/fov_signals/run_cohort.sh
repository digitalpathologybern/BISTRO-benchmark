#!/bin/bash
# Signals, fits and figure of the slides of datasets.csv on a cohort root, as chained SLURM jobs.
#
#   bash run_cohort.sh tables --cohort <root> --configs <folder> --bistro <checkout> --out <folder> \
#        --waiters <table> --intensity <folder> [--recompute-intensity <run,run>] [--images <folder>] \
#        [--redo <run,run>]
#   bash run_cohort.sh fits --cohort <root> --configs <folder> --out <folder> \
#        [--intercepts-root <folder>] [--after <job ids, colon separated>] [--images <folder>] \
#        [--fov-order <folder>] [--redo <run,run>]
#
# tables  One chain per run, started after the job of that run in the waiter table (one header line,
#         then run, any column, job id; the job ends when norm/ of the run is complete). The chain
#         is the assignment fraction, the per-cell DAPI table for the runs of --recompute-intensity
#         (the other runs read theirs from --intensity: the table is keyed by the vendor's cell
#         identifiers and does not depend on the cohort), then the per-cell frame and the per-FOV table.
#         Only the metadata of the run is read.
# fits    One fit per run with the library-size intercepts of <intercepts-root>/<run>/ (default:
#         evaluation/batch_effect/ of the run folder), then one job that collects the tables,
#         summarizes them and draws the figure, and the inventory. A fit waits for the per-FOV job of
#         its run while that job is queued, and for the jobs of --after. With --fov-order, the fit of
#         a run with a file <run>_fov_order.csv in that folder ranks its FOVs by that order.
#
# Outputs under --out: assignment/, intensity/, obs/, fits/, figures/, inventory/, logs/ and jobs/
# (tables_jobs.tsv and fits_jobs.tsv: the job ids of each run). An output that exists is never
# written again; a job whose output exists ends with an error. A stage is submitted once per run;
# --redo submits it again for the runs named (after their jobs were cancelled or ended without output)
# and, in the fits stage, repeats the collection.
#
# Environment: FOV_SIGNALS_SBATCH (the sbatch options of the lane: account, partition, qos),
# FOV_SIGNALS_PYTHON (the python of the environment), FOV_SIGNALS_NAME (job name prefix, default fov),
# FOV_SIGNALS_DRY (if set, the sbatch commands are printed and nothing is submitted or recorded).

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="${1:?stage: tables or fits}"; shift
COHORT=""; CFG=""; BISTRO=""; OUT=""; WAITERS=""; INTENSITY=""; RECOMPUTE=""; IMAGES=""; INTERCEPTS=""; AFTER=""; REDO=""; ORDER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --cohort) COHORT="$2";; --configs) CFG="$2";; --bistro) BISTRO="$2";; --out) OUT="$2";;
    --waiters) WAITERS="$2";; --intensity) INTENSITY="$2";; --recompute-intensity) RECOMPUTE="$2";;
    --images) IMAGES="$2";; --intercepts-root) INTERCEPTS="$2";; --after) AFTER="$2";; --redo) REDO="$2";;
    --fov-order) ORDER="$2";;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
  shift 2
done
: "${COHORT:?--cohort}" "${CFG:?--configs}" "${OUT:?--out}"
LANE="${FOV_SIGNALS_SBATCH:?set FOV_SIGNALS_SBATCH to the sbatch options of the lane}"
PY="${FOV_SIGNALS_PYTHON:?set FOV_SIGNALS_PYTHON to the python of the environment}"
NAME="${FOV_SIGNALS_NAME:-fov}"
DRY="${FOV_SIGNALS_DRY:-}"
mkdir -p "$OUT"/{assignment,intensity,obs,fits,figures,inventory,logs,jobs}
RUNS=$("$PY" -I -c 'import csv, sys; print("\n".join(r["run"] for r in csv.DictReader(open(sys.argv[1]))))' \
       "$HERE/../../datasets.csv")
PLATFORM_OF() { "$PY" -I -c 'import csv, sys; print(next(r["platform"] for r in csv.DictReader(open(sys.argv[1])) if r["run"] == sys.argv[2]))' "$HERE/../../datasets.csv" "$1"; }

# submit <name> <time> <memory> <cpus> <dependency or empty> <script> [arguments]: prints the job id
submit() {
  local name="$1" time="$2" mem="$3" cpus="$4" dep="$5"; shift 5
  if [ -n "$DRY" ]; then
    echo "sbatch $LANE --job-name=${NAME}_${name} --time=$time --mem=$mem --cpus-per-task=$cpus ${dep:+--dependency=$dep} $*" >&2
    echo "dry_${name}"; return
  fi
  # shellcheck disable=SC2086
  sbatch --parsable $LANE --job-name="${NAME}_${name}" --time="$time" --mem="$mem" --cpus-per-task="$cpus" \
    --output="$OUT/logs/${NAME}_${name}_%j.out" ${dep:+--dependency="$dep"} \
    --export="ALL,FOV_SIGNALS_PYTHON=$PY,FOV_SIGNALS_CODE=$HERE" "$@" | tail -1
}
selected() { [ -z "$REDO" ] || case ",$REDO," in *",$1,"*) return 0;; *) return 1;; esac; }
queued() { [ -n "$1" ] && [ -n "$(squeue -h -j "$1" -o %i 2>/dev/null)" ]; }
ended_well() { sacct -j "$1" -X -n -o State 2>/dev/null | grep -q COMPLETED; }

case "$STAGE" in
tables)
  : "${BISTRO:?--bistro}" "${WAITERS:?--waiters}" "${INTENSITY:?--intensity}"
  REC="$OUT/jobs/tables_jobs.tsv"; [ -n "$DRY" ] && REC="$(mktemp)"
  [ -s "$REC" ] || printf 'run\twaits_for\tassignment_job\tintensity_job\tper_fov_job\n' > "$REC"
  for run in $RUNS; do
    selected "$run" || continue
    if [ -z "$REDO" ] && awk -F'\t' -v r="$run" '$1 == r {found = 1} END {exit !found}' "$REC"; then
      echo "$run: already in $REC, not submitted"; continue
    fi
    w=$(awk -v r="$run" 'NR > 1 && $1 == r {print $3}' "$WAITERS")
    [ -n "$w" ] || { echo "$run: no job in $WAITERS" >&2; exit 1; }
    dep=""
    if queued "$w"; then dep="afterok:$w"
    elif ! ended_well "$w"; then echo "$run: job $w is neither queued nor completed" >&2; exit 1; fi
    common=(--run "$run" --root "$COHORT" --configs "$CFG")
    a=$(submit "assign_$run" 01:00:00 4G 2 "$dep" "$HERE/run_python.sbatch" "$HERE/assignment_fraction.py" \
        "${common[@]}" --out "$OUT/assignment")
    d=""; idir="$INTENSITY"; pdep="afterok:$a"
    case ",$RECOMPUTE," in *",$run,"*)
      d=$(submit "dapi_$run" 00:40:00 8G 2 "$dep" "$HERE/run_python.sbatch" "$HERE/cell_intensity.py" \
          "${common[@]}" ${IMAGES:+--images "$IMAGES"} --out "$OUT/intensity")
      idir="$OUT/intensity"; pdep="$pdep:$d";;
    esac
    ptime=01:00:00; [ "$(PLATFORM_OF "$run")" = Xenium ] && ptime=03:00:00
    p=$(submit "perfov_$run" "$ptime" 8G 2 "$pdep" "$HERE/run_python.sbatch" "$HERE/per_fov_signals.py" \
        "${common[@]}" --bistro "$BISTRO" --intensity "$idir" --assignment "$OUT/assignment" --out "$OUT/obs")
    printf '%s\t%s\t%s\t%s\t%s\n' "$run" "${dep:-none}" "$a" "${d:-none}" "$p" >> "$REC"
    echo "$run: assignment $a, intensity ${d:-reused}, per-FOV $p (${dep:-no dependency})"
  done;;
fits)
  REC="$OUT/jobs/fits_jobs.tsv"
  [ -z "$REDO" ] && [ -e "$REC" ] && { echo "$REC exists: the fits of $OUT were already submitted" >&2; exit 1; }
  per_fov_job() {
    [ -e "$OUT/jobs/tables_jobs.tsv" ] || return 0
    awk -F'\t' -v r="$1" 'NR > 1 && $1 == r {print $5}' "$OUT/jobs/tables_jobs.tsv" | tail -1
  }
  for run in $RUNS; do
    selected "$run" || continue
    queued "$(per_fov_job "$run")" || [ -e "$OUT/obs/${run}_per_fov.csv" ] \
      || { echo "$run: no per-FOV table in $OUT/obs and no queued job that writes it" >&2; exit 1; }
  done
  [ -n "$DRY" ] && REC="$(mktemp)"
  [ -s "$REC" ] || printf 'run\twaits_for\tfit_job\n' > "$REC"
  all=""
  for run in $RUNS; do
    selected "$run" || continue
    p=$(per_fov_job "$run")
    dep=""
    queued "$p" && dep="afterok:$p"
    [ -n "$AFTER" ] && dep="${dep:+$dep,}afterok:$AFTER"
    f=$(submit "fit_$run" 01:00:00 8G 2 "$dep" "$HERE/run_python.sbatch" "$HERE/fit_signal_drift.py" \
        --run "$run" --root "$COHORT" --configs "$CFG" --obs_dir "$OUT/obs" --out "$OUT/fits" \
        ${INTERCEPTS:+--intercepts-root "$INTERCEPTS"} \
        $([ -n "$ORDER" ] && [ -e "$ORDER/${run}_fov_order.csv" ] && echo "--fov-order $ORDER/${run}_fov_order.csv"))
    printf '%s\t%s\t%s\n' "$run" "${dep:-none}" "$f" >> "$REC"
    all="$all:$f"
  done
  export FOV_SIGNALS_ROOT="$COHORT" FOV_SIGNALS_BATCH_EFFECT_ROOT="$INTERCEPTS"
  g=$(submit collect 00:30:00 4G 1 "afterok$all" "$HERE/collect_and_plot.sbatch" "$CFG" "$OUT/obs" "$OUT/fits" \
      "$OUT/figures")
  i="none"
  [ -z "$REDO" ] && i=$(submit inventory 00:20:00 8G 2 "${AFTER:+afterok:$AFTER}" "$HERE/run_python.sbatch" \
      "$HERE/inventory.py" --root "$COHORT" --configs "$CFG" ${IMAGES:+--images "$IMAGES"} --out "$OUT/inventory")
  printf 'collect\tafterok%s\t%s\ninventory\t%s\t%s\n' "$all" "$g" "${AFTER:-none}" "$i" >> "$REC"
  echo "fits: $all; collection and figure: $g; inventory: $i";;
*) echo "unknown stage $STAGE" >&2; exit 2;;
esac
