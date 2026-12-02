#!/bin/bash
# Launch the runs of the computational cost experiment through a site launcher, as throttled
# chains of SLURM jobs. Nothing runs detached: every driver and every cleanup is a SLURM job,
# and the chains are built with --dependency=afterany.
#
#   launch_grid.sh --repo <frozen BISTRO checkout> --launcher <launcher script> [--root <experiment root>]
#                  [--grid <grid.csv>] [--logs <folder>] [--dry-run | --submit]
#                  [--only diagnose|full] [--lanes-diagnose 8] [--lanes-full 4]
#                  [--a-after-b] [--after-ok <jobid>] [--cleanup --prune-models (default) | --no-cleanup]
#
# The launcher is the script of the site that submits one Nextflow driver job of BISTRO; it is
# not part of this repository. It is called as
#   <launcher> [--dry-run] --repo <checkout> --profile <profile> --name <job name>
#              [--dependency <sbatch dependency>] --time <time limit> <config>
# and the last number of its output is read as the SLURM job id of the driver. It is given with
# --launcher or in the environment variable CC_LAUNCHER.
#
# --root is the experiment root (default: CC_ROOT, else <BISTRO_OUTPUT_ROOT>/compute_cost);
# --logs the folder of the logs of the cleanup jobs (default: <root>/launch/slurm_logs). The
# cleanup jobs take account, partition and QOS from SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS.
#
# Plan (grid.csv, written by make_grid.py): the runs of each profile are listed in waves of
# L runs balanced by estimated peak disk. Lane j of a profile runs its j-th run of every
# wave in sequence: driver (the pipeline), then its cleanup job (afterany the driver), then
# the next driver (afterany the cleanup), so that at most L drivers of that profile are
# alive at once (8 for diagnose and 4 for full in the default plan) and a run's work
# directory and normalized matrices are gone before the lane starts its next run. The
# diagnose lanes are submitted first; the full lanes are submitted next and run alongside
# them, unless --a-after-b makes every full lane wait for the end of all diagnose lanes.
#
# Without --submit the script only prints the plan (the default is a dry run; --dry-run is
# accepted too). Every submission is appended to <root>/launch/submitted.tsv.
#
# Relaunch plan: --grid <grid_relaunch.csv> takes the plan that make_grid.py --job-states
# writes for the runs whose driver failed or was cancelled. Unless --lanes-diagnose or
# --lanes-full is given, the number of lanes of each profile is read from the plan itself
# (the largest lane number plus one), so a relaunch plan made with 4 and 2 lanes is launched
# with 4 and 2 lanes. Before anything is submitted, every run of the plan is checked against
# the queue: a run whose driver (nf_cc_<profile>_<run id>) is pending or running is never
# submitted twice; the script stops with exit code 3.
# --after-ok <jobid>: the first driver of every lane also waits for that SLURM job to end
# with exit code 0 (afterok), so a batch can be chained on a gate run; if the gate fails,
# the chained drivers stay pending as DependencyNeverSatisfied and have to be cancelled by
# hand.
#
# Cleanup: the default is a cleanup job with --prune-models after every driver (--cleanup
# and --prune-models are accepted and change nothing), and --no-cleanup opts out: each lane
# then chains its drivers directly, nothing deletes files, the record carries "none" as the
# cleanup job id, and cleanup_run.sh stays available as a tool to run by hand.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${CC_ROOT:-${BISTRO_OUTPUT_ROOT:+$BISTRO_OUTPUT_ROOT/compute_cost}}"
LAUNCHER="${CC_LAUNCHER:-}"
SLURM_LOGS=""
CLEANUP_SCRIPT="${HERE}/cleanup_run.sh"
REPO=""; GRID=""; MODE="dry"; ONLY=""; LANES_B=""; LANES_A=""; A_AFTER_B=0; PRUNE=1; CLEANUP=1; AFTER_OK=""

while [ $# -gt 0 ]; do
    case "$1" in
        --repo) REPO="$2"; shift 2 ;;
        --grid) GRID="$2"; shift 2 ;;
        --root) ROOT="$2"; shift 2 ;;
        --launcher) LAUNCHER="$2"; shift 2 ;;
        --logs) SLURM_LOGS="$2"; shift 2 ;;
        --dry-run) MODE="dry"; shift ;;
        --submit) MODE="submit"; shift ;;
        --only) ONLY="$2"; shift 2 ;;
        --lanes-diagnose) LANES_B="$2"; shift 2 ;;
        --lanes-full) LANES_A="$2"; shift 2 ;;
        --a-after-b) A_AFTER_B=1; shift ;;
        --after-ok) AFTER_OK="$2"; shift 2 ;;
        --prune-models) PRUNE=1; shift ;;
        --no-cleanup) CLEANUP=0; PRUNE=0; shift ;;
        --cleanup) CLEANUP=1; shift ;;
        -h|--help) sed -n '2,49p' "$0"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
[ "$CLEANUP" = "1" ] || [ "$PRUNE" = "0" ] || { echo "--prune-models makes no sense with --no-cleanup" >&2; exit 2; }
[ -n "$REPO" ] || { echo "--repo <frozen checkout> is required" >&2; exit 2; }
[ -f "$REPO/run_BISTRO.nf" ] || { echo "no run_BISTRO.nf under $REPO" >&2; exit 2; }
[ -n "$ROOT" ] || { echo "--root <experiment root> is required (or CC_ROOT, or BISTRO_OUTPUT_ROOT)" >&2; exit 2; }
[ -n "$LAUNCHER" ] || { echo "--launcher <launcher script> is required (or CC_LAUNCHER)" >&2; exit 2; }
[ -x "$LAUNCHER" ] || { echo "launcher $LAUNCHER is not executable" >&2; exit 2; }
SLURM_LOGS="${SLURM_LOGS:-$ROOT/launch/slurm_logs}"
[ -f "$CLEANUP_SCRIPT" ] || { echo "no cleanup_run.sh beside this script" >&2; exit 2; }
GRID="${GRID:-$ROOT/configs/grid.csv}"
[ -f "$GRID" ] || { echo "no plan at $GRID (run make_grid.py first)" >&2; exit 2; }
command -v sbatch >/dev/null || { echo "sbatch not found" >&2; exit 2; }

# ---- read the plan (comma separated, no commas inside fields: make_grid.py enforces it) ----
header="$(head -1 "$GRID")"
col() { echo "$header" | tr ',' '\n' | grep -n -x "$1" | cut -d: -f1; }
c_profile=$(col profile); c_run=$(col run_id); c_level=$(col level); c_genes=$(col genes_panel)
c_lane=$(col lane); [ -n "$c_lane" ] || { echo "grid.csv has no lane column (rerun make_grid.py)" >&2; exit 2; }
c_seed=$(col seed); c_launch=$(col launch); c_zarr=$(col zarr); c_config=$(col config)
c_runjson=$(col run_json); c_rundir=$(col run_dir); c_prov=$(col provenance)
c_disk=$(col est_disk_peak_gb); c_kept=$(col est_kept_models_gb); c_cpu=$(col est_cpu_h)
for v in c_profile c_run c_level c_genes c_seed c_launch c_zarr c_config c_runjson c_rundir c_prov c_disk c_kept c_cpu; do
    [ -n "${!v}" ] || { echo "grid.csv lacks the column for $v" >&2; exit 2; }
done
# Lanes: from the plan (largest lane number plus one among the launch = yes runs of the
# profile) unless given on the command line; 0 when the profile has no run to launch.
lanes_in_plan() {
    tail -n +2 "$GRID" | awk -F',' -v p="$1" -v cp="$c_profile" -v cl="$c_launch" -v cn="$c_lane" \
        '$cp == p && $cl == "yes" && $cn != "" { if ($cn + 0 > m) m = $cn + 0; n = 1 } END { if (n) print m + 1; else print 0 }'
}
[ -n "$LANES_B" ] || LANES_B="$(lanes_in_plan diagnose)"
[ -n "$LANES_A" ] || LANES_A="$(lanes_in_plan full)"

# Guard: a run whose driver is already pending or running is never submitted twice.
if [ "$MODE" = "submit" ]; then
    live=""
    while IFS=',' read -r -a f; do
        [ "${f[$((c_launch-1))]}" = "yes" ] || continue
        prof="${f[$((c_profile-1))]}"
        [ -z "$ONLY" ] || [ "$prof" = "$ONLY" ] || continue
        # the driver, and the cleanup job of an earlier attempt: a stale cleanup job that
        # runs after the new driver has started would delete the new attempt's work directory
        for name in "nf_cc_${prof}_${f[$((c_run-1))]}" "clean_cc_${prof}_${f[$((c_run-1))]}"; do
            found="$(squeue -u "$USER" -h -n "$name" -o '%i %T' 2>/dev/null | tr '\n' ' ')"
            [ -z "$found" ] || live="${live}  ${name}: ${found}\n"
        done
    done < <(tail -n +2 "$GRID")
    if [ -n "$live" ]; then
        printf 'refusing to submit: these runs of the plan still have a driver or a cleanup job in the queue\n%b' "$live" >&2
        exit 3
    fi
fi

LOG_DIR="$ROOT/launch"
RECORD="$LOG_DIR/submitted.tsv"
STAMP="$(date '+%Y-%m-%d_%H%M%S')"
if [ "$MODE" = "submit" ]; then
    mkdir -p "$LOG_DIR" "$SLURM_LOGS"
    [ -f "$RECORD" ] || printf 'submitted_at\tprofile\trun_id\tlane\tposition\tdriver_jobid\tcleanup_jobid\tdependency\tconfig\trun_dir\tprune_models\trepo\n' > "$RECORD"
    # The checkout each driver ran is recorded in the last column, repo. A record without
    # that column gets it appended to its header; the rows already there leave it empty.
    head -1 "$RECORD" | grep -q $'\trepo$' || sed -i '1s/$/\trepo/' "$RECORD"
fi

echo "============================================================================"
echo " BISTRO computational cost experiment: launch plan ($MODE)"
echo "   repo      : $REPO"
echo "   plan      : $GRID"
echo "   launcher  : $LAUNCHER"
echo "   lanes     : diagnose $LANES_B, full $LANES_A (from the plan unless --lanes-* is given)$( [ "$A_AFTER_B" = "1" ] && echo ' (full lanes wait for every diagnose lane)' )"
if [ "$CLEANUP" = "1" ]; then
    echo "   cleanup   : work/ and norm/*.csv after every run$( [ "$PRUNE" = "1" ] && echo '; batch-effect model pickles pruned' || echo '; batch-effect model pickles kept (pass --prune-models to drop them)')"
else
    echo "   cleanup   : none (--no-cleanup): every output is kept; each lane chains its drivers directly"
fi
echo "============================================================================"

last_cleanup_b=""        # colon-joined cleanup ids that end the diagnose lanes
total_kept=0

# Driver time limit per run: a QOS may cap the running CPU-minutes per user, and a 2-day driver
# reserves 2,880 of them; short limits on short runs let more drivers run at once.
time_limit() {   # $1 estimated CPU h, $2 level (FOVs), $3 profile
    local cpu="$1" lvl="$2" prof="$3"
    if [ "$prof" = "diagnose" ] && { [ "$lvl" = "392" ] || [ "$lvl" = "196" ]; }; then echo "2-00:00:00"; return; fi
    awk -v c="$cpu" 'BEGIN{ if (c < 60) print "12:00:00"; else if (c < 200) print "1-00:00:00"; else print "2-00:00:00" }'
}
submit_profile() {
    local profile="$1" lanes="$2" head_dep="$3"
    local -a run_ids levels genes seeds zarrs configs runjsons rundirs provs disks kepts cpus lanecol
    local n=0
    while IFS=',' read -r -a f; do
        [ "${f[$((c_profile-1))]}" = "$profile" ] || continue
        [ "${f[$((c_launch-1))]}" = "yes" ] || continue
        run_ids[$n]="${f[$((c_run-1))]}"; levels[$n]="${f[$((c_level-1))]}"; genes[$n]="${f[$((c_genes-1))]}"
        seeds[$n]="${f[$((c_seed-1))]}"; zarrs[$n]="${f[$((c_zarr-1))]}"; configs[$n]="${f[$((c_config-1))]}"
        runjsons[$n]="${f[$((c_runjson-1))]}"; rundirs[$n]="${f[$((c_rundir-1))]}"; provs[$n]="${f[$((c_prov-1))]}"
        disks[$n]="${f[$((c_disk-1))]}"; kepts[$n]="${f[$((c_kept-1))]}"; cpus[$n]="${f[$((c_cpu-1))]}"; lanecol[$n]="${f[$((c_lane-1))]}"
        n=$((n+1))
    done < <(tail -n +2 "$GRID")
    echo ""
    echo "---- profile $profile: $n runs, $lanes lanes ----"
    local lane pos i
    local -a lane_last
    for ((lane=0; lane<lanes; lane++)); do
        local prev="$head_dep"
        pos=0
        echo "lane $lane:"
        for ((i=0; i<n; i++)); do
            [ "${lanecol[$i]}" = "$lane" ] || continue
            local rid="${run_ids[$i]}" cfg="${configs[$i]}" rdir="${rundirs[$i]}"
            local name="nf_cc_${profile}_${rid}"
            local dep=""
            [ -n "$prev" ] && dep="afterany:${prev}"
            if [ "$pos" = "0" ] && [ -n "$AFTER_OK" ]; then dep="${dep:+${dep},}afterok:${AFTER_OK}"; fi
            printf '  %2d. %-24s %3s FOVs %5s genes seed %s  est. %7s CPU h, peak disk %6s GB, kept pickles %6s GB%s\n' \
                "$pos" "$rid" "${levels[$i]}" "${genes[$i]}" "${seeds[$i]}" "${cpus[$i]}" "${disks[$i]}" "${kepts[$i]}" \
                "$( [ -n "$dep" ] && echo "  depends ${dep}" )"
            total_kept=$(awk -v a="$total_kept" -v b="${kepts[$i]}" 'BEGIN{print a+b}')
            [ -f "$cfg" ] || { echo "     missing config $cfg" >&2; exit 2; }
            if [ "$MODE" = "submit" ]; then
                [ -d "${zarrs[$i]}" ] || { echo "     missing input store ${zarrs[$i]} (run make_subsamples.sbatch first)" >&2; exit 2; }
                mkdir -p "$rdir"
                cp "$cfg" "$rdir/run.config"
                [ -f "${runjsons[$i]}" ] && cp "${runjsons[$i]}" "$rdir/run.json"
                [ -f "${provs[$i]}" ] && cp "${provs[$i]}" "$rdir/provenance.json"
                local out drv
                local tl; tl="$(time_limit "${cpus[$i]}" "${levels[$i]}" "$profile")"
                out="$("$LAUNCHER" --repo "$REPO" --profile "$profile" --name "$name" ${dep:+--dependency "$dep"} --time "$tl" "$cfg")"
                echo "     $out"
                drv="$(echo "$out" | grep -o '[0-9]\+$' | tail -1)"
                [ -n "$drv" ] || { echo "     could not read the driver job id from the launcher output" >&2; exit 2; }
                local cln="none"
                if [ "$CLEANUP" = "1" ]; then
                    cln="$(sbatch --parsable --dependency="afterany:${drv}" --job-name="clean_cc_${profile}_${rid}" \
                            --output="${SLURM_LOGS}/clean_cc_${profile}_${rid}_%j.out" --error="${SLURM_LOGS}/clean_cc_${profile}_${rid}_%j.err" \
                            "$CLEANUP_SCRIPT" $( [ "$PRUNE" = "1" ] && echo --prune-models ) "$rdir")"
                    echo "     cleanup clean_cc_${profile}_${rid} as job ${cln} (afterany:${drv})"
                    prev="$cln"
                else
                    prev="$drv"
                fi
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$profile" "$rid" "$lane" "$pos" \
                    "$drv" "$cln" "${dep:-none}" "$cfg" "$rdir" "$PRUNE" "$REPO" >> "$RECORD"
            else
                local sym_d="<D:${profile}:${lane}:${pos}>" sym_c="<C:${profile}:${lane}:${pos}>"
                local tl; tl="$(time_limit "${cpus[$i]}" "${levels[$i]}" "$profile")"
                echo "     $("$LAUNCHER" --dry-run --repo "$REPO" --profile "$profile" --name "$name" ${dep:+--dependency "$dep"} --time "$tl" "$cfg" | head -1) -> job $sym_d (time limit $tl)"
                echo "       launcher: $LAUNCHER --repo $REPO --profile $profile --name $name${dep:+ --dependency $dep} \"$cfg\""
                if [ "$CLEANUP" = "1" ]; then
                    echo "       cleanup : sbatch --dependency=afterany:$sym_d --job-name=clean_cc_${profile}_${rid} $CLEANUP_SCRIPT$( [ "$PRUNE" = "1" ] && echo ' --prune-models' ) \"$rdir\" -> job $sym_c"
                    prev="$sym_c"
                else
                    prev="$sym_d"
                fi
            fi
            pos=$((pos+1))
        done
        lane_last[$lane]="$prev"
    done
    LANE_ENDS=""
    for ((lane=0; lane<lanes; lane++)); do
        [ -n "${lane_last[$lane]:-}" ] && [ "${lane_last[$lane]}" != "$head_dep" ] && LANE_ENDS="${LANE_ENDS}${LANE_ENDS:+:}${lane_last[$lane]}"
    done
}

LANE_ENDS=""
if [ "$ONLY" != "full" ]; then
    submit_profile diagnose "$LANES_B" ""
    last_cleanup_b="$LANE_ENDS"
fi
if [ "$ONLY" != "diagnose" ]; then
    head=""
    [ "$A_AFTER_B" = "1" ] && [ -n "$last_cleanup_b" ] && head="$last_cleanup_b"
    submit_profile full "$LANES_A" "$head"
fi
echo ""
echo "estimated batch-effect pickles kept by the cleanup: ${total_kept} GB$( [ "$PRUNE" = "1" ] && echo ' (pruned: --prune-models)' || echo ' (kept; --prune-models drops them)')"
if [ "$MODE" = "submit" ]; then
    echo "submissions recorded in $RECORD"
else
    echo "dry run: nothing submitted (pass --submit to launch)"
fi
