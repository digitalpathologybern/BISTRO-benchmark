#!/bin/bash
#SBATCH --job-name=bistro-subsample
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
# One SLURM job that writes every subsampled input store of the computational cost
# experiment (62 stores: 8 levels x 4 panels x 2 seeds minus the two 392-FOV all-genes
# points, which use the original store) with subsample_zarr.py, validates each one with the
# pipeline's loader and writes the manifest. The source table is read once into memory
# (about 5 GB for the sparse counts); the peak is well under the 96 GB requested.
#
#   sbatch --output=<logs>/bistro-subsample_%j.out --error=<logs>/bistro-subsample_%j.err \
#       --export=ALL,BISTRO_CHECKOUT=<checkout>,BISTRO_OUTPUT_ROOT=<cohort output root>,BISTRO_DATA_ROOT=<data root> \
#       make_subsamples.sbatch
#
# Account, partition and QOS are site settings: add --account, --partition and --qos to the sbatch
# command or set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS.
#
# Regenerating a subset:
#
#   sbatch --job-name=bistro-subsample-subset --time=04:00:00 \
#       --output=<logs>/bistro-subsample-subset_%j.out --error=<logs>/bistro-subsample-subset_%j.err \
#       --export=ALL,CC_ONLY=<file with one run id per line>,CC_CHECK=fov3_gall_s1,BISTRO_CHECKOUT=<checkout>,... \
#       make_subsamples.sbatch
#
# Environment:
#   BISTRO_CHECKOUT  a checkout of the BISTRO repository (default: BISTRO_DIR); its loader validates the stores.
#   CC_ROOT          the experiment root (default: <BISTRO_OUTPUT_ROOT>/compute_cost).
#   CC_SRC           the source zarr (default: <BISTRO_DATA_ROOT>/CosMx-Colon-18k/12/Colon_12_filtered.zarr).
#   CC_GEOJSON       its tissue annotation (default: under the same slide folder of BISTRO_DATA_ROOT).
#   CC_REFERENCE     the InSituType RData (default: <BISTRO_DATA_ROOT>/References_single_cell/ColonCRC.RData).
#   CC_PIXEL_SIZE    pixel size in micrometres (default 0.12).
#   CC_CODE          the folder that holds subsample_zarr.py (default: the folder of this script).
#   BISTRO_PYTHON    the interpreter of the pipeline's Python environment (default: python on PATH).
#   BISTRO_R_MODULES environment modules that provide R, separated by spaces (default: none, Rscript on PATH).
# and for a subset:
#   CC_ONLY        file with one run id per line: only these stores and provenance files are
#                  written, in place; the manifest rows of every other point are carried over.
#   CC_LIVE_GUARD  1 (default): a run id of CC_ONLY whose driver (nf_cc_diagnose_<id> or
#                  nf_cc_full_<id>) is in the queue is skipped, because the pipeline reads
#                  the store in several tasks; the skipped ids are listed and the job ends
#                  with exit code 3 once the other stores are written. 0 disables the guard.
#   CC_CHECK       comma list of run ids: before any store is written in place, each is
#                  regenerated into <root>/inputs_check/ and compared byte by byte with the
#                  store in place (diff -r); a difference aborts the job (exit 4) because the
#                  draws would then differ from the stores that are not regenerated.
#   CC_QC_TABLE    CSV with the QC counts of every point (default <root>/inputs/qc_<job>.csv).
# Every run also passes --check-existing: the recomputed draw of every point (start rank, FOV
# ids, gene names) must match the provenance file on disk, otherwise nothing is written.
set -uo pipefail

# SLURM runs a copy of this script from its spool directory, so BASH_SOURCE does not point
# at the repository under a job: the folder of subsample_zarr.py is taken from the path
# given to sbatch (the Command field of scontrol), and from BASH_SOURCE when run directly.
locate_code() {
    if [ -n "${CC_CODE:-}" ]; then echo "$CC_CODE"; return; fi
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        local cmd wd
        # Command and WorkDir each sit on their own line of the multi-line output; the
        # whole remainder of the line is the value (a path may contain spaces).
        cmd="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^[[:space:]]*Command=//p' | head -1)"
        wd="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^[[:space:]]*WorkDir=//p' | head -1)"
        if [ -n "$cmd" ]; then
            case "$cmd" in /*) ;; *) cmd="$wd/$cmd" ;; esac
            if [ -f "$cmd" ]; then echo "$(cd "$(dirname "$cmd")" && pwd)"; return; fi
        fi
    fi
    echo "$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
}
REPO="$(locate_code)"
[ -f "$REPO/subsample_zarr.py" ] || { echo "subsample_zarr.py not found under $REPO (set CC_CODE=<folder of the script>)" >&2; exit 2; }
CHECKOUT="${BISTRO_CHECKOUT:-${BISTRO_DIR:-}}"
[ -n "$CHECKOUT" ] || { echo "set BISTRO_CHECKOUT (or BISTRO_DIR) to a checkout of the BISTRO repository" >&2; exit 2; }
if [ -z "${CC_ROOT:-}" ] && [ -z "${BISTRO_OUTPUT_ROOT:-}" ]; then
    echo "set CC_ROOT (the experiment root) or BISTRO_OUTPUT_ROOT" >&2; exit 2
fi
if [ -z "${BISTRO_DATA_ROOT:-}" ] && { [ -z "${CC_SRC:-}" ] || [ -z "${CC_GEOJSON:-}" ]; }; then
    echo "set BISTRO_DATA_ROOT, or CC_SRC and CC_GEOJSON" >&2; exit 2
fi
ROOT="${CC_ROOT:-${BISTRO_OUTPUT_ROOT:-}/compute_cost}"
SLIDE="${BISTRO_DATA_ROOT:-}/CosMx-Colon-18k/12"
SRC="${CC_SRC:-$SLIDE/Colon_12_filtered.zarr}"
GEOJSON="${CC_GEOJSON:-$SLIDE/shapes/shapes/120/tissue_annotations.geojson}"
PIXEL="${CC_PIXEL_SIZE:-0.12}"
REFERENCE="${CC_REFERENCE:-${BISTRO_DATA_ROOT:-}/References_single_cell/ColonCRC.RData}"
PY="${BISTRO_PYTHON:-python}"
OUT="$ROOT/inputs"
ONLY_FILE="${CC_ONLY:-}"
CHECK_IDS="${CC_CHECK:-}"
GUARD="${CC_LIVE_GUARD:-1}"
QC_TABLE="${CC_QC_TABLE:-$OUT/qc_${SLURM_JOB_ID:-local}.csv}"

echo "bistro-subsample: job ${SLURM_JOB_ID:-none} on $(hostname), $(date '+%Y-%m-%d %H:%M:%S')"
echo "  script   : $REPO/subsample_zarr.py (commit $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "  checkout : $CHECKOUT"
echo "  source   : $SRC"
echo "  geojson  : $GEOJSON (pixel size $PIXEL um)"
echo "  output   : $OUT"
[ -n "$ONLY_FILE" ] && echo "  only     : $ONLY_FILE (live-driver guard: $GUARD)"
[ -n "$CHECK_IDS" ] && echo "  check    : $CHECK_IDS (byte identity before writing)"
echo "  QC table : $QC_TABLE"
mkdir -p "$OUT"
df -h "$ROOT" | tail -1 | awk '{print "  free     : " $4 " of " $2 " (" $5 " used)"}'

# 1. Gene names of the InSituType reference, written by R. The overlap of every panel with
#    them goes into the provenance; if R fails the overlap is skipped and the subsampling
#    continues. An existing list is reused.
REF_GENES="$OUT/reference_genes.txt"
if [ -f "$REFERENCE" ] && [ ! -s "$REF_GENES" ]; then
    ( for m in ${BISTRO_R_MODULES:-}; do module load "$m" 2>/dev/null; done
      Rscript -e 'args <- commandArgs(TRUE); e <- new.env(); objs <- load(args[1], envir = e)
                  for (o in objs) { x <- get(o, envir = e)
                    if (!is.null(rownames(x))) { writeLines(rownames(x), args[2]); cat("reference genes:", length(rownames(x)), "from object", o, "\n"); break } }' \
              "$REFERENCE" "$REF_GENES" ) || { echo "  reference gene extraction failed; overlap skipped"; rm -f "$REF_GENES"; }
fi

# 2. The Python environment of the pipeline: the interpreter is BISTRO_PYTHON.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export BLOSC_NTHREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$OUT" || exit 1
BASE=(--zarr "$SRC" --geojson "$GEOJSON" --pixel-size "$PIXEL" --checkout "$CHECKOUT"
      --panels 300,1000,5000,all --seeds 1,2 --min-coverage 0.5
      --threads "${SLURM_CPUS_PER_TASK:-8}")
[ -s "$REF_GENES" ] && BASE+=(--reference-genes "$REF_GENES")

# 3. Subset mode: the run ids to regenerate, minus those whose driver is in the queue.
SKIPPED=""
ONLY_EFFECTIVE=""
if [ -n "$ONLY_FILE" ]; then
    [ -f "$ONLY_FILE" ] || { echo "CC_ONLY file $ONLY_FILE not found" >&2; exit 2; }
    ONLY_EFFECTIVE="$OUT/regenerate_${SLURM_JOB_ID:-local}.txt"
    : > "$ONLY_EFFECTIVE"
    n_only=0
    while IFS= read -r rid || [ -n "$rid" ]; do
        rid="${rid%%#*}"; rid="$(echo "$rid" | tr -d '[:space:]')"
        [ -n "$rid" ] || continue
        live=""
        if [ "$GUARD" = "1" ]; then
            live="$(squeue -u "$USER" -h -o '%i %j %T' 2>/dev/null | awk -v a="nf_cc_diagnose_$rid" -v b="nf_cc_full_$rid" '$2 == a || $2 == b {printf "%s %s (%s) ", $1, $2, $3}')"
        fi
        if [ -n "$live" ]; then
            echo "  SKIPPED $rid: its driver is in the queue: $live"
            SKIPPED="$SKIPPED $rid"
        else
            echo "$rid" >> "$ONLY_EFFECTIVE"
            n_only=$((n_only + 1))
        fi
    done < "$ONLY_FILE"
    echo "  regenerating $n_only store(s) of $(grep -cv '^[[:space:]]*\(#\|$\)' "$ONLY_FILE") listed; skipped:${SKIPPED:- none}"
    if [ "$n_only" -eq 0 ]; then
        echo "nothing to regenerate (every listed store has a live driver); exit 3"
        exit 3
    fi
fi

# 4. Byte-identity check: the named stores are regenerated beside the inputs and compared
#    with the stores in place before anything is written in place.
if [ -n "$CHECK_IDS" ]; then
    CHECK_DIR="$ROOT/inputs_check"
    rm -rf "$CHECK_DIR"; mkdir -p "$CHECK_DIR"
    echo "=== byte-identity check of $CHECK_IDS into $CHECK_DIR ($(date '+%H:%M:%S')) ==="
    "$PY" -I "$REPO/subsample_zarr.py" "${BASE[@]}" --out-dir "$CHECK_DIR" --manifest "$CHECK_DIR/subsamples.csv" \
        --only "$CHECK_IDS" --check-existing --check-existing-dir "$OUT" --overwrite
    rc=$?
    [ $rc -eq 0 ] || { echo "the check run failed (exit $rc); nothing written in place; exit 4"; exit 4; }
    for rid in ${CHECK_IDS//,/ }; do
        if diff -r "$OUT/$rid.zarr" "$CHECK_DIR/$rid.zarr" >/dev/null 2>&1; then
            echo "  byte-identical: $rid.zarr ($(find "$CHECK_DIR/$rid.zarr" -type f | wc -l) files)"
        else
            echo "  DIFFERENT: $rid.zarr is not reproduced byte for byte; nothing written in place; exit 4"
            diff -rq "$OUT/$rid.zarr" "$CHECK_DIR/$rid.zarr" | head -20
            exit 4
        fi
    done
    rm -rf "$CHECK_DIR"
fi

# 5. The stores.
echo "=== subsampling ($(date '+%H:%M:%S')) ==="
ARGS=("${BASE[@]}" --out-dir "$OUT" --manifest "$OUT/subsamples.csv" --overwrite --check-existing --qc-table "$QC_TABLE")
[ -n "$ONLY_EFFECTIVE" ] && ARGS+=(--only-file "$ONLY_EFFECTIVE")
"$PY" -I "$REPO/subsample_zarr.py" "${ARGS[@]}"
rc=$?
echo "subsample_zarr.py exit code $rc"
echo "  stores   : $(ls -d "$OUT"/*.zarr 2>/dev/null | wc -l)"
echo "  on disk  : $(du -sh "$OUT" 2>/dev/null | cut -f1)"
df -h "$ROOT" | tail -1 | awk '{print "  free     : " $4 " of " $2 " (" $5 " used)"}'
if [ -n "$SKIPPED" ]; then
    echo "  skipped (driver in the queue, store NOT regenerated):$SKIPPED"
    echo "  rerun this job with CC_ONLY listing them once their drivers are cancelled or finished"
    [ $rc -eq 0 ] && rc=3
fi
echo "finished $(date '+%Y-%m-%d %H:%M:%S')"
exit $rc
