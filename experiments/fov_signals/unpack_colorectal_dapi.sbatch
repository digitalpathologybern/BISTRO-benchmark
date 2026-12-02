#!/bin/bash
# After download_colorectal_dapi.sbatch: checks each DNA.tar.gz against the MD5 the server sent with the
# file (the oc-checksum header kept in the wget log) and unpacks, per slide, the zarr metadata and one
# resolution level of the DAPI pyramid into <folder>/<slide>/DNA/ (the level cell_intensity.py reads).
#
#   sbatch [SLURM options] unpack_colorectal_dapi.sbatch <folder of the archives> [level, default 3]
#
# Nothing is downloaded and no archive is changed. A level already unpacked is left as it is. Every chunk
# of the unpacked level is then decompressed (its own checksum) and counted against the member list of
# the archive (verify_zarr_level.py; needs FOV_SIGNALS_PYTHON and FOV_SIGNALS_CODE in the environment).
#
#SBATCH --job-name=fov_signals_dapi_unpack
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -uo pipefail
OUT="${1:?usage: unpack_colorectal_dapi.sbatch <folder of the archives> [level]}"
LEVEL="${2:-3}"
PY="${FOV_SIGNALS_PYTHON:-python}"
HERE="${FOV_SIGNALS_CODE:?set FOV_SIGNALS_CODE to the experiments/fov_signals folder}"
FAIL=0
one() {
  local slide="$1" dir="$OUT/$1" arch="$OUT/$1/DNA.tar.gz"
  [ -f "$arch" ] || { echo "[$slide] MISSING $arch"; return 1; }
  local log; log=$(ls "$dir"/wget_*.log 2>/dev/null | tail -1)
  local remote_md5 local_md5
  remote_md5=$(awk 'BEGIN{IGNORECASE=1} /oc-checksum: *md5:/{sub(/.*md5:/,""); gsub(/[\r ]/,""); v=$0} END{print tolower(v)}' "$log")
  local_md5=$(md5sum "$arch" | awk '{print $1}')
  # the two checksums are compared as 32 hexadecimal digits (the header may come without leading zeros)
  [ -n "$remote_md5" ] && remote_md5=$(printf '%32s' "$remote_md5" | tr ' ' 0)
  local_md5=$(printf '%32s' "$local_md5" | tr ' ' 0)
  if [ -n "$remote_md5" ] && [ "$remote_md5" != "$local_md5" ]; then
    echo "[$slide] MD5-MISMATCH local $local_md5 server $remote_md5"; return 1
  fi
  echo "[$slide] md5 $local_md5 (server: ${remote_md5:-not sent})"
  if [ ! -e "$dir/DNA/$LEVEL/.zarray" ]; then
    # tar may return non-zero after the requested members are out: the chunks are verified one by one below
    tar -xzf "$arch" -C "$dir" DNA/.zattrs DNA/.zgroup "DNA/$LEVEL" 2> "$dir/tar_unpack_${SLURM_JOB_ID:-manual}.err" \
      || echo "[$slide] tar returned non-zero: $(tail -1 "$dir/tar_unpack_${SLURM_JOB_ID:-manual}.err")"
  else
    echo "[$slide] level $LEVEL already unpacked"
  fi
  [ -e "$dir/DNA/$LEVEL/.zarray" ] || { echo "[$slide] UNPACK-FAIL: no DNA/$LEVEL/.zarray"; return 1; }
  "$PY" -I "$HERE/verify_zarr_level.py" "$dir/DNA/$LEVEL" --members "$dir/DNA_members.txt" --prefix "DNA/$LEVEL/" \
    || { echo "[$slide] CHUNK-CHECK-FAIL"; return 1; }
  echo "[$slide] level $LEVEL unpacked and verified"
}
pids=()
for s in 11 12 21 22 23 24; do one "$s" & pids+=("$!"); done
for p in "${pids[@]}"; do wait "$p" || FAIL=$((FAIL+1)); done
echo "finished $(date '+%Y-%m-%d %H:%M:%S'); slides that failed: $FAIL"
exit $FAIL
