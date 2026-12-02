#!/bin/bash
# Step 0 of experiments/fov_signals: the DAPI channel archive (DNA.tar.gz) of the six CosMx
# colorectal slides, one file per public Zenodo record ("WTx CosMx SMI data - Napari inputs
# (slide NN)", Crowell et al.; the records are linked from https://zenodo.org/records/15550908).
#
#   sbatch [SLURM options] download_colorectal_dapi.sbatch <output folder>
#
# Writes <output folder>/<slide>/DNA.tar.gz, its md5 and sha256, the member list of the archive
# and the zarr metadata files (.zattrs, .zgroup, .zarray) unpacked under <output folder>/<slide>/meta/.
# Each file is requested once (wget --tries=1, no resume, no loop). A file that is already there
# is never overwritten: the slide is skipped. An interrupted transfer stays on disk as
# DNA.tar.gz.part.<job id> and is reported, not removed.
#
#SBATCH --job-name=fov_signals_dapi_download
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue

set -uo pipefail

OUT="${1:?usage: download_colorectal_dapi.sbatch <output folder>}"
JOB="${SLURM_JOB_ID:-manual$$}"
mkdir -p "$OUT"

LOCK="$OUT/.download.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "Another download holds $LOCK: refusing to run (two transfers would write the same files)."
  exit 1
fi

echo "job $JOB on $(hostname), started $(date '+%Y-%m-%d %H:%M:%S')"
echo "output folder: $OUT"

# slide, Zenodo record
MANIFEST="11 15556499
12 15556609
21 15556207
22 15555405
23 15552301
24 15551924"

dl_one() {
  local slide="$1" rec="$2"
  local dir="$OUT/$slide" url="https://zenodo.org/records/${rec}/files/DNA.tar.gz?download=1"
  local final="$dir/DNA.tar.gz" part="$dir/DNA.tar.gz.part.$JOB" log="$dir/wget_$JOB.log"
  mkdir -p "$dir/meta"
  if [ -e "$final" ]; then
    echo "[$slide] SKIP: $final exists"
    return 0
  fi
  local t0; t0=$(date '+%Y-%m-%d %H:%M:%S')
  wget --tries=1 --timeout=120 --no-verbose --server-response -O "$part" "$url" 2> "$log"
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$slide] WGET-FAIL (exit $rc), partial file left at $part; see $log"
    return 1
  fi
  local remote size
  remote=$(awk 'BEGIN{IGNORECASE=1} /^ *content-length:/{v=$2} END{gsub(/\r/,"",v); print v+0}' "$log")
  size=$(stat -c %s "$part")
  if [ "$remote" -gt 0 ] && [ "$size" != "$remote" ]; then
    echo "[$slide] SIZE-MISMATCH: local $size, Content-Length $remote; partial file left at $part"
    return 1
  fi
  mv -n "$part" "$final"
  local t1; t1=$(date '+%Y-%m-%d %H:%M:%S')
  local md5 sha
  md5=$(md5sum "$final" | awk '{print $1}')
  sha=$(sha256sum "$final" | awk '{print $1}')
  # The member list reads the whole gzip stream, so it is also the integrity check of the archive.
  if ! tar -tzvf "$final" > "$dir/DNA_members.txt" 2> "$dir/tar_list_$JOB.err"; then
    echo "[$slide] BAD-ARCHIVE: tar could not list $final; see $dir/tar_list_$JOB.err"
    return 1
  fi
  local n_members; n_members=$(wc -l < "$dir/DNA_members.txt")
  tar -xzf "$final" -C "$dir/meta" --wildcards '*.zattrs' '*.zgroup' '*.zarray' \
      2> "$dir/tar_meta_$JOB.err" || echo "[$slide] note: metadata extraction returned non-zero; see $dir/tar_meta_$JOB.err"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$slide" "$rec" "$url" "$size" "$remote" \
      "$md5" "$sha" "$n_members" "$t0" "$t1" > "$dir/checksum_$JOB.tsv"
  echo "[$slide] OK: $size bytes, md5 $md5, $n_members archive members"
  return 0
}

pids=()
while read -r slide rec; do
  [ -z "$slide" ] && continue
  dl_one "$slide" "$rec" &
  pids+=("$!")
done <<< "$MANIFEST"

FAIL=0
for p in "${pids[@]}"; do
  wait "$p" || FAIL=$((FAIL+1))
done

SUMMARY="$OUT/checksums_$JOB.tsv"
printf 'slide\tzenodo_record\turl\tbytes\tcontent_length\tmd5\tsha256\tn_archive_members\tstarted\tfinished\n' > "$SUMMARY"
cat "$OUT"/*/checksum_"$JOB".tsv >> "$SUMMARY" 2>/dev/null
echo
cat "$SUMMARY"
echo
echo "finished $(date '+%Y-%m-%d %H:%M:%S'); slides that failed: $FAIL"
exit $FAIL
