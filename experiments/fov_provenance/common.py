"""Shared pieces of the FOV provenance experiment: the runs, file lookup and the manifest."""
import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

# Cohort output root when --root is not given: the environment variable BISTRO_OUTPUT_ROOT
# (env.example.sh). None when it is unset; need_root() then stops the script.
ROOT_VARIABLE = "BISTRO_OUTPUT_ROOT"
DEFAULT_ROOT = os.environ.get(ROOT_VARIABLE) or None

# Folder, inside a run folder, with the per-cell metadata of the pseudo-FOV
# assignment (FOV by rasterized cell centroid).
ARCHIVE_DIR = "archive-prefov-2026-09-17"
# Folder, inside a run folder, with the batch-effect outputs on pseudo-FOVs.
PSEUDO_BATCH_DIR = "batch_effectV0"

# The seven slides that have both a pseudo-FOV run and a vendor FOV assignment:
# (run folder, platform, short slide name).
RUNS = [
    ("Xenium-BreastCancer-300-S2", "Xenium", "BreastCancer-300-S2"),
    ("Xenium-Colon-300", "Xenium", "HealthyColon-300"),
    ("Xenium-BreastCancer-5K", "Xenium", "BreastCancer-5K"),
    ("MERFISH-Brain-1K", "MERSCOPE", "Brain-1K"),
    ("MERFISH-ColonCancer-500-P1", "MERSCOPE", "ColonCancer-500"),
    ("MERFISH-LiverCancer-500-P1", "MERSCOPE", "LiverCancer-500"),
    ("MERFISH-LungCancer-500-P1", "MERSCOPE", "LungCancer-500"),
]

# The five Xenium slides whose export carries a tile label per transcript, and
# hence a tile map. The pooled multiple-tile fraction is defined over these five.
TILE_MAP_RUNS = [
    "Xenium-BreastCancer-300-S2",
    "Xenium-BreastCancer-5K",
    "Xenium-CervicalCancer-5K",
    "Xenium-Colon-300",
    "Xenium-OvarianCancer-5K",
]

TILE_LABEL = re.compile(r"^([A-Z]+)([0-9]+)$")
REGION_SUFFIX = r"_\d+$"


def parse_tile_label(name):
    """(row, column) of a Xenium tile label: the letters are the row (A=1, Z=26, AA=27),
    the number is the column. None if the label has another form."""
    m = TILE_LABEL.match(str(name))
    if not m:
        return None
    row = 0
    for ch in m.group(1):
        row = row * 26 + (ord(ch) - ord("A") + 1)
    return row, int(m.group(2))


def tile_lattice(tiles):
    """Pitch and origin of a Xenium tile lattice from the extent of every tile
    (columns row, col, x_min, y_min; one line per tile).

    The pitch is the median step between the left edges of two tiles that are
    neighbours in a tile row (x), and between the top edges of two tiles that are
    neighbours in a tile column (y). Only adjacent tiles are compared, so a tile
    whose transcripts do not reach its edge moves two steps and not the median.
    The origin is the median left edge of the first tile column and the median
    top edge of the first tile row."""
    import numpy as np

    def steps(value, axis):
        grid = tiles.pivot(index="row", columns="col", values=value)
        grid = grid.reindex(index=range(grid.index.min(), grid.index.max() + 1),
                            columns=range(grid.columns.min(), grid.columns.max() + 1))
        d = grid.diff(axis=axis).to_numpy().ravel()
        return d[np.isfinite(d)]

    sx, sy = steps("x_min", 1), steps("y_min", 0)
    x_edge = tiles.groupby("col")["x_min"].median().sort_index()
    y_edge = tiles.groupby("row")["y_min"].median().sort_index()
    return {
        "pitch_x_um": float(np.median(sx)) if len(sx) else float("nan"),
        "pitch_y_um": float(np.median(sy)) if len(sy) else float("nan"),
        "pitch_x_pairs": int(len(sx)), "pitch_y_pairs": int(len(sy)),
        "origin_x_um": float(x_edge.iloc[0]), "origin_y_um": float(y_edge.iloc[0]),
        "first_row": int(y_edge.index[0]), "first_col": int(x_edge.index[0]),
    }


def need_root(value, option="--root"):
    """The root given with an option; stops when neither the option nor BISTRO_OUTPUT_ROOT names one."""
    if not value:
        sys.exit(f"Stopped: give {option} or set {ROOT_VARIABLE} (the cohort output root).")
    return value


def one_file(pattern):
    """The single file matching a glob pattern; an error names what was found."""
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one file for {pattern!r}, found {len(hits)}: {hits}")
    return hits[0]


def metadata_file(run_dir):
    return one_file(os.path.join(run_dir, "norm", "*_metadata.csv"))


def archived_metadata_file(run_dir):
    return one_file(os.path.join(run_dir, ARCHIVE_DIR, "norm", "*_metadata.csv"))


def file_record(path, with_hash=True):
    """Path, size, modification time and SHA-256 of an input, for the manifest."""
    st = os.stat(path)
    rec = {
        "path": os.path.abspath(path),
        "bytes": st.st_size,
        "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
    }
    if with_hash:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        rec["sha256"] = h.hexdigest()
    return rec


def code_version():
    """Commit of the repository that holds this file, and whether it has local changes."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", here, "status", "--porcelain", "--", here],
                                    check=True, capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "uncommitted_changes_in_folder": dirty}
    except Exception as exc:  # the scripts also run from an exported copy
        return {"commit": None, "error": str(exc)}


def write_manifest(out_dir, script, args, inputs, outputs, started, extra=None,
                   name="manifest.json", code=None):
    """Write the manifest of a run. `code` is the code_version() read when the
    script started (a commit made while the job runs must not be recorded as the
    code that ran); `name` lets several runs share an output folder."""
    import numpy
    import pandas
    manifest = {
        "script": os.path.abspath(script),
        "command": " ".join([sys.executable] + sys.argv),
        "arguments": {k: v for k, v in vars(args).items()},
        "code": code if code is not None else code_version(),
        "started": started,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": sys.version.split()[0],
        "packages": {"pandas": pandas.__version__, "numpy": numpy.__version__},
        "random_seed": None,
        "random_seed_note": "no random draw in this script",
        "inputs": inputs,
        "outputs": outputs,
    }
    if extra:
        manifest.update(extra)
    path = os.path.join(out_dir, name)
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    return path
