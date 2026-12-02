"""Shared helpers of experiments/fov_signals: the run list, the per-run inputs and small utilities.

Every script of this folder takes --root (the cohort output root, one folder per run; default: the
environment variable BISTRO_OUTPUT_ROOT of env.example.sh) and --out.
The vendor files of a run (images, cell shapes, transcript tables) are located from the folder of the
run's standardized store, which is the zarrFile of the run's pipeline config, so no data root is
written here.
"""
import glob
import json
import os
import re
import resource
import subprocess
import sys
import time

DEFAULT_ROOT = os.environ.get("BISTRO_OUTPUT_ROOT") or None

# Vendor files of each run, relative to the folder that holds the run's standardized store.
# reader: which reader of cell_intensity.py applies; outs: the Xenium output bundle; tx: one transcript
# table of the slide; tx_fov: pattern of the per-FOV transcript tables.
FOV_TX = "FOV*/*__complete_code_cell_target_call_coord.csv"
SOURCES = {
    "CosMx-Colon-18k-11": dict(reader="cosmx_record", slide="11"),
    "CosMx-Colon-18k-12": dict(reader="cosmx_record", slide="12"),
    "CosMx-Colon-18k-21": dict(reader="cosmx_record", slide="21"),
    "CosMx-Colon-18k-22": dict(reader="cosmx_record", slide="22"),
    "CosMx-Colon-18k-23": dict(reader="cosmx_record", slide="23"),
    "CosMx-Colon-18k-24": dict(reader="cosmx_record", slide="24"),
    "CosMx-LiverCancer-1k": dict(reader="cosmx_store", tx_fov="AnalysisResults/*/" + FOV_TX),
    "CosMx-LiverNormal-1k": dict(reader="cosmx_store", tx_fov="AnalysisResults/*/" + FOV_TX),
    "CosMx-NormalPancreas-18k": dict(reader="cosmx_store", tx="Pancreas_tx_file.csv"),
    "CosMx-PrefrontalCortex-6k": dict(reader="cosmx_store", tx_fov="*/" + FOV_TX),
    "MERFISH-Brain-1K": dict(reader="merscope", polygons="cell_boundaries.parquet"),
    "MERFISH-ColonCancer-500-P1": dict(reader="merscope"),
    "MERFISH-LiverCancer-500-P1": dict(reader="merscope"),
    "MERFISH-LungCancer-500-P1": dict(reader="merscope"),
    "Xenium-BreastCancer-300-S1R1": dict(reader="xenium", outs="outs"),
    "Xenium-BreastCancer-300-S1R2": dict(reader="xenium", outs="outs"),
    "Xenium-BreastCancer-300-S2": dict(reader="xenium", outs="outs"),
    "Xenium-BreastCancer-5K": dict(reader="xenium", outs="outs"),
    "Xenium-Colon-300": dict(reader="xenium", outs="outs"),
    "Xenium-OvarianCancer-5K": dict(reader="xenium",
                                    outs="Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_outs"),
    "Xenium-CervicalCancer-5K": dict(reader="xenium",
                                     outs="Xenium_Prime_Cervical_Cancer_FFPE_outs"),
}

# Zenodo records of the DAPI archives of the six CosMx colorectal slides (Crowell et al.).
COLORECTAL_RECORDS = {"11": 15556499, "12": 15556609, "21": 15556207,
                      "22": 15555405, "23": 15552301, "24": 15551924}

# Secondary intensity channels the vendor exports per cell (never the source of the DAPI signal).
VENDOR_DAPI_COLUMNS = ("Mean.DAPI", "mean_dapi", "DAPI_raw")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 2


def git_commit(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=30).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def read_datasets(path):
    import pandas as pd
    df = pd.read_csv(path)
    missing = [r for r in df["run"] if r not in SOURCES]
    if missing:
        raise SystemExit(f"runs of {path} without an entry in common.SOURCES: {missing}")
    return df


def default_datasets():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "..", "datasets.csv"))


def parse_config(path):
    """The input paths of a pipeline config (sample_configs/<config>.config)."""
    text = open(path).read()
    out = {}
    for key in ("zarrFile", "tissueAnnotation", "heAlignmentPath", "datasetName", "technology"):
        m = re.search(rf"^\s*{key}\s*=\s*'([^']*)'", text, flags=re.M)
        out[key] = m.group(1) if m else ""
    m = re.search(r"^\s*pixelSize\s*=\s*([0-9.eE+-]+)", text, flags=re.M)
    out["pixelSize"] = float(m.group(1)) if m else float("nan")
    m = re.search(r"^\s*params\.fovMap\s*=\s*'([^']*)'", text, flags=re.M)
    out["fovMap"] = m.group(1) if m else ""
    return out


def one(pattern, what):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{what}: expected one file for {pattern}, found {len(hits)}")
    return hits[0]


class Run:
    """Paths of one run: the pipeline outputs under --root and the inputs named by its config."""

    def __init__(self, run, root, datasets, configs):
        if not root:
            raise SystemExit("give --root or set BISTRO_OUTPUT_ROOT (the cohort output root)")
        row = datasets.loc[datasets["run"] == run]
        if len(row) != 1:
            raise SystemExit(f"run {run!r} is not in the run list")
        row = row.iloc[0]
        self.run = run
        self.platform = row["platform"]
        self.dataset_name = row["dataset_name"]
        self.config_path = os.path.join(configs, f"{row['config']}.config")
        self.config = parse_config(self.config_path)
        self.folder = os.path.join(root, run)
        self.source = SOURCES[run]
        self.zarr = self.config["zarrFile"].rstrip("/")
        self.slide_folder = os.path.dirname(self.zarr)

    @property
    def metadata_csv(self):
        return one(os.path.join(glob.escape(self.folder), "norm", "*_metadata.csv"),
                   f"{self.run} metadata")

    @property
    def fov_summary_csv(self):
        return one(os.path.join(glob.escape(self.folder), "evaluation", "batch_effect",
                                "*_fov_summary.csv"), f"{self.run} fov_summary")

    @property
    def random_intercepts_csv(self):
        return one(os.path.join(glob.escape(self.folder), "evaluation", "batch_effect",
                                "*_random_intercepts.csv"), f"{self.run} random_intercepts")

    def batch_effect_file(self, suffix, root=""):
        """A file of the batch-effect stage of the run: <root>/<run>/*<suffix> if a root is given,
        otherwise evaluation/batch_effect/*<suffix> of the run folder. None if there is not exactly one."""
        folder = os.path.join(root, self.run) if root else os.path.join(self.folder, "evaluation",
                                                                        "batch_effect")
        hits = sorted(glob.glob(os.path.join(glob.escape(folder), "*" + suffix)))
        return hits[0] if len(hits) == 1 else None

    def tx_fov_files(self):
        """The per-FOV transcript tables of the run, sorted; empty if the export has none."""
        if "tx_fov" not in self.source:
            return []
        return sorted(glob.glob(os.path.join(glob.escape(self.slide_folder), self.source["tx_fov"])))

    @property
    def fov_info(self):
        p = os.path.join(self.folder, "norm", "fov_info.json")
        return json.load(open(p)) if os.path.exists(p) else {}

    def src(self, rel):
        return os.path.join(self.slide_folder, rel)


def add_common_args(p, need_run=True):
    p.add_argument("--root", default=DEFAULT_ROOT,
                   help="cohort output root, one folder per run (default: BISTRO_OUTPUT_ROOT)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--datasets", default=default_datasets(), help="run list (datasets.csv)")
    p.add_argument("--configs", required=True,
                   help="folder of the pipeline configs (sample_configs of a BISTRO checkout)")
    if need_run:
        p.add_argument("--run", default=None, help="run name of the run list")
        p.add_argument("--task", type=int, default=None,
                       help="1-based row of the run list (for SLURM arrays), instead of --run")


def resolve_run(args):
    datasets = read_datasets(args.datasets)
    run = args.run
    if run is None:
        task = args.task if args.task is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        if not 1 <= task <= len(datasets):
            raise SystemExit("give --run, --task or run inside a SLURM array")
        run = datasets["run"].iloc[task - 1]
    return Run(run, args.root, datasets, args.configs), datasets


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def refuse_overwrite(path, force=False):
    if os.path.exists(path) and not force:
        raise SystemExit(f"{path} exists; pass --force to write it again")
