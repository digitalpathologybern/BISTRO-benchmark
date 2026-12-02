"""Configuration shared by the figure notebooks of BISTRO-benchmark.

Every notebook imports this module in its configuration cell. It resolves the roots the notebooks read from and write
to, and the list of benchmark runs, so that no absolute path and no run name
is written into the notebooks themselves.

Everything comes from environment variables with a documented default (the
defaults are placeholders; env.example.sh at the repository root is the
template of the variables: copy it to env.local.sh, fill in the values and
source it):

    BISTRO_BENCHMARK_REPO    this repository (default: the parent of figures/)
    BISTRO_OUTPUT_ROOT       BISTRO runs, one folder per run; the run column of
                             datasets.csv names the folders
    BISTRO_DATA_ROOT         the public datasets as the pipeline consumed them
                             (zarr archives, tissue annotations, images); the
                             notebooks that draw raw data read it, and the
                             defaults of BISTRO_SCRNASEQ_STATS_DIR and
                             BISTRO_LEGACY_PICKLE_DIR derive from it
    BISTRO_HE_ANNOTATION_DIR folder, under BISTRO_DATA_ROOT, of the pathologist
                             annotations of the Xenium slides (GeoJSON files),
                             read by the notebooks and by supp_figure_pairs.py
                             (default: HE_Annotations)
    BISTRO_TABLES_DIR        aggregated tables written by aggregate/aggregate_runs.py
                             (default: <repo>/aggregate/output)
    BISTRO_FIGURES_DIR       where the notebooks write figure files
                             (default: <repo>/figures/output)
    BISTRO_SIM_OUTPUT_ROOT   BISTRO runs on the simulated datasets
    BISTRO_SIM_CHECKPOINT_DIR  per simulation pickles of the batch effect model
    BISTRO_SIM_ZARR_ROOT     the simulated datasets (zarr archives)
    BISTRO_SCRNASEQ_STATS_DIR  per dataset scRNA-seq (single-cell RNA
                             sequencing) mean and variance statistics
                             (default: <data root>/scRNAseq-comparison/2026-11-11)
    BISTRO_LEGACY_PICKLE_DIR per slide pickles of the batch effect model
                             (default: <data root>/Figures-data/figure2V0)
    BISTRO_TMA_RUN, BISTRO_TMA_ZARR, BISTRO_TMA_HE_PROPS, BISTRO_TMA_CLINICAL
                             the in-house CRC TMA (colorectal cancer tissue
                             microarray, the application part): its run folder
                             name, its zarr archive, the H and E (hematoxylin
                             and eosin) cell proportion table and the clinical
                             table. They are never recorded in this repository.

The run list is datasets.csv at the repository root. Only the runs listed
there are ever read from BISTRO_OUTPUT_ROOT; the in-house TMA is not in the
list and is reached only through the BISTRO_TMA_* variables.
"""

import csv
import glob
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

REPO_ROOT = os.environ.get("BISTRO_BENCHMARK_REPO") or os.path.abspath(os.path.join(_HERE, os.pardir))

OUTPUT_ROOT = os.environ.get("BISTRO_OUTPUT_ROOT", "/path/to/nextflow_output")
DATA_ROOT = os.environ.get("BISTRO_DATA_ROOT", "/path/to/External-datasets")
TABLES_DIR = os.environ.get("BISTRO_TABLES_DIR", os.path.join(REPO_ROOT, "aggregate", "output"))
FIGURES_DIR = os.environ.get("BISTRO_FIGURES_DIR", os.path.join(REPO_ROOT, "figures", "output"))

SIM_OUTPUT_ROOT = os.environ.get("BISTRO_SIM_OUTPUT_ROOT", "/path/to/simulations/nextflow_output")
SIM_CHECKPOINT_DIR = os.environ.get("BISTRO_SIM_CHECKPOINT_DIR", "/path/to/simulations/checkpoints")
SIM_ZARR_ROOT = os.environ.get("BISTRO_SIM_ZARR_ROOT", "/path/to/Simulations")
SCRNASEQ_STATS_DIR = os.environ.get("BISTRO_SCRNASEQ_STATS_DIR",
                                    os.path.join(DATA_ROOT, "scRNAseq-comparison", "2026-11-11"))
LEGACY_PICKLE_DIR = os.environ.get("BISTRO_LEGACY_PICKLE_DIR",
                                   os.path.join(DATA_ROOT, "Figures-data", "figure2V0"))

# The in-house CRC TMA (application). Empty unless set in the environment.
TMA_RUN = os.environ.get("BISTRO_TMA_RUN", "")
TMA_ZARR = os.environ.get("BISTRO_TMA_ZARR", "")
TMA_HE_PROPS_CSV = os.environ.get("BISTRO_TMA_HE_PROPS", "")
TMA_CLINICAL_CSV = os.environ.get("BISTRO_TMA_CLINICAL", "")

DATASETS_CSV = os.path.join(REPO_ROOT, "datasets.csv")


def load_datasets(path=DATASETS_CSV):
    """The rows of datasets.csv as a list of dicts, in file order."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


DATASETS = load_datasets()
BENCHMARK_RUNS = [row["run"] for row in DATASETS]
RUN_TO_DATASET = {row["run"]: row["dataset_name"] for row in DATASETS}      # the datasetName the pipeline writes
RUN_TO_TECHNOLOGY = {row["run"]: row["platform"] for row in DATASETS}       # CosMx, Xenium or MERSCOPE
RUN_TO_SLIDE = {row["run"]: row["slide"] for row in DATASETS}               # short slide label used in figures
DATASET_TO_RUN = {v: k for k, v in RUN_TO_DATASET.items()}
SLIDE_TO_RUN = {v: k for k, v in RUN_TO_SLIDE.items()}


def run_dir(run):
    """The folder of one BISTRO run."""
    return os.path.join(OUTPUT_ROOT, run)


def benchmark_run_dirs(existing_only=True):
    """The run folders of the benchmark, in datasets.csv order."""
    dirs = [run_dir(r) for r in BENCHMARK_RUNS]
    return [d for d in dirs if os.path.isdir(d)] if existing_only else dirs


def benchmark_glob(pattern):
    """Glob a pattern relative to each benchmark run folder, for example
    'evaluation/batch_effect/*_random_intercepts.csv'. Only the runs listed in
    datasets.csv are visited, so nothing else under OUTPUT_ROOT is ever read."""
    out = []
    for d in benchmark_run_dirs():
        out.extend(sorted(glob.glob(os.path.join(d, pattern))))
    return out


def run_of(path):
    """The run folder name of a path under OUTPUT_ROOT (None when it is not under it)."""
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(OUTPUT_ROOT))
    if rel.startswith(os.pardir):
        return None
    return rel.split(os.sep)[0]


def table_path(name):
    return os.path.join(TABLES_DIR, name)


def load_table(name, **read_csv_kwargs):
    """Read an aggregated table from TABLES_DIR (pandas is imported here so that
    the module itself needs nothing beyond the standard library)."""
    import pandas as pd
    path = table_path(name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} does not exist: run aggregate/aggregate_runs.py first "
            f"(see README.md), or point BISTRO_TABLES_DIR at the tables")
    return pd.read_csv(path, **read_csv_kwargs)


def figure_path(*parts):
    """A path under FIGURES_DIR whose directory exists. A last component with a
    file extension is a file (its parent is created); without one it is a
    directory (created itself)."""
    full = os.path.join(FIGURES_DIR, *parts)
    target = full if os.path.splitext(full)[1] == "" else os.path.dirname(full)
    os.makedirs(target, exist_ok=True)
    return full


def describe():
    """Print the configuration and warn about roots that do not exist."""
    rows = [
        ("repository", REPO_ROOT),
        ("BISTRO runs (OUTPUT_ROOT)", OUTPUT_ROOT),
        ("datasets (DATA_ROOT)", DATA_ROOT),
        ("aggregated tables (TABLES_DIR)", TABLES_DIR),
        ("figure files (FIGURES_DIR)", FIGURES_DIR),
        ("simulation runs (SIM_OUTPUT_ROOT)", SIM_OUTPUT_ROOT),
        ("simulation pickles (SIM_CHECKPOINT_DIR)", SIM_CHECKPOINT_DIR),
        ("simulation archives (SIM_ZARR_ROOT)", SIM_ZARR_ROOT),
        ("scRNA-seq statistics (SCRNASEQ_STATS_DIR)", SCRNASEQ_STATS_DIR),
        ("slide pickles (LEGACY_PICKLE_DIR)", LEGACY_PICKLE_DIR),
    ]
    width = max(len(k) for k, _ in rows)
    for key, value in rows:
        flag = "" if os.path.exists(value) else "   (not found)"
        print(f"{key:<{width}}  {value}{flag}")
    present = len(benchmark_run_dirs())
    print(f"benchmark runs listed: {len(BENCHMARK_RUNS)}, run folders present: {present}")
    print("in-house TMA variables set:", ", ".join(
        name for name, value in (("BISTRO_TMA_RUN", TMA_RUN), ("BISTRO_TMA_ZARR", TMA_ZARR),
                                 ("BISTRO_TMA_HE_PROPS", TMA_HE_PROPS_CSV),
                                 ("BISTRO_TMA_CLINICAL", TMA_CLINICAL_CSV)) if value) or "none")


__all__ = [
    "REPO_ROOT", "OUTPUT_ROOT", "DATA_ROOT", "TABLES_DIR", "FIGURES_DIR",
    "SIM_OUTPUT_ROOT", "SIM_CHECKPOINT_DIR", "SIM_ZARR_ROOT", "SCRNASEQ_STATS_DIR", "LEGACY_PICKLE_DIR",
    "TMA_RUN", "TMA_ZARR", "TMA_HE_PROPS_CSV", "TMA_CLINICAL_CSV",
    "DATASETS_CSV", "DATASETS", "BENCHMARK_RUNS", "RUN_TO_DATASET", "RUN_TO_TECHNOLOGY",
    "RUN_TO_SLIDE", "DATASET_TO_RUN", "SLIDE_TO_RUN",
    "load_datasets", "run_dir", "benchmark_run_dirs", "benchmark_glob", "run_of",
    "table_path", "load_table", "figure_path", "describe",
]
