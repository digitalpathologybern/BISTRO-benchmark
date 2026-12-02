#!/usr/bin/env python
"""Build the cohort design table of the benchmark (the design that Supplementary Tables 2 to 4 give per platform).

One row per public slide of datasets.csv. Every cell is either computed here from a
file (the run folder of the slide, its pipeline config, the store the config names,
the vendor export) or taken from provenance_curated.csv, where each curated value
carries its source and, when the source is on disk, a check that this script
re-evaluates at every build. Metadata that the release does not state is written
"not reported". The in-house tissue microarray is not part of the table.

Usage
-----
    python build_design_table.py --root "/path/to/nextflow_output" --out output/ \
        --configs-dir /path/to/BISTRO/sample_configs [--bib sn-bibliography.bib]
        [--run-override RUN=ROOT[,CONFIGS_DIR]] [--preview-run RUN=reason] [--strict-files]

--root is the BISTRO output root (one folder per run, <root>/<run>/norm/...). The same
command with another root rebuilds the table from another cohort of runs. --run-override
reads one run from another root (and another config folder), for a slide that was run
on its own. --preview-run marks the columns of a run that depend on its store or its
run folder as previews in the value and source tables.

Outputs (in --out)
------------------
    supp_table_cohort_design.csv    the table, the columns the caption names
    supp_table_cohort_design.tex    the same table as two LaTeX longtables (landscape)
    cohort_design_values.csv        one row per slide, the numbers behind the cells
    cohort_design_cell_sources.csv  one row per cell: value, source, check, status
    cohort_counts_check.csv         the counts of quoted_counts.csv against this build
    build_manifest.json             inputs, commits, options

No random number is drawn anywhere in this script.
"""

import argparse
import csv
import glob
import gzip
import json
import os
import re
import subprocess
import sys
import tarfile
from collections import OrderedDict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
NOT_REPORTED = "not reported"
PLATFORM_ORDER = ["CosMx", "Xenium", "MERSCOPE"]

# The columns the caption of the table names, in its order.
TABLE_COLUMNS = OrderedDict([
    ("slide", "Slide"),
    ("source_study", "Source study"),
    ("platform", "Platform"),
    ("instrument_software", "Instrument and software"),
    ("panel", "Panel"),
    ("tissue", "Tissue"),
    ("specimen_section", "Specimen and section"),
    ("shared_runs_blocks", "Shared runs or blocks"),
    ("fov_definition_ordering", "FOV definition and ordering"),
    ("tissue_annotation", "Tissue annotation"),
    ("cells_before_qc", "Cells before QC"),
    ("cells_after_qc", "Cells after QC"),
    ("per_fov_signals", "Per-FOV signals"),
    ("spanorm_fit", "SpaNorm fitting mode"),
])
PANEL_A = ["slide", "source_study", "platform", "instrument_software", "panel", "tissue"]
PANEL_B = ["slide", "specimen_section", "shared_runs_blocks", "fov_definition_ordering", "tissue_annotation",
           "cells_before_qc", "cells_after_qc", "per_fov_signals", "spanorm_fit"]
# Columns of a run that change if its store or its run folder changes.
RUN_DEPENDENT = ["cells_before_qc", "cells_after_qc", "fov_definition_ordering", "per_fov_signals"]

TABLE_NOTES = [
    "Panel: the name of the panel and its gene targets, written base + add-on where the panel has an add-on. "
    "Negative-control and system-control features and antisense probes are not counted. On Xenium the targets "
    "are the entries of type gene of the release's gene_panel.json other than antisense probes; on CosMx and "
    "MERSCOPE they are the features of the released count matrix that are not control features. The add-on of "
    "Xenium breast cancer S2 holds 8 antisense probes, which the release of S1R1 and S1R2 lists as negative-control "
    "probes, and the 200 add-on features of the CosMx prefrontal cortex slide are named Custom1 to Custom200.",
    "Tissue: organ; disease state; preservation. The slides of one source study that share the organ and the "
    "disease state are one dataset.",
    "FOV definition and ordering: what a field of view (FOV) is for the slide, with the pitch of the FOV grid, "
    "the identifier whose rank is the FOV index, and whether the release records the order in which the FOVs were "
    "visited. Two CosMx releases list an Order per FOV in their file of FOV positions; r is the Pearson correlation "
    "of the FOV number with it. No release records the time at which a FOV was imaged.",
    "Tissue annotation: the source of the tissue region used as the fixed effect of the FOV model. BANKSY domains "
    "were computed from the counts where no region annotation was available.",
    "Cells before and after QC: cells in the released cell table as ingested, and cells retained by quality control (QC).",
    "Per-FOV signals: N, negative-control probes; S, system-control features (CosMx) or negative-control codewords "
    "(Xenium); F, fluorescence (the per-cell DAPI intensity of the release or its DAPI image); A, cell area; V, cell "
    "volume; D, cell density; T, transcript assignment (a transcript table, or the released fraction of unassigned "
    "transcripts per FOV).",
    "SpaNorm fitting mode: fitted once on the whole slide, or separately on groups of consecutive FOVs that hold at "
    "least {min_cells} cells; sample.p is the proportion of cells SpaNorm samples to fit its model.",
    "ISH, in situ hybridization; FFPE, formalin-fixed paraffin-embedded; H&E, haematoxylin and eosin.",
]


# --------------------------------------------------------------------------- small readers
def read_config(path):
    """Parameters of a pipeline config written as name = 'value' (comment lines skipped)."""
    out = {}
    with open(path, errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith(("//", "*", "/*")):
                continue
            m = re.match(r"(?:params\.)?(\w+)\s*=\s*'([^']*)'", s)
            if m and m.group(1) not in out:
                out[m.group(1)] = m.group(2)
    return out


def _decode(a):
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in a])


def read_store_table(zarr_path, table):
    """Cells and features of one table of a SpatialData store, without loading the counts."""
    import zarr
    g = zarr.open(zarr_path, mode="r")["tables"][table]
    obs_index = g["obs"][g["obs"].attrs.get("_index", "_index")]
    var = g["var"]
    names = _decode(var[var.attrs.get("_index", "_index")][:])
    flags = {}
    for col in ("System", "Negative"):
        if col in var:
            flags[col] = np.asarray(var[col][:]).astype(bool)
    return int(obs_index.shape[0]), names, flags


def open_text(path):
    return gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")


def fmt_int(n):
    return f"{int(n):,}"


def disease_state(tissue_cell):
    """Second item of a tissue cell written as organ; disease state; preservation."""
    parts = [p.strip() for p in str(tissue_cell).split(";")]
    return parts[1] if len(parts) > 1 else NOT_REPORTED


def is_antisense(name):
    """Antisense probes are control probes, whatever type the panel file gives them."""
    return str(name).lower().startswith("antisense")


def git_commit(path):
    """Short commit of a repository, with the suffix +modified when its tracked files differ from it."""
    try:
        run = lambda *args: subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, check=True).stdout.strip()
        return run("rev-parse", "--short", "HEAD") + ("+modified" if run("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:
        return "unknown"


def module_version(name):
    try:
        return __import__(name).__version__
    except Exception:
        return "not imported"


# --------------------------------------------------------------------------- checks of curated values
class Checker:
    """Evaluates the check strings of provenance_curated.csv (see README.md for the grammar)."""

    def __init__(self, subst, configs):
        self.subst = subst
        self.configs = configs
        self._json = {}
        self._text = {}
        self._csv = {}
        self._csv_cols = {}

    def expand(self, s):
        for k, v in self.subst.items():
            s = s.replace("{" + k + "}", v)
        return s

    def plan_csv(self, checks):
        """Collect the columns every csvuniq check needs, so that each file is read once."""
        for chk in checks:
            for part in filter(None, (p.strip() for p in chk.split("&&"))):
                f = part.split("|")
                if f[0] == "csvuniq":
                    self._csv_cols.setdefault(self.expand(f[1]), set()).add(f[2])

    def _load_json(self, path):
        if path not in self._json:
            with open(path) as fh:
                self._json[path] = json.load(fh)
        return self._json[path]

    def _load_text(self, path):
        if path not in self._text:
            with open_text(path) as fh:
                self._text[path] = fh.read()
        return self._text[path]

    def _load_csv(self, path):
        if path not in self._csv:
            self._csv[path] = pd.read_csv(path, usecols=sorted(self._csv_cols[path]), dtype=str, low_memory=False)
        return self._csv[path]

    def one(self, part, run):
        f = part.split("|")
        kind = f[0]
        if kind == "special":
            return True, "computed by the build"
        if kind in ("json", "jsonci", "jsonstarts"):
            path, key, want = self.expand(f[1]), f[2], f[3] if len(f) > 3 else ""
            got = self._load_json(path).get(key)
            got = "" if got is None else str(got)
            ok = (got == want if kind == "json" else got.lower() == want.lower() if kind == "jsonci"
                  else got.startswith(want))
            return ok, f"{key}={got!r}"
        if kind in ("jsoneq", "jsonne"):
            a, b, key = self._load_json(self.expand(f[1])).get(f[3]), self._load_json(self.expand(f[2])).get(f[3]), f[3]
            ok = bool(a) and bool(b) and ((a == b) if kind == "jsoneq" else (a != b))
            return ok, f"{key}: {'equal' if a == b else 'different'}"
        if kind == "text":
            path, want = self.expand(f[1]), "|".join(f[2:])
            return want in self._load_text(path), f"contains {want!r}"
        if kind in ("glob", "noglob"):
            hits = glob.glob(self.expand(f[1]))
            return (len(hits) > 0) if kind == "glob" else (len(hits) == 0), f"{len(hits)} match(es)"
        if kind == "csvuniq":
            path, col, want = self.expand(f[1]), f[2], f[3]
            got = sorted(self._load_csv(path)[col].dropna().unique())
            return got == sorted(want.split(";")), f"{col} unique: {';'.join(got)[:80]}"
        if kind == "config":
            got = self.configs[run].get(f[1], "")
            return got.endswith(f[2]), f"{f[1]} ends with {f[2]!r}"
        raise ValueError(f"unknown check {part!r}")

    def run_checks(self, chk, run):
        """(status, detail): status is 'verified', 'failed' or 'no check'."""
        parts = [p.strip() for p in chk.split("&&") if p.strip()]
        if not parts:
            return "no check", ""
        details, ok_all = [], True
        for part in parts:
            try:
                ok, d = self.one(part, run)
            except Exception as exc:  # a missing file is a failed check, never a crash
                ok, d = False, f"{type(exc).__name__}: {exc}"
            ok_all &= ok
            details.append(("ok " if ok else "FAILED ") + d)
        return ("verified" if ok_all else "failed"), "; ".join(details)


# --------------------------------------------------------------------------- measurements
def nn_pitch(xy):
    """Median distance from each point to its nearest neighbour."""
    from scipy.spatial import cKDTree
    xy = np.asarray(xy, dtype=float)
    d, _ = cKDTree(xy).query(xy, k=2)
    return float(np.median(d[:, 1]))


def positions_pitch_um(spec, expand):
    """FOV pitch from a vendor FOV position file: 'path|xcol|ycol|factor[|noheader]'."""
    f = spec.split("|")
    path, factor = expand(f[0]), float(f[3])
    if len(f) > 4 and f[4] == "noheader":
        df = pd.read_csv(path, header=None)
        xy = df[[int(f[1]), int(f[2])]].to_numpy()
    else:
        df = pd.read_csv(path)
        xy = df[[f[1], f[2]]].to_numpy()
    xy = np.unique(xy, axis=0)
    return nn_pitch(xy) * factor, len(xy)


def lattice_pitch_from_cells(df, min_cells=50):
    """Pitch of the FOV grid from per-cell coordinates: nearest-neighbour distance between the
    centres of the cell bounding boxes of the FOVs that hold at least min_cells cells."""
    g = df.groupby("fov")
    n = g.size()
    box = g.agg(xmin=("x", "min"), xmax=("x", "max"), ymin=("y", "min"), ymax=("y", "max"))
    box = box[n >= min_cells]
    centres = np.c_[(box.xmin + box.xmax) / 2, (box.ymin + box.ymax) / 2]
    span = (float(np.median(box.xmax - box.xmin)), float(np.median(box.ymax - box.ymin)))
    return nn_pitch(centres), span, len(box)


def parse_tile_label(name):
    """(row, column) of a Xenium tile label: the letters are the row, the number the column."""
    m = re.match(r"^([A-Z]+)([0-9]+)$", str(name))
    if not m:
        return None
    row = 0
    for ch in m.group(1):
        row = row * 26 + (ord(ch) - ord("A") + 1)
    return row, int(m.group(2))


def tile_pitch(origins):
    """Median step between adjacent tiles of a labelled grid: {label: (x, y)} -> (pitch_x, pitch_y, n_tiles)."""
    grid = {}
    for name, (x, y) in origins.items():
        rc = parse_tile_label(name)
        if rc:
            grid[rc] = (x, y)
    dx = [grid[(r, c + 1)][0] - x for (r, c), (x, y) in grid.items() if (r, c + 1) in grid]
    dy = [grid[(r + 1, c)][1] - y for (r, c), (x, y) in grid.items() if (r + 1, c) in grid]
    return float(np.median(dx)), float(np.median(dy)), len(grid)


def xenium_tiles(vendor_dir, cache_path):
    """Tile pitch of a Xenium release with tile labels. Read from morphology_fov_locations.json when the
    release ships it (aux_outputs.tar.gz), else measured in one pass over transcripts.parquet as the
    step between the smallest transcript coordinates of adjacent tiles. Cached, the inputs being vendor files."""
    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            return json.load(fh)
    aux = os.path.join(vendor_dir, "aux_outputs.tar.gz")
    out = None
    if os.path.exists(aux):
        with tarfile.open(aux) as tf:
            for m in tf:
                if m.name.endswith("morphology_fov_locations.json"):
                    loc = json.load(tf.extractfile(m))["fov_locations"]
                    px, py, n = tile_pitch({k: (v["x"], v["y"]) for k, v in loc.items()})
                    w = sorted({v["width"] for v in loc.values()})
                    h = sorted({v["height"] for v in loc.values()})
                    out = dict(pitch_x_um=px, pitch_y_um=py, n_tiles=n, extent_x_um=w, extent_y_um=h,
                               method="step between adjacent tile origins of morphology_fov_locations.json",
                               source=aux + " (member aux_outputs/morphology_fov_locations.json)")
                    break
    if out is None:
        import pyarrow.parquet as pq
        path = os.path.join(vendor_dir, "transcripts.parquet")
        pf = pq.ParquetFile(path)
        if "fov_name" not in pf.schema_arrow.names:
            return None
        lo = None
        for batch in pf.iter_batches(batch_size=2_000_000, columns=["fov_name", "x_location", "y_location"]):
            b = batch.to_pandas()
            b["fov_name"] = b["fov_name"].map(lambda v: v.decode() if isinstance(v, bytes) else v)
            m = b.groupby("fov_name")[["x_location", "y_location"]].min()
            lo = m if lo is None else pd.concat([lo, m]).groupby(level=0).min()
        px, py, n = tile_pitch({k: (r.x_location, r.y_location) for k, r in lo.iterrows()})
        out = dict(pitch_x_um=px, pitch_y_um=py, n_tiles=n,
                   method="step between the smallest transcript coordinates of adjacent tiles",
                   source=path + " (columns fov_name, x_location, y_location)")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def spanorm_constants(tool_repo):
    """The sampling proportions and the FOV group size that spanorm.R hard-codes."""
    path = os.path.join(tool_repo, "bin", "normalization", "spanorm.R")
    src = open(path).read()
    per_fov = {}
    for tech in PLATFORM_ORDER:
        m = re.search(r"technology == '%s'\).*?sampling <- ([0-9.]+)" % tech, src, flags=re.S)
        per_fov[tech] = m.group(1)
    whole = re.search(r"\n\s*spe <- SpaNorm\(spe, sample\.p = ([0-9.]+)", src).group(1)
    min_cells = re.search(r"min_cells_spanorm <- (\d+)", src).group(1)
    return dict(per_fov=per_fov, whole=whole, min_cells=min_cells, path=path)


# --------------------------------------------------------------------------- LaTeX
_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "µ": r"\textmu{}",
        "×": r"$\times$", "≥": r"$\geq$"}


def tex(s):
    out = "".join(_TEX.get(ch, ch) for ch in str(s))
    return re.sub(r"(?<== )-(?=\d)", "$-$", out)  # a minus sign, not a hyphen


def write_tex(path, rows, cites, notes, n_slides):
    # column widths as fractions of the line width (each column also loses its two column separations)
    widths_a = {"slide": 0.12, "source_study": 0.20, "platform": 0.08, "instrument_software": 0.20, "panel": 0.22, "tissue": 0.18}
    widths_b = {"slide": 0.12, "specimen_section": 0.08, "shared_runs_blocks": 0.20, "fov_definition_ordering": 0.22,
                "tissue_annotation": 0.10, "cells_before_qc": 0.06, "cells_after_qc": 0.06, "per_fov_signals": 0.07,
                "spanorm_fit": 0.09}
    right = {"cells_before_qc", "cells_after_qc"}

    def table(cols, widths, label):
        assert abs(sum(widths[c] for c in cols) - 1) < 1e-9, "column fractions must sum to 1"
        spec = "@{}" + "".join(
            (r">{\raggedleft\arraybackslash}" if c in right else r">{\raggedright\arraybackslash}")
            + r"p{\dimexpr %.2f\linewidth-2\tabcolsep\relax}" % widths[c] for c in cols) + "@{}"
        head = " & ".join(r"\textbf{%s}" % tex(TABLE_COLUMNS[c]) for c in cols) + r" \\"
        out = [r"\begin{longtable}{%s}" % spec,
               r"\multicolumn{%d}{@{}l}{\textbf{%s}}\\" % (len(cols), label), r"\toprule", head, r"\midrule", r"\endfirsthead",
               r"\multicolumn{%d}{@{}l}{\textbf{%s} (continued)}\\" % (len(cols), label), r"\toprule", head, r"\midrule", r"\endhead",
               r"\bottomrule", r"\endfoot"]
        for r in rows:
            cells = []
            for c in cols:
                v = tex(r[c])
                if c == "source_study" and cites.get(r["run"]):
                    v += r" \cite{%s}" % cites[r["run"]]
                cells.append(v)
            out.append(" & ".join(cells) + r" \\")
        out.append(r"\end{longtable}")
        return out

    caption = (
        "One row per slide (n = %d), recording its source study, platform, instrument and software, panel, tissue, "
        "specimen and section, shared runs or blocks, FOV definition and ordering, tissue annotation, and cell counts "
        "before and after quality control. The table also records available per-FOV signals and the SpaNorm fitting "
        "mode. Missing metadata are marked ``not reported''. The relationships between slides identify the scope of "
        "the within-slide preprocessing comparisons." % n_slides)
    lines = [
        "% Design of the public benchmark cohort.",
        "% Written by experiments/cohort_design_table/build_design_table.py of BISTRO-benchmark; do not edit by hand.",
        r"% Needs \usepackage{longtable}, \usepackage{pdflscape}, \usepackage{array}, \usepackage{booktabs},",
        r"% \usepackage{textcomp} and the geometry package (loaded by sn-jnl.cls) in the preamble.",
        r"\newgeometry{left=15mm,right=15mm,top=15mm,bottom=18mm}",
        r"\begin{landscape}",
        r"\section*{Design of the public benchmark cohort}\label{suptab:cohort_design}",
        caption,
        "",
        r"{\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\setlength{\LTleft}{0pt}\setlength{\LTright}{0pt}",
    ]
    lines += table(PANEL_A, widths_a, "a")
    lines += table(PANEL_B, widths_b, "b")
    lines += ["", r"\noindent " + " ".join(tex(n) for n in notes) + r"\par", "}", r"\end{landscape}", r"\restoregeometry", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


# --------------------------------------------------------------------------- the build
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="BISTRO output root, one folder per run")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--runs", default=os.path.join(REPO, "datasets.csv"), help="datasets.csv of this repository")
    ap.add_argument("--configs-dir", default=os.path.join(os.environ.get("BISTRO_DIR", os.path.join(os.path.dirname(REPO), "BISTRO")), "sample_configs"),
                    help="folder of the pipeline configs (<config>.config)")
    ap.add_argument("--tool-repo", default=None, help="BISTRO repository (default: parent of --configs-dir)")
    ap.add_argument("--data-root", default=os.environ.get("BISTRO_DATA_ROOT"),
                    help="folder of the public datasets (default: common parent of the stores the configs name)")
    ap.add_argument("--provenance", default=os.path.join(HERE, "provenance_curated.csv"))
    ap.add_argument("--quoted-counts", default=os.path.join(HERE, "quoted_counts.csv"),
                    help="counts to check against the build; columns other than key, quantity, quoted, tolerance and note are copied")
    ap.add_argument("--bib", default=None, help="bibliography of the manuscript, to check the citation keys")
    ap.add_argument("--run-override", action="append", default=[], metavar="RUN=ROOT[,CONFIGS_DIR]")
    ap.add_argument("--preview-run", action="append", default=[], metavar="RUN=reason")
    ap.add_argument("--strict-files", action="store_true",
                    help="replace every curated value whose source is not a file on disk by its strict value")
    ap.add_argument("--allow-failed-checks", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tool_repo = a.tool_repo or os.path.dirname(os.path.abspath(a.configs_dir))

    override = {}
    for o in a.run_override:
        run, rest = o.split("=", 1)
        parts = rest.split(",")
        override[run] = (parts[0], parts[1] if len(parts) > 1 else a.configs_dir)
    preview = dict(p.split("=", 1) for p in a.preview_run)

    slides = list(csv.DictReader(open(a.runs)))
    slides.sort(key=lambda r: PLATFORM_ORDER.index(r["platform"]))  # stable: datasets.csv order within a platform
    runs = [s["run"] for s in slides]
    configs, config_paths, roots = {}, {}, {}
    for s in slides:
        root, cdir = override.get(s["run"], (a.root, a.configs_dir))
        roots[s["run"]] = root
        config_paths[s["run"]] = os.path.join(cdir, s["config"] + ".config")
        configs[s["run"]] = read_config(config_paths[s["run"]])
    data_root = a.data_root or os.path.commonpath([configs[r]["zarrFile"] for r in runs])

    prov = {}
    with open(a.provenance) as fh:
        for row in csv.DictReader(fh):
            prov.setdefault(row["run"], {})[row["field"]] = row
    missing = [r for r in runs if r not in prov]
    if missing:
        sys.exit(f"provenance_curated.csv has no rows for {missing}")

    checker = Checker({"data": data_root, "bib": a.bib or "", "datasets": a.runs}, configs)
    checker.plan_csv([p["check"] for r in runs for p in prov[r].values()])
    span = spanorm_constants(tool_repo)

    # sections and specimens of the six CosMx colorectal slides, from the release's section table
    crc_sections = {}
    crc_meta = os.path.join(data_root, "CosMx-Colon-18k", "metadata.txt")
    if os.path.exists(crc_meta):
        t = pd.read_csv(crc_meta, sep="\t", dtype=str).dropna(subset=["did"])
        for did, g in t.groupby("did"):
            crc_sections[did] = (g["sid"].nunique(), g["pid"].nunique())

    # identical feature lists of the three MERSCOPE 500-gene stores
    m500 = [r for r in runs if "500-P1" in r]
    m500_names = {r: frozenset(read_store_table(configs[r]["zarrFile"], "table")[1]) for r in m500}
    m500_identical = len(set(m500_names.values())) == 1 if m500 else False

    values, cells, table_rows, cites = [], [], [], {}
    failed = []

    def cell(run, column, value, source, check_status="computed", detail="", basis="file", status="final"):
        cells.append(dict(run=run, column=column, value=value, basis=basis, source=source,
                          check=check_status, check_detail=detail, status=status))

    for s in slides:
        run, cfg, root = s["run"], configs[s["run"]], roots[s["run"]]
        P = prov[run]
        norm = os.path.join(root, run, "norm")
        run_status = "final" if run not in preview else "preview: " + preview[run]

        last = {}

        def curated(field, column=None):
            """Value of a curated field, after its check; the strict value when the source is not on disk."""
            row = P[field]
            status, detail = checker.run_checks(row["check"], run)
            if "{bib}" in row["check"] and not a.bib:
                status, detail = "not checked", "no --bib given"
            if status == "failed":
                failed.append((run, field, detail))
            value = row["value"]
            on_disk = row["basis"] in ("file", "file name", "name")
            if a.strict_files and not on_disk:
                value = row["strict_value"] or NOT_REPORTED
            elif status == "verified" and not on_disk:
                status = "partly verified"  # the check covers the part of the value that a file holds
            last[field] = (status, detail)
            if column:
                cell(run, column, value, checker.expand(row["source"]), status, detail, row["basis"])
            return value

        # ---- store: cells before QC, features of the released matrix
        n_raw, names, flags = read_store_table(cfg["zarrFile"], "table")
        n_filt_store, names_filt, _ = read_store_table(cfg["zarrFile"], "filtered")
        control = flags.get("System", np.zeros(len(names), bool)) | flags.get("Negative", np.zeros(len(names), bool))
        store_targets = names[~control]
        n_neg_features = int(flags.get("Negative", np.zeros(1, bool)).sum())
        n_sys_features = int(flags.get("System", np.zeros(1, bool)).sum())

        # ---- run folder: cells after QC, genes after QC, FOVs
        meta_files = glob.glob(os.path.join(norm, "*_filtered_metadata.csv"))
        count_files = glob.glob(os.path.join(norm, "*_filtered_counts.csv"))
        if len(meta_files) != 1 or len(count_files) != 1:
            sys.exit(f"{run}: expected one metadata and one counts file in {norm}")
        header = open(meta_files[0]).readline().rstrip("\n").split(",")
        xcol, ycol = ("x_global_um", "y_global_um")
        use = [c for c in ("fov", "total_counts_Negative", "total_counts_System", xcol, ycol) if c in header]
        md = pd.read_csv(meta_files[0], usecols=use, low_memory=False)
        n_after = len(md)
        n_fovs = int(md["fov"].nunique())
        with open(count_files[0]) as fh:
            genes_after = len(fh.readline().rstrip("\n").split(",")) - 1
        fov_info = json.load(open(os.path.join(norm, "fov_info.json")))
        assert n_after == n_filt_store, (run, "cells after QC: run folder", n_after, "store", n_filt_store)
        assert genes_after == len(names_filt), (run, "genes after QC", genes_after, len(names_filt))
        assert n_fovs == fov_info["n_fovs"], (run, "FOVs", n_fovs, fov_info["n_fovs"])
        assert fov_info["technology"] == cfg["technology"] == s["platform"], (run, "platform")

        # ---- panel targets: one definition for every slide
        platform = cfg["technology"]
        if platform == "Xenium":
            vdir = checker.expand(P["vendor_dir"]["value"])
            ex = json.load(open(os.path.join(vdir, "experiment.xenium")))
            gp = json.load(open(os.path.join(vdir, "gene_panel.json")))
            entries = [(t["type"]["descriptor"], t["type"]["data"].get("name", "")) for t in gp["payload"]["targets"]]
            gene_entries = [name for kind, name in entries if kind == "gene"]
            n_antisense = sum(is_antisense(name) for name in gene_entries)
            base_t, custom_t = int(ex["panel_num_targets_predesigned"]), int(ex["panel_num_targets_custom"])
            assert len(gene_entries) == base_t + custom_t, (run, "gene_panel.json against experiment.xenium")
            assert n_antisense <= custom_t, (run, "antisense probes outside the add-on")
            addon_t = custom_t - n_antisense
            panel_entries = len(entries)
            target_src = (f"{vdir}/gene_panel.json (entries of type gene: {len(gene_entries)} of {panel_entries}, "
                          f"{n_antisense} of them antisense probes); "
                          f"{vdir}/experiment.xenium (panel_num_targets_predesigned, panel_num_targets_custom)")
        else:
            antisense = np.array([is_antisense(n) for n in store_targets], dtype=bool)
            n_antisense = int(antisense.sum())
            custom = np.array([bool(re.match(r"^Custom\d+$", n)) for n in store_targets], dtype=bool)
            base_t, addon_t = int((~custom & ~antisense).sum()), int(custom.sum())
            panel_entries = len(names)
            target_src = (f"{cfg['zarrFile']}/tables/table/var (features that are neither negative nor system "
                          "controls nor antisense probes)")
        targets = base_t + addon_t
        targets_txt = f"{fmt_int(base_t)} + {fmt_int(addon_t)}" if addon_t else fmt_int(base_t)
        targets_txt += " targets"
        if n_antisense:
            targets_txt += f" (the release also lists {n_antisense} antisense control probes)"

        # ---- FOV definition, grid pitch and ordering
        src = fov_info["fov_source"]
        pitch_x = pitch_y = None
        if src == "rasterized":
            pitch_x, pitch_y = [float(v) for v in fov_info["fov_tile_size_um"]]
            fov_def = f"Rasterized grid, {pitch_x:.1f} × {pitch_y:.1f} µm (set from the tiles of Xenium breast cancer S2)"
            fov_src = f"{norm}/fov_info.json (fov_source, fov_tile_size_um); {config_paths[run]} (fovTileUm)"
        elif src == "vendor_native":
            tiles = xenium_tiles(vdir, os.path.join(a.out, "cache", f"xenium_tiles_{run}.json"))
            pitch_x, pitch_y = tiles["pitch_x_um"], tiles["pitch_y_um"]
            fov_def = f"Vendor tiles, pitch {pitch_x:.1f} × {pitch_y:.1f} µm"
            fov_src = f"{norm}/fov_info.json (fov_source, fov_map); {tiles['source']}"
        elif platform == "CosMx":
            pitch_x, n_pos = positions_pitch_um(P["fov_positions"]["value"], checker.expand)
            pitch_y = pitch_x
            fov_def = f"Vendor FOVs, pitch {pitch_x:.1f} µm"
            fov_src = (f"{norm}/fov_info.json (fov_source); "
                       f"{checker.expand(P['fov_positions']['value'].split('|')[0])} (nearest-neighbour distance of {n_pos} FOV positions)")
        else:
            dfc = md.rename(columns={xcol: "x", ycol: "y"})
            pitch_x, sp, n_used = lattice_pitch_from_cells(dfc)
            pitch_y = pitch_x
            fov_def = f"Vendor FOVs, pitch about {round(pitch_x / 10) * 10:.0f} µm"
            fov_src = (f"{norm}/fov_info.json (fov_source); {meta_files[0]} (nearest-neighbour distance between the "
                       f"centres of the cell bounding boxes of {n_used} FOVs with at least 50 cells: {pitch_x:.1f} µm; "
                       f"median span of cell centroids {sp[0]:.0f} × {sp[1]:.0f} µm)")
        fov_index = curated("fov_index")
        visit = checker.expand(P["visit_order"]["value"])
        visit_detail = ""
        if visit.startswith("special:fov_order"):
            # the release lists an Order per FOV: is the FOV number the same ordering?
            _, opath, fcol, ocol = visit.split("|")[:4]
            if visit.endswith("|noheader"):
                od = pd.read_csv(checker.expand(opath), header=None)
                od = od[[int(fcol), int(ocol)]].set_axis(["FOV", "Order"], axis=1)
            else:
                od = pd.read_csv(checker.expand(opath))[[fcol, ocol]].set_axis(["FOV", "Order"], axis=1)
            same = bool(np.all(np.diff(od.sort_values("Order")["FOV"].to_numpy()) > 0))
            r_ord = float(np.corrcoef(od["FOV"], od["Order"])[0, 1])
            visit_txt = ("the FOV number follows the recorded Order" if same
                         else f"a recorded Order differs from the FOV number (r = {r_ord:.2f})")
            visit_detail = (f"{len(od)} FOVs; FOV number strictly increasing along Order: {same}; "
                            f"Pearson r of FOV number and Order {r_ord:.4f}")
            values_order = (len(od), round(r_ord, 4), same)
        else:
            visit_txt = f"visit order {visit}"
            values_order = ("", "", "")
        fov_cell = f"{fov_def}; index: {fov_index}; {visit_txt}"

        # ---- per-FOV signals, as the files hold them
        sig, sig_src = [], []
        neg_sum = float(md["total_counts_Negative"].sum()) if "total_counts_Negative" in md else 0.0
        sys_sum = float(md["total_counts_System"].sum()) if "total_counts_System" in md else 0.0
        if neg_sum > 0:
            sig.append("N")
        if sys_sum > 0:
            sig.append("S")
        sig_src.append(f"total_counts_Negative sum {neg_sum:.0f}, total_counts_System sum {sys_sum:.0f}")
        dapi_cols = [h for h in header if h in ("Mean.DAPI", "mean_dapi", "DAPI_raw")]
        dapi_img = glob.glob(checker.expand(P["dapi_image"]["value"])) if "dapi_image" in P else []
        if dapi_cols or dapi_img:
            sig.append("F")
            sig_src.append("column " + dapi_cols[0] if dapi_cols else "image " + checker.expand(P["dapi_image"]["value"]))
        if "volume" in header:
            sig.append("V")
            sig_src.append("column volume")
        elif "area_um2" in header:
            sig.append("A")
            sig_src.append("column area_um2")
        sig.append("D")
        tx = glob.glob(checker.expand(P["transcripts"]["value"])) if "transcripts" in P else []
        if "unassignedTranscripts" in header or tx:
            sig.append("T")
            sig_src.append("column unassignedTranscripts" if "unassignedTranscripts" in header
                           else "table " + checker.expand(P["transcripts"]["value"]))

        # ---- SpaNorm fitting mode, from the config and the constants of the tool
        if cfg["separate_fovs"] == "1":
            spanorm = f"Per FOV group, sample.p {span['per_fov'][platform]}"
        else:
            spanorm = f"Whole slide, sample.p {span['whole']}"

        # ---- sections and specimens
        if P["sections_specimens"]["value"] == "computed":
            did = run.rsplit("-", 1)[1]
            n_sec, n_spec = crc_sections[did]
            secspec = f"{n_sec} section{'s' if n_sec > 1 else ''}; {n_spec} specimen{'s' if n_spec > 1 else ''}"
            cell(run, "specimen_section", secspec, crc_meta + " (sections: distinct sid; specimens: distinct pid)")
        else:
            secspec = curated("sections_specimens", "specimen_section")

        # ---- relations
        if P["relations"]["check"] == "special:merscope500_panel":
            relations = P["relations"]["value"] if m500_identical else "Run not reported"
            cell(run, "shared_runs_blocks", relations, "tables/table/var of the three 500-gene stores",
                 "verified" if m500_identical else "failed", f"identical feature lists: {m500_identical}")
            if not m500_identical:
                failed.append((run, "relations", "the three 500-gene feature lists differ"))
        else:
            relations = curated("relations", "shared_runs_blocks")

        row = dict(
            run=run,
            slide=curated("slide", "slide"),
            source_study=curated("study", "source_study"),
            platform=platform,
            instrument_software=curated("instrument_software", "instrument_software"),
            panel=f"{curated('panel_name')}: {targets_txt}",
            tissue=curated("tissue", "tissue"),
            specimen_section=secspec,
            shared_runs_blocks=relations,
            fov_definition_ordering=fov_cell,
            tissue_annotation=curated("tissue_annotation", "tissue_annotation"),
            cells_before_qc=fmt_int(n_raw),
            cells_after_qc=fmt_int(n_after),
            per_fov_signals=", ".join(sig),
            spanorm_fit=spanorm,
        )
        cites[run] = curated("study_cite")
        organ = curated("organ")
        table_rows.append(row)
        cell(run, "platform", platform, f"{config_paths[run]} (technology); {norm}/fov_info.json (technology)")
        cell(run, "panel", row["panel"], f"{checker.expand(P['panel_name']['source'])}; targets: {target_src}",
             last["panel_name"][0], last["panel_name"][1], P["panel_name"]["basis"])
        cell(run, "fov_definition_ordering", fov_cell, f"{fov_src}; ordering: {checker.expand(P['visit_order']['source'])}",
             detail=visit_detail, status=run_status)
        cell(run, "cells_before_qc", row["cells_before_qc"], f"{cfg['zarrFile']}/tables/table/obs (rows)", status=run_status)
        cell(run, "cells_after_qc", row["cells_after_qc"],
             f"{meta_files[0]} (rows); equal to {cfg['zarrFile']}/tables/filtered/obs", status=run_status)
        cell(run, "per_fov_signals", row["per_fov_signals"], f"{meta_files[0]} (columns); " + "; ".join(sig_src), status=run_status)
        cell(run, "spanorm_fit", spanorm, f"{config_paths[run]} (separate_fovs = {cfg['separate_fovs']}); {span['path']}")
        values.append(dict(
            row=len(table_rows), run=run, config=s["config"], dataset=s["dataset"], slide=row["slide"], platform=platform,
            organ=organ, source_study=row["source_study"], disease_state=disease_state(row["tissue"]),
            citation_keys=cites[run], panel_targets=targets, panel_targets_base=base_t,
            panel_targets_addon=addon_t, antisense_probes=n_antisense,
            panel_file_entries=panel_entries if platform == "Xenium" else "",
            released_matrix_features=len(names), released_matrix_gene_features=len(store_targets),
            negative_control_features=n_neg_features, system_control_features=n_sys_features,
            genes_after_qc=genes_after, cells_before_qc=n_raw, cells_after_qc=n_after, fovs_analysed=n_fovs,
            fov_source=src, fov_pitch_x_um=round(pitch_x, 2), fov_pitch_y_um=round(pitch_y, 2),
            fov_order_n=values_order[0], fov_order_pearson_r=values_order[1], fov_number_follows_order=values_order[2],
            negative_control_counts=int(neg_sum), system_control_counts=int(sys_sum), per_fov_signals=row["per_fov_signals"],
            separate_fovs=cfg["separate_fovs"], store=cfg["zarrFile"], run_folder=os.path.join(root, run), status=run_status))
        print(f"{len(table_rows):>2} {run:<30} cells {n_raw:>8,} -> {n_after:>8,}  targets {targets:>7,}  genes after QC {genes_after:>6,}  "
              f"FOVs {n_fovs:>5,}  pitch {pitch_x:7.1f} x {pitch_y:7.1f}  signals {row['per_fov_signals']}", flush=True)

    if failed and not a.allow_failed_checks:
        for f in failed:
            print("FAILED CHECK", *f, file=sys.stderr)
        sys.exit(f"{len(failed)} curated value(s) failed their check; nothing written")

    # ------------------------------------------------------------------- outputs
    V = pd.DataFrame(values)
    with open(os.path.join(a.out, "supp_table_cohort_design.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(TABLE_COLUMNS.values()))
        for r in table_rows:
            w.writerow([r[c] for c in TABLE_COLUMNS])
    pd.DataFrame(cells).sort_values(["run", "column"], kind="stable").to_csv(
        os.path.join(a.out, "cohort_design_cell_sources.csv"), index=False)
    notes = [n.format(min_cells=span["min_cells"]) for n in TABLE_NOTES]
    write_tex(os.path.join(a.out, "supp_table_cohort_design.tex"), table_rows, cites, notes, len(table_rows))

    # ------------------------------------------------------------------- counts checked against the build
    by_run = V.set_index("run")
    tile_cache = {r: json.load(open(os.path.join(a.out, "cache", f"xenium_tiles_{r}.json")))
                  for r in V.run[V.fov_source == "vendor_native"]}
    fmap = {}
    for r in V.run[V.fov_source == "vendor_native"]:
        jp = configs[r].get("fovMap", "").replace(".csv", ".json")
        if os.path.exists(jp):
            fmap[r] = json.load(open(jp))
    # a dataset: the slides of one source study that share the organ and the disease state
    dataset_of = V.source_study + " | " + V.organ.astype(str) + " | " + V.disease_state
    same_partition = (pd.crosstab(dataset_of, V.dataset) > 0).sum(axis=1).eq(1).all() and \
        dataset_of.nunique() == V.dataset.nunique()
    V["dataset_of_table"] = dataset_of
    V.to_csv(os.path.join(a.out, "cohort_design_values.csv"), index=False)
    recomputed = {
        "slides": len(V),
        "datasets": dataset_of.nunique(),
        "datasets_label_column": V.dataset.nunique(),
        "datasets_same_grouping": bool(same_partition),
        "source_studies": V.source_study.nunique(),
        "platforms": V.platform.nunique(),
        "slides_cosmx": int((V.platform == "CosMx").sum()),
        "slides_xenium": int((V.platform == "Xenium").sum()),
        "slides_merscope": int((V.platform == "MERSCOPE").sum()),
        "tissue_types": V.organ.nunique(),
        "cells_before_qc": int(V.cells_before_qc.sum()),
        "cells_before_qc_millions": round(V.cells_before_qc.sum() / 1e6, 1),
        "cells_after_qc": int(V.cells_after_qc.sum()),
        "panel_targets_min": int(V.panel_targets.min()),
        "panel_targets_max": int(V.panel_targets.max()),
        "distinct_panels": V.drop_duplicates(["platform", "panel_targets", "panel_targets_addon"]).shape[0],
        "slides_vendor_fov": int((V.fov_source != "rasterized").sum()),
        "slides_fov_per_cell": int((V.fov_source == "native").sum()),
        "xenium_slides_tile_label": int((V.fov_source == "vendor_native").sum()),
        "slides_rasterized": int((V.fov_source == "rasterized").sum()),
        "merscope_fovs_min": int(V[V.platform == "MERSCOPE"].fovs_analysed.min()),
        "merscope_fovs_max": int(V[V.platform == "MERSCOPE"].fovs_analysed.max()),
        "slides_all_five_signals": int(V.per_fov_signals.str.contains("T").sum()),
        "straddling_cells": sum(j["cells_straddling_tiles"] for j in fmap.values()) if len(fmap) == len(tile_cache) else "",
        "straddling_cells_denominator": sum(j["n_cells"] for j in fmap.values()) if len(fmap) == len(tile_cache) else "",
    }
    if recomputed["straddling_cells"] != "":
        recomputed["straddling_cells_percent"] = round(100 * recomputed["straddling_cells"] / recomputed["straddling_cells_denominator"], 2)
    for r in V.run:
        for col in ("cells_before_qc", "cells_after_qc", "genes_after_qc", "fovs_analysed", "panel_targets",
                    "panel_targets_base", "panel_targets_addon", "fov_pitch_x_um", "fov_pitch_y_um",
                    "fov_number_follows_order", "fov_order_pearson_r"):
            recomputed[f"{r}:{col}"] = by_run.loc[r, col]
    check_rows = []
    if os.path.exists(a.quoted_counts):
        for q in csv.DictReader(open(a.quoted_counts)):
            got = recomputed.get(q["key"], "")
            try:
                tol = float(q.get("tolerance") or 0)
                match = abs(float(got) - float(q["quoted"])) <= tol
            except (TypeError, ValueError):
                match = str(got) == q["quoted"]
            extra = {k: v for k, v in q.items() if k not in ("key", "quantity", "quoted", "tolerance", "note")}
            check_rows.append(dict(key=q["key"], quantity=q["quantity"], quoted=q["quoted"], recomputed=got,
                                   match="yes" if match else "NO", **extra, note=q.get("note", "")))
        pd.DataFrame(check_rows).to_csv(os.path.join(a.out, "cohort_counts_check.csv"), index=False)
        bad = [c for c in check_rows if c["match"] == "NO"]
        print(f"\ncounts checked against the build: {len(check_rows)} checked, {len(bad)} mismatch(es)")
        for c in bad:
            print("  MISMATCH", c["key"], "quoted", c["quoted"], "recomputed", c["recomputed"])

    manifest = dict(
        built=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        script="experiments/cohort_design_table/build_design_table.py",
        benchmark_repo_commit=git_commit(REPO), tool_repo=tool_repo, tool_repo_commit=git_commit(tool_repo),
        root=a.root, run_overrides=override, preview_runs=preview, configs_dir=a.configs_dir, data_root=data_root,
        runs_file=a.runs, provenance=a.provenance, bib=a.bib, strict_files=a.strict_files, random_seed="none: no random draw",
        n_slides=len(V), curated_cells=len([c for c in cells if c["check"] != "computed"]),
        curated_cells_by_check=pd.Series([c["check"] for c in cells]).value_counts().to_dict(),
        curated_cells_by_basis=pd.Series([c["basis"] for c in cells]).value_counts().to_dict(),
        spanorm_constants=span,
        totals=dict(cells_before_qc=int(V.cells_before_qc.sum()), cells_after_qc=int(V.cells_after_qc.sum()),
                    fovs_analysed=int(V.fovs_analysed.sum()), datasets=int(dataset_of.nunique()),
                    source_studies=int(V.source_study.nunique()), panel_targets_min=int(V.panel_targets.min()),
                    panel_targets_max=int(V.panel_targets.max())),
        versions=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__,
                      scipy=module_version("scipy"), zarr=module_version("zarr"), pyarrow=module_version("pyarrow")),
    )
    with open(os.path.join(a.out, "build_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"\n{len(V)} slides; cells before QC {manifest['totals']['cells_before_qc']:,}; after QC "
          f"{manifest['totals']['cells_after_qc']:,}; FOVs {manifest['totals']['fovs_analysed']:,}")
    print("written to", a.out)


if __name__ == "__main__":
    main()
