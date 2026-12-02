#!/usr/bin/env python
"""
Subsample a BISTRO input store (a SpatialData zarr archive) into blocks of consecutive
fields of view (FOVs) and gene panels, for the computational cost experiment.

One subsample is a block of n consecutive FOVs in acquisition rank (the sorted unique
``fov`` values of the QC-passing table) and a gene panel of 300, 1,000, 5,000 or all genes,
drawn stratified by decile of mean expression over the block. The block start is drawn
with the run's seed among the starts whose block has at least half of its cells inside an
annotated tissue region; the coverage is computed with the same GeoJSON and pixel size the
pipeline uses, through the pipeline's own loader (``utils/data_loader.py`` of the BISTRO
checkout) when it is importable, and with a line-by-line reimplementation of it otherwise.

QC on the drawn panel. A panel of 300 or 1,000 genes leaves some cells of a block with zero
counts, and the TMM normalization is undefined for a zero-count cell (edgeR
``normLibSizes``: the 75th percentile factor of a column with library size 0 is NaN, and
``if (median(f75) < 1e-20)`` then stops with "missing value where TRUE/FALSE needed"), as
are the DESeq2 and scran size factors. The quality control that builds the pipeline's input store
(Supplementary Information, "Quality control per platform": on CosMx a cell needs at least 20
transcripts and 20 detected genes, and a FOV that keeps fewer than 200 cells is dropped) is therefore
re-applied to the drawn panel after the gene draw: cells with fewer than ``--qc-min-counts``
counts or fewer than ``--qc-min-genes`` detected genes over the panel are removed, and then
the FOVs left with fewer than ``--qc-min-cells-per-fov`` cells are dropped, unless that
would leave the block with fewer than ``--qc-min-fov`` FOVs, in which case the FOV rule is
suspended, every FOV is kept with its remaining cells, and the provenance says so. The
block start, the mean expression that stratifies the gene draw and the draws themselves are
computed on the block before the QC, so the seeds, starts and gene panels never depend on
the QC, and a store on which the QC removes nothing is reproduced byte for byte. The
full-slide, all-genes point reads the original store and is never filtered.

Each store holds ``tables/filtered`` subset to the block's cells (after the QC) and the
panel's genes (obs, var, X, layers, obsm and uns are kept) and the cell-centroid shapes of
the block's remaining FOVs, so that the table's region annotation stays valid. The pre-QC
table ``tables/table`` is not read by any BISTRO process on this platform (the only code
path that touches it is the MERSCOPE ``EntityID`` branch), so it is omitted unless
``--keep-table`` asks for a subset of it; the ``raw`` slot of the filtered table (21,731
pre-QC genes) and the label images are not read by any process and are omitted. Beside each
store a provenance JSON records the seed, the start rank, the FOV ids, the cells, the genes,
the annotation coverage, the QC removals and the overlap with the InSituType reference genes
when a gene list is given.

Levels, panels and seeds are command line options; the full-slide, all-genes point is not
copied (the pipeline reads the original store) but gets a provenance file and a manifest
row like every other point. Every written store is validated by reading it back with
``load_spatialdata`` of the checkout.

Regenerating a subset: ``--only fov3_g300_s1,fov3_g1000_s1`` (or ``--only-file``, one run
id per line) writes only those stores and their provenance files and carries the manifest
rows of every other point over from the existing manifest. ``--check-existing`` recomputes
every draw first and compares the start rank, the FOV ids and the gene names with the
provenance files already in the output folder (or ``--check-existing-dir``); on any
difference nothing is written and the exit code is 2. ``--dry-run`` stops after that pass
(no store, provenance or manifest is written); ``--qc-table`` writes the QC counts of every
point to a CSV in both modes.

Usage (see make_subsamples.sbatch for the production call):

    python -I subsample_zarr.py --zarr SRC.zarr --geojson tissue.geojson --pixel-size 0.12 \
        --checkout /path/to/BISTRO --out-dir /path/to/inputs \
        [--levels 392,196,98,49,25,12,6,3] [--panels 300,1000,5000,all] [--seeds 1,2] \
        [--reference-genes reference_genes.txt] [--lazy] [--keep-table] [--overwrite] \
        [--only RUN_ID,...] [--check-existing] [--dry-run] [--qc-table qc.csv]
"""

import argparse
import copy
import datetime as dt
import json
import os
import subprocess
import sys
import time
import types

import numpy as np
import pandas as pd

SCRIPT_VERSION = "2026-10-14b"
DEFAULT_PANELS = ["300", "1000", "5000", "all"]
MIN_COVERAGE = 0.5
N_STRATA = 10
# The pipeline's quality control, re-applied to the drawn panel (Supplementary Information,
# "Quality control per platform"): on CosMx, at least 20 transcripts and 20 detected genes per
# cell, and a FOV that keeps fewer than 200 cells is dropped. The FOV rule is
# suspended when it would leave a block with fewer than QC_MIN_FOV FOVs.
QC_MIN_COUNTS = 20
QC_MIN_GENES = 20
QC_MIN_CELLS_PER_FOV = 200
QC_MIN_FOV = 3
MANIFEST_COLUMNS = ["run_id", "level_fov", "panel", "seed", "store", "provenance", "source_is_original",
                    "n_fov", "n_cells", "n_genes", "start_rank", "first_fov", "last_fov", "annotation_coverage",
                    "coverage_fallback", "n_panel_genes_in_reference", "validated", "size_gb", "created",
                    "n_fov_drawn", "n_cells_drawn", "qc_applied", "qc_cells_removed", "qc_fovs_removed",
                    "qc_fov_rule_suspended"]


# ----------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------

def log(msg):
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def git_commit_of(path):
    """Commit of the repository that holds ``path`` (or None)."""
    try:
        out = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(path)),
                              "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or None
    except Exception:
        return None


def dir_size_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def halving_levels(n_fov, n_levels=8):
    """392, 196, 98, 49, 25, 12, 6, 3 for n_fov = 392: int(n / 2**k + 0.5)."""
    return [int(n_fov / 2 ** k + 0.5) for k in range(n_levels)]


def parse_int_list(text):
    return [int(x) for x in text.split(",") if x.strip()]


def parse_panels(text):
    out = []
    for x in text.split(","):
        x = x.strip().lower()
        if not x:
            continue
        out.append("all" if x == "all" else str(int(x)))
    return out


def run_id_of(level, panel, seed):
    return f"fov{level}_g{panel}_s{seed}"


# ----------------------------------------------------------------------------------------
# Source reading
# ----------------------------------------------------------------------------------------

def open_table_group(zarr_path, table_key):
    import zarr
    return zarr.open(os.path.join(zarr_path, "tables", table_key), mode="r")


def read_table_parts(group, lazy):
    """obs, var, obsm, uns and X (a csr_matrix, or a lazy sparse dataset when lazy)."""
    from anndata.experimental import read_elem, sparse_dataset
    t0 = time.time()
    obs = read_elem(group["obs"])
    var = read_elem(group["var"])
    obsm = {k: read_elem(group["obsm"][k]) for k in group["obsm"].keys()} if "obsm" in group else {}
    uns = read_elem(group["uns"]) if "uns" in group else {}
    layers = {k: group["layers"][k] for k in group["layers"].keys()} if "layers" in group else {}
    log(f"obs {obs.shape}, var {var.shape}, obsm {list(obsm)}, layers {list(layers)} read in {time.time() - t0:.1f} s")
    t0 = time.time()
    if lazy:
        X = sparse_dataset(group["X"])
        log("X opened lazily (rows are read per block)")
    else:
        X = read_elem(group["X"])
        log(f"X {X.shape} with {X.nnz:,} stored values read in {time.time() - t0:.1f} s")
    return obs, var, obsm, uns, layers, X


def read_rows(X, rows, lazy):
    """Row subset of X for a sorted array of row positions."""
    contiguous = len(rows) > 0 and rows[-1] - rows[0] + 1 == len(rows)
    if contiguous:
        return X[int(rows[0]):int(rows[-1]) + 1]
    return X[rows]


# ----------------------------------------------------------------------------------------
# Annotation coverage: the pipeline's own point-in-polygon mapping
# ----------------------------------------------------------------------------------------

def pipeline_loader(checkout):
    """Import load_tissue_annotations and load_spatialdata from the checkout, or None."""
    if not checkout:
        return None, None, "no checkout given"
    utils_dir = os.path.join(checkout, "utils")
    if not os.path.isfile(os.path.join(utils_dir, "data_loader.py")):
        return None, None, f"no data_loader.py under {utils_dir}"
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    try:
        import data_loader  # noqa: E402  (the checkout's module)
        return data_loader.load_tissue_annotations, data_loader.load_spatialdata, \
            os.path.join(utils_dir, "data_loader.py")
    except Exception as exc:  # pragma: no cover
        return None, None, f"import failed: {type(exc).__name__}: {exc}"


def coverage_fallback(obs, geojson, pixel_size):
    """Reimplementation of the GeoJSON branch of data_loader.load_tissue_annotations
    (BISTRO utils/data_loader.py): QuPath polygons in image pixels, scaled by the pixel
    size to micrometres, point-in-polygon on x_global_um / y_global_um with an STRtree."""
    import ast
    import geopandas as gpd
    from shapely.affinity import scale as shapely_scale
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    def _name(c):
        if isinstance(c, dict):
            return c.get("name")
        if isinstance(c, str):
            try:
                p = ast.literal_eval(c)
                return p.get("name") if isinstance(p, dict) else None
            except (ValueError, SyntaxError):
                return None
        return None

    anno = gpd.read_file(geojson)
    anno["category"] = anno["classification"].apply(_name)
    geoms = [shapely_scale(g, xfact=pixel_size, yfact=pixel_size, origin=(0, 0)) for g in anno["geometry"]]
    cats = list(anno["category"])
    tree = STRtree(geoms)
    labels = []
    for x, y in zip(obs["x_global_um"].values, obs["y_global_um"].values):
        pt = Point(x, y)
        found = None
        for idx in tree.query(pt):
            if geoms[idx].contains(pt):
                found = cats[idx]
                break
        labels.append(found if found else "None")
    return np.array(labels, dtype=object)


def annotation_labels(obs, geojson, pixel_size, load_tissue_annotations):
    """Per-cell tissue label ('None' when outside every polygon) and the loader used."""
    if load_tissue_annotations is not None:
        stand_in = types.SimpleNamespace(tables={"filtered": types.SimpleNamespace(
            obs=obs[["x_global_um", "y_global_um"]].copy())})
        load_tissue_annotations(stand_in, geojson, he_alignment_path=None,
                                pixel_size_um=pixel_size, polygon_out_path=None)
        labels = stand_in.tables["filtered"].obs["tissue_annotations"].astype(str).values
        return labels, "pipeline utils/data_loader.py:load_tissue_annotations"
    labels = coverage_fallback(obs, geojson, pixel_size)
    return labels, "fallback reimplementation of data_loader.load_tissue_annotations (GeoJSON branch)"


# ----------------------------------------------------------------------------------------
# Blocks and gene panels
# ----------------------------------------------------------------------------------------

def fov_table(obs, annotated):
    """Per FOV (acquisition rank order): fov id, cells, annotated cells, row positions."""
    fov = obs["fov"].to_numpy().astype(int)
    ids = np.unique(fov)                      # sorted unique fov values = acquisition rank
    rows_of = {}
    order = np.argsort(fov, kind="stable")
    sorted_fov = fov[order]
    bounds = np.searchsorted(sorted_fov, ids, side="left")
    bounds = np.append(bounds, len(fov))
    for i, f in enumerate(ids):
        rows_of[int(f)] = np.sort(order[bounds[i]:bounds[i + 1]])
    n_cells = np.array([len(rows_of[int(f)]) for f in ids])
    n_anno = np.array([int(annotated[rows_of[int(f)]].sum()) for f in ids])
    return ids, n_cells, n_anno, rows_of


def candidate_starts(n_cells, n_anno, level, min_coverage):
    """Coverage of every block of ``level`` consecutive FOVs and the eligible starts."""
    cum_c = np.concatenate([[0], np.cumsum(n_cells)])
    cum_a = np.concatenate([[0], np.cumsum(n_anno)])
    n_starts = len(n_cells) - level + 1
    cov = np.array([(cum_a[s + level] - cum_a[s]) / max(1, cum_c[s + level] - cum_c[s]) for s in range(n_starts)])
    eligible = np.where(cov >= min_coverage)[0]
    return cov, eligible


def draw_start(cov, eligible, seed, level):
    rng = np.random.default_rng([seed, level])
    if len(eligible):
        return int(rng.choice(eligible)), False
    return int(np.argmax(cov)), True       # no block reaches the threshold: best available


def gene_strata(mean_expr, rng):
    """Decile of mean expression (0 = lowest) by rank, ties broken by a seeded permutation."""
    g = len(mean_expr)
    tiebreak = rng.random(g)
    order = np.lexsort((tiebreak, mean_expr))     # primary key: mean expression
    rank = np.empty(g, dtype=int)
    rank[order] = np.arange(g)
    return (rank * N_STRATA) // g


def nested_panels(strata, panels, rng):
    """Nested stratified draws: the 300-gene panel is a subset of the 1,000-gene panel,
    which is a subset of the 5,000-gene panel, which is a subset of all genes. Every panel
    takes n // 10 genes from each decile and distributes the remainder, one per decile,
    from the highest-expression decile downwards. Returns {panel: sorted gene positions}
    and {panel: genes per decile}."""
    g = len(strata)
    sizes = []
    for p in panels:
        sizes.append(g if p == "all" else min(int(p), g))
    out, per_decile = {}, {}
    current = np.arange(g)
    for p, n in sorted(zip(panels, sizes), key=lambda t: -t[1]):
        if n >= len(current):
            chosen = current
        else:
            base, extra = divmod(n, N_STRATA)
            counts = [base + (1 if d >= N_STRATA - extra else 0) for d in range(N_STRATA)]
            chosen = []
            for d in range(N_STRATA):
                members = current[strata[current] == d]
                k = min(counts[d], len(members))
                if k:
                    chosen.append(rng.choice(members, size=k, replace=False))
            chosen = np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)
        out[p] = np.sort(chosen)
        per_decile[p] = [int((strata[out[p]] == d).sum()) for d in range(N_STRATA)]
        current = out[p]
    return out, per_decile


def draw_block(seed, level, ids, n_cells, n_anno, rows_of, min_coverage):
    """The block of a seed and level: coverage of every start, the drawn start, its FOV ids
    and the sorted row positions of its cells."""
    cov, eligible = candidate_starts(n_cells, n_anno, level, min_coverage)
    start, fallback = draw_start(cov, eligible, seed, level)
    block_ids = ids[start:start + level]
    rows = np.sort(np.concatenate([rows_of[int(f)] for f in block_ids]))
    return cov, eligible, start, fallback, block_ids, rows


def draw_panels(X, rows, lazy, seed, level, panels):
    """The block's cells at all genes (before the QC) and the nested panels drawn on the
    mean expression over those cells."""
    Xb_all = read_rows(X, rows, lazy)
    mean_expr = np.asarray(Xb_all.mean(axis=0)).ravel()
    rng_genes = np.random.default_rng([seed, level, 1000003])
    strata = gene_strata(mean_expr, rng_genes)
    panel_cols, per_decile = nested_panels(strata, panels, rng_genes)
    return Xb_all, panel_cols, per_decile


# ----------------------------------------------------------------------------------------
# QC on the drawn panel
# ----------------------------------------------------------------------------------------

def panel_qc(Xp, fov_rows, block_ids, min_counts, min_genes, min_cells_per_fov, min_fov):
    """The pipeline's cell-level QC and the CosMx FOV rule over the drawn panel.

    ``Xp`` is the block's cells (rows, before the QC) at the panel's genes; ``fov_rows``
    the FOV id of each row; ``block_ids`` the block's FOV ids in rank order. Returns the
    boolean mask of the rows that stay and a dict for the provenance."""
    counts = np.asarray(Xp.sum(axis=1)).ravel()
    detected = np.asarray((Xp > 0).sum(axis=1)).ravel()
    low_counts = counts < min_counts
    low_genes = detected < min_genes
    keep = ~(low_counts | low_genes)
    fov_rows = np.asarray(fov_rows).astype(int)
    kept_ids, kept_n = np.unique(fov_rows[keep], return_counts=True)
    kept_per_fov = dict(zip(kept_ids.tolist(), kept_n.tolist()))
    block_ids = [int(f) for f in block_ids]
    small = [f for f in block_ids if kept_per_fov.get(f, 0) < min_cells_per_fov]
    n_left = len(block_ids) - len(small)
    suspended = bool(small) and n_left < min_fov
    removed_by_fov_rule = 0
    if small and not suspended:
        in_small = np.isin(fov_rows, small)
        removed_by_fov_rule = int((keep & in_small).sum())
        keep = keep & ~in_small
    n_after = int(keep.sum())
    fov_after = [f for f in block_ids if kept_per_fov.get(f, 0) > 0 and (suspended or f not in small)]
    info = {
        "rule": (f"cells with fewer than {min_counts} counts or fewer than {min_genes} detected genes over the "
                 f"drawn panel are removed; then FOVs left with fewer than {min_cells_per_fov} cells are dropped, "
                 f"unless the block would keep fewer than {min_fov} FOVs (the FOV rule is then suspended)"),
        "source": "the quality control that builds the pipeline's input store (Supplementary Information, Quality control per platform)",
        "min_counts": int(min_counts), "min_genes": int(min_genes),
        "min_cells_per_fov": int(min_cells_per_fov), "min_fov_per_block": int(min_fov),
        "cells_before": int(len(counts)),
        "cells_zero_count": int((counts == 0).sum()),
        "cells_below_min_counts": int(low_counts.sum()),
        "cells_below_min_genes": int(low_genes.sum()),
        "cells_removed_by_cell_rule": int((low_counts | low_genes).sum()),
        "fovs_below_min_cells_after_cell_rule": small,
        "cells_left_in_those_fovs": [kept_per_fov.get(f, 0) for f in small],
        "fov_rule_applied": bool(small) and not suspended,
        "fov_rule_suspended": suspended,
        "fov_rule_note": (f"dropping the {len(small)} FOV(s) below {min_cells_per_fov} cells would leave {n_left} FOV(s), "
                          f"fewer than {min_fov}: the FOV rule is suspended and the block is kept with every FOV and its remaining cells"
                          if suspended else ""),
        "fovs_removed": [] if suspended else small,
        "cells_removed_by_fov_rule": removed_by_fov_rule,
        "cells_removed": int(len(counts)) - n_after,
        "cells_after": n_after,
        "n_fov_after": len(fov_after),
        "fov_ids_after": fov_after,
        "min_counts_per_cell_after": (float(counts[keep].min()) if n_after else None),
        "min_detected_genes_after": (int(detected[keep].min()) if n_after else None),
    }
    return keep, info


def compare_with_existing(prov_path, start, block_ids, genes_names):
    """Differences between a recomputed draw and an existing provenance file (or None)."""
    with open(prov_path) as fh:
        old = json.load(fh)
    diffs = []
    if int(old["block"]["start_rank"]) != int(start):
        diffs.append(f"start rank {old['block']['start_rank']} on disk, {start} recomputed")
    if [int(f) for f in old["block"]["fov_ids"]] != [int(f) for f in block_ids]:
        diffs.append("FOV ids differ")
    old_genes = [str(g) for g in old["genes"]["names"]]
    if old_genes != [str(g) for g in genes_names]:
        diffs.append(f"gene names differ ({len(set(old_genes) ^ set(genes_names))} genes not shared)")
    return "; ".join(diffs) or None


# ----------------------------------------------------------------------------------------
# Writing and validation
# ----------------------------------------------------------------------------------------

def read_all_shapes(zarr_path):
    import spatialdata as sd
    t0 = time.time()
    s = sd.read_zarr(zarr_path, selection=("shapes",))
    log(f"{len(s.shapes)} shape elements read in {time.time() - t0:.1f} s")
    return dict(s.shapes)


def region_name_of(obs, rows):
    """The region names (table annotation targets) of the given cells, in rank order."""
    if "region" in obs.columns:
        vals = obs["region"].astype(str).values[rows]
        return list(dict.fromkeys(vals))
    return []


def build_subset(obs, var, obsm, uns, layers, X, rows, cols, lazy):
    """AnnData of the block's cells and the panel's genes."""
    import anndata as ad
    import scipy.sparse as sp
    Xb = read_rows(X, rows, lazy)
    if not sp.issparse(Xb):
        Xb = sp.csr_matrix(Xb)
    Xb = sp.csr_matrix(Xb)
    if cols is not None and len(cols) != Xb.shape[1]:
        Xb = Xb[:, cols]
    Xb = sp.csr_matrix(Xb)
    obs_b = obs.iloc[rows].copy()
    for c in obs_b.columns:
        if str(obs_b[c].dtype) == "category":
            obs_b[c] = obs_b[c].cat.remove_unused_categories()
    var_b = var.iloc[cols].copy() if cols is not None else var.copy()
    a = ad.AnnData(X=Xb, obs=obs_b, var=var_b)
    for k, v in obsm.items():
        a.obsm[k] = np.asarray(v)[rows]
    for k, arr in layers.items():
        from anndata.experimental import sparse_dataset
        try:
            lay = sparse_dataset(arr)
            lb = read_rows(lay, rows, True)
            a.layers[k] = sp.csr_matrix(lb)[:, cols] if cols is not None else sp.csr_matrix(lb)
        except Exception:
            lb = np.asarray(arr)[rows]
            a.layers[k] = lb[:, cols] if cols is not None else lb
    u = copy.deepcopy(uns) if uns else {}
    attrs = dict(u.get("spatialdata_attrs", {}))
    region_key = attrs.get("region_key", "region")
    instance_key = attrs.get("instance_key", "cell_ID")
    regions = region_name_of(obs_b, np.arange(len(obs_b)))
    u["spatialdata_attrs"] = {"region": regions, "region_key": region_key, "instance_key": instance_key}
    a.uns = u
    return a, regions


def write_store(out_path, adata, shapes, overwrite):
    import shutil
    import spatialdata as sd
    if os.path.exists(out_path):
        if not overwrite:
            raise FileExistsError(f"{out_path} exists; pass --overwrite to replace it")
        shutil.rmtree(out_path)
    t0 = time.time()
    sdata = sd.SpatialData(tables={"filtered": adata}, shapes=shapes)
    sdata.write(out_path)
    log(f"written {out_path} ({adata.n_obs:,} cells x {adata.n_vars:,} genes, {len(shapes)} shape elements) in {time.time() - t0:.1f} s")


def validate_store(out_path, load_spatialdata, n_cells, n_genes, n_shapes):
    """Read the store back with the pipeline's loader and compare the dimensions."""
    result = {"loader": "utils/data_loader.py:load_spatialdata", "ok": False}
    try:
        sd_obj = load_spatialdata(out_path)
        t = sd_obj.tables["filtered"]
        result.update({
            "cells": int(t.n_obs), "genes": int(t.n_vars), "n_shapes": int(len(sd_obj.shapes)),
            "obs_has": {c: bool(c in t.obs.columns) for c in
                        ["fov", "x_global_um", "y_global_um", "area_um2", "cell_ID", "region", "nCount_RNA"]},
            "region_attrs_ok": bool(set(t.obs["region"].astype(str).unique())
                                    <= set(t.uns["spatialdata_attrs"]["region"])),
            "fov_unique": int(t.obs["fov"].nunique()),
        })
        result["ok"] = (result["cells"] == n_cells and result["genes"] == n_genes
                        and result["n_shapes"] == n_shapes and all(result["obs_has"].values())
                        and result["region_attrs_ok"])
        del sd_obj
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def keep_table_subset(zarr_path, cell_ids, cols_names, out_sdata_path):
    """Optional: tables/table (pre-QC) subset to the same cells, every pre-QC gene kept.
    Written into an existing store with spatialdata after the main write."""
    import anndata as ad
    import scipy.sparse as sp
    import spatialdata as sd
    from anndata.experimental import read_elem, sparse_dataset
    g = open_table_group(zarr_path, "table")
    obs = read_elem(g["obs"])
    pos = pd.Series(np.arange(len(obs)), index=obs.index.astype(str))
    rows = np.sort(pos.reindex(pd.Index(cell_ids).astype(str)).dropna().astype(int).values)
    X = read_rows(sparse_dataset(g["X"]), rows, True)
    var = read_elem(g["var"])
    obsm = {k: np.asarray(read_elem(g["obsm"][k]))[rows] for k in g["obsm"].keys()} if "obsm" in g else {}
    uns = read_elem(g["uns"]) if "uns" in g else {}
    obs_b = obs.iloc[rows].copy()
    for c in obs_b.columns:
        if str(obs_b[c].dtype) == "category":
            obs_b[c] = obs_b[c].cat.remove_unused_categories()
    a = ad.AnnData(X=sp.csr_matrix(X), obs=obs_b, var=var)
    for k, v in obsm.items():
        a.obsm[k] = v
    attrs = dict(uns.get("spatialdata_attrs", {}))
    a.uns = {"spatialdata_attrs": {"region": region_name_of(obs_b, np.arange(len(obs_b))),
                                   "region_key": attrs.get("region_key", "region"),
                                   "instance_key": attrs.get("instance_key", "cell_ID")}}
    sdata = sd.read_zarr(out_sdata_path)
    sdata.tables["table"] = a
    sdata.write_element("table")
    return int(a.n_obs), int(a.n_vars)


# ----------------------------------------------------------------------------------------
# Reference genes (optional)
# ----------------------------------------------------------------------------------------

def load_reference_genes(path, rdata_path):
    """Gene names of the InSituType reference. A text list (one gene per line, written for
    example by make_subsamples.sbatch with R) is used when given; otherwise the RData file
    is read with pyreadr or rdata when one of them is importable, else the overlap is
    skipped. Returns (set or None, note)."""
    if path and os.path.isfile(path):
        with open(path) as fh:
            genes = {ln.strip() for ln in fh if ln.strip()}
        return genes, f"text list {path} ({len(genes)} genes)"
    if rdata_path and os.path.isfile(rdata_path):
        try:
            import pyreadr
            res = pyreadr.read_r(rdata_path)
            for k, v in res.items():
                if hasattr(v, "index"):
                    return set(map(str, v.index)), f"pyreadr on {rdata_path} (object {k})"
        except ImportError:
            pass
        except Exception as exc:
            return None, f"pyreadr failed: {type(exc).__name__}: {exc}"
        try:
            import rdata
            parsed = rdata.parser.parse_file(rdata_path)
            conv = rdata.conversion.convert(parsed)
            for k, v in conv.items():
                if hasattr(v, "index"):
                    return set(map(str, v.index)), f"rdata on {rdata_path} (object {k})"
        except ImportError:
            pass
        except Exception as exc:
            return None, f"rdata failed: {type(exc).__name__}: {exc}"
        return None, "skipped: neither a gene list nor pyreadr or rdata available"
    return None, "skipped: no reference given"


def clean_gene_name(g):
    """Mirror of clean_gene_names in bin/annotation/run_insitutype.R as far as the overlap
    needs it: InSituType matches on exact names after cleaning; here only whitespace is
    stripped, so the count is a lower bound when the R cleaning changes names."""
    return str(g).strip()


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------

def read_only_list(only, only_file):
    ids = set()
    if only:
        ids |= {x.strip() for x in only.split(",") if x.strip()}
    if only_file:
        with open(only_file) as fh:
            ids |= {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zarr", required=True, help="source SpatialData zarr (the QC'd store the pipeline reads)")
    ap.add_argument("--geojson", required=True, help="tissue annotation GeoJSON of the slide (params.tissueAnnotation)")
    ap.add_argument("--pixel-size", type=float, required=True, help="image pixel size in um (params.pixelSize)")
    ap.add_argument("--out-dir", required=True, help="folder for the stores and the provenance files")
    ap.add_argument("--checkout", default=None, help="BISTRO checkout: its utils/data_loader.py maps cells to the annotation and validates the stores")
    ap.add_argument("--table-key", default="filtered")
    ap.add_argument("--levels", default=None, help="comma list of FOVs per block; default: halving series of the slide's FOV count")
    ap.add_argument("--panels", default=",".join(DEFAULT_PANELS))
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    ap.add_argument("--reference-genes", default=None, help="text file with one reference gene per line")
    ap.add_argument("--reference-rdata", default=None, help="the InSituType RData, read only if pyreadr or rdata is importable")
    ap.add_argument("--lazy", action="store_true", help="read X rows per block from the zarr instead of loading it once")
    ap.add_argument("--keep-table", action="store_true", help="also write tables/table subset to the block's cells (all pre-QC genes)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--manifest", default=None, help="CSV manifest to write (default <out-dir>/subsamples.csv)")
    ap.add_argument("--threads", type=int, default=None, help="blosc compression threads")
    ap.add_argument("--qc-min-counts", type=int, default=QC_MIN_COUNTS, help="QC on the drawn panel: minimum counts per cell")
    ap.add_argument("--qc-min-genes", type=int, default=QC_MIN_GENES, help="QC on the drawn panel: minimum detected genes per cell")
    ap.add_argument("--qc-min-cells-per-fov", type=int, default=QC_MIN_CELLS_PER_FOV, help="QC on the drawn panel: a FOV left with fewer cells is dropped")
    ap.add_argument("--qc-min-fov", type=int, default=QC_MIN_FOV, help="the FOV rule is suspended when it would leave a block with fewer FOVs")
    ap.add_argument("--only", default=None, help="comma list of run ids: write only these stores and provenance files; the manifest rows of the other points are carried over")
    ap.add_argument("--only-file", default=None, help="file with one run id per line, added to --only")
    ap.add_argument("--check-existing", action="store_true", help="recompute every draw and compare it with the provenance files on disk before writing anything; exit 2 on a difference")
    ap.add_argument("--check-existing-dir", default=None, help="folder of the provenance files to compare with (default --out-dir)")
    ap.add_argument("--dry-run", action="store_true", help="compute the draws and the QC, write the QC table if asked, write no store, provenance or manifest")
    ap.add_argument("--qc-table", default=None, help="CSV with the QC counts of every point (written in both modes)")
    args = ap.parse_args()

    if args.threads:
        try:
            import numcodecs.blosc
            numcodecs.blosc.set_nthreads(args.threads)
        except Exception:
            pass

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = args.manifest or os.path.join(args.out_dir, "subsamples.csv")
    panels = parse_panels(args.panels)
    seeds = parse_int_list(args.seeds)
    only = read_only_list(args.only, args.only_file)
    if (args.only is not None or args.only_file is not None) and not only:
        sys.exit("--only or --only-file given but no run id listed; refusing to regenerate everything")
    check_dir = args.check_existing_dir or args.out_dir
    qc_args = (args.qc_min_counts, args.qc_min_genes, args.qc_min_cells_per_fov, args.qc_min_fov)

    load_tissue_annotations, load_spatialdata, loader_note = pipeline_loader(args.checkout)
    log(f"pipeline loader: {loader_note}")
    if only:
        log(f"regenerating only {len(only)} point(s): {', '.join(sorted(only))}")
    if args.dry_run:
        log("dry run: no store, provenance or manifest is written")

    # ---- source ----
    group = open_table_group(args.zarr, args.table_key)
    obs, var, obsm, uns, layers, X = read_table_parts(group, args.lazy)
    n_cells_total, n_genes_total = len(obs), len(var)
    for col in ("fov", "x_global_um", "y_global_um"):
        if col not in obs.columns:
            sys.exit(f"obs has no column {col}; this script expects the BISTRO coordinate convention")
    fov_all = obs["fov"].to_numpy().astype(int)

    # ---- annotation coverage (whole slide, once) ----
    t0 = time.time()
    labels, loader_used = annotation_labels(obs, args.geojson, args.pixel_size, load_tissue_annotations)
    annotated = (labels != "None") & (labels != "nan") & (labels != "")
    slide_cov = float(annotated.mean())
    log(f"annotation: {int(annotated.sum()):,} of {n_cells_total:,} cells ({100 * slide_cov:.1f}%) inside a polygon, "
        f"via {loader_used}, in {time.time() - t0:.0f} s")

    ids, n_cells, n_anno, rows_of = fov_table(obs, annotated)
    n_fov = len(ids)
    levels = parse_int_list(args.levels) if args.levels else halving_levels(n_fov)
    levels = [lv for lv in levels if 1 <= lv <= n_fov]
    log(f"{n_fov} FOVs with cells (ids {ids.min()} to {ids.max()}); cells per FOV {n_cells.min()} to {n_cells.max()}; "
        f"levels {levels}; panels {panels}; seeds {seeds}")
    log(f"QC on the drawn panel: at least {args.qc_min_counts} counts and {args.qc_min_genes} detected genes per cell; "
        f"FOVs left with fewer than {args.qc_min_cells_per_fov} cells dropped unless fewer than {args.qc_min_fov} FOVs would remain")

    ref_genes, ref_note = load_reference_genes(args.reference_genes, args.reference_rdata)
    log(f"reference genes: {ref_note}")
    ref_clean = {clean_gene_name(g) for g in ref_genes} if ref_genes else None
    var_names = np.array(var.index.astype(str))

    def panel_order(ps):
        return sorted(ps, key=lambda q: -(n_genes_total if q == "all" else int(q)))

    # ---- pass 1: every draw recomputed, compared with the provenance on disk, QC counted ----
    qc_rows = []
    if args.check_existing or args.dry_run or args.qc_table:
        mismatches = []
        n_compared = 0
        for seed in seeds:
            for level in levels:
                cov, eligible, start, fallback, block_ids, rows = draw_block(seed, level, ids, n_cells, n_anno, rows_of, args.min_coverage)
                Xb_all, panel_cols, per_decile = draw_panels(X, rows, args.lazy, seed, level, panels)
                for p in panel_order(panels):
                    cols = panel_cols[p]
                    rid = run_id_of(level, p, seed)
                    genes_names = [str(g) for g in var_names[cols]]
                    prov_path = os.path.join(check_dir, rid + ".provenance.json")
                    status = "no provenance on disk"
                    if args.check_existing and os.path.isfile(prov_path):
                        d = compare_with_existing(prov_path, start, block_ids, genes_names)
                        n_compared += 1
                        status = "same draw as on disk" if d is None else d
                        if d is not None:
                            mismatches.append(f"{rid}: {d}")
                    Xp = Xb_all if len(cols) == Xb_all.shape[1] else Xb_all[:, cols]
                    _keep, info = panel_qc(Xp, fov_all[rows], block_ids, *qc_args)
                    is_original = (level == n_fov and p == "all")
                    qc_rows.append({"run_id": rid, "seed": seed, "level_fov": level, "panel": p, "start_rank": start,
                                    "n_cells_drawn": int(len(rows)), "n_genes": int(len(cols)),
                                    "cells_zero_count": info["cells_zero_count"],
                                    "cells_below_min_counts": info["cells_below_min_counts"],
                                    "cells_below_min_genes": info["cells_below_min_genes"],
                                    "cells_removed_by_cell_rule": info["cells_removed_by_cell_rule"],
                                    "fovs_below_min_cells": len(info["fovs_below_min_cells_after_cell_rule"]),
                                    "fov_rule_suspended": info["fov_rule_suspended"],
                                    "fovs_removed": len(info["fovs_removed"]),
                                    "cells_removed_by_fov_rule": info["cells_removed_by_fov_rule"],
                                    "cells_removed": info["cells_removed"], "n_cells_after": info["cells_after"],
                                    "n_fov_after": info["n_fov_after"],
                                    "qc_applied_to_store": ("no: original store" if is_original else "yes"),
                                    "selected": ("yes" if (not only or rid in only) else "no"),
                                    "draw_check": status})
                    log(f"  {rid}: {status}; QC removes {info['cells_removed']:,} of {len(rows):,} cells "
                        f"({info['cells_zero_count']:,} with zero counts) and {len(info['fovs_removed'])} of {level} FOVs"
                        f"{' (FOV rule suspended)' if info['fov_rule_suspended'] else ''}")
                del Xb_all
        if args.qc_table:
            pd.DataFrame(qc_rows).to_csv(args.qc_table, index=False)
            log(f"QC table written to {args.qc_table} ({len(qc_rows)} points)")
        if args.check_existing:
            log(f"draw check: {n_compared} provenance files compared, {len(mismatches)} differ")
            if mismatches:
                for m in mismatches:
                    log(f"  DIFFERENT: {m}")
                log("nothing written: the draws do not reproduce the provenance on disk")
                sys.exit(2)
        if args.dry_run:
            log("dry run finished")
            return

    all_shapes = None
    software = {}
    try:
        import anndata, spatialdata, zarr
        software = {"python": sys.version.split()[0], "spatialdata": spatialdata.__version__,
                    "anndata": anndata.__version__, "zarr": zarr.__version__,
                    "numpy": np.__version__, "pandas": pd.__version__}
    except Exception:
        pass
    script_info = {"path": os.path.abspath(__file__), "git_commit": git_commit_of(__file__), "version": SCRIPT_VERSION}

    # ---- pass 2: the stores ----
    cov_rows = []
    manifest_rows = []
    existing_manifest = None
    if only and os.path.isfile(manifest_path):
        existing_manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        log(f"existing manifest {manifest_path}: {len(existing_manifest)} rows; the rows of the other points are carried over")

    def write_manifest():
        new = pd.DataFrame(manifest_rows)
        if existing_manifest is not None:
            new = new.astype(str)        # text like the carried rows: integers stay integers after the merge
            old = existing_manifest[~existing_manifest["run_id"].isin(set(new["run_id"]))]
            new = pd.concat([old, new], ignore_index=True)
            order = {rid: i for i, rid in enumerate(existing_manifest["run_id"])}
            new = new.iloc[np.argsort([order.get(r, len(order) + i) for i, r in enumerate(new["run_id"])], kind="stable")]
        cols_out = [c for c in MANIFEST_COLUMNS if c in new.columns] + [c for c in new.columns if c not in MANIFEST_COLUMNS]
        new.to_csv(manifest_path, index=False, columns=cols_out)
        return new

    for seed in seeds:
        for level in levels:
            cov, eligible, start, fallback, block_ids, rows = draw_block(seed, level, ids, n_cells, n_anno, rows_of, args.min_coverage)
            for s, c in enumerate(cov):
                cov_rows.append({"seed": seed, "level_fov": level, "start_rank": s, "coverage": c,
                                 "eligible": bool(c >= args.min_coverage), "chosen": bool(s == start)})
            if only and not any(run_id_of(level, p, seed) in only for p in panels):
                continue
            block_cov = float(annotated[rows].mean())
            log(f"seed {seed} level {level}: start rank {start} (FOV ids {block_ids[0]} to {block_ids[-1]}), "
                f"{len(rows):,} cells, coverage {100 * block_cov:.1f}% ({len(eligible)} of {len(cov)} starts eligible"
                f"{', fallback to the best start' if fallback else ''})")

            # mean expression over the block (all genes, before the QC) and the nested panels
            t0 = time.time()
            Xb_all, panel_cols, per_decile = draw_panels(X, rows, args.lazy, seed, level, panels)
            log(f"  mean expression over the block and nested panels drawn in {time.time() - t0:.1f} s")

            block_info = {
                "start_rank": start, "end_rank": start + level - 1, "n_fov": int(level),
                "fov_ids": [int(f) for f in block_ids], "n_cells": int(len(rows)),
                "cells_per_fov_min": int(n_cells[start:start + level].min()),
                "cells_per_fov_max": int(n_cells[start:start + level].max()),
                "annotation_coverage": block_cov, "min_coverage": args.min_coverage,
                "n_candidate_starts": int(len(cov)), "n_eligible_starts": int(len(eligible)),
                "coverage_fallback": bool(fallback),
                "rng": f"numpy default_rng([seed, level]) = default_rng([{seed}, {level}]), choice among the eligible starts",
                "note": "the block as drawn, before the QC on the drawn panel; the cells and FOVs written are under qc and written",
            }

            larger = None
            for p in panel_order(panels):
                cols = panel_cols[p]
                rid = run_id_of(level, p, seed)
                is_original = (level == n_fov and p == "all")
                selected = (not only) or (rid in only)
                if not selected:
                    larger = rid
                    continue
                store = args.zarr if is_original else os.path.join(args.out_dir, rid + ".zarr")
                genes_names = [str(g) for g in var_names[cols]]
                n_ref = int(sum(1 for g in genes_names if clean_gene_name(g) in ref_clean)) if ref_clean else None

                # QC on the drawn panel (counted for every point, applied to every copied store)
                Xp = Xb_all if len(cols) == Xb_all.shape[1] else Xb_all[:, cols]
                keep, qc_info = panel_qc(Xp, fov_all[rows], block_ids, *qc_args)
                del Xp
                qc_info["applied"] = not is_original
                if is_original:
                    qc_info["note"] = "not applied: the pipeline reads the original store at this point; the counts above describe it"
                rows_p = rows[keep] if not is_original else rows
                fov_after = qc_info["fov_ids_after"] if not is_original else [int(f) for f in block_ids]
                log(f"  {rid}: QC removes {qc_info['cells_removed']:,} of {len(rows):,} cells "
                    f"({qc_info['cells_zero_count']:,} with zero counts, {qc_info['cells_below_min_counts']:,} below "
                    f"{args.qc_min_counts} counts, {qc_info['cells_below_min_genes']:,} below {args.qc_min_genes} genes) and "
                    f"{len(qc_info['fovs_removed'])} of {level} FOVs"
                    f"{' (FOV rule suspended: ' + qc_info['fov_rule_note'] + ')' if qc_info['fov_rule_suspended'] else ''}"
                    f"{'; not applied to the original store' if is_original else ''}")

                prov = {
                    "run_id": rid, "store": store, "source_is_original": is_original,
                    "source_zarr": args.zarr, "source_table": args.table_key,
                    "seed": seed, "level_fov": int(level), "panel": p,
                    "n_genes_requested": (n_genes_total if p == "all" else int(p)),
                    "block": block_info,
                    "genes": {
                        "n_genes": int(len(cols)),
                        "stratification": "decile of mean expression over the block's cells (10 strata by rank, ties broken by a seeded permutation); n // 10 genes per decile, remainder one per decile from the highest decile down",
                        "nested_in": larger, "per_decile": per_decile[p],
                        "rng": f"numpy default_rng([seed, level, 1000003]) = default_rng([{seed}, {level}, 1000003]), shared by the tie-break and the nested draws",
                        "names": genes_names,
                    },
                    "qc": qc_info,
                    "reference": {"file": args.reference_rdata or args.reference_genes, "note": ref_note,
                                  "n_reference_genes": (len(ref_clean) if ref_clean else None),
                                  "n_panel_genes_in_reference": n_ref},
                    "annotation": {"geojson": args.geojson, "pixel_size_um": args.pixel_size, "loader": loader_used,
                                   "slide_annotated_fraction": slide_cov},
                    "slide": {"n_fov": int(n_fov), "fov_ids_min": int(ids.min()), "fov_ids_max": int(ids.max()),
                              "n_cells": int(n_cells_total), "n_genes": int(n_genes_total)},
                    "written": None, "validation": None,
                    "software": software, "script": script_info,
                    "created": dt.datetime.now().isoformat(timespec="seconds"),
                }
                larger = rid
                size_gb = None
                if is_original:
                    prov["written"] = {"note": "no copy: the pipeline reads the original store at this point",
                                       "cells": int(len(rows)), "genes": int(len(cols)), "n_fov": int(level),
                                       "fov_ids": [int(f) for f in block_ids]}
                    prov["validation"] = {"skipped": "original store"}
                    validated = ""
                else:
                    if all_shapes is None:
                        all_shapes = read_all_shapes(args.zarr)
                    adata, regions = build_subset(obs, var, obsm, uns, layers, X, rows_p, cols, args.lazy)
                    shapes = {}
                    missing_shapes = []
                    for r in regions:
                        if r in all_shapes:
                            g2 = all_shapes[r].copy(deep=True)
                            g2.attrs = copy.deepcopy(all_shapes[r].attrs)
                            shapes[r] = g2
                        else:
                            missing_shapes.append(r)
                    write_store(store, adata, shapes, args.overwrite)
                    written = {"elements": ["tables/filtered"] + [f"shapes/{r}" for r in shapes],
                               "kept_in_table": ["obs", "var", "X", "layers", "obsm", "uns"],
                               "dropped": ["tables/filtered/raw", "labels"] + ([] if args.keep_table else ["tables/table"]),
                               "missing_shapes": missing_shapes, "keep_table": bool(args.keep_table),
                               "cells": int(adata.n_obs), "genes": int(adata.n_vars),
                               "n_fov": int(len(fov_after)), "fov_ids": [int(f) for f in fov_after],
                               "note": "the store after the QC on the drawn panel; block gives the cells and FOVs as drawn"}
                    if args.keep_table:
                        nt = keep_table_subset(args.zarr, list(adata.obs.index.astype(str)), None, store)
                        written["table_subset"] = {"cells": nt[0], "genes": nt[1]}
                        written["elements"].append("tables/table")
                    prov["written"] = written
                    if load_spatialdata is not None:
                        prov["validation"] = validate_store(store, load_spatialdata, adata.n_obs, adata.n_vars, len(shapes))
                        validated = "yes" if prov["validation"].get("ok") else "FAILED"
                        log(f"  validation {validated}: {json.dumps({k: v for k, v in prov['validation'].items() if k != 'obs_has'})}")
                    else:
                        prov["validation"] = {"skipped": loader_note}
                        validated = "skipped"
                    size_gb = dir_size_bytes(store) / 1e9
                    del adata
                prov_path = os.path.join(args.out_dir, rid + ".provenance.json")
                with open(prov_path, "w") as fh:
                    json.dump(prov, fh, indent=1)
                manifest_rows.append({
                    "run_id": rid, "level_fov": level, "panel": p, "seed": seed, "store": store,
                    "provenance": prov_path, "source_is_original": is_original,
                    "n_fov": int(len(fov_after)), "n_cells": int(len(rows_p)), "n_genes": int(len(cols)),
                    "start_rank": start, "first_fov": int(block_ids[0]), "last_fov": int(block_ids[-1]),
                    "annotation_coverage": round(block_cov, 4), "coverage_fallback": bool(fallback),
                    "n_panel_genes_in_reference": n_ref if n_ref is not None else "",
                    "validated": validated, "size_gb": (round(size_gb, 3) if size_gb is not None else ""),
                    "created": prov["created"],
                    "n_fov_drawn": int(level), "n_cells_drawn": int(len(rows)),
                    "qc_applied": ("no: original store" if is_original else "yes"),
                    "qc_cells_removed": (0 if is_original else qc_info["cells_removed"]),
                    "qc_fovs_removed": (0 if is_original else len(qc_info["fovs_removed"])),
                    "qc_fov_rule_suspended": (False if is_original else qc_info["fov_rule_suspended"]),
                })
                write_manifest()
            del Xb_all

    cov_path = os.path.join(args.out_dir, "block_coverage.csv")
    if not only or not os.path.isfile(cov_path):
        pd.DataFrame(cov_rows).to_csv(cov_path, index=False)
    man = write_manifest() if manifest_rows else (existing_manifest if existing_manifest is not None else pd.DataFrame())
    new = pd.DataFrame(manifest_rows) if manifest_rows else pd.DataFrame(columns=MANIFEST_COLUMNS)
    total_gb = pd.to_numeric(man["size_gb"], errors="coerce").fillna(0).sum() if len(man) else 0.0
    n_fail = int((new["validated"] == "FAILED").sum()) if len(new) else 0
    n_written = int((~new["source_is_original"].astype(bool)).sum()) if len(new) else 0
    log(f"done: {len(new)} points computed, {n_written} stores written, manifest {manifest_path} with {len(man)} rows, "
        f"{total_gb:.1f} GB on disk, {n_fail} validation failures")
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
