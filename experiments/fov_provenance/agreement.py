#!/usr/bin/env python
"""
Agreement between the pseudo-FOV assignment (FOV by rasterized cell centroid)
and the vendor FOV assignment, on the seven slides that have both.

Per run, on the cells present in both per-cell metadata files (inner join on
cell_id):
  ari                       adjusted Rand index between the two partitions
  purity_vendor_in_pseudo   fraction of cells in the majority pseudo-FOV of their vendor FOV
  purity_pseudo_in_vendor   fraction of cells in the majority vendor FOV of their pseudo-FOV
  vendor_per_pseudo_*       vendor FOVs sharing at least one cell with a pseudo-FOV
  pseudo_per_vendor_*       pseudo-FOVs sharing at least one cell with a vendor FOV
  offset_x_um, offset_y_um  Xenium only: origin of the vendor tiles minus origin of
                            the pseudo grid
  edge_shift_*              Xenium only: distance of the left (top) edge of every
                            vendor tile from the nearest line of the pseudo grid
and the checks that the join pairs the same cells and that, on Xenium, the tile
of every cell equals the tile of the map file named in norm/fov_info.json
(map_tile_differs). The integer FOV index of a tile can differ from the map
(map_fov_integer_differs, map_tiles_fov_integer_differs) when the run and the map
number the tiles in another order. The measures above depend on the partition,
not on its labels.

Inputs
  <root>/<run>/norm/*_metadata.csv                      vendor FOV (column fov; fov_name on Xenium)
  <root>/<run>/norm/fov_info.json                       names the Xenium tile map
  <pseudo-root>/<run>/archive-prefov-2026-09-17/norm/*_metadata.csv   pseudo-FOV (column fov)
  <pseudo-root>/<run>/batch_effectV0/*_fov_centers_row.csv            pseudo grid centres
  --tile-geometry tile_geometry.csv of straddle_recount.py (optional): the extent of
      every Xenium tile over all transcripts. With it the vendor origin and pitch are
      those of the lattice of all tiles of the slide (common.tile_lattice, the same
      values as straddle_per_slide.csv) and the edge shifts those of the tiles that
      hold analysed cells; without it, all come from the cells of each tile.

Outputs, under --out
  agreement.csv, contingency/<run>.csv.gz, manifest.json

No random draw. Usage:
  python agreement.py --out <folder> --root <cohort root> [--pseudo-root <root>]
                      [--tile-geometry <tile_geometry.csv>]
--root and --pseudo-root default to BISTRO_OUTPUT_ROOT; the script stops when neither
the option nor the variable names a root.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_ROOT, REGION_SUFFIX, RUNS, PSEUDO_BATCH_DIR,  # noqa: E402
                    archived_metadata_file, code_version, file_record, metadata_file,
                    need_root, one_file, parse_tile_label, tile_lattice, write_manifest)

COORDS = ("x_local_um", "y_local_um")  # the columns the rasteriser binned


def read_metadata(path, want):
    """The wanted columns that the file has, with cell_id as text."""
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in want if c in header]
    missing = {"cell_id", "fov"} - set(cols)
    if missing:
        raise ValueError(f"{path} lacks {sorted(missing)}")
    df = pd.read_csv(path, usecols=cols, dtype={"cell_id": str, "fov_name": str})
    if not df["cell_id"].is_unique:
        raise ValueError(f"{path}: cell_id is not unique")
    return df


def partition_measures(pairs, n):
    """Purities and FOV counts from the contingency table in long form
    (one row per pair of FOVs that share cells, column n = shared cells)."""
    by_vendor = pairs.groupby("fov_vendor")["n"]
    by_pseudo = pairs.groupby("fov_pseudo")["n"]
    vendor_per_pseudo = by_pseudo.size()
    pseudo_per_vendor = by_vendor.size()
    return {
        "purity_vendor_in_pseudo": by_vendor.max().sum() / n,
        "purity_pseudo_in_vendor": by_pseudo.max().sum() / n,
        "vendor_per_pseudo_median": float(vendor_per_pseudo.median()),
        "vendor_per_pseudo_min": int(vendor_per_pseudo.min()),
        "vendor_per_pseudo_max": int(vendor_per_pseudo.max()),
        "pseudo_per_vendor_median": float(pseudo_per_vendor.median()),
        "pseudo_per_vendor_min": int(pseudo_per_vendor.min()),
        "pseudo_per_vendor_max": int(pseudo_per_vendor.max()),
    }


def pseudo_grid(centers_path):
    """Tile size and origin of the pseudo grid from its tile centres: the tile is
    the smallest spacing between distinct centres, the origin the smallest centre
    minus half a tile."""
    c = pd.read_csv(centers_path)
    out = {}
    for axis, col in (("x", "fov_center_x_um"), ("y", "fov_center_y_um")):
        v = np.sort(c[col].unique())
        tile = float(np.diff(v).min()) if len(v) > 1 else np.nan
        out[f"pseudo_tile_{axis}_um"] = tile
        out[f"pseudo_origin_{axis}_um"] = float(v[0] - tile / 2)
    return out


def vendor_grid(cells):
    """Origin and pitch of the vendor tiles from the cells assigned to them.
    The left edge of a tile column is taken as the smallest x of its cells and
    the top edge of a tile row as the smallest y of its cells; the origin is the
    edge of the first column and row, the pitch the median step between
    consecutive columns and rows."""
    grid = {name: parse_tile_label(name) for name in cells["fov_name"].unique()}
    bad = sorted(name for name, rc in grid.items() if rc is None)
    if bad:
        raise ValueError(f"tile labels without the <letters><number> form: {bad[:5]}")
    row = cells["fov_name"].map({name: rc[0] for name, rc in grid.items()})
    col = cells["fov_name"].map({name: rc[1] for name, rc in grid.items()})
    x_edge = cells.groupby(col)["x_vendor"].min().sort_index()
    y_edge = cells.groupby(row)["y_vendor"].min().sort_index()

    def pitch(edge):
        idx = edge.index.to_numpy()
        step = np.diff(edge.to_numpy()) / np.diff(idx)
        return float(np.median(step)) if len(step) else np.nan

    return {
        "vendor_origin_x_um": float(x_edge.iloc[0]),
        "vendor_origin_y_um": float(y_edge.iloc[0]),
        "vendor_pitch_x_um": pitch(x_edge),
        "vendor_pitch_y_um": pitch(y_edge),
        "vendor_tile_rows": int(len(y_edge)),
        "vendor_tile_cols": int(len(x_edge)),
    }


def vendor_grid_from_tiles(all_tiles, tiles, grid):
    """Origin, pitch and extent of the vendor tile lattice from the extents of all
    tiles of the slide over all transcripts (common.tile_lattice), and the distance
    of the edges of the tiles that hold analysed cells (`tiles`) from the nearest
    line of the pseudo grid."""
    lat = tile_lattice(all_tiles)
    out = {
        "vendor_origin_x_um": lat["origin_x_um"],
        "vendor_origin_y_um": lat["origin_y_um"],
        "vendor_pitch_x_um": lat["pitch_x_um"],
        "vendor_pitch_y_um": lat["pitch_y_um"],
        "vendor_tiles_in_lattice": int(len(all_tiles)),
        "vendor_extent_x_um": float((all_tiles["x_max"] - all_tiles["x_min"]).median()),
        "vendor_extent_y_um": float((all_tiles["y_max"] - all_tiles["y_min"]).median()),
    }
    for axis, col in (("x", "x_min"), ("y", "y_min")):
        tile = grid[f"pseudo_tile_{axis}_um"]
        d = tiles[col].to_numpy() - grid[f"pseudo_origin_{axis}_um"]
        shift = np.abs(d - np.round(d / tile) * tile)
        out[f"edge_shift_{axis}_um_median"] = float(np.median(shift))
        out[f"edge_shift_{axis}_um_max"] = float(shift.max())
    return out


def map_check(run_dir, cells):
    """Compare the tile of every cell in the metadata with the tile map that
    norm/fov_info.json names (the file a new run of the slide reads)."""
    info_path = os.path.join(run_dir, "norm", "fov_info.json")
    with open(info_path) as fh:
        info = json.load(fh)
    map_path = info.get("fov_map")
    if not map_path:
        return {}, [file_record(info_path)]
    fmap = pd.read_csv(map_path, dtype={"cell_id": str, "fov_name": str}).set_index("cell_id")
    keys = pd.Index(cells["cell_id"])
    if len(keys.intersection(fmap.index)) < 0.5 * len(keys):
        keys = pd.Index(cells["cell_id"].str.replace(REGION_SUFFIX, "", regex=True))
    matched = keys.isin(fmap.index)
    map_tile = fmap["fov_name"].reindex(keys).to_numpy()
    map_fov = fmap["fov"].reindex(keys).to_numpy()
    integer_differs = map_fov[matched] != cells["fov_vendor"].to_numpy()[matched]
    out = {
        "map_file": map_path,
        "map_cells_matched": int(matched.sum()),
        # Cells whose tile differs from the map: the partition would move.
        "map_tile_differs": int((map_tile[matched] != cells["fov_name"].to_numpy()[matched]).sum()),
        # Cells, and tiles, whose integer FOV index differs from the map: the
        # labels move (and with them the FOV index), the partition does not.
        "map_fov_integer_differs": int(integer_differs.sum()),
        "map_tiles_fov_integer_differs": int(
            pd.Series(cells["fov_name"].to_numpy()[matched][integer_differs]).nunique()),
    }
    return out, [file_record(info_path), file_record(map_path)]


def one_run(run, platform, slide, root, pseudo_root, out_dir, tile_geometry=None):
    from sklearn.metrics import adjusted_rand_score

    cur_path = metadata_file(os.path.join(root, run))
    arc_path = archived_metadata_file(os.path.join(pseudo_root, run))
    inputs = [file_record(arc_path), file_record(cur_path)]
    want = ["cell_id", "fov", "fov_name", "total_counts", *COORDS]
    arc = read_metadata(arc_path, [c for c in want if c != "fov_name"])
    cur = read_metadata(cur_path, want)

    m = arc.merge(cur, on="cell_id", how="inner", suffixes=("_pseudo", "_vendor"))
    m = m.rename(columns={f"{COORDS[0]}_pseudo": "x_pseudo", f"{COORDS[1]}_pseudo": "y_pseudo",
                          f"{COORDS[0]}_vendor": "x_vendor", f"{COORDS[1]}_vendor": "y_vendor"})
    n_joined = len(m)
    no_fov = m["fov_pseudo"].isna() | m["fov_vendor"].isna()
    m = m.loc[~no_fov].copy()
    n = len(m)
    m["fov_pseudo"] = m["fov_pseudo"].astype(np.int64)
    m["fov_vendor"] = m["fov_vendor"].astype(np.int64)

    row = {
        "run": run, "platform": platform, "slide": slide,
        "cells_joined": n,
        "cells_archive": len(arc), "cells_current": len(cur),
        "cells_only_archive": len(arc) - n_joined, "cells_only_current": len(cur) - n_joined,
        "cells_without_fov": int(no_fov.sum()),
        "n_pseudo": int(m["fov_pseudo"].nunique()),
        "n_vendor": int(m["fov_vendor"].nunique()),
        "ari": float(adjusted_rand_score(m["fov_pseudo"].to_numpy(), m["fov_vendor"].to_numpy())),
    }

    pairs = (m.groupby(["fov_vendor", "fov_pseudo"]).size().rename("n").reset_index())
    row.update(partition_measures(pairs, n))
    os.makedirs(os.path.join(out_dir, "contingency"), exist_ok=True)
    pairs.to_csv(os.path.join(out_dir, "contingency", f"{run}.csv.gz"), index=False)

    # The join pairs the same cells: identical counts, coordinates in a fixed ratio.
    row["total_counts_identical"] = float(
        np.isclose(m["total_counts_pseudo"], m["total_counts_vendor"], rtol=0, atol=1e-6).mean())
    far = (m["x_pseudo"].abs() > 1) & (m["y_pseudo"].abs() > 1)
    sx = float((m.loc[far, "x_vendor"] / m.loc[far, "x_pseudo"]).median())
    sy = float((m.loc[far, "y_vendor"] / m.loc[far, "y_pseudo"]).median())
    row["coord_ratio_x"] = sx
    row["coord_ratio_y"] = sy
    row["coord_max_abs_residual_um"] = float(max(
        (m["x_vendor"] - sx * m["x_pseudo"]).abs().max(),
        (m["y_vendor"] - sy * m["y_pseudo"]).abs().max()))

    centers_path = one_file(os.path.join(pseudo_root, run, PSEUDO_BATCH_DIR,
                                         "*_fov_centers_row.csv"))
    inputs.append(file_record(centers_path))
    grid = pseudo_grid(centers_path)
    row.update(grid)
    # Size of a pseudo tile in the coordinates of the vendor-FOV metadata.
    row["pseudo_tile_x_current_um"] = grid["pseudo_tile_x_um"] * sx
    row["pseudo_tile_y_current_um"] = grid["pseudo_tile_y_um"] * sy

    if "fov_name" in m.columns:
        names_per_fov = m.groupby("fov_vendor")["fov_name"].nunique().max()
        fov_per_name = m.groupby("fov_name")["fov_vendor"].nunique().max()
        row["fov_name_one_to_one"] = bool(names_per_fov == 1 and fov_per_name == 1)
        from_cells = vendor_grid(m)
        row.update({f"{k}_from_cells": v for k, v in from_cells.items()})
        vg, row["offset_source"] = from_cells, "cells of each tile"
        if tile_geometry is not None:
            all_tiles = tile_geometry[tile_geometry["run"] == run]
            tiles = all_tiles[all_tiles["fov_name"].isin(m["fov_name"].unique())]
            if len(tiles) != m["fov_name"].nunique():
                raise ValueError(f"{run}: the tile geometry lacks tiles of the metadata")
            vg = vendor_grid_from_tiles(all_tiles, tiles, grid)
            row["offset_source"] = "tile extents over all transcripts"
        row.update(vg)
        row["offset_x_um"] = vg["vendor_origin_x_um"] - grid["pseudo_origin_x_um"]
        row["offset_y_um"] = vg["vendor_origin_y_um"] - grid["pseudo_origin_y_um"]
        chk, recs = map_check(os.path.join(root, run), m)
        row.update(chk)
        inputs.extend(recs)

    row["archive_file"] = arc_path
    row["current_file"] = cur_path
    return row, inputs


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT,
                   help="cohort output root with the vendor FOV assignment")
    p.add_argument("--pseudo-root", default=DEFAULT_ROOT,
                   help="root that holds the pseudo-FOV metadata (archive-prefov-2026-09-17) "
                        "and the batch_effectV0 folders of the seven runs")
    p.add_argument("--tile-geometry", default=None,
                   help="tile_geometry.csv of straddle_recount.py; the Xenium tile origin, "
                        "pitch and edge shifts are then taken from the tile extents")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--runs", nargs="*", default=None,
                   help="run folders to process (default: the seven)")
    args = p.parse_args()
    args.root = need_root(args.root)
    args.pseudo_root = need_root(args.pseudo_root, "--pseudo-root")

    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    code = code_version()
    os.makedirs(args.out, exist_ok=True)
    rows, inputs = [], []
    tile_geometry = None
    if args.tile_geometry:
        tile_geometry = pd.read_csv(args.tile_geometry, dtype={"fov_name": str})
        inputs.append(file_record(args.tile_geometry))
    for run, platform, slide in RUNS:
        if args.runs and run not in args.runs:
            continue
        t0 = time.time()
        row, recs = one_run(run, platform, slide, args.root, args.pseudo_root, args.out,
                            tile_geometry)
        rows.append(row)
        inputs.extend(recs)
        print(f"{run}: {row['cells_joined']} cells, {row['n_pseudo']} pseudo-FOVs, "
              f"{row['n_vendor']} vendor FOVs, ARI {row['ari']:.4f}, purity "
              f"{row['purity_vendor_in_pseudo']:.4f} / {row['purity_pseudo_in_vendor']:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)

    first = ["run", "platform", "slide", "cells_joined", "cells_archive", "cells_current",
             "n_pseudo", "n_vendor", "ari", "purity_vendor_in_pseudo",
             "purity_pseudo_in_vendor", "vendor_per_pseudo_median", "vendor_per_pseudo_min",
             "vendor_per_pseudo_max", "offset_x_um", "offset_y_um"]
    table = pd.DataFrame(rows)
    first = [c for c in first if c in table.columns]
    table = table[first + [c for c in table.columns if c not in first]]
    out_csv = os.path.join(args.out, "agreement.csv")
    table.to_csv(out_csv, index=False)
    import sklearn
    write_manifest(args.out, __file__, args, inputs,
                   [out_csv, os.path.join(args.out, "contingency")], started,
                   extra={"scikit_learn": sklearn.__version__}, code=code)
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
