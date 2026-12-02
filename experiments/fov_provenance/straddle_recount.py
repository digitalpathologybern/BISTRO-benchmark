#!/usr/bin/env python
"""
Recount, from the vendor transcripts, the Xenium cells whose transcripts lie in
more than one tile, and the extent of every tile.

Every run under --root whose norm/fov_info.json names a tile map is processed.
The pooled fraction is defined over the five slides of common.TILE_MAP_RUNS: the
script stops when the runs found under --root are not exactly these five (for
example a cohort that is still running), unless --allow-partial is given, and the
pooled table then says that it is incomplete.

The map's JSON summary gives the transcripts.parquet it was built from and the
counts recorded when it was built. From the transcripts the script recounts
  cells                 cells with at least one transcript assigned to them
                        (every decoded transcript, as the map was built)
  cells_multi_tile      cells with transcripts in more than one tile
  cells_tied_top_tile   cells whose two largest tiles hold the same number of
                        transcripts (the larger label is assigned)
  assigned tile         the tile holding the largest number of a cell's transcripts
                        (ties: the larger label), compared with the map
  *_q20                 the same two counts over the transcripts with a quality
                        value of 20 or more, the ones the vendor counts per cell
and repeats the fraction on the cells kept after quality control (the cells of
<root>/<run>/norm/*_metadata.csv). The tile extents are taken over all
transcripts, assigned to a cell or not; the tile pitch is the median step
between adjacent tiles (common.tile_lattice).

Outputs, under --out
  straddle_per_slide.csv, straddle_pooled.csv, tile_geometry.csv, manifest.json

No random draw. Usage:
  python straddle_recount.py --out <folder> --root <cohort root> [--allow-partial]
--root defaults to BISTRO_OUTPUT_ROOT.
"""
import argparse
import glob
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_ROOT, REGION_SUFFIX, TILE_MAP_RUNS, code_version, need_root,  # noqa: E402
                    file_record, metadata_file, parse_tile_label, tile_lattice,
                    write_manifest)

UNASSIGNED = ["UNASSIGNED", "-1", ""]
MIN_QV = 20.0  # the vendor counts a transcript in a cell from this quality value
CONSOLIDATE_EVERY = 8  # row groups


def runs_with_tile_map(root):
    """(run, map csv) for every run folder whose fov_info.json names a tile map."""
    found = []
    for info_path in sorted(glob.glob(os.path.join(root, "*", "norm", "fov_info.json"))):
        with open(info_path) as fh:
            info = json.load(fh)
        if info.get("fov_map"):
            run = os.path.basename(os.path.dirname(os.path.dirname(info_path)))
            found.append((run, info["fov_map"], info_path))
    return found


def as_text(column):
    import pyarrow as pa
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        return column
    return column.cast(pa.string())


def count_pairs(transcripts_path, verbose=True):
    """Transcripts per (cell, tile) over the assigned transcripts (all of them in
    column n, those with a quality value of MIN_QV or more in column n_q20), and
    the extent of every tile over all transcripts."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(transcripts_path)
    parts, tiles = [], []

    def consolidate(frames):
        return (pd.concat(frames, ignore_index=True)
                .groupby(["cell_id", "fov_name"], sort=False, as_index=False)[["n", "n_q20"]]
                .sum())

    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["cell_id", "fov_name", "x_location", "y_location",
                                           "qv"])
        cell = as_text(t.column("cell_id"))
        tile = as_text(t.column("fov_name"))
        geo = (pa.table({"fov_name": tile, "x": t.column("x_location"),
                         "y": t.column("y_location")})
               .group_by("fov_name")
               .aggregate([("x", "min"), ("x", "max"), ("y", "min"), ("y", "max"),
                           ("x", "count")]))
        tiles.append(geo.to_pandas())
        assigned = pc.invert(pc.is_in(cell, value_set=pa.array(UNASSIGNED, type=cell.type)))
        good = pc.cast(pc.greater_equal(t.column("qv"), MIN_QV), pa.int64())
        pairs = (pa.table({"cell_id": cell, "fov_name": tile, "q20": good}).filter(assigned)
                 .group_by(["cell_id", "fov_name"])
                 .aggregate([([], "count_all"), ("q20", "sum")]))
        parts.append(pairs.to_pandas().rename(columns={"count_all": "n", "q20_sum": "n_q20"}))
        if len(parts) >= CONSOLIDATE_EVERY:
            parts = [consolidate(parts)]
        if verbose and (rg + 1) % 20 == 0:
            print(f"    row group {rg + 1}/{pf.num_row_groups}", flush=True)

    pairs = consolidate(parts)
    geo = (pd.concat(tiles, ignore_index=True).groupby("fov_name")
           .agg(x_min=("x_min", "min"), x_max=("x_max", "max"),
                y_min=("y_min", "min"), y_max=("y_max", "max"),
                n_transcripts=("x_count", "sum")).reset_index())
    return pairs, geo, int(pf.metadata.num_rows)


def per_cell(pairs):
    """Per cell: number of tiles, total transcripts, the tile with most transcripts
    (ties: the larger label, as make_fov_map.py breaks them), its share, and
    whether another tile holds as many transcripts."""
    ordered = pairs.sort_values(["cell_id", "n", "fov_name"])
    top = ordered.groupby("cell_id", sort=False).tail(1).set_index("cell_id")
    g = pairs.groupby("cell_id")["n"]
    cells = pd.DataFrame({"n_tiles": g.size(), "n_transcripts": g.sum()})
    cells["tile"] = top["fov_name"].reindex(cells.index)
    cells["share_in_tile"] = top["n"].reindex(cells.index) / cells["n_transcripts"]
    at_top = pairs["n"] == g.transform("max")
    cells["tied"] = at_top.groupby(pairs["cell_id"]).sum().reindex(cells.index) > 1
    return cells


def lattice(geo):
    """Pitch, extent and origin of the tile lattice from the tile extents."""
    rc = geo["fov_name"].map(parse_tile_label)
    geo = geo.assign(row=rc.map(lambda t: t[0]), col=rc.map(lambda t: t[1]))
    lat = tile_lattice(geo)
    summary = {
        "tile_pitch_x_um": lat["pitch_x_um"], "tile_pitch_y_um": lat["pitch_y_um"],
        "tile_pitch_x_pairs": lat["pitch_x_pairs"], "tile_pitch_y_pairs": lat["pitch_y_pairs"],
        "tile_extent_x_um": float((geo["x_max"] - geo["x_min"]).median()),
        "tile_extent_y_um": float((geo["y_max"] - geo["y_min"]).median()),
        "tile_origin_x_um": lat["origin_x_um"], "tile_origin_y_um": lat["origin_y_um"],
        "first_tile_row": lat["first_row"], "first_tile_col": lat["first_col"],
    }
    return geo, summary


def one_run(run, map_csv, root):
    map_json = os.path.splitext(map_csv)[0] + ".json"
    with open(map_json) as fh:
        recorded = json.load(fh)
    source = recorded["source"]
    inputs = [file_record(map_json), file_record(map_csv), file_record(source)]
    print(f"{run}: {source}", flush=True)
    pairs, geo, n_rows = count_pairs(source)
    cells = per_cell(pairs)
    multi = cells["n_tiles"] > 1
    q20 = pairs[pairs["n_q20"] > 0].groupby("cell_id").size()

    fmap = pd.read_csv(map_csv, dtype={"cell_id": str, "fov_name": str}).set_index("cell_id")
    both = cells.index.intersection(fmap.index)
    row = {
        "run": run,
        "transcripts": n_rows,
        "cells": int(len(cells)),
        "cells_multi_tile": int(multi.sum()),
        "fraction_multi_tile": float(multi.mean()),
        "cells_in_2_tiles": int((cells["n_tiles"] == 2).sum()),
        "cells_in_3_tiles": int((cells["n_tiles"] == 3).sum()),
        "cells_in_4_or_more_tiles": int((cells["n_tiles"] >= 4).sum()),
        "cells_tied_top_tile": int(cells["tied"].sum()),
        "cells_q20": int(len(q20)),
        "cells_multi_tile_q20": int((q20 > 1).sum()),
        "fraction_multi_tile_q20": float((q20 > 1).mean()),
        "median_share_in_assigned_tile_multi": float(cells.loc[multi, "share_in_tile"].median()),
        "map_cells_recorded": int(recorded["n_cells"]),
        "map_multi_tile_recorded": int(recorded["cells_straddling_tiles"]),
        "map_cells": int(len(fmap)),
        "cells_in_both": int(len(both)),
        "assigned_tile_differs_from_map": int(
            (cells.loc[both, "tile"] != fmap.loc[both, "fov_name"]).sum()),
        "tiles": int(len(geo)),
        "map_tiles_recorded": int(recorded["n_tiles"]),
    }

    # The cells kept after quality control.
    meta_path = metadata_file(os.path.join(root, run))
    inputs.append(file_record(meta_path))
    ids = pd.read_csv(meta_path, usecols=["cell_id"], dtype=str)["cell_id"]
    keys = pd.Index(ids)
    if len(keys.intersection(cells.index)) < 0.5 * len(keys):
        keys = pd.Index(ids.str.replace(REGION_SUFFIX, "", regex=True))
    kept = cells.reindex(keys)
    row["cells_after_qc"] = int(len(keys))
    row["cells_after_qc_found"] = int(kept["n_tiles"].notna().sum())
    row["cells_after_qc_multi_tile"] = int((kept["n_tiles"] > 1).sum())
    row["fraction_after_qc_multi_tile"] = row["cells_after_qc_multi_tile"] / max(
        row["cells_after_qc_found"], 1)

    geo, lat = lattice(geo)
    row.update(lat)
    row["transcripts_file"] = source
    row["map_file"] = map_csv
    geo.insert(0, "run", run)
    return row, geo, inputs


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT,
                   help="cohort output root; its fov_info.json files name the tile maps")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--runs", nargs="*", default=None,
                   help="run folders to process (default: every run with a tile map)")
    p.add_argument("--allow-partial", action="store_true",
                   help="pool the runs found even when they are not the five expected ones")
    args = p.parse_args()
    args.root = need_root(args.root)

    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    code = code_version()
    todo = [r for r in runs_with_tile_map(args.root) if not args.runs or r[0] in args.runs]
    found = sorted(r[0] for r in todo)
    missing = sorted(set(TILE_MAP_RUNS) - set(found))
    extra = sorted(set(found) - set(TILE_MAP_RUNS))
    complete = not missing and not extra
    if not complete:
        message = (f"the runs with a tile map under {args.root!r} are not the five expected: "
                   f"missing {missing or 'none'}, unexpected {extra or 'none'}")
        if not args.allow_partial:
            sys.exit(f"Stopped: {message}. Nothing written. Give --allow-partial to pool "
                     "the runs found; the pooled table then says that it is incomplete.")
        print(f"WARNING: {message}; the pooled fraction is not the one of the five slides.",
              flush=True)
    os.makedirs(args.out, exist_ok=True)
    rows, geos, inputs = [], [], []
    for run, map_csv, info_path in todo:
        t0 = time.time()
        inputs.append(file_record(info_path))
        row, geo, recs = one_run(run, map_csv, args.root)
        rows.append(row)
        geos.append(geo)
        inputs.extend(recs)
        print(f"  {row['cells_multi_tile']} of {row['cells']} cells in more than one tile "
              f"({100 * row['fraction_multi_tile']:.3f}%); recorded {row['map_multi_tile_recorded']} "
              f"of {row['map_cells_recorded']}; {time.time() - t0:.0f} s", flush=True)
        # Written after every slide, so that an interrupted job leaves its finished slides.
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "straddle_per_slide.csv"), index=False)
        pd.concat(geos, ignore_index=True).to_csv(
            os.path.join(args.out, "tile_geometry.csv"), index=False)

    table = pd.DataFrame(rows)
    pooled = pd.DataFrame([{
        "slides": len(table),
        "complete": complete,
        "missing_runs": ";".join(missing),
        "unexpected_runs": ";".join(extra),
        "runs": ";".join(table["run"]),
        "cells": int(table["cells"].sum()),
        "cells_multi_tile": int(table["cells_multi_tile"].sum()),
        "percent_multi_tile": 100 * table["cells_multi_tile"].sum() / table["cells"].sum(),
        "map_cells_recorded": int(table["map_cells_recorded"].sum()),
        "map_multi_tile_recorded": int(table["map_multi_tile_recorded"].sum()),
        "percent_multi_tile_recorded": 100 * table["map_multi_tile_recorded"].sum()
        / table["map_cells_recorded"].sum(),
        "cells_tied_top_tile": int(table["cells_tied_top_tile"].sum()),
        "cells_q20": int(table["cells_q20"].sum()),
        "cells_multi_tile_q20": int(table["cells_multi_tile_q20"].sum()),
        "percent_multi_tile_q20": 100 * table["cells_multi_tile_q20"].sum()
        / table["cells_q20"].sum(),
        "cells_after_qc": int(table["cells_after_qc_found"].sum()),
        "cells_after_qc_multi_tile": int(table["cells_after_qc_multi_tile"].sum()),
        "percent_after_qc_multi_tile": 100 * table["cells_after_qc_multi_tile"].sum()
        / table["cells_after_qc_found"].sum(),
    }])
    pooled_csv = os.path.join(args.out, "straddle_pooled.csv")
    pooled.to_csv(pooled_csv, index=False)
    import pyarrow
    write_manifest(args.out, __file__, args, inputs,
                   [os.path.join(args.out, "straddle_per_slide.csv"), pooled_csv,
                    os.path.join(args.out, "tile_geometry.csv")], started,
                   extra={"pyarrow": pyarrow.__version__, "pooled_complete": complete,
                          "expected_runs": TILE_MAP_RUNS, "minimum_quality_value": MIN_QV},
                   code=code)
    print(pooled.T.to_string())


if __name__ == "__main__":
    main()
