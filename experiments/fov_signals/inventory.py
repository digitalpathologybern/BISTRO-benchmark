#!/usr/bin/env python
"""Inventory of what each benchmark slide provides for the per-FOV quality-control signals.

For every run of the run list: the pipeline outputs (metadata CSV, per-FOV summary, library-size random
intercepts), the inputs named by the config, the standardized store, the image and the cell shapes of
the DAPI signal, the transcript table of the assignment fraction, and a scan of the per-cell columns
(control-probe sparsity, the vendor intensity columns, area against volume on MERSCOPE). Everything is
verified on disk; a missing item is written as missing, never assumed.

    python inventory.py --configs <sample_configs> --out <folder> [--root <cohort root>] [--images <folder>]

Writes <out>/inventory.csv (one row per run) and <out>/inventory.json (the details).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

UNOPENED = {
    "CosMx-PrefrontalCortex-6k": "RawFiles.zip",
    "CosMx-LiverCancer-1k": "../LiverDataRelease.RDS",
    "CosMx-LiverNormal-1k": "../LiverDataRelease.RDS",
}


def fsize(p):
    return os.path.getsize(p) if os.path.isfile(p) else (-1 if not os.path.exists(p) else 0)


def zarr_children(path):
    return sorted(d for d in os.listdir(path) if not d.startswith(".")) if os.path.isdir(path) else []


def obs_columns(zarr_path, table):
    p = os.path.join(zarr_path, "tables", table, "obs", ".zattrs")
    if not os.path.exists(p):
        return None
    return json.load(open(p)).get("column-order", [])


def intensity_columns(cols):
    out = []
    for c in cols:
        lc = c.lower()
        if lc.startswith("mean.") or lc.startswith("mean_") or lc.endswith("_raw"):
            out.append(c)
    return out


def image_source(run, images):
    """Where the DAPI image of the run is, with the level the reader uses."""
    src = run.source
    d = {"reader": src["reader"]}
    if src["reader"] == "xenium":
        import tifffile
        outs = run.src(src["outs"])
        single = os.path.join(outs, "morphology_focus.ome.tif")
        multi = os.path.join(outs, "morphology_focus", "morphology_focus_0000.ome.tif")
        path = single if os.path.exists(single) else multi
        d.update(image=path, image_exists=os.path.exists(path), image_bytes=fsize(path))
        if os.path.exists(path):
            with tifffile.TiffFile(path, is_ome=False) as tf:
                levels = tf.series[0].levels
                d["levels"] = [list(l.shape) for l in levels]
                d["level_read"] = 2
                d["level_shape"] = list(levels[2].shape)
            with tifffile.TiffFile(path) as tf:
                import re
                m = re.search(r'PhysicalSizeX="([0-9.]+)"', tf.ome_metadata or "")
                d["pixel_um_level0"] = float(m.group(1)) if m else None
                d["channels"] = re.findall(r'<Channel [^>]*Name="([^"]*)"', tf.ome_metadata or "")
        shapes = os.path.join(outs, "cell_boundaries.parquet")
        tx = os.path.join(outs, "transcripts.parquet")
        d.update(shapes=shapes, shapes_exists=os.path.exists(shapes), shape_kind="vendor polygons",
                 transcripts=tx, transcripts_exists=os.path.exists(tx), transcripts_bytes=fsize(tx))
        if os.path.exists(tx):
            import pyarrow.parquet as pq
            names = pq.read_schema(tx).names
            d["transcripts_has_fov_name"] = "fov_name" in names
            d["transcripts_columns"] = names
    elif src["reader"] == "merscope":
        raw = run.src("images/mosaic_DAPI_z3.tif")
        tr = run.src("images/micron_to_mosaic_pixel_transform.csv")
        d.update(raw_mosaic=raw, raw_mosaic_exists=os.path.exists(raw), raw_mosaic_bytes=fsize(raw),
                 transform=tr, transform_exists=os.path.exists(tr))
        elems = zarr_children(os.path.join(run.zarr, "images"))
        d["store_images"] = elems
        if elems:
            za = json.load(open(os.path.join(run.zarr, "images", elems[0], ".zattrs")))
            ms = za["multiscales"][0]
            d["image"] = os.path.join(run.zarr, "images", elems[0])
            d["image_exists"] = True
            d["channels"] = [c["label"] for c in za.get("omero", {}).get("channels", [])]
            d["level_scales"] = [ds["coordinateTransformations"][0]["scale"] for ds in ms["datasets"]]
            d["level_read"] = 3
            zr = os.path.join(run.zarr, "images", elems[0], "3", ".zarray")
            d["level_shape"] = json.load(open(zr))["shape"] if os.path.exists(zr) else None
        if "polygons" in src:
            p = run.src(src["polygons"])
            d.update(shapes=p, shapes_exists=os.path.exists(p), shape_kind="vendor polygons (ZIndex 3)")
        else:
            p = os.path.join(run.zarr, "shapes", "cell_circles", "shapes.parquet")
            d.update(shapes=p, shapes_exists=os.path.exists(p), shape_kind="store cell circles")
        d.update(transcripts="", transcripts_exists=False)
        hits = [f for f in os.listdir(run.slide_folder) if "transcript" in f.lower()]
        d["transcript_like_files"] = hits
        d["vzg_bundles"] = {f: fsize(run.src(f)) for f in os.listdir(run.slide_folder)
                            if f.endswith(".vzg")}
    elif src["reader"] == "cosmx_store":
        ims = zarr_children(os.path.join(run.zarr, "images"))
        labs = zarr_children(os.path.join(run.zarr, "labels"))
        d.update(image=os.path.join(run.zarr, "images"), image_exists=bool(ims), n_fov_images=len(ims),
                 shapes=os.path.join(run.zarr, "labels"), shapes_exists=bool(labs),
                 n_fov_labels=len(labs), shape_kind="label mask per FOV", level_read=0)
        if ims:
            za = os.path.join(run.zarr, "images", ims[0], "0", ".zarray")
            d["level_shape"] = json.load(open(za))["shape"] if os.path.exists(za) else None
        if labs:
            za = os.path.join(run.zarr, "labels", labs[0], "0", ".zarray")
            d["label_shape"] = json.load(open(za))["shape"] if os.path.exists(za) else None
        tx = run.src(src["tx"]) if "tx" in src else ""
        d.update(transcripts=tx, transcripts_exists=bool(tx) and os.path.exists(tx),
                 transcripts_bytes=fsize(tx) if tx else -1)
        if "tx_fov" in src:
            files = run.tx_fov_files()
            d.update(transcripts=run.src(src["tx_fov"]), transcripts_exists=bool(files),
                     transcripts_n_files=len(files), transcripts_per_fov=True)
    elif src["reader"] == "cosmx_record":
        slide = src["slide"]
        arch = os.path.join(images, slide, "DNA.tar.gz") if images else ""
        lab = run.src("labels")
        d.update(image=arch, image_exists=bool(arch) and os.path.exists(arch),
                 image_bytes=fsize(arch) if arch else -1,
                 zenodo_record=common.COLORECTAL_RECORDS[slide],
                 shapes=lab, shapes_exists=os.path.isdir(lab), shape_kind="label pyramid of the slide")
        za = os.path.join(lab, ".zattrs")
        if os.path.exists(za):
            ms = json.load(open(za))["multiscales"][0]["datasets"]
            scales = [ds["coordinateTransformations"][0]["scale"][0] for ds in ms]
            lvl = int(np.argmin([abs(s - 1.0) for s in scales]))
            d.update(label_scales_um=scales, level_read=lvl)
            zr = os.path.join(lab, str(lvl), ".zarray")
            d["label_shape"] = json.load(open(zr))["shape"] if os.path.exists(zr) else None
        d.update(transcripts="", transcripts_exists=False)
    return d


def column_scan(run, cols):
    """Per-cell scan of the metadata CSV: probe sparsity, area against volume, vendor intensities."""
    want = [c for c in ("fov", "total_counts", "total_counts_Negative", "total_counts_System",
                        "area_um2", "volume", "unassignedTranscripts") if c in cols]
    want += [c for c in common.VENDOR_DAPI_COLUMNS if c in cols]
    df = pd.read_csv(run.metadata_csv, usecols=want)
    out = {"n_cells": int(len(df)), "n_fov": int(df["fov"].nunique())}
    for k in ("total_counts_Negative", "total_counts_System"):
        if k in df:
            v = df[k].to_numpy(dtype=float)
            out[f"{k}_sum"] = float(np.nansum(v))
            out[f"{k}_frac_cells_nonzero"] = float(np.mean(v > 0))
            out[f"{k}_mean_per_cell"] = float(np.nanmean(v))
            per_fov = df.groupby("fov")[k].sum()
            out[f"{k}_median_count_per_fov"] = float(per_fov.median())
    if "volume" in df and "area_um2" in df:
        out["area_equals_volume"] = bool(np.array_equal(df["volume"].to_numpy(),
                                                        df["area_um2"].to_numpy()))
    if "unassignedTranscripts" in df:
        nun = df.groupby("fov")["unassignedTranscripts"].nunique()
        out["unassigned_one_value_per_fov"] = bool((nun == 1).all())
        u = df.groupby("fov")["unassignedTranscripts"].first()
        out["unassigned_min"], out["unassigned_max"] = float(u.min()), float(u.max())
    for c in common.VENDOR_DAPI_COLUMNS:
        if c in df:
            out["vendor_dapi_column"] = c
            out["vendor_dapi_non_null"] = int(df[c].notna().sum())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(p, need_run=False)
    p.add_argument("--images", default="",
                   help="folder of the downloaded DAPI archives of the CosMx colorectal slides")
    p.add_argument("--no-scan", action="store_true", help="skip the per-cell column scan")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    datasets = common.read_datasets(args.datasets)
    rows, details = [], {}
    for run_name in datasets["run"]:
        run = common.Run(run_name, args.root, datasets, args.configs)
        common.log(run_name)
        d = {"run": run_name, "platform": run.platform, "run_folder": run.folder,
             "run_folder_exists": os.path.isdir(run.folder), "config": run.config_path,
             "config_exists": os.path.exists(run.config_path)}
        cfg = run.config
        d.update(zarr=run.zarr, zarr_exists=os.path.isdir(run.zarr),
                 tissue_annotation=cfg["tissueAnnotation"],
                 tissue_annotation_exists=os.path.exists(cfg["tissueAnnotation"]),
                 he_alignment=cfg["heAlignmentPath"],
                 he_alignment_exists=(os.path.exists(cfg["heAlignmentPath"])
                                      if cfg["heAlignmentPath"] else None),
                 pixel_size=cfg["pixelSize"], fov_map=cfg["fovMap"],
                 fov_map_exists=os.path.exists(cfg["fovMap"]) if cfg["fovMap"] else None)
        try:
            meta = run.metadata_csv
            cols = list(pd.read_csv(meta, nrows=0).columns)
            d.update(metadata_csv=meta, metadata_bytes=fsize(meta))
        except FileNotFoundError as exc:
            cols = []
            d.update(metadata_csv=f"MISSING: {exc}")
        for c in ("fov", "total_counts", "total_counts_Negative", "total_counts_System", "area_um2",
                  "volume", "unassignedTranscripts", "fov_name", "label_id", "fov_labels",
                  "x_local_um", "y_local_um"):
            d[f"col_{c}"] = c in cols
        d["intensity_columns"] = intensity_columns(cols)
        d["fov_source"] = run.fov_info.get("fov_source", "")
        d["fov_tile_size_um"] = run.fov_info.get("fov_tile_size_um", "")
        try:
            fs = pd.read_csv(run.fov_summary_csv)
            d.update(fov_summary_csv=run.fov_summary_csv, fov_summary_n_fov=int(len(fs)),
                     fov_summary_columns=list(fs.columns))
        except FileNotFoundError as exc:
            d.update(fov_summary_csv=f"MISSING: {exc}")
        try:
            ri = pd.read_csv(run.random_intercepts_csv)
            none = ri[ri["layer"] == "none"]
            d.update(random_intercepts_csv=run.random_intercepts_csv,
                     random_intercepts_layers=sorted(ri["layer"].unique()),
                     random_intercepts_none_n_fov=int(len(none)))
        except FileNotFoundError as exc:
            d.update(random_intercepts_csv=f"MISSING: {exc}")
        for table in ("filtered", "table"):
            oc = obs_columns(run.zarr, table)
            d[f"store_obs_{table}"] = oc is not None
            if oc is not None and table == "table":
                d["store_preqc_has_negative"] = "total_counts_Negative" in oc
                d["store_preqc_has_area"] = "area_um2" in oc
        d["store_images"] = len(zarr_children(os.path.join(run.zarr, "images")))
        d["store_labels"] = len(zarr_children(os.path.join(run.zarr, "labels")))
        d["store_shapes"] = zarr_children(os.path.join(run.zarr, "shapes"))[:6]
        try:
            d.update({f"dapi_{k}": v for k, v in image_source(run, args.images).items()})
        except Exception as exc:  # written, not hidden
            d["dapi_error"] = f"{type(exc).__name__}: {exc}"
        if run_name in UNOPENED:
            pth = os.path.normpath(run.src(UNOPENED[run_name]))
            d["unopened_archive"] = pth
            d["unopened_archive_bytes"] = fsize(pth)
        # which source gives the assignment fraction
        if d.get("dapi_transcripts_exists") and run.platform == "Xenium":
            d["assignment_source"] = ("transcript table, vendor tile (fov_name)"
                                      if d.get("dapi_transcripts_has_fov_name")
                                      else "transcript table, pseudo-FOV grid of the pipeline")
        elif d.get("dapi_transcripts_exists"):
            d["assignment_source"] = ("transcript table per FOV" if d.get("dapi_transcripts_per_fov")
                                      else "transcript table (fov)")
        elif "unassignedTranscripts" in cols:
            d["assignment_source"] = "vendor per-FOV unassignedTranscripts"
        else:
            d["assignment_source"] = "none (no transcript-level file located)"
        if cols and not args.no_scan:
            try:
                d.update({f"scan_{k}": v for k, v in column_scan(run, cols).items()})
            except Exception as exc:
                d["scan_error"] = f"{type(exc).__name__}: {exc}"
        details[run_name] = d
        rows.append({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in d.items()})
    out_csv = os.path.join(args.out, "inventory.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    common.write_json(os.path.join(args.out, "inventory.json"),
                      {"root": args.root, "configs": args.configs, "images": args.images,
                       "code_commit": common.git_commit(os.path.dirname(os.path.abspath(__file__))),
                       "runs": details})
    common.log(f"wrote {out_csv} ({len(rows)} runs); peak RSS {common.peak_rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
