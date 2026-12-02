#!/usr/bin/env python
"""Per-cell mean DAPI intensity from the image and the cell shape, one reader per export layout.

    python cell_intensity.py --run <run> --configs <sample_configs> --out <folder>
                             [--root <cohort root>] [--images <folder of the colorectal DAPI zarrs>]

The signal is the mean pixel value of the DAPI image inside the cell shape:

  xenium        level 2 of the OME-TIFF pyramid (0.85 micrometre per pixel), the vendor polygons
                (cell_boundaries.parquet) rasterized onto that level;
  merscope      level 3 of the standardized store's pyramid (about 0.86 micrometre per pixel), the vendor
                polygons of the plane of the mosaic (ZIndex 3) where the export has them (Brain-1K), the
                circles of the store otherwise, both moved from micrometres to mosaic pixels with
                images/micron_to_mosaic_pixel_transform.csv;
  cosmx_store   the per-FOV image of the store at its native resolution with the label mask of the same
                FOV (one grid, nothing resampled); the DAPI channel is the last channel of the stack (the
                vendor's order) and is verified against the vendor's per-cell DAPI mean;
  cosmx_record  the whole-slide DAPI zarr of the public record of the slide with the label pyramid of
                the same slide, both at the level nearest 1 micrometre per pixel; a label is the Szudzik
                pair of the FOV and the cell number within the FOV.

The per-cell mean does not depend on the pixel size. Where the vendor exports a per-cell DAPI value it
is written beside ours with the Pearson and Spearman correlation: a check of the reader, never a source.

Writes <out>/<run>_cell_intensity.parquet (cell_id, vendor_key, fov, in_run, dapi_mean, n_pixels,
level_read, pixel_um) for every cell that has a shape, and <out>/<run>_cell_intensity_check.json.
cell_id is the cell key of the pipeline metadata (its cell_id column, or its first column).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


# --------------------------------------------------------------------------- helpers
def metadata_keys(run):
    """The cell key of the pipeline metadata and the columns the readers join on."""
    head = list(pd.read_csv(run.metadata_csv, nrows=0).columns)
    first = head[0]
    want = [first] + [c for c in ("cell_id", "cell_ID", "fov", "label_id", "fov_labels", "EntityID")
                      + common.VENDOR_DAPI_COLUMNS if c in head and c != first]
    meta = pd.read_csv(run.metadata_csv, usecols=want, dtype={first: str}, low_memory=False)
    key = "cell_id" if "cell_id" in meta.columns else first
    meta["cell_key"] = meta[key].astype(str)
    return meta


def szudzik(a, b):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    return np.where(a >= b, a * a + a + b, a + b * b)


def label_means(labels, image, n_labels):
    """Sum, pixel count and mean of image inside each label 1..n_labels (0 is background)."""
    lab = labels.ravel()
    cnt = np.bincount(lab, minlength=n_labels + 1)[: n_labels + 1]
    s = np.bincount(lab, weights=image.ravel().astype(np.float64), minlength=n_labels + 1)[: n_labels + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / cnt
    return mean[1:], cnt[1:]


def rasterize(geoms, shape):
    """Label image of the geometries (pixel coordinates, pixel j covers [j, j+1)); label = index + 1."""
    from rasterio import features
    from rasterio.transform import Affine
    return features.rasterize(((g, i + 1) for i, g in enumerate(geoms) if g is not None),
                              out_shape=shape, fill=0, transform=Affine.identity(),
                              all_touched=False, dtype="int32")


def circle_means(img, cx, cy, rx, ry):
    """Mean of img over the pixels whose centre lies inside each circle (an ellipse in pixel units when
    the two axes are scaled differently). Circles may overlap: each is read on its own, so a pixel can
    belong to several cells, which a label image cannot represent."""
    import numba

    @numba.njit(cache=False)
    def kernel(img, cx, cy, rx, ry):
        h, w = img.shape
        n = cx.shape[0]
        s = np.zeros(n, np.float64)
        c = np.zeros(n, np.int64)
        for k in range(n):
            i0 = max(0, int(np.floor(cy[k] - ry[k] - 0.5)))
            i1 = min(h - 1, int(np.ceil(cy[k] + ry[k] - 0.5)))
            j0 = max(0, int(np.floor(cx[k] - rx[k] - 0.5)))
            j1 = min(w - 1, int(np.ceil(cx[k] + rx[k] - 0.5)))
            for i in range(i0, i1 + 1):
                dy = (i + 0.5 - cy[k]) / ry[k]
                for j in range(j0, j1 + 1):
                    dx = (j + 0.5 - cx[k]) / rx[k]
                    if dx * dx + dy * dy <= 1.0:
                        s[k] += img[i, j]
                        c[k] += 1
        return s, c

    s, c = kernel(np.ascontiguousarray(img), cx.astype(np.float64), cy.astype(np.float64),
                  rx.astype(np.float64), ry.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / c, c


def registration_profile(img, mask, steps=(-24, -12, -6, 0, 6, 12, 24)):
    """Mean of img under the union of the cell shapes moved by (dy, dx) pixels. Nuclei sit inside
    cells, so the mean must peak at no shift if image and shapes are registered."""
    prof = {}
    for dy in steps:
        for dx in steps:
            prof[(dy, dx)] = float(img[np.roll(mask, (dy, dx), axis=(0, 1))].mean())
    peak = max(prof, key=prof.get)
    return {"steps_px": list(steps), "peak_shift_px": list(peak), "mean_at_peak": prof[peak],
            "mean_at_zero": prof[(0, 0)],
            "mean_at_largest_shifts": float(np.mean([v for (dy, dx), v in prof.items()
                                                     if max(abs(dy), abs(dx)) == max(steps)]))}


def agreement(ours, vendor):
    from scipy import stats
    m = np.isfinite(ours) & np.isfinite(vendor)
    if m.sum() < 3 or np.std(ours[m]) == 0 or np.std(vendor[m]) == 0:
        return {"n": int(m.sum()), "pearson": None, "spearman": None}
    return {"n": int(m.sum()), "pearson": float(stats.pearsonr(ours[m], vendor[m])[0]),
            "spearman": float(stats.spearmanr(ours[m], vendor[m])[0])}


# --------------------------------------------------------------------------- Xenium
def read_xenium(run, meta, check):
    import pyarrow.parquet as pq
    import shapely
    import tifffile
    outs = run.src(run.source["outs"])
    single = os.path.join(outs, "morphology_focus.ome.tif")
    path = single if os.path.exists(single) else os.path.join(outs, "morphology_focus",
                                                              "morphology_focus_0000.ome.tif")
    level = 2
    with tifffile.TiffFile(path) as tf:
        import re
        ome = tf.ome_metadata or ""
        px0 = float(re.search(r'PhysicalSizeX="([0-9.]+)"', ome).group(1))
        channels = re.findall(r'<Channel [^>]*Name="([^"]*)"', ome)
    if not channels or channels[0] != "DAPI":
        raise SystemExit(f"{path}: the first channel is {channels[:1]}, not DAPI")
    # is_ome=False: the 5K exports are one file per channel and the pyramid is read from this file alone
    with tifffile.TiffFile(path, is_ome=False) as tf:
        levels = tf.series[0].levels
        shape0 = levels[0].shape[-2:]
        img = levels[level].asarray()
    img = np.squeeze(img)
    sy, sx = shape0[0] / img.shape[0], shape0[1] / img.shape[1]
    check.update(image=path, level_read=level, level_shape=list(img.shape), pixel_um_level0=px0,
                 pixel_um=px0 * (sx + sy) / 2, channel="DAPI")
    common.log(f"image level {level}: {img.shape}, {px0 * sx:.4f} um per pixel")

    poly = pq.read_table(os.path.join(outs, "cell_boundaries.parquet"),
                         columns=["cell_id", "vertex_x", "vertex_y"]).to_pandas()
    ids = poly["cell_id"]
    if ids.dtype == object and len(ids) and isinstance(ids.iloc[0], bytes):
        ids = ids.str.decode("utf-8")
    codes, uniq = pd.factorize(ids.astype(str), sort=False)
    coords = np.column_stack([poly["vertex_x"].to_numpy(np.float64) / (px0 * sx),
                              poly["vertex_y"].to_numpy(np.float64) / (px0 * sy)])
    rings = shapely.linearrings(coords, indices=codes)
    geoms = shapely.polygons(rings)
    bad = ~shapely.is_valid(geoms)
    if bad.any():
        geoms[bad] = shapely.make_valid(geoms[bad])
    check["n_shapes"] = int(len(geoms))
    check["n_shapes_repaired"] = int(bad.sum())
    lab = rasterize(geoms, img.shape)
    mean, cnt = label_means(lab, img, len(geoms))
    check["registration"] = registration_profile(img, lab > 0)
    if max(abs(v) for v in check["registration"]["peak_shift_px"]) > 6:
        raise SystemExit(f"image and shapes are not registered: {check['registration']}")
    out = pd.DataFrame({"vendor_key": np.asarray(uniq, dtype=str), "dapi_mean": mean, "n_pixels": cnt})
    # the pipeline key is the vendor id, with a "_0" suffix in the stores of this project
    keys = set(meta["cell_key"])
    cand = {"vendor id": out["vendor_key"], "vendor id + _0": out["vendor_key"] + "_0"}
    hits = {k: int(v.isin(keys).sum()) for k, v in cand.items()}
    best = max(hits, key=hits.get)
    check["key_rule"], check["key_rule_hits"] = best, hits
    out["cell_id"] = cand[best]
    return out


# --------------------------------------------------------------------------- MERSCOPE
def read_merscope(run, meta, check):
    import pyarrow.parquet as pq
    import shapely
    import zarr
    elems = [d for d in os.listdir(os.path.join(run.zarr, "images")) if not d.startswith(".")]
    if len(elems) != 1:
        raise SystemExit(f"{run.zarr}: expected one image element, found {elems}")
    elem = os.path.join(run.zarr, "images", elems[0])
    za = json.load(open(os.path.join(elem, ".zattrs")))
    labels = [c["label"] for c in za["omero"]["channels"]]
    if "DAPI" not in labels:
        raise SystemExit(f"{elem}: no DAPI channel among {labels}")
    ci = labels.index("DAPI")
    level = 3
    scale = za["multiscales"][0]["datasets"][level]["coordinateTransformations"][0]["scale"]
    sy, sx = float(scale[-2]), float(scale[-1])
    img = zarr.open(os.path.join(elem, str(level)), mode="r")[ci]
    A = np.loadtxt(run.src("images/micron_to_mosaic_pixel_transform.csv"))
    px_per_um = (A[0, 0] + A[1, 1]) / 2
    check.update(image=elem, level_read=level, level_shape=list(img.shape), channel="DAPI",
                 channel_index=ci, channels=labels, pixel_um=(sx + sy) / 2 / px_per_um,
                 micron_to_mosaic=A.tolist())
    common.log(f"image level {level}: {img.shape}, {(sx + sy) / 2 / px_per_um:.4f} um per pixel")

    def to_level(c):
        x = (A[0, 0] * c[:, 0] + A[0, 1] * c[:, 1] + A[0, 2]) / sx
        y = (A[1, 0] * c[:, 0] + A[1, 1] * c[:, 1] + A[1, 2]) / sy
        return np.column_stack([x, y])

    if A[0, 1] != 0 or A[1, 0] != 0:
        raise SystemExit("micron_to_mosaic_pixel_transform.csv has a rotation term; not handled")
    if "polygons" in run.source:
        tab = pq.read_table(run.src(run.source["polygons"]), columns=["EntityID", "ZIndex", "Geometry"],
                            filters=[("ZIndex", "=", 3)]).to_pandas()
        if tab["EntityID"].duplicated().any():
            raise SystemExit("more than one polygon row per cell at ZIndex 3")
        geoms = shapely.from_wkb(tab["Geometry"].to_numpy())
        vendor_key = tab["EntityID"].astype(str).to_numpy()
        check.update(shapes=run.src(run.source["polygons"]), shape_kind="vendor polygons, ZIndex 3")
        key_map = dict(zip(meta["EntityID"].astype(str), meta["cell_key"])) if "EntityID" in meta else {}
        cell_id = np.array([key_map.get(k, "") for k in vendor_key], dtype=object)
        geoms = shapely.transform(geoms, to_level)
        bad = ~shapely.is_valid(geoms)
        if bad.any():
            geoms[bad] = shapely.make_valid(geoms[bad])
        check["n_shapes_repaired"] = int(bad.sum())
        lab = rasterize(geoms, img.shape)
        mean, cnt = label_means(lab, img, len(geoms))
        mask = lab > 0
        del lab
    else:
        p = os.path.join(run.zarr, "shapes", "cell_circles", "shapes.parquet")
        tab = pq.read_table(p).to_pandas()
        pts = shapely.from_wkb(tab["geometry"].to_numpy())
        r = tab["radius"].to_numpy(np.float64)
        vendor_key = tab.index.astype(str).to_numpy()
        cell_id = vendor_key.copy()
        check.update(shapes=p, shape_kind="store cell circles (read one by one: they overlap)")
        c = to_level(np.column_stack([shapely.get_x(pts), shapely.get_y(pts)]))
        rx, ry = A[0, 0] * r / sx, A[1, 1] * r / sy
        mean, cnt = circle_means(img, c[:, 0], c[:, 1], rx, ry)
        geoms = shapely.transform(shapely.buffer(pts, r, quad_segs=4), to_level)
        mask = rasterize(geoms, img.shape) > 0
    check["n_shapes"] = int(len(vendor_key))
    check["registration"] = registration_profile(img, mask)
    if max(abs(v) for v in check["registration"]["peak_shift_px"]) > 6:
        raise SystemExit(f"image and shapes are not registered: {check['registration']}")
    return pd.DataFrame({"vendor_key": vendor_key, "cell_id": cell_id, "dapi_mean": mean,
                         "n_pixels": cnt})


# --------------------------------------------------------------------------- CosMx, store
def read_cosmx_store(run, meta, check, max_fovs=None):
    import zarr
    ims = sorted(d for d in os.listdir(os.path.join(run.zarr, "images")) if d.startswith("FL_"))
    labs = set(d for d in os.listdir(os.path.join(run.zarr, "labels")) if d.startswith("SEG_"))
    fov_col = "fov_labels" if "fov_labels" in meta.columns else "fov"
    wanted = set(int(v) for v in meta[fov_col].unique())
    todo = [d for d in ims if int(d.split("_")[1]) in wanted and d.replace("FL_", "SEG_") in labs]
    missing = sorted(wanted - set(int(d.split("_")[1]) for d in todo))
    check.update(image=os.path.join(run.zarr, "images"), shapes=os.path.join(run.zarr, "labels"),
                 shape_kind="label mask per FOV", level_read=0, pixel_um=0.12,
                 pixel_um_note="nominal; not recorded in the store; never enters the mean",
                 n_fov_in_run=len(wanted), n_fov_read=len(todo), fov_without_image=missing)
    if max_fovs:
        todo = todo[:: max(1, len(todo) // max_fovs)][:max_fovs]
    parts, n_ch = [], None
    for i, name in enumerate(todo):
        fov = int(name.split("_")[1])
        img = zarr.open(os.path.join(run.zarr, "images", name, "0"), mode="r")[:]
        lab = zarr.open(os.path.join(run.zarr, "labels", name.replace("FL_", "SEG_"), "0"), mode="r")[:]
        if img.shape[-2:] != lab.shape:
            raise SystemExit(f"{name}: image {img.shape} and mask {lab.shape} are not on one grid")
        n_ch = img.shape[0]
        n = int(lab.max())
        if n == 0:
            continue
        lab = lab.astype(np.int64)
        d = {"fov_image": fov, "label": np.arange(1, n + 1)}
        for c in range(n_ch):
            d[f"ch{c}"], cnt = label_means(lab, img[c], n)
        d["n_pixels"] = cnt
        part = pd.DataFrame(d)
        parts.append(part[part["n_pixels"] > 0])
        if i % 25 == 0:
            common.log(f"FOV {fov} ({i + 1}/{len(todo)}): {n} labels; peak RSS {common.peak_rss_gb():.1f} GB")
    out = pd.concat(parts, ignore_index=True)
    dapi_ch = n_ch - 1
    out["dapi_mean"] = out[f"ch{dapi_ch}"]
    out["vendor_key"] = out["label"].astype(str) + "_" + out["fov_image"].astype(str)
    out["cell_id"] = out["vendor_key"]
    check.update(n_channels=n_ch, channel_index=dapi_ch,
                 channel="DAPI (last channel of the stack, the vendor's order)", n_shapes=int(len(out)))
    # channel check: every channel against every vendor intensity column of the same cells
    head = list(pd.read_csv(run.metadata_csv, nrows=0).columns)
    vcols = [c for c in head if c.lower().startswith(("mean.", "mean_"))]
    first = head[0]
    v = pd.read_csv(run.metadata_csv, usecols=[first] + [c for c in vcols if c != first],
                    dtype={first: str}, low_memory=False)
    v["cell_key"] = meta["cell_key"].to_numpy()
    j = out.merge(v, left_on="cell_id", right_on="cell_key", how="inner")
    mat = {}
    for c in range(n_ch):
        mat[f"ch{c}"] = {vc: agreement(j[f"ch{c}"].to_numpy(float), j[vc].to_numpy(float))["pearson"]
                         for vc in vcols}
    check["channel_check_pearson"] = mat
    vd = [c for c in vcols if c.lower() in ("mean.dapi", "mean_dapi")]
    if vd:
        best = max(range(n_ch), key=lambda c: mat[f"ch{c}"][vd[0]] or -2)
        check["channel_best_matching_vendor_dapi"] = best
        check["channel_check_passed"] = bool(best == dapi_ch)
    return out[["vendor_key", "cell_id", "dapi_mean", "n_pixels"]]


# --------------------------------------------------------------------------- CosMx, public record
def find_multiscale(folder):
    """The zarr group under folder that holds a multiscale image (the unpacked DNA archive)."""
    for base, dirs, files in os.walk(folder):
        if ".zattrs" in files:
            za = json.load(open(os.path.join(base, ".zattrs")))
            if "multiscales" in za:
                return base, za
    raise SystemExit(f"no multiscale zarr under {folder}")


def read_cosmx_record(run, meta, check, images):
    import zarr
    slide = run.source["slide"]
    lab_root = run.src("labels")
    lz = json.load(open(os.path.join(lab_root, ".zattrs")))["multiscales"][0]["datasets"]
    lscale = [float(d["coordinateTransformations"][0]["scale"][-1]) for d in lz]
    llev = int(np.argmin([abs(s - 1.0) for s in lscale]))
    dna_root, za = find_multiscale(os.path.join(images, slide, "DNA"))
    dz = za["multiscales"][0]["datasets"]
    dscale = [float(d["coordinateTransformations"][0]["scale"][-1]) for d in dz]
    dlev = int(np.argmin([abs(s - 1.0) for s in dscale]))
    lab = zarr.open(os.path.join(lab_root, lz[llev]["path"]), mode="r")
    img = zarr.open(os.path.join(dna_root, dz[dlev]["path"]), mode="r")
    check.update(image=dna_root, shapes=lab_root, shape_kind="label pyramid of the slide",
                 level_read=dlev, label_level_read=llev, pixel_um=dscale[dlev],
                 label_pixel_um=lscale[llev], level_shape=list(img.shape), label_shape=list(lab.shape),
                 channel="DNA (DAPI)", zenodo_record=common.COLORECTAL_RECORDS[slide])
    img = np.squeeze(img[:])
    lab = lab[:]
    if img.shape != lab.shape:
        if abs(dscale[dlev] - lscale[llev]) > 1e-6:
            raise SystemExit(f"image level {dlev} ({dscale[dlev]} um) and label level {llev} "
                             f"({lscale[llev]} um) differ in pixel size")
        h, w = min(img.shape[0], lab.shape[0]), min(img.shape[1], lab.shape[1])
        check["grid_note"] = (f"image {img.shape} and labels {lab.shape} at one pixel size; "
                              f"compared on the common {h} by {w} corner")
        if max(abs(img.shape[0] - lab.shape[0]), abs(img.shape[1] - lab.shape[1])) > 2:
            raise SystemExit(check["grid_note"] + ": more than 2 pixels apart, not read")
        img, lab = img[:h, :w], lab[:h, :w]
    common.log(f"image level {dlev}: {img.shape}, {dscale[dlev]:.4f} um per pixel; "
               f"peak RSS {common.peak_rss_gb():.1f} GB")
    check["registration"] = registration_profile(img, lab > 0)
    if max(abs(v) for v in check["registration"]["peak_shift_px"]) > 6:
        raise SystemExit(f"image and labels are not registered: {check['registration']}")
    flat = lab.ravel()
    cnt = np.bincount(flat)
    s = np.bincount(flat, weights=img.ravel().astype(np.float64))
    ids = np.flatnonzero(cnt)
    ids = ids[ids != 0]
    out = pd.DataFrame({"label": ids.astype(np.int64), "dapi_mean": s[ids] / cnt[ids],
                        "n_pixels": cnt[ids]})
    # a label is the Szudzik pair of (FOV, cell number within the FOV)
    fov_col = "fov_labels" if "fov_labels" in meta.columns else "fov"
    num = meta["label_id"] if "label_id" in meta.columns else meta["cell_ID"]
    code = szudzik(meta[fov_col].to_numpy(), num.to_numpy())
    key_map = pd.Series(meta["cell_key"].to_numpy(), index=code)
    if key_map.index.duplicated().any():
        raise SystemExit("the label code of (FOV, cell) is not unique in the metadata")
    out["vendor_key"] = out["label"].astype(str)
    out["cell_id"] = out["label"].map(key_map).fillna("")
    check["n_shapes"] = int(len(out))
    check["label_code"] = "Szudzik pair of (fov, cell number)"
    return out[["vendor_key", "cell_id", "dapi_mean", "n_pixels"]]


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(p)
    p.add_argument("--images", default="",
                   help="folder with <slide>/DNA/ (the unpacked DAPI archives of the CosMx colorectal slides)")
    p.add_argument("--max-fovs", type=int, default=None, help="CosMx store reader: read a subset (tests)")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run, _ = common.resolve_run(args)
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{run.run}_cell_intensity.parquet")
    check_path = os.path.join(args.out, f"{run.run}_cell_intensity_check.json")
    common.refuse_overwrite(out_path, args.force)
    t0 = time.time()
    common.log(f"{run.run}: reader {run.source['reader']}")
    meta = metadata_keys(run)
    check = {"run": run.run, "platform": run.platform, "reader": run.source["reader"],
             "root": args.root, "metadata_csv": run.metadata_csv, "n_cells_run": int(len(meta)),
             "code_commit": common.git_commit(os.path.dirname(os.path.abspath(__file__))),
             "seed": "none (deterministic)", "host": os.uname().nodename,
             "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
             "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID", "")}
    reader = run.source["reader"]
    if reader == "xenium":
        out = read_xenium(run, meta, check)
    elif reader == "merscope":
        out = read_merscope(run, meta, check)
    elif reader == "cosmx_store":
        out = read_cosmx_store(run, meta, check, args.max_fovs)
    else:
        if not args.images:
            raise SystemExit("--images is required for the CosMx colorectal slides")
        out = read_cosmx_record(run, meta, check, args.images)

    out["cell_id"] = out["cell_id"].astype(str)
    fov = pd.Series(meta["fov"].to_numpy(), index=meta["cell_key"].to_numpy())
    out["fov"] = out["cell_id"].map(fov)
    out["in_run"] = out["cell_id"].isin(set(meta["cell_key"]))
    out["level_read"] = check["level_read"]
    out["pixel_um"] = check["pixel_um"]
    out = out[["cell_id", "vendor_key", "fov", "in_run", "dapi_mean", "n_pixels", "level_read", "pixel_um"]]

    n_run = int(out["in_run"].sum())
    ok = out["in_run"] & (out["n_pixels"] > 0)
    check.update(n_cells_with_shape=int(len(out)), n_cells_run_matched=n_run,
                 frac_cells_run_matched=n_run / max(1, len(meta)),
                 n_cells_run_with_pixels=int(ok.sum()),
                 n_cells_run_without_pixels=int((out["in_run"] & (out["n_pixels"] == 0)).sum()),
                 median_pixels_per_cell=float(out.loc[ok, "n_pixels"].median()) if ok.any() else None)
    vcol = next((c for c in common.VENDOR_DAPI_COLUMNS if c in meta.columns), None)
    if vcol:
        j = out[ok].merge(meta[["cell_key", vcol]], left_on="cell_id", right_on="cell_key", how="inner")
        check["vendor_column"] = vcol
        check["vendor_agreement"] = agreement(j["dapi_mean"].to_numpy(float), j[vcol].to_numpy(float))
        if vcol == "DAPI_raw":  # the MERSCOPE value is an integrated intensity, not a mean
            check["vendor_agreement_integrated"] = agreement(
                (j["dapi_mean"] * j["n_pixels"]).to_numpy(float), j[vcol].to_numpy(float))
            check["vendor_note"] = ("DAPI_raw is an integrated intensity of the cell; compared with our "
                                    "mean and with our mean times the pixel count")
    check.update(wall_seconds=round(time.time() - t0, 1), peak_rss_gb=round(common.peak_rss_gb(), 2),
                 output=out_path)
    if check["frac_cells_run_matched"] < 0.99 and not args.max_fovs:
        common.write_json(check_path + ".failed", check)
        raise SystemExit(f"only {check['frac_cells_run_matched']:.3%} of the run's cells have a shape; "
                         f"table not written (see {check_path}.failed)")
    if check.get("channel_check_passed") is False:
        common.write_json(check_path + ".failed", check)
        raise SystemExit("the DAPI channel index failed the check against the vendor's per-cell mean; "
                         f"table not written (see {check_path}.failed)")
    tmp = out_path + ".tmp"
    out.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    common.write_json(check_path, check)
    common.log(json.dumps({k: check[k] for k in ("n_cells_run", "n_cells_run_matched",
                                                 "n_cells_run_without_pixels", "wall_seconds",
                                                 "peak_rss_gb") if k in check}))
    if "vendor_agreement" in check:
        common.log(f"vendor check ({vcol}): {check['vendor_agreement']}")


if __name__ == "__main__":
    main()
