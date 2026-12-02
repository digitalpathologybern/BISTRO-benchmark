#!/usr/bin/env python
"""
Supplementary Figures 2 to 4: for every benchmark slide, the tissue image (left) beside the
segmented cells drawn as discs coloured by tissue annotation (right). One page per platform:
Figure 2 the ten CosMx slides, Figure 3 the seven Xenium slides, Figure 4 the four MERSCOPE
slides, in the order of display_names.SLIDES.

Two steps.

  prepare  One slide (heavy: reads the images of the store or of the release). Reads the cells
           of the store's 'filtered' table, assigns each cell its tissue annotation with the
           pipeline's own function (utils/data_loader.load_tissue_annotations of the BISTRO
           code that ran the cohort), builds the tissue image on a regular grid and writes
           <cache>/<run>/cells.parquet   x_um, y_um, r_um, label, fov (one row per cell)
           <cache>/<run>/image.npz       rgba (uint8) and extent (x0, x1, y0, y1) in micrometres;
                                         for fluorescence also the channel planes and the imaged
                                         area, from which draw renders the composite
           <cache>/<run>/slide.json      inputs, channels, frames, resolution, checks
  draw     Reads the cache and writes, under <out>/supp-figure<N>/, the page
           supp_fig<N>.{svg,pdf,png}, one file set per slide (<name>-paired.*), the Source Data
           (supp_fig<N>_source_data.csv, cells per annotation class; supp_fig<N>_slides.csv,
           image parameters per slide; on Figure 2 also the cells drawn and the cells without an
           annotation that are left out, per slide) and the caption (supp_fig<N>_caption.txt, from --captions).

Frames. The cell panel shows the bounding box of all cells plus a margin of 2 percent of its
longer side. Figure 2 draws only the cells that carry an annotation: its cell panel shows the
bounding box of those cells, and a cell panel that shares the frame of its image keeps that frame
when the drawn cells span it to within the margin (otherwise it gets its own frame and scale bar). Where the image can be placed in the cell coordinates (CosMx fluorescence: each
FOV at the origin given by its cells; Xenium H&E: the alignment matrix of the release, which
maps H&E pixels to morphology pixels of 0.2125 um; MERSCOPE mosaic: the micron-to-mosaic
transform of the release), the image is resampled onto the same frame and both panels share
frame and scale. The H&E of the CosMx colorectal slides has no registration to the cell
coordinates: it is shown whole, in its own frame, cropped to the tissue, and the cell map is
turned by 90 degrees to the orientation of the scan (DRAW_VIEW). On NormalPancreas-18k the
empty band between the two groups of FOVs is cut out of both panels (dashed line).

Fluorescence. CosMx channels are block-averaged FOV images divided by their median profile
across FOVs (flat-field); every channel is scaled linearly between its 5th and 99th
percentiles inside the imaged area, raised to a display exponent, coloured and added. The
exponent (0.3 to 1) brings the mean luminance of the imaged area to FLUO_TARGET; a composite
that is brighter than that stays linear. On Brain-1k the lower end of each channel is raised to
the 95th percentile of its signal in the imaged area farther than 100 um from every cell (the
camera fields without tissue), so that the exponent leaves those fields black (DRAW_VIEW).

H&E. Every channel is divided by the colour of the glass (median of the 10 percent of pixels
whose darkest channel is brightest), then the contrast is stretched from the 2nd percentile.

Discs. Every cell is a disc centred on its centroid with DISC_SCALE times the radius of a
circle of the segmented cell area (radius sqrt(area / pi)): the cell area of the store for
CosMx and Xenium, and for MERSCOPE the cell volume divided by 10.5 um (seven z planes 1.5 um
apart; the ratio of volume to boundary area is 10.5 on every cell of the slide whose boundaries
are in the store). Cells are drawn in a random order (seed 0), so that no class is painted
systematically over another; cells without an annotation are drawn light grey on Figures 3 and
4 and left out on Figure 2, where the other cells keep their drawing order. Pathologist regions
take their colours from display_names.REGION_COLOURS.

Usage:
  python supp_figure_pairs.py prepare --run <run> --cache <dir> --data-root <dir> --pipeline-utils <dir>
                                      [--image-only]
  python supp_figure_pairs.py draw --cache <dir> --out <figures folder> [--figure 2 3 4]
                                   [--captions <json>] [--svg-text <svg_text.py>] [--no-pairs]
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import display_names as dn  # noqa: E402

CYAN, MAGENTA, YELLOW = "#00FFFF", "#FF00FF", "#FFFF00"

# Inputs per slide, relative to the data root. Store and annotation are those of the cohort
# configuration of the run; 'source' says who delineated the annotation (Methods).
SLIDE_INPUTS = {
    "CosMx-LiverNormal-1k": dict(
        store="CosMx-Liver-1k/NormalLiverFiles/NormalLiver_filtered.zarr",
        annotation="CosMx-Liver-1k/NormalLiver_CosMx_annotation.csv", source="published",
        image=dict(kind="cosmx_fluorescence",
                   channels=[(4, "DAPI", CYAN), (2, "Membrane", MAGENTA)])),
    "CosMx-LiverCancer-1k": dict(
        store="CosMx-Liver-1k/LiverCancerFiles/LiverCancer_filtered.zarr",
        annotation="CosMx-Liver-1k/CancerLiver_CosMx_annotation.csv", source="published",
        image=dict(kind="cosmx_fluorescence",
                   channels=[(4, "DAPI", CYAN), (2, "CD298/B2M", MAGENTA)])),
    "CosMx-PrefrontalCortex-6k": dict(
        store="CosMx-PrefrontalCortex-6k/PrefrontalCortex_filtered_.zarr",
        annotation="CosMx-PrefrontalCortex-6k/frontalCortex_CosMx_annotation.csv", source="published",
        image=dict(kind="cosmx_fluorescence",
                   channels=[(4, "DAPI", CYAN), (2, "rRNA", MAGENTA)])),
    "CosMx-NormalPancreas-18k": dict(
        store="CosMx-Pancreas-18k/Pancreas-CosMx-WTx-FlatFiles/Pancreas_filtered.zarr",
        annotation="CosMx-Pancreas-18k/banksy_annotation_raw.csv", source="banksy",
        # The store holds the vendor's CellComposite images (RGB); their colours, from the
        # release's ReadMe, are given in the key.
        image=dict(kind="cosmx_composite",
                   channels=[(None, "DAPI", "#0000FF"), (None, "PanCK", "#00FF00"),
                             (None, "CD45", "#FF0000"), (None, "CD68/CK8-18", YELLOW)])),
}
for _n in ("11", "12", "21", "22", "23", "24"):
    _sid = {"11": "110", "12": "120", "21": "210", "22": "221", "23": "231", "24": "242"}[_n]
    SLIDE_INPUTS[f"CosMx-Colon-18k-{_n}"] = dict(
        store=f"CosMx-Colon-18k/{_n}/Colon_{_n}_filtered.zarr",
        annotation=f"CosMx-Colon-18k/{_n}/shapes/shapes/{_sid}/tissue_annotations.geojson",
        pixel_size=0.12, source="pathologist",
        image=dict(kind="czi_he", path=f"CosMx-Colon-18k/{_n}/{_n}.czi"))
# Folder, under the data root, of the pathologist annotations of the Xenium slides (GeoJSON files):
# the environment variable BISTRO_HE_ANNOTATION_DIR, by default HE_Annotations.
HE_ANNOTATION_DIR = os.environ.get("BISTRO_HE_ANNOTATION_DIR", "HE_Annotations")
_XENIUM = {
    "Xenium-BreastCancer-300-S1R1": ("Xenium-BreastCancer-300/Xenium_S1R1/BreastCancerS1R1_filtered.zarr",
                                     f"{HE_ANNOTATION_DIR}/Xenium_FFPE_Human_Breast_Cancer_Rep1_he_image.geojson",
                                     "Xenium-BreastCancer-300/Xenium_S1R1/Xenium_FFPE_Human_Breast_Cancer_Rep1_he_imagealignment.csv",
                                     "Xenium-BreastCancer-300/Xenium_S1R1/Xenium_FFPE_Human_Breast_Cancer_Rep1_he_image.ome.tif"),
    "Xenium-BreastCancer-300-S1R2": ("Xenium-BreastCancer-300/Xenium_S1R2/BreastCancerS1R2_filtered.zarr",
                                     f"{HE_ANNOTATION_DIR}/Xenium_FFPE_Human_Breast_Cancer_Rep2_he_image_F001.geojson",
                                     "Xenium-BreastCancer-300/Xenium_S1R2/Xenium_FFPE_Human_Breast_Cancer_Rep2_he_imagealignment.csv",
                                     "Xenium-BreastCancer-300/Xenium_S1R2/Xenium_FFPE_Human_Breast_Cancer_Rep2_he_image.tif"),
    "Xenium-BreastCancer-300-S2": ("Xenium-BreastCancer-300/Xenium_S2/BreastCancerS2_filtered.zarr",
                                   f"{HE_ANNOTATION_DIR}/Xenium_V1_FFPE_Preview_Human_Breast_Cancer_Sample_2_he_image.geojson",
                                   "Xenium-BreastCancer-300/Xenium_S2/Xenium_V1_FFPE_Preview_Human_Breast_Cancer_Sample_2_he_image_alignment_files.csv",
                                   "Xenium-BreastCancer-300/Xenium_S2/Xenium_V1_FFPE_Preview_Human_Breast_Cancer_Sample_2_he_image.ome.tif"),
    "Xenium-Colon-300": ("Xenium-Colon-300/HealthyColon_filtered.zarr",
                         f"{HE_ANNOTATION_DIR}/Xenium_V1_hColon_Non_diseased_Base_FFPE_he_image.geojson",
                         "Xenium-Colon-300/Xenium_V1_hColon_Non_diseased_Base_FFPE_he_imagealignment.csv",
                         "Xenium-Colon-300/Xenium_V1_hColon_Non_diseased_Base_FFPE_he_image.ome.tif"),
    "Xenium-BreastCancer-5K": ("Xenium-BreastCancer-5K/BreastCancer_filtered.zarr",
                               f"{HE_ANNOTATION_DIR}/Xenium_Prime_Breast_Cancer_FFPE_he_image.geojson",
                               "Xenium-BreastCancer-5K/Xenium_Prime_Breast_Cancer_FFPE_he_imagealignment.csv",
                               "Xenium-BreastCancer-5K/Xenium_Prime_Breast_Cancer_FFPE_he_image.ome.tif"),
    "Xenium-OvarianCancer-5K": ("Xenium-OvarianCancer-5K/OvarianCancer_filtered.zarr",
                                f"{HE_ANNOTATION_DIR}/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_he_image.geojson",
                                "Xenium-OvarianCancer-5K/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_he_imagealignment.csv",
                                "HE_Annotations/Xenium_Prime_Ovarian_Cancer_FFPE_XRrun_he_image.ome.tif"),
    "Xenium-CervicalCancer-5K": ("Xenium-CervicalCancer-5K/CervicalCancer_filtered.zarr",
                                 f"{HE_ANNOTATION_DIR}/Xenium_Prime_Cervical_Cancer_FFPE_he_image.geojson",
                                 "Xenium-CervicalCancer-5K/Xenium_Prime_Cervical_Cancer_FFPE_he_imagealignment.csv",
                                 "HE_Annotations/Xenium_Prime_Cervical_Cancer_FFPE_he_image.ome.tif"),
}
for _run, (_store, _ann, _align, _he) in _XENIUM.items():
    SLIDE_INPUTS[_run] = dict(store=_store, annotation=_ann, alignment=_align, pixel_size=0.2125,
                              source="pathologist", image=dict(kind="xenium_he", path=_he, alignment=_align))
_MERSCOPE = {
    "MERFISH-LiverCancer-500-P1": ("MERFISH-LiverCancer-500-P1", "LiverCancer-500-P1_filtered.zarr"),
    "MERFISH-ColonCancer-500-P1": ("MERFISH-ColonCancer-500-P1", "ColonCancer-500-P1_filtered.zarr"),
    "MERFISH-LungCancer-500-P1": ("MERFISH-LungCancer-500-P1", "LungCancer-500-P1_filtered.zarr"),
    "MERFISH-Brain-1K": ("MERFISH-Brain-1K", "Brain-1K_filtered.zarr"),
}
for _run, (_folder, _store) in _MERSCOPE.items():
    SLIDE_INPUTS[_run] = dict(
        store=f"{_folder}/{_store}", annotation=f"{_folder}/banksy_annotation_raw.csv", source="banksy",
        image=dict(kind="merscope_fluorescence", transform=f"{_folder}/images/micron_to_mosaic_pixel_transform.csv",
                   channels=[(None, "DAPI", CYAN), (None, "PolyT", MAGENTA), (None, "Cellbound1", YELLOW)]))

MERSCOPE_Z_SPAN_UM = 10.5      # volume / boundary area of a MERSCOPE cell (7 planes x 1.5 um)
FLUO_CLIP = (5.0, 99.0)        # per-channel percentiles of the fluorescence scaling
FLUO_TARGET = 0.40             # mean luminance of the imaged area that the display exponent aims at
FLUO_GAMMA_MIN = 0.3           # smallest display exponent
HE_GLASS, HE_BLACK = 10.0, 2.0  # H&E: percent of pixels taken as glass (white point), stretch from this percentile
FRAME_MARGIN = 0.02
NOT_ANNOTATED = "not annotated"


# ======================================================================================
# prepare
# ======================================================================================
def read_obs(store):
    import zarr
    from anndata.experimental import read_elem
    return read_elem(zarr.open(store, mode="r")["tables/filtered/obs"])


def clean_label(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).replace("\\/", "/").strip()
    if text in ("", "None", "nan"):
        return None
    return text


def join_annotation(obs, spec, data_root, utils_dir):
    """Tissue annotation of every cell, as the pipeline assigns it."""
    sys.path.insert(0, utils_dir)
    from data_loader import load_tissue_annotations
    table = obs.copy()
    if "EntityID" in table.columns:            # the pipeline indexes MERSCOPE cells by EntityID
        table = table.set_index("EntityID", drop=False)
        table.index.name = None
    shim = SimpleNamespace(tables={"filtered": SimpleNamespace(obs=table)})
    align = spec.get("alignment")
    load_tissue_annotations(shim, os.path.join(data_root, spec["annotation"]),
                            he_alignment_path=os.path.join(data_root, align) if align else None,
                            pixel_size_um=spec.get("pixel_size", 0.2125))
    joined = shim.tables["filtered"].obs
    if len(joined) != len(obs):
        raise RuntimeError("annotation join changed the number of cells")
    return [clean_label(v) for v in joined["tissue_annotations"].values]


def cell_radius(obs, platform):
    if platform == "MERSCOPE":
        area = pd.to_numeric(obs["volume"], errors="coerce").values / MERSCOPE_Z_SPAN_UM
    else:
        area = pd.to_numeric(obs["area_um2"], errors="coerce").values
    return np.sqrt(area / np.pi)


def cell_frame(x, y):
    x0, x1, y0, y1 = np.nanmin(x), np.nanmax(x), np.nanmin(y), np.nanmax(y)
    pad = FRAME_MARGIN * max(x1 - x0, y1 - y0)
    return [float(x0 - pad), float(x1 + pad), float(y0 - pad), float(y1 + pad)]


def scale_channel(values, mask, lo_p, hi_p, floor=None):
    """Linear scaling of one channel between two percentiles of its signal inside mask; with floor,
    the lower end is at least floor (black point)."""
    ref = values[mask & (values > 0)]
    if ref.size == 0:
        return np.zeros_like(values, dtype=np.float32), (0.0, 0.0)
    lo, hi = np.percentile(ref, [lo_p, hi_p])
    if floor is not None:
        lo = max(lo, floor)
    if hi <= lo:
        return np.zeros_like(values, dtype=np.float32), (float(lo), float(hi))
    return np.clip((values - lo) / (hi - lo), 0, 1).astype(np.float32), (float(lo), float(hi))


def mix_channels(planes, colours):
    rgb = np.zeros(planes[0].shape + (3,), np.float32)
    for plane, colour in zip(planes, colours):
        c = np.array([int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)
        rgb += plane[..., None] * c
    return np.clip(rgb, 0, 1)


def image_transform_scale(group, key):
    """Pixel size (um) of a CosMx FOV image, from its transformation to 'global'."""
    for t in group[key].attrs["multiscales"][0]["coordinateTransformations"]:
        if t["output"]["name"] == "global":
            for step in t.get("transformations", [t]):
                if step["type"] == "scale":
                    return float(step["scale"][-1])
    raise KeyError(f"no scale in the transformation of {key}")


def fov_placements(obs):
    """Origin and orientation of every FOV in the cell coordinates, from its cells:
    x_global = ox + sx * x_local and y_global = oy + sy * y_local, with the signs that make
    the origin constant over the cells of the FOV."""
    out = {}
    for fov, cells in obs.groupby(pd.to_numeric(obs["fov"]).astype(int)):
        place = {}
        for axis in ("x", "y"):
            g = pd.to_numeric(cells[f"{axis}_global_um"]).values
            loc = pd.to_numeric(cells[f"{axis}_local_um"]).values
            plus, minus = g - loc, g + loc
            if np.std(plus) <= np.std(minus):
                place[f"s{axis}"], place[f"o{axis}"], spread = 1, float(np.median(plus)), float(np.std(plus))
            else:
                place[f"s{axis}"], place[f"o{axis}"], spread = -1, float(np.median(minus)), float(np.std(minus))
            place[f"spread_{axis}"] = spread
        out[int(fov)] = place
    return out


def build_cosmx(store, obs, spec, frame, block=32, workers=8):
    """Stitch the FOV images that hold cells onto the cell frame, block-averaged."""
    import zarr
    from concurrent.futures import ThreadPoolExecutor
    group = zarr.open(store, mode="r")["images"]
    keys = {int(k.split("_")[-1]): k for k in group.keys()}
    places = fov_placements(obs)
    missing = sorted(set(places) - set(keys))
    fovs = sorted(set(places) & set(keys))
    px = image_transform_scale(group, keys[fovs[0]])
    res = px * block
    x0, x1, y0, y1 = frame
    H, W = int(math.ceil((y1 - y0) / res)), int(math.ceil((x1 - x0) / res))
    kind = spec["kind"]
    chan = [c[0] for c in spec["channels"]] if kind == "cosmx_fluorescence" else [0, 1, 2]
    canvas = np.zeros((len(chan), H, W), np.float32)
    cover = np.zeros((H, W), bool)

    def load(fov):
        arr = group[keys[fov]]["0"]
        data = np.asarray(arr.oindex[chan, :, :], dtype=np.float32)
        c, h, w = data.shape
        hb, wb = h // block, w // block
        small = data[:, :hb * block, :wb * block].reshape(c, hb, block, wb, block).mean(axis=(2, 4))
        return fov, small, h * px, w * px

    with ThreadPoolExecutor(workers) as pool:
        loaded = list(pool.map(load, fovs))
    # Illumination profile of the tiles: per channel, the median over FOVs of each block,
    # smoothed and scaled to mean 1; every FOV is divided by it (flat-field correction).
    from scipy import ndimage
    stack = np.stack([small for _, small, _, _ in loaded])
    profile = np.median(stack, axis=0)
    profile = np.stack([ndimage.gaussian_filter(profile[i], 2.0, mode="nearest") for i in range(profile.shape[0])])
    profile /= profile.mean(axis=(1, 2), keepdims=True)
    profile = np.clip(profile, 0.2, None)
    del stack
    for fov, small, h_um, w_um in loaded:
        if kind == "cosmx_fluorescence":
            small = small / profile
        p = places[fov]
        if p["sy"] < 0:
            small = small[:, ::-1, :]
        if p["sx"] < 0:
            small = small[:, :, ::-1]
        top = p["oy"] if p["sy"] > 0 else p["oy"] - h_um
        left = p["ox"] if p["sx"] > 0 else p["ox"] - w_um
        r0, c0 = int(round((top - y0) / res)), int(round((left - x0) / res))
        hb, wb = small.shape[1:]
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + hb, H), min(c0 + wb, W)
        if re <= rs or ce <= cs:
            continue
        sub = small[:, rs - r0:re - r0, cs - c0:ce - c0]
        canvas[:, rs:re, cs:ce] = np.maximum(canvas[:, rs:re, cs:ce], sub)
        cover[rs:re, cs:ce] = True

    info = dict(pixel_um=res, source_pixel_um=px, block=block, fovs_drawn=len(fovs), fovs_without_image=missing,
                orientation={"sx": sorted({p["sx"] for p in places.values()}),
                             "sy": sorted({p["sy"] for p in places.values()})},
                max_origin_spread_um=float(max(max(p["spread_x"], p["spread_y"]) for p in places.values())),
                flat_field_range=[float(profile.min()), float(profile.max())] if kind == "cosmx_fluorescence"
                else None)
    if kind == "cosmx_fluorescence":
        return canvas, cover, [x0, x0 + W * res, y0, y0 + H * res], info
    rgb = np.clip(np.moveaxis(canvas, 0, -1) / 255.0, 0, 1)
    rgba = np.concatenate([rgb, cover[..., None].astype(np.float32)], axis=-1)
    return rgba, [x0, x0 + W * res, y0, y0 + H * res], info, canvas[2] / 255.0


def display_exponent(scaled, cover, colours):
    """Exponent (FLUO_GAMMA_MIN to 1) that brings the mean luminance of the imaged area of the
    composite to FLUO_TARGET; 1 where the linear composite is already as bright."""
    step = max(1, int(math.sqrt(cover.size / 2e6)))
    sub = [p[::step, ::step] for p in scaled]
    mask = cover[::step, ::step]
    weights = np.array([0.299, 0.587, 0.114], np.float32)

    def mean_lum(g):
        return float((mix_channels([p ** g for p in sub], colours) @ weights)[mask].mean())

    if mean_lum(1.0) >= FLUO_TARGET:
        return 1.0
    lo, hi = FLUO_GAMMA_MIN, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        if mean_lum(mid) < FLUO_TARGET:
            hi = mid
        else:
            lo = mid
    return round((lo + hi) / 2, 2)


def render_fluorescence(planes, cover, colours, clip=None, gamma=None, black=None):
    """RGBA of a fluorescence composite: each channel scaled linearly between two percentiles of
    its signal inside the imaged area (the lower one raised to black[i] when given), raised to the
    display exponent (display_exponent when gamma is None), coloured and added. Returns the RGBA,
    the first channel, the clip values and the exponent."""
    clip = clip or FLUO_CLIP
    scaled, values = [], []
    for i, plane in enumerate(planes):
        s, v = scale_channel(np.asarray(plane, np.float32), cover, *clip,
                             floor=None if black is None else black[i])
        scaled.append(s)
        values.append(v)
    if gamma is None:
        gamma = display_exponent(scaled, cover, colours)
    scaled = [p ** gamma for p in scaled]
    rgb = mix_channels(scaled, colours)
    return np.concatenate([rgb, cover[..., None].astype(np.float32)], axis=-1), scaled[0], values, gamma


def empty_field_level(planes, cover, extent, cells, min_dist_um, percentile):
    """Per channel, the given percentile of the signal in the imaged area farther than min_dist_um
    from every cell centroid (camera fields without tissue). Returns the levels and the share of
    the imaged area used."""
    from scipy import ndimage
    H, W = cover.shape
    x0, x1, y0, y1 = extent
    res_x, res_y = (x1 - x0) / W, (y1 - y0) / H
    cols = np.clip(((cells["x_um"].values - x0) / res_x).astype(int), 0, W - 1)
    rows = np.clip(((cells["y_um"].values - y0) / res_y).astype(int), 0, H - 1)
    occupied = np.zeros((H, W), bool)
    occupied[rows, cols] = True
    dist = ndimage.distance_transform_edt(~occupied, sampling=(res_y, res_x))
    empty = cover & (dist > min_dist_um)
    levels = []
    for plane in planes:
        v = np.asarray(plane, np.float32)[empty]
        v = v[v > 0]
        levels.append(float(np.percentile(v, percentile)) if v.size else None)
    return levels, float(empty.sum() / max(cover.sum(), 1))


def he_balance(img, valid):
    """Divide every channel by the colour of the glass, then stretch the contrast from the 2nd
    percentile. The glass is the HE_GLASS percent of pixels whose darkest channel is brightest;
    its median colour is the white point."""
    from skimage import exposure
    ref = img[valid]
    darkest = ref.min(axis=-1)
    glass = ref[darkest >= np.percentile(darkest, 100.0 - HE_GLASS)]
    wp = np.median(glass, axis=0)
    wp[wp == 0] = 1.0
    img = np.clip(img / wp, 0, 1)
    p2 = np.percentile(img[valid], HE_BLACK)
    img = exposure.rescale_intensity(img, in_range=(p2, 1.0), out_range=(0.0, 1.0))
    img[~valid] = 1.0
    return img.astype(np.float32), [float(v) for v in wp]


def block_mean(img, b):
    """Mean over b x b blocks of a (H, W) or (H, W, C) array, as float32."""
    if b <= 1:
        return img.astype(np.float32)
    h, w = (img.shape[0] // b) * b, (img.shape[1] // b) * b
    planes = img[..., None] if img.ndim == 2 else img
    out = np.stack([planes[:h, :w, c].astype(np.float32).reshape(h // b, b, w // b, b).mean(axis=(1, 3))
                    for c in range(planes.shape[-1])], axis=-1)
    return out[..., 0] if img.ndim == 2 else out


def resample(img, A, out_shape, factor, cval):
    """Resample img onto the output grid; A maps output (col, row, 1) to input (col, row, 1).
    A Gaussian of sigma 0.5 (factor - 1) input pixels limits aliasing when factor > 1."""
    from scipy import ndimage
    from skimage.transform import AffineTransform, warp
    sigma = max(0.0, 0.5 * (factor - 1.0))
    planes = img[..., None] if img.ndim == 2 else img
    out = []
    for c in range(planes.shape[-1]):
        p = planes[..., c]
        if sigma > 0.3:
            p = ndimage.gaussian_filter(p, sigma)
        out.append(warp(p, AffineTransform(matrix=A), output_shape=out_shape, order=1, mode="constant",
                        cval=cval, preserve_range=True).astype(np.float32))
    out = np.stack(out, axis=-1)
    return out[..., 0] if img.ndim == 2 else out


def output_grid(frame, res):
    x0, x1, y0, y1 = frame
    H, W = int(math.ceil((y1 - y0) / res)), int(math.ceil((x1 - x0) / res))
    out_to_um = np.array([[res, 0, x0 + res / 2], [0, res, y0 + res / 2], [0, 0, 1]])
    return H, W, out_to_um, [x0, x0 + W * res, y0, y0 + H * res]


def build_xenium_he(path, align_path, frame, res=4.0):
    """H&E resampled onto the cell frame through the alignment matrix of the release."""
    import tifffile
    M = np.loadtxt(align_path, delimiter=",")            # H&E pixel -> morphology pixel
    morph_um = 0.2125
    he_um = morph_um * math.sqrt(abs(np.linalg.det(M[:2, :2])))
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        full = series.levels[0].shape
        level = 0
        for i, lev in enumerate(series.levels):
            if he_um * full[0] / lev.shape[0] <= res / 2:
                level = i
        img = series.levels[level].asarray()
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
        img = np.moveaxis(img, 0, -1)
    img = img[..., :3]
    down = full[0] / img.shape[0]
    level_um = he_um * down
    b = max(1, int((res / 2) / level_um))
    img = block_mean(img, b) / 255.0
    down *= b
    H, W, out_to_um, extent = output_grid(frame, res)
    A = np.diag([1 / down, 1 / down, 1]) @ np.linalg.inv(M) @ np.diag([1 / morph_um, 1 / morph_um, 1]) @ out_to_um
    rgb = resample(img, A, (H, W), res / (he_um * down), cval=-1.0)
    # Output pixels at the border of the H&E interpolate with the fill value; two pixels are
    # removed along that border.
    from scipy import ndimage
    valid = ndimage.binary_erosion(rgb.min(axis=-1) >= 0, iterations=2, border_value=1)
    rgb[~valid] = 1.0
    rgb, white = he_balance(rgb, valid)
    rgba = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), np.float32)], axis=-1)
    info = dict(pixel_um=res, he_pixel_um=he_um, pyramid_level=level, level_pixel_um=level_um, block=b,
                he_coverage_of_frame=float(valid.mean()), he_white_point=white)
    return rgba, extent, info, 1.0 - rgb.mean(axis=-1)


def build_czi_he(path, res=4.0):
    """Whole H&E of a CZI scan in its own frame, cropped to the tissue."""
    import xml.etree.ElementTree as ET
    from pylibCZIrw import czi as pyczi
    from scipy import ndimage
    with pyczi.open_czi(path) as doc:
        root = ET.fromstring(doc.raw_metadata)
        node = root.find(".//Distance[@Id='X']/Value")
        base_um = float(node.text) * 1e6
        zoom = base_um / res
        img = np.squeeze(doc.read(zoom=zoom))
    img = img[..., :3][..., ::-1].astype(np.float32) / 255.0      # BGR -> RGB
    eff_um = base_um / zoom
    unscanned = np.all(img == 0, axis=-1)
    gray = img.mean(axis=-1)
    tissue = (gray < 0.85) & ~unscanned
    tissue = ndimage.binary_opening(tissue, iterations=2)
    lab, n = ndimage.label(tissue)
    sizes = ndimage.sum(tissue, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.01 * sizes.max()))
    rows, cols = np.flatnonzero(keep.any(axis=1)), np.flatnonzero(keep.any(axis=0))
    pad = int(0.02 * max(rows.ptp(), cols.ptp()))
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, img.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, img.shape[1])
    img = img[r0:r1, c0:c1]
    valid = ~unscanned[r0:r1, c0:c1]
    rgb, white = he_balance(img, valid)
    rgba = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), np.float32)], axis=-1)
    H, W = rgb.shape[:2]
    info = dict(pixel_um=eff_um, he_pixel_um=base_um, crop_px=[int(r0), int(r1), int(c0), int(c1)],
                he_white_point=white)
    return rgba, [0.0, W * eff_um, 0.0, H * eff_um], info, None


def build_merscope(store, transform_path, spec, frame, res=4.0):
    """Mosaic (z3) resampled onto the cell frame through the micron-to-mosaic transform."""
    import zarr
    group = zarr.open(store, mode="r")["images"]
    key = next(k for k in group.keys() if k.endswith("_z3"))
    node = group[key]
    names = [c.get("label") for c in node.attrs["omero"]["channels"]]
    T = np.loadtxt(transform_path)                     # mosaic pixel = T @ (um, 1)
    level = 3
    arr = node[str(level)]
    down = node["0"].shape[-1] / arr.shape[-1]
    level_um = down / T[0, 0]
    b = max(1, int((res / 2) / level_um))
    H, W, out_to_um, extent = output_grid(frame, res)
    A = np.diag([1 / (down * b), 1 / (down * b), 1]) @ T @ out_to_um
    planes, used, clips = [], [], []
    for _, name, colour in spec["channels"]:
        if name not in names:
            continue
        data = block_mean(np.asarray(arr[names.index(name)]), b)
        planes.append(resample(data, A, (H, W), res / (level_um * b), cval=0.0))
        used.append((name, colour))
    cover = np.zeros((H, W), bool)
    for p in planes:
        cover |= p > 0
    info = dict(pixel_um=res, mosaic_level=level, level_pixel_um=float(level_um), block=b, channels_found=names,
                channels_drawn=[u[0] for u in used])
    spec_channels = [(None, n, c) for n, c in used]
    return np.stack(planes), cover, extent, info, spec_channels


def registration_check(nuclear, extent, x, y, rng):
    """Mean nuclear signal (fluorescence) or H&E darkness at the cell centroids, over its mean
    at random positions of the same frame: above 1 when cells sit on nuclei."""
    if nuclear is None:
        return None
    H, W = nuclear.shape
    x0, x1, y0, y1 = extent
    cols = ((x - x0) / (x1 - x0) * W).astype(int)
    rows = ((y - y0) / (y1 - y0) * H).astype(int)
    ok = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
    at_cells = float(np.mean(nuclear[rows[ok], cols[ok]]))
    rr, cc = rng.integers(0, H, 200000), rng.integers(0, W, 200000)
    at_random = float(np.mean(nuclear[rr, cc]))
    return dict(at_cells=at_cells, at_random=at_random, ratio=at_cells / at_random if at_random > 0 else None)


def prepare(args):
    t0 = time.time()
    run = args.run
    spec = SLIDE_INPUTS[run]
    platform = dn.platform_of(run)
    store = os.path.join(args.data_root, spec["store"])
    obs = read_obs(store)
    out = os.path.join(args.cache, run)
    x = pd.to_numeric(obs["x_global_um"]).values.astype(float)
    y = pd.to_numeric(obs["y_global_um"]).values.astype(float)
    r = cell_radius(obs, platform)
    if args.image_only:
        # cells and annotations from the cache that prepare wrote for the same store
        cells = pd.read_parquet(os.path.join(out, "cells.parquet"))
        if len(cells) != len(obs) or not np.allclose(cells["x_um"].values, x):
            raise RuntimeError("the cached cells do not match the store")
    else:
        labels = join_annotation(obs, spec, args.data_root, args.pipeline_utils)
        cells = pd.DataFrame({"x_um": x, "y_um": y, "r_um": r, "label": labels,
                              "fov": pd.to_numeric(obs["fov"]).values.astype(int)})
    frame = cell_frame(x, y)
    image = spec["image"]
    channels = [list(c[1:]) for c in image.get("channels", [])]
    planes = cover = None
    if image["kind"] == "cosmx_fluorescence":
        planes, cover, extent, info = build_cosmx(store, obs, image, frame)
        registered = True
    elif image["kind"] == "cosmx_composite":
        rgba, extent, info, nuclear = build_cosmx(store, obs, image, frame)
        registered = True
    elif image["kind"] == "xenium_he":
        rgba, extent, info, nuclear = build_xenium_he(os.path.join(args.data_root, image["path"]),
                                                      os.path.join(args.data_root, image["alignment"]), frame)
        registered = True
    elif image["kind"] == "czi_he":
        rgba, extent, info, nuclear = build_czi_he(os.path.join(args.data_root, image["path"]))
        registered = False
    elif image["kind"] == "merscope_fluorescence":
        planes, cover, extent, info, used = build_merscope(store, os.path.join(args.data_root, image["transform"]),
                                                           image, frame)
        channels = [list(c[1:]) for c in used]
        registered = True
    else:
        raise ValueError(image["kind"])
    if planes is not None:
        rgba, nuclear, info["clip_values"], _ = render_fluorescence(planes, cover, [c[1] for c in channels],
                                                                     gamma=1.0)
    check = registration_check(nuclear, extent, x, y, np.random.default_rng(0)) if registered else None
    os.makedirs(out, exist_ok=True)
    if not args.image_only:
        cells.to_parquet(os.path.join(out, "cells.parquet"), index=False)
    arrays = dict(rgba=(np.clip(rgba, 0, 1) * 255).round().astype(np.uint8), extent=np.array(extent, float))
    if planes is not None:
        arrays.update(planes=np.asarray(planes, np.float32), cover=cover)
    np.savez_compressed(os.path.join(out, "image.npz"), **arrays)
    counts = cells["label"].fillna(NOT_ANNOTATED).value_counts()
    meta = dict(run=run, name=dn.slide_name(run), platform=platform, store=spec["store"],
                annotation=spec["annotation"], annotation_source=spec["source"],
                alignment=spec.get("alignment"), image=dict(image, channels=channels), image_info=info,
                image_extent_um=extent, cell_frame_um=frame, registered=registered,
                registration_check=check, n_cells=int(len(cells)),
                n_annotated=int(cells["label"].notna().sum()), counts={k: int(v) for k, v in counts.items()},
                radius_um_median=float(np.nanmedian(r)), seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "slide.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: meta[k] for k in ("run", "n_cells", "n_annotated", "registration_check", "seconds")}))


# ======================================================================================
# draw
# ======================================================================================
MM = 1 / 25.4
PT_PER_MM = 72 / 25.4
NOT_ANNOTATED_COLOUR = "#D9D9D9"
DISC_SCALE = 2.0       # disc radius over the radius of a circle with the area of the cell
# Colours of the published annotation classes (same name, same colour on every page); the
# pathologist regions take theirs from display_names.REGION_COLOURS.
NAMED_COLOURS = {
    # CosMx liver: zones from portal to central vein, and the cancer slide
    "Zone_1a/PV": "#440154", "Zone_1b": "#414487", "Zone_2a": "#2A788E", "Zone_2b": "#22A884",
    "Zone_3a": "#7AD151", "Zone_3b/CV": "#E6C800",
    "tumor": "#D62728", "tumor subtype": "#FF7F0E", "interface": "#9467BD", "non-malignant": "#2CA02C",
    # CosMx prefrontal cortex
    "L2_3": "#6BAED6", "L4": "#2171B5", "L6": "#08306B", "Inh.1": "#FDAE6B", "Inh.2": "#F16913",
    "Inh.3": "#A63603", "astro.1": "#74C476", "astro.2": "#238B45", "OPC": "#E377C2",
    "microglia.1": "#9E9AC8", "microglia.2": "#54278F", "oligodendrocyte": "#17BECF",
    "endothelial": "#D62728", "unknown": "#545454",
}
# Numbered niches (BANKSY): colour by number, from the glasbey_dark palette of colorcet.
NUMBERED_COLOURS = ["#d60000", "#8c3bff", "#018700", "#00acc6", "#e6a500", "#ff7ed1", "#6b004f", "#573b00",
                    "#005659", "#15e18c", "#0000dd", "#a17569", "#bcb6ff", "#bf03b8", "#645472", "#790000",
                    "#0774d8", "#729a7c", "#ff7752", "#004b00", "#8e7b01", "#f2007b", "#8eba00", "#a57bb8",
                    "#5901a3", "#e2afaf", "#a03a52", "#a1c8c8", "#9e4b00", "#546744"]

# How a slide is shown, where it differs from its coordinates.
#   rotate_cells  the cell map is turned by 90 degrees counterclockwise (x' = y, y' = -x): the
#                 CosMx colorectal cells are shown in the orientation of the H&E scan, which is
#                 not registered to them.
#   image_crop_um the H&E is cut at this y (um, image frame); below it the scan holds a dark line.
#   cut_gap       the empty band between two groups of FOVs is cut out of image and cells, leaving
#                 CUT_KEEP_UM; a dashed line marks the cut.
#   black_point   fluorescence: the lower end of each channel's scaling is at least the given
#                 percentile of its signal in the imaged area farther than min_dist_um from every
#                 cell (empty camera fields), so that the display exponent keeps those fields black.
COLORECTAL = [f"CosMx-Colon-18k-{n}" for n in ("11", "12", "21", "22", "23", "24")]
DRAW_VIEW = {run: dict(rotate_cells=True) for run in COLORECTAL}
DRAW_VIEW["CosMx-Colon-18k-11"]["image_crop_um"] = 20500.0
DRAW_VIEW["CosMx-NormalPancreas-18k"] = dict(cut_gap=True)
DRAW_VIEW["MERFISH-Brain-1K"] = dict(black_point=dict(min_dist_um=100.0, percentile=95.0))
CUT_KEEP_UM = 150.0

# annotated_only: the cell maps draw only the cells that carry an annotation (keep_annotated).
FIGURES = {
    2: dict(platform="CosMx", folder="supp-figure2", stem="supp_fig2", annotated_only=True),
    3: dict(platform="Xenium", folder="supp-figure3", stem="supp_fig3"),
    4: dict(platform="MERSCOPE", folder="supp-figure4", stem="supp_fig4"),
}
# Page geometry per figure (mm): pairs per row, map box, key width or key below.
LAYOUTS = {
    2: dict(ncols=2, box_w=34.0, box_h=36.0, key="right", key_w=19.0),
    3: dict(ncols=2, box_w=42.0, box_h=40.0, key="below", key_w=0.0),
    4: dict(ncols=1, box_w=72.0, box_h=50.0, key="right", key_w=26.0),
}
PAGE_W = 180.0
MARGIN = 0.8           # left and right page margin (mm)
GAP_MAPS, GAP_KEY, COL_GAP, ROW_GAP = 1.5, 2.0, 5.0, 2.5
HEAD_H, FOOT_H = 3.6, 3.4
BAR_H = 3.6            # space of a scale bar under a map (mm)
FS_NAME, FS_KEY = 7.0, 5.5
KEY_ROW_H, KEY_PATCH = 2.15, 1.6


def label_sort_key(label):
    try:
        return (0, float(label), "")
    except ValueError:
        return (1, 0.0, label.lower())


def grey_label(meta):
    """Key label of the cells without an annotation class."""
    return dn.OUTSIDE_REGIONS if meta["annotation_source"] == "pathologist" else NOT_ANNOTATED


def label_colour(label, source):
    if label in (NOT_ANNOTATED, dn.OUTSIDE_REGIONS):
        return NOT_ANNOTATED_COLOUR
    if source == "pathologist":
        return dn.region_colour(label)
    if label in NAMED_COLOURS:
        return NAMED_COLOURS[label]
    try:
        return NUMBERED_COLOURS[int(float(label)) % len(NUMBERED_COLOURS)]
    except ValueError:
        raise KeyError(f"no colour for annotation class {label!r}")


def cut_empty_band(cells, rgba, extent, keep):
    """Remove the widest band of y without cells, leaving keep um; rows of the image are removed
    in whole pixels and the cells above the band move by the same distance."""
    ys = np.sort(cells["y_um"].values)
    i = int(np.argmax(np.diff(ys)))
    lo, hi = ys[i], ys[i + 1]
    a, b = lo + keep / 2, hi - keep / 2
    x0, x1, y0, y1 = extent
    res = (y1 - y0) / rgba.shape[0]
    r0, r1 = int(math.ceil((a - y0) / res)), int(math.floor((b - y0) / res))
    shift = (r1 - r0) * res
    rgba = np.concatenate([rgba[:r0], rgba[r1:]], axis=0)
    cells = cells.copy()
    above = cells["y_um"].values > (lo + hi) / 2
    cells.loc[above, "y_um"] = cells.loc[above, "y_um"].values - shift
    line_y = y0 + r0 * res
    return cells, rgba, [x0, x1, y0, y1 - shift], dict(empty_um=[float(lo), float(hi)], removed_um=float(shift),
                                                        line_y_um=float(line_y))


def load_slide(cache, run):
    folder = os.path.join(cache, run)
    meta = json.load(open(os.path.join(folder, "slide.json")))
    cells = pd.read_parquet(os.path.join(folder, "cells.parquet"))
    view = DRAW_VIEW.get(run, {})
    with np.load(os.path.join(folder, "image.npz")) as z:
        rgba, extent = z["rgba"], z["extent"].tolist()
        if "planes" in z.files:
            colours = [c[1] for c in meta["image"]["channels"]]
            black = None
            if view.get("black_point"):
                bp = view["black_point"]
                black, share = empty_field_level(z["planes"], z["cover"], extent, cells, bp["min_dist_um"],
                                                 bp["percentile"])
                meta["black_point"] = dict(bp, levels=black, share_of_imaged_area=share)
            rgba, _, clips, gamma = render_fluorescence(z["planes"], z["cover"], colours, black=black)
            rgba = (np.clip(rgba, 0, 1) * 255).round().astype(np.uint8)
            meta["image_info"]["clip_values"] = clips
            meta["display_gamma"] = gamma
    meta["view"] = {}
    if view.get("image_crop_um") is not None:
        y_cut = view["image_crop_um"]
        res = (extent[3] - extent[2]) / rgba.shape[0]
        rows = int((y_cut - extent[2]) / res)
        rgba = rgba[:rows]
        extent = [extent[0], extent[1], extent[2], extent[2] + rows * res]
        meta["view"]["image_crop_y_um"] = extent[3]
    if view.get("rotate_cells"):
        x, y = cells["x_um"].values.copy(), cells["y_um"].values.copy()
        cells = cells.assign(x_um=y, y_um=-x)
        meta["view"]["cells"] = "rotated 90 degrees counterclockwise"
    if view.get("cut_gap"):
        cells, rgba, extent, cut = cut_empty_band(cells, rgba, extent, CUT_KEEP_UM)
        meta["view"]["cut"] = cut
    if meta["view"]:
        meta["cell_frame_um"] = cell_frame(cells["x_um"].values, cells["y_um"].values)
    meta["image_extent_um"] = extent
    return dict(meta=meta, rgba=rgba, extent=extent, cells=cells)


def keep_annotated(slide):
    """Restrict the cell map of a slide to the cells that carry an annotation. The cells are put
    in the random drawing order of the whole slide (seed 0) before the others are removed, so the
    drawn cells keep the order they have when every cell is drawn. The cell map takes the frame of
    the drawn cells (map_frame_um); a map that shares the frame of its image keeps that frame when
    the drawn cells span it to within FRAME_MARGIN of its longer side."""
    meta, cells = slide["meta"], slide["cells"]
    ordered = cells.iloc[np.random.default_rng(0).permutation(len(cells))]
    keep = ordered["label"].notna().values
    slide["cells"] = ordered[keep]
    meta["cells_in_draw_order"] = True
    meta["n_drawn"], meta["n_not_drawn"] = int(keep.sum()), int((~keep).sum())
    full = meta["cell_frame_um"]
    frame = cell_frame(slide["cells"]["x_um"].values, slide["cells"]["y_um"].values)
    tol = FRAME_MARGIN * max(full[1] - full[0], full[3] - full[2])
    if meta["registered"] and max(abs(a - b) for a, b in zip(frame, full)) <= tol:
        frame = full
    if frame != full:
        meta["map_frame_um"] = frame
    return slide


def fit_maps_to_rows(slides, layout, cell_w, ncols):
    """Height of the box of every cell map with a frame of its own that keep_annotated changed
    (map_box_h). First each such map is limited to the larger of the height of its image and the
    height that the map of all cells had, so that no row of the page grows; then it grows up to the
    height of its row, less the space of its scale bar, and up to the height of the box."""
    def changed(s):
        return "map_frame_um" in s["meta"] and not s["meta"]["registered"]

    for s in slides:
        if changed(s):
            g = pair_geometry(s, layout, cell_w)
            fr = s["meta"]["cell_frame_um"]
            h_all = fit(fr[1] - fr[0], fr[3] - fr[2], g["box_w"], layout["box_h"])[2]
            s["meta"]["map_box_h"] = max(g["left"]["h"], h_all)
    for i in range(0, len(slides), ncols):
        row = slides[i:i + ncols]
        height = max(pair_geometry(s, layout, cell_w)["height"] for s in row)
        for s in row:
            if changed(s):
                s["meta"]["map_box_h"] = min(layout["box_h"], height - HEAD_H - BAR_H)


def nice_bar(width_um):
    for length in (5000, 2000, 1000, 500, 200, 100):
        if length <= 0.3 * width_um:
            return length
    return 50


def bar_label(length):
    return f"{length // 1000:g} mm" if length >= 1000 else f"{length:g} µm"


def classes_of(slide):
    labels = slide["cells"]["label"].dropna().unique().tolist()
    labels = sorted(labels, key=label_sort_key)
    if slide["cells"]["label"].isna().any():
        labels.append(grey_label(slide["meta"]))
    return labels


_FONT_CACHE = {}


def text_mm(text, size=None, bold=False):
    """Width (mm) of a text line at the given size, from the glyph outlines of the font in use."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    size = size or FS_KEY
    key = (text, size, bold)
    if key not in _FONT_CACHE:
        prop = FontProperties(family="sans-serif", weight="bold" if bold else "normal")
        ext = TextPath((0, 0), text, size=size, prop=prop).get_extents()
        _FONT_CACHE[key] = ext.width / PT_PER_MM
    return _FONT_CACHE[key]


def entry_w(label):
    """Width (mm) of one key entry: patch, gap, text."""
    return KEY_PATCH + 0.6 + text_mm(label)


def line_w(labels, gap=1.6):
    return sum(entry_w(lbl) for lbl in labels) + gap * (len(labels) - 1)


def fit(ext_w, ext_h, box_w, box_h):
    s = min(box_w / ext_w, box_h / ext_h)
    return s, ext_w * s, ext_h * s


def flow(labels, width, gap=1.6):
    """Lines of key entries that fit in width (mm), in order."""
    lines, line, used = [], [], 0.0
    for lbl in labels:
        w = entry_w(lbl)
        if line and used + gap + w > width:
            lines.append(line)
            line, used = [], 0.0
        used += (gap if line else 0.0) + w
        line.append(lbl)
    if line:
        lines.append(line)
    return lines


def pair_geometry(slide, layout, cell_w, key_x=None):
    """Positions (mm, relative to the top left corner of the pair) of every element of a pair.
    key_x places a key on the right at a given distance from the left edge of the pair."""
    meta = slide["meta"]
    frame = meta["cell_frame_um"]
    fw, fh = frame[1] - frame[0], frame[3] - frame[2]
    mframe = meta.get("map_frame_um", frame)
    mw, mh = mframe[1] - mframe[0], mframe[3] - mframe[2]
    own_map_frame = not meta["registered"] or "map_frame_um" in meta
    maps_w = cell_w - (layout["key_w"] + GAP_KEY if layout["key"] == "right" else 0.0)
    box_w = min(layout["box_w"], (maps_w - GAP_MAPS) / 2)
    box_h = layout["box_h"]
    g = dict(top=HEAD_H, box_w=box_w)
    if meta["registered"]:
        s, w, h = fit(fw, fh, box_w, box_h)
        g["left"] = dict(x=0.0, w=w, h=h, s=s, width_um=fw)
    else:
        ex = slide["extent"]
        s, w, h = fit(ex[1] - ex[0], ex[3] - ex[2], box_w, box_h)
        g["left"] = dict(x=0.0, w=w, h=h, s=s, width_um=ex[1] - ex[0])
    rs, rw, rh = fit(mw, mh, box_w, meta.get("map_box_h", box_h))
    g["right"] = dict(x=g["left"]["w"] + GAP_MAPS, w=rw, h=rh, s=rs, width_um=mw)
    # Below the image: the scale bar at its right end and the key of the channels. Channels and
    # bar share one line when they fit in the width of the image; otherwise the bar comes first,
    # directly under the image, and the channels follow across the width of both maps.
    L = g["left"]
    bar = nice_bar(L["width_um"])
    bar_w = max(bar * L["s"], text_mm(bar_label(bar)))
    channels = [c[0] for c in (meta["image"].get("channels") or [])]
    labels = classes_of(slide)
    col_w = max(entry_w(lbl) for lbl in labels) + 1.8
    if layout["key"] == "right":
        avail_h = box_h + FOOT_H
        rows = max(1, int(avail_h // KEY_ROW_H))
        ncol = int(math.ceil(len(labels) / rows))
        rows = int(math.ceil(len(labels) / ncol))
    y = g["top"] + L["h"] + 0.6
    g["channel_lines"] = []
    g["bar"] = dict(y=y, length=bar)
    if channels and line_w(channels) + 2.0 + bar_w <= L["w"]:
        g["channel_lines"].append(dict(y=y, labels=channels))
        y += max(KEY_ROW_H, 3.0)
    else:
        y += 3.0
        width = g["right"]["x"] + g["right"]["w"]
        if layout["key"] == "right" and y >= g["top"] + rows * KEY_ROW_H:
            width = cell_w
        for line in flow(channels, width) if channels else []:
            g["channel_lines"].append(dict(y=y, labels=line))
            y += KEY_ROW_H
    foot_left = y
    foot_right = g["top"] + g["right"]["h"]
    if own_map_frame:
        g["bar_right"] = dict(y=foot_right + 0.6, length=nice_bar(mw))
        foot_right += BAR_H
    # key of the annotation classes
    if layout["key"] == "right":
        kx = key_x if key_x is not None else g["right"]["x"] + g["right"]["w"] + GAP_KEY
        g["key"] = dict(x=kx, y=g["top"], ncol=ncol, rows=rows, col_w=col_w, labels=labels)
        bottom = max(foot_left, foot_right, g["top"] + rows * KEY_ROW_H)
        g["key_overflow"] = kx + ncol * col_w - 1.8 - cell_w
    else:
        ncol = max(1, int((cell_w + 1.8) // col_w))
        rows = int(math.ceil(len(labels) / ncol))
        ncol = int(math.ceil(len(labels) / rows))
        ky = max(foot_left, foot_right) + 0.4
        g["key"] = dict(x=0.0, y=ky, ncol=ncol, rows=rows, col_w=col_w, labels=labels)
        bottom = ky + rows * KEY_ROW_H
        g["key_overflow"] = ncol * col_w - 1.8 - cell_w
    g["height"] = bottom
    return g


class Page:
    """A figure whose drawing coordinates are millimetres from the top left corner."""

    def __init__(self, width, height):
        import matplotlib.pyplot as plt
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width * MM, height * MM), facecolor="white")
        self.ov = self.fig.add_axes([0, 0, 1, 1], zorder=10)
        self.ov.set_xlim(0, width)
        self.ov.set_ylim(height, 0)
        self.ov.axis("off")
        self.ov.patch.set_alpha(0)

    def axes(self, x, y, w, h):
        ax = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])
        ax.axis("off")
        return ax


def draw_map_image(page, slide, limits, x, y, w, h):
    ax = page.axes(x, y, w, h)
    x0, x1, y0, y1 = slide["extent"]
    ax.imshow(slide["rgba"], extent=(x0, x1, y1, y0), origin="upper", interpolation="antialiased")
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[3], limits[2])
    return ax


def draw_map_cells(page, slide, frame, x, y, w, h, colours):
    ax = page.axes(x, y, w, h)
    cells = slide["cells"]
    if slide["meta"].get("cells_in_draw_order"):
        c = cells
    else:
        c = cells.iloc[np.random.default_rng(0).permutation(len(cells))]
    pt_per_um = w * PT_PER_MM / (frame[1] - frame[0])
    size = (2 * DISC_SCALE * c["r_um"].fillna(c["r_um"].median()).values * pt_per_um) ** 2
    col = c["label"].fillna(grey_label(slide["meta"])).map(colours).values
    ax.scatter(c["x_um"].values, c["y_um"].values, s=size, c=col, marker="o", linewidths=0, rasterized=True)
    ax.set_xlim(frame[0], frame[1])
    ax.set_ylim(frame[3], frame[2])
    return ax


def draw_cut(ax, frame, y_um):
    ax.plot([frame[0], frame[1]], [y_um, y_um], color="#7F7F7F", lw=0.5, ls=(0, (3, 2)), zorder=5)


def draw_scale_bar(page, x_right, y, length_um, mm_per_um):
    L = length_um * mm_per_um
    page.ov.plot([x_right - L, x_right], [y + 0.5, y + 0.5], color="black", lw=1.0, solid_capstyle="butt")
    page.ov.text(x_right - L / 2, y + 0.95, bar_label(length_um), ha="center", va="top", fontsize=FS_KEY)


def draw_entry(page, x, y, label, colour, outline=False):
    from matplotlib.patches import Rectangle
    page.ov.add_patch(Rectangle((x, y + 0.25), KEY_PATCH, KEY_PATCH, facecolor=colour,
                                edgecolor="#4D4D4D" if outline else "none", lw=0.3 if outline else 0))
    page.ov.text(x + KEY_PATCH + 0.6, y + 0.25 + KEY_PATCH / 2, label, ha="left", va="center_baseline",
                 fontsize=FS_KEY)


def draw_pair(page, slide, x, y, layout, cell_w, colours, key_x=None):
    """Draw one pair with its top left corner at (x, y) mm; returns its geometry."""
    meta = slide["meta"]
    g = pair_geometry(slide, layout, cell_w, key_x)
    page.ov.text(x, y, meta["name"], ha="left", va="top", fontsize=FS_NAME, fontweight="bold")
    top = y + g["top"]
    frame = meta["cell_frame_um"]
    mframe = meta.get("map_frame_um", frame)
    L, R = g["left"], g["right"]
    limits = frame if meta["registered"] else slide["extent"]
    ax_img = draw_map_image(page, slide, limits, x + L["x"], top, L["w"], L["h"])
    ax_cells = draw_map_cells(page, slide, mframe, x + R["x"], top, R["w"], R["h"], colours)
    if "cut" in meta["view"]:
        for ax, fr in ((ax_img, frame), (ax_cells, mframe)):
            draw_cut(ax, fr, meta["view"]["cut"]["line_y_um"])
    chan = dict((n, c) for n, c in (meta["image"].get("channels") or []))
    for line in g["channel_lines"]:
        xx = x
        for lbl in line["labels"]:
            draw_entry(page, xx, y + line["y"], lbl, chan[lbl], outline=True)
            xx += entry_w(lbl) + 1.6
    draw_scale_bar(page, x + L["x"] + L["w"], y + g["bar"]["y"], g["bar"]["length"], L["s"])
    if "bar_right" in g:
        draw_scale_bar(page, x + R["x"] + R["w"], y + g["bar_right"]["y"], g["bar_right"]["length"], R["s"])
    k = g["key"]
    for i, lbl in enumerate(k["labels"]):
        c, r = i // k["rows"], i % k["rows"]
        draw_entry(page, x + k["x"] + c * k["col_w"], y + k["y"] + r * KEY_ROW_H, lbl, colours[lbl])
    if g["key_overflow"] > 0.05:
        print(f"WARNING: the key of {meta['name']} is {g['key_overflow']:.1f} mm wider than its pair")
    return g


def figure_colours(slides):
    colours = {}
    for s in slides:
        for lbl in classes_of(s):
            colours[lbl] = label_colour(lbl, s["meta"]["annotation_source"])
    return colours


def save(fig, stem, save_svg, dpi_vector, dpi_png):
    save_svg(fig, stem + ".svg", format="svg", dpi=dpi_vector, facecolor="white")
    fig.savefig(stem + ".pdf", format="pdf", dpi=dpi_vector, facecolor="white")
    fig.savefig(stem + ".png", format="png", dpi=dpi_png, facecolor="white")


def draw_figure(number, slides, out_dir, save_svg, dpi_vector, dpi_png, pairs=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]})
    spec, layout = FIGURES[number], LAYOUTS[number]
    folder = os.path.join(out_dir, spec["folder"])
    os.makedirs(folder, exist_ok=True)
    if spec.get("annotated_only"):
        slides = [keep_annotated(s) for s in slides]
    colours = figure_colours(slides)
    ncols = layout["ncols"]
    cell_w = (PAGE_W - 2 * MARGIN - (ncols - 1) * COL_GAP) / ncols
    if spec.get("annotated_only"):
        fit_maps_to_rows(slides, layout, cell_w, ncols)
    # keys on the right start at one x per column, right of the widest pair of maps of the column
    key_x = {}
    for i, s in enumerate(slides):
        g = pair_geometry(s, layout, cell_w)
        col = i % ncols
        key_x[col] = max(key_x.get(col, 0.0), g["right"]["x"] + g["right"]["w"] + GAP_KEY)
    if layout["key"] != "right":
        key_x = {}
    rows = [slides[i:i + ncols] for i in range(0, len(slides), ncols)]
    heights = [max(pair_geometry(s, layout, cell_w, key_x.get(j))["height"] for j, s in enumerate(row))
               for row in rows]
    page_h = sum(heights) + ROW_GAP * (len(rows) - 1) + 1.2
    if page_h > 240.0:
        print(f"WARNING: page {number} is {page_h:.1f} mm high")
    page = Page(PAGE_W, page_h)
    y = 0.3
    for row, hgt in zip(rows, heights):
        for j, s in enumerate(row):
            g = draw_pair(page, s, MARGIN + j * (cell_w + COL_GAP), y, layout, cell_w, colours, key_x.get(j))
            s["meta"]["drawn"] = dict(scale_bar_image_um=g["bar"]["length"],
                                      scale_bar_cells_um=g.get("bar_right", g["bar"])["length"])
        y += hgt + ROW_GAP
    stem = os.path.join(folder, spec["stem"])
    save(page.fig, stem, save_svg, dpi_vector, dpi_png)
    plt.close(page.fig)
    print(f"figure {number}: {stem}.svg/.pdf/.png, {PAGE_W:.0f} x {page_h:.1f} mm")
    if pairs:
        for i, s in enumerate(slides):
            kx = key_x.get(i % ncols)
            hgt = pair_geometry(s, layout, cell_w, kx)["height"]
            p = Page(cell_w + 2 * MARGIN, hgt + 0.6)
            draw_pair(p, s, MARGIN, 0.3, layout, cell_w, colours, kx)
            save(p.fig, os.path.join(folder, f"{s['meta']['name']}-paired"), save_svg, dpi_vector, dpi_png)
            plt.close(p.fig)
        print(f"single pairs: {cell_w + 2 * MARGIN:.1f} mm wide")
    source_data(number, slides, colours, folder, spec["stem"], annotated_only=spec.get("annotated_only", False))
    return page_h


def source_data(number, slides, colours, folder, stem, annotated_only=False):
    rows, srows = [], []
    for s in slides:
        m = s["meta"]
        grey = grey_label(m)
        drawn = dict(slide_cells_drawn=m["n_drawn"], slide_cells_without_annotation_not_drawn=m["n_not_drawn"]) \
            if annotated_only else {}
        for lbl in classes_of(s):
            rows.append(dict(slide=m["name"], platform=m["platform"], annotation_source=m["annotation_source"],
                             annotation_class=lbl, colour=colours[lbl],
                             n_cells=m["counts"][NOT_ANNOTATED if lbl == grey else lbl], **drawn))
        info = m["image_info"]
        frame = m.get("map_frame_um", m["cell_frame_um"])
        view = m.get("view", {})
        cut = view.get("cut")
        counts = dict(n_cells_drawn=m["n_drawn"], n_cells_not_drawn=m["n_not_drawn"],
                      percent_not_drawn=round(100.0 * m["n_not_drawn"] / m["n_cells"], 2)) if annotated_only else {}
        srows.append(dict(
            slide=m["name"], platform=m["platform"], run=m["run"], n_cells=m["n_cells"],
            n_annotated=m["n_annotated"], **counts, annotation_source=m["annotation_source"], image=m["image"]["kind"],
            channels="; ".join(f"{n} {c}" for n, c in m["image"].get("channels") or []),
            display_gamma=m.get("display_gamma", ""),
            black_point=("; ".join(f"{n} {v:.0f}" if v is not None else f"{n} none"
                                   for (n, _), v in zip(m["image"]["channels"], m["black_point"]["levels"]))
                         if m.get("black_point") else ""),
            he_white_point=(" ".join(f"{v:.3f}" for v in info["he_white_point"]) if info.get("he_white_point")
                            else ""),
            registered_to_cells=m["registered"], image_pixel_um=round(info["pixel_um"], 3),
            cell_map_view=view.get("cells", "as in the store"),
            cut_out_um=(f"y {cut['line_y_um']:.1f} + {cut['removed_um']:.1f}" if cut else ""),
            cell_frame_um=" ".join(f"{v:.1f}" for v in frame),
            image_extent_um=" ".join(f"{v:.1f}" for v in m["image_extent_um"]),
            scale_bar_image_um=m["drawn"]["scale_bar_image_um"],
            scale_bar_cells_um=m["drawn"]["scale_bar_cells_um"],
            cell_radius_um_median=round(m["radius_um_median"], 2), disc_scale=DISC_SCALE,
            registration_ratio=(round(m["registration_check"]["ratio"], 3) if m["registration_check"] else ""),
            store=m["store"], annotation_file=os.path.basename(m["annotation"]),
            alignment_file=os.path.basename(m.get("alignment") or "")))
    pd.DataFrame(rows).to_csv(os.path.join(folder, f"{stem}_source_data.csv"), index=False)
    pd.DataFrame(srows).to_csv(os.path.join(folder, f"{stem}_slides.csv"), index=False)


def draw(args):
    save_svg = lambda fig, path, **kw: fig.savefig(path, **kw)  # noqa: E731
    if args.svg_text:
        spec = importlib.util.spec_from_file_location("svg_text", args.svg_text)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        save_svg = module.save_figure
    captions = json.load(open(args.captions)) if args.captions else {}
    for number in args.figure:
        platform = FIGURES[number]["platform"]
        runs = [r for r in dn.RUNS if dn.platform_of(r) == platform]
        slides = [load_slide(args.cache, r) for r in runs]
        draw_figure(number, slides, args.out, save_svg, args.dpi, args.dpi_png, pairs=not args.no_pairs)
        text = captions.get(str(number))
        if text:
            with open(os.path.join(args.out, FIGURES[number]["folder"], f"{FIGURES[number]['stem']}_caption.txt"),
                      "w") as fh:
                fh.write(text.rstrip() + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("prepare", help="cache the cells and the image of one slide")
    p.add_argument("--run", required=True, choices=list(SLIDE_INPUTS))
    p.add_argument("--cache", required=True)
    p.add_argument("--data-root", default=os.environ.get("BISTRO_DATA_ROOT"), required=False)
    p.add_argument("--pipeline-utils", default=os.environ.get("BISTRO_PIPELINE_UTILS"),
                   help="utils/ folder of the BISTRO code that ran the cohort (data_loader.py)")
    p.add_argument("--image-only", action="store_true",
                   help="rebuild the image only; the cells and annotations are read from the cache")
    d = sub.add_parser("draw", help="draw the pages and the single pairs from the cache")
    d.add_argument("--cache", required=True)
    d.add_argument("--out", required=True, help="figures folder (supp-figure2/ ... are created inside)")
    d.add_argument("--figure", type=int, nargs="+", default=[2, 3, 4], choices=[2, 3, 4])
    d.add_argument("--captions", default=None, help="JSON {\"2\": text, \"3\": text, \"4\": text}")
    d.add_argument("--svg-text", default=None, help="svg_text.py: its save_figure writes the SVG text attributes")
    d.add_argument("--dpi", type=int, default=450, help="resolution of the raster layers of the SVG and PDF")
    d.add_argument("--dpi-png", type=int, default=300)
    d.add_argument("--no-pairs", action="store_true", help="draw the pages only")
    args = ap.parse_args()
    if args.step == "prepare":
        if not args.data_root or not (args.pipeline_utils or args.image_only):
            ap.error("prepare needs --data-root and --pipeline-utils (or BISTRO_DATA_ROOT, BISTRO_PIPELINE_UTILS)")
        prepare(args)
    else:
        draw(args)


if __name__ == "__main__":
    main()
