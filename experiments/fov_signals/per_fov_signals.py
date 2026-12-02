#!/usr/bin/env python
"""Per-cell signal frame and per-FOV signal table of one run.

    python per_fov_signals.py --run <run> --configs <sample_configs> --bistro <BISTRO checkout>
                              --intensity <folder> --assignment <folder> --out <folder> [--root <cohort root>]
                              [--batch-effect-root <folder>]
    python per_fov_signals.py --collect --configs <sample_configs> --out <folder> [--batch-effect-root <folder>]

Per run:
  1. the per-cell columns of the pipeline metadata CSV (norm/*_metadata.csv);
  2. the tissue label of every cell, attached with the pipeline's own loader (load_tissue_annotations of
     utils/data_loader.py of the checkout given by --bistro) with the tissueAnnotation, heAlignmentPath and
     pixelSize of the run's config. The loader only reads the obs table, so it is given the obs of
     tables/filtered of the store (index as load_spatialdata sets it), not the whole store; the labels are
     compared with those the pipeline wrote for its 50,000-cell overview (*_cell_overview.csv of the
     batch-effect stage) and the agreement is written to the check file;
  3. the per-cell DAPI mean of cell_intensity.py, joined on the cell key;
  4. <run>_obs_signals.parquet: cell_id, fov, tissue_annotations and the per-cell signals (on MERSCOPE the
     exported cell volume takes the place of the area);
  5. <run>_obs_preqc.parquet: the same for the cells before quality control (tables/table of the store),
     for the negative-probe sensitivity;
  6. <run>_per_fov.csv: fov, fov_rank, n_cells, mean_ls, the mean of each per-cell signal with its standard
     error (sem_<signal>: on Xenium the control-probe means rest on a few counts per FOV), the assignment
     fraction, the tissue composition (tissue_frac__<level>, fractions of the labelled cells) and the
     pre-QC mean of the negative probes. A signal the export does not allow is NaN, never 0.

The files of the batch-effect stage (*_fov_summary.csv for mean_ls, *_cell_overview.csv for the label
comparison) are read from <batch-effect-root>/<run>/ or, without that argument, from
evaluation/batch_effect/ of the run folder. Where the stage has not run yet, mean_ls is NaN and the
label comparison is left out; --collect fills mean_ls once the summary exists.

--collect concatenates the per-run tables of --out into per_fov_signals.csv and
per_fov_tissue_composition.csv (long format), in the order of the run list.
"""
import argparse
import json
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TISSUE = "tissue_annotations"


def is_intensity(col):
    lc = col.lower()
    return (lc.startswith("mean.") or lc.startswith("mean_") or lc.endswith("_raw"))


def signal_name(col):
    """Name of a vendor intensity column as a signal: if_<channel>."""
    lc = col.lower()
    for pre in ("mean.", "mean_"):
        if lc.startswith(pre):
            lc = lc[len(pre):]
    if lc.endswith("_raw"):
        lc = lc[:-4]
    return "if_" + "".join(ch if ch.isalnum() else "_" for ch in lc)


def sem_columns(frame, fovs):
    """Standard error of the per-FOV mean of each per-cell signal (sd / sqrt(n) over the cells of the FOV)."""
    skip = {"cell_id", "fov", TISSUE, "total_counts", "dapi_n_pixels", "vendor_dapi"}
    out = {}
    g = frame.groupby("fov", sort=True)
    for c in frame.columns:
        if c in skip:
            continue
        out[f"sem_{c}"] = g[c].sem().reindex(fovs).to_numpy()
    return out


def store_obs(zarr_path, table):
    """obs of a table of the store, indexed as the pipeline's load_spatialdata indexes it."""
    import zarr
    from anndata.experimental import read_elem
    obs = read_elem(zarr.open(os.path.join(zarr_path, "tables", table), mode="r")["obs"])
    if "EntityID" in obs.columns:
        obs = obs.set_index("EntityID", drop=False)
        obs.index.name = None
    obs.index = obs.index.astype(str)
    return obs


def attach_tissue(obs, run, bistro):
    """Tissue label per cell with the pipeline's loader; returns a Series aligned to obs."""
    import anndata
    utils = os.path.join(bistro, "utils")
    if utils not in sys.path:
        sys.path.insert(0, utils)
    from data_loader import load_tissue_annotations
    stand_in = types.SimpleNamespace(tables={"filtered": anndata.AnnData(obs=obs.copy())})
    cfg = run.config
    load_tissue_annotations(stand_in, cfg["tissueAnnotation"],
                            he_alignment_path=cfg["heAlignmentPath"] or None,
                            pixel_size_um=cfg["pixelSize"])
    out = stand_in.tables["filtered"].obs
    if TISSUE not in out.columns:
        raise SystemExit(f"the loader attached no {TISSUE} column for {run.run}")
    lab = out[TISSUE]
    if lab.index.duplicated().any():
        raise SystemExit("the annotation join duplicated cells")
    lab = lab.reindex(obs.index)
    # as batch_effect.py: a blank label is a missing label
    lab = lab.astype(object).where(lab.astype(str).str.strip() != "", np.nan)
    return lab


def check_against_overview(run, obs, tissue, check, be_root=""):
    """Compare our labels with the pipeline's own on the cells of its 50,000-cell overview."""
    path = run.batch_effect_file("_cell_overview.csv", be_root)
    if path is None:
        check["overview_check"] = "no cell_overview.csv of the batch-effect stage"
        return
    # keep_default_na=False: the label of a cell outside every polygon is the string "None"
    ov = pd.read_csv(path, keep_default_na=False, na_values=[""])
    xy = None
    for xc, yc in (("x_global_um", "y_global_um"), ("x_local_um", "y_local_um")):
        if xc in obs.columns and yc in obs.columns:
            xy = (xc, yc)
            break
    if xy is None or "tissue" not in ov.columns:
        check["overview_check"] = "no coordinates to match on"
        return
    f32 = lambda v: pd.to_numeric(v, errors="coerce").to_numpy(np.float64).astype(np.float32)  # noqa: E731
    mine = pd.DataFrame({"x": f32(obs[xy[0]]), "y": f32(obs[xy[1]]),
                         "fov": obs["fov"].to_numpy(), "mine": tissue.to_numpy()})
    mine = mine.drop_duplicates(["x", "y", "fov"], keep=False)
    ov = ov.assign(x=f32(ov["x"]), y=f32(ov["y"])).drop_duplicates(["x", "y", "fov"], keep=False)
    j = ov.merge(mine, on=["x", "y", "fov"], how="inner")
    a = j["tissue"].astype(object).where(j["tissue"].notna(), "<missing>").astype(str)
    b = j["mine"].astype(object).where(j["mine"].notna(), "<missing>").astype(str)
    check["overview_check"] = {"file": path, "n_overview": int(len(ov)), "n_matched": int(len(j)),
                               "n_equal": int((a == b).sum()),
                               "agreement": float((a == b).mean()) if len(j) else None}


def preqc_fov(pre, meta_fov, run):
    """FOV of the cells before quality control, on the pipeline's FOV definition."""
    fov = pd.Series(meta_fov.reindex(pre.index).to_numpy(), index=pre.index, dtype="float64")
    src = run.fov_info.get("fov_source", "")
    miss = fov.isna()
    how = "run metadata"
    if miss.any():
        if src == "vendor_native" and run.config["fovMap"]:
            fm = pd.read_csv(run.config["fovMap"])
            key = fm["cell_id"].astype(str)
            m = pd.Series(fm["fov"].to_numpy(), index=key)
            cand = pre.index[miss]
            got = m.reindex(cand)
            if got.isna().all():
                got = pd.Series(m.reindex(cand.str.replace(r"_0$", "", regex=True)).to_numpy(), index=cand)
            fov.loc[cand] = got.to_numpy()
            how = "run metadata, then the FOV map of the config"
        elif src == "rasterized":
            tile = run.fov_info["fov_tile_size_um"]
            m = pd.read_csv(run.metadata_csv, usecols=["fov", "x_local_um", "y_local_um"])
            code = lambda x, y: (np.floor(x / tile[0]).astype(int) + 1000) * 100000 + np.floor(y / tile[1]).astype(int) + 1000  # noqa: E731
            bins = pd.Series(m["fov"].to_numpy(), index=code(m["x_local_um"].to_numpy(), m["y_local_um"].to_numpy()))
            bins = bins[~bins.index.duplicated()]
            c = code(pre.loc[miss, "x_local_um"].to_numpy(float), pre.loc[miss, "y_local_um"].to_numpy(float))
            fov.loc[miss] = bins.reindex(c).to_numpy()
            how = "run metadata, then the pseudo-FOV grid of the pipeline"
        elif "fov" in pre.columns:
            own = pd.to_numeric(pre["fov"], errors="coerce")
            both = fov.notna()
            same = bool(np.array_equal(own[both].to_numpy(float), fov[both].to_numpy(float)))
            if not same:
                raise SystemExit("the fov column of the pre-QC table differs from the run's fov")
            known = set(meta_fov.unique())
            fov.loc[miss] = own[miss].where(own[miss].isin(known)).to_numpy()
            how = "run metadata, then the native fov column of the store"
    return fov, how


def per_run(args):
    run, _ = common.resolve_run(args)
    os.makedirs(args.out, exist_ok=True)
    f_obs = os.path.join(args.out, f"{run.run}_obs_signals.parquet")
    f_pre = os.path.join(args.out, f"{run.run}_obs_preqc.parquet")
    f_fov = os.path.join(args.out, f"{run.run}_per_fov.csv")
    f_chk = os.path.join(args.out, f"{run.run}_per_fov_check.json")
    common.refuse_overwrite(f_fov, args.force)
    t0 = time.time()
    check = {"run": run.run, "platform": run.platform, "root": args.root, "config": run.config_path,
             "bistro_checkout": args.bistro, "bistro_commit": common.git_commit(args.bistro),
             "code_commit": common.git_commit(os.path.dirname(os.path.abspath(__file__))),
             "seed": "none (deterministic)", "metadata_csv": run.metadata_csv, "zarr": run.zarr}
    import hashlib
    check["data_loader_md5"] = hashlib.md5(
        open(os.path.join(args.bistro, "utils", "data_loader.py"), "rb").read()).hexdigest()

    # 1. metadata of the run
    head = list(pd.read_csv(run.metadata_csv, nrows=0).columns)
    first = head[0]
    icols = [c for c in head if is_intensity(c)]
    base = ["fov", "total_counts", "total_counts_Negative", "total_counts_System", "area_um2", "volume",
            "x_global_um", "y_global_um", "x_local_um", "y_local_um", "cell_id"]
    use = [first] + [c for c in base + icols if c in head and c != first]
    meta = pd.read_csv(run.metadata_csv, usecols=use, dtype={first: str}, low_memory=False)
    meta.index = meta[first].astype(str)
    meta.index.name = None
    cell_key = (meta["cell_id"] if "cell_id" in meta.columns else meta[first]).astype(str)
    common.log(f"{run.run}: {len(meta)} cells, {meta['fov'].nunique()} FOVs")

    # 2. tissue labels with the pipeline's loader, on the obs of the store
    obs = store_obs(run.zarr, "filtered")
    if not obs.index.equals(meta.index):
        if set(obs.index) != set(meta.index):
            raise SystemExit(f"the store ({len(obs)} cells) and the metadata ({len(meta)} cells) "
                             f"do not hold the same cells")
        obs = obs.reindex(meta.index)
    obs["fov"] = meta["fov"].to_numpy()
    tissue = attach_tissue(obs, run, args.bistro)
    check_against_overview(run, obs, tissue, check, args.batch_effect_root)
    check["tissue_levels"] = {str(k): int(v) for k, v in tissue.value_counts(dropna=True).items()}
    check["n_cells_without_label"] = int(tissue.isna().sum())

    # 3. per-cell DAPI
    ipath = os.path.join(args.intensity, f"{run.run}_cell_intensity.parquet")
    inten = pd.read_parquet(ipath, columns=["cell_id", "dapi_mean", "n_pixels"])
    inten = inten[inten["cell_id"] != ""].drop_duplicates("cell_id").set_index("cell_id")
    dapi = inten["dapi_mean"].reindex(cell_key.to_numpy()).to_numpy()
    npx = inten["n_pixels"].reindex(cell_key.to_numpy()).to_numpy()
    check["intensity_table"] = ipath
    check["n_cells_with_dapi"] = int(np.isfinite(dapi).sum())

    # 4. the per-cell frame
    area_col = "volume" if run.platform == "MERSCOPE" and "volume" in meta.columns else "area_um2"
    frame = pd.DataFrame({"cell_id": cell_key.to_numpy(), "fov": meta["fov"].to_numpy(),
                          TISSUE: tissue.to_numpy(),
                          "total_counts": meta["total_counts"].to_numpy(float),
                          "negative": meta["total_counts_Negative"].to_numpy(float),
                          "system": meta["total_counts_System"].to_numpy(float),
                          "area": meta[area_col].to_numpy(float),
                          "dapi": dapi, "dapi_n_pixels": npx})
    check["area_quantity"] = "cell volume (um3)" if area_col == "volume" else "cell area (um2)"
    vendor_dapi = next((c for c in common.VENDOR_DAPI_COLUMNS if c in meta.columns), None)
    secondary = {}
    for c in icols:
        if c == vendor_dapi:
            frame["vendor_dapi"] = meta[c].to_numpy(float)
        else:
            secondary[signal_name(c)] = c
            frame[signal_name(c)] = meta[c].to_numpy(float)
    check["secondary_channels"] = secondary
    check["vendor_dapi_column"] = vendor_dapi
    frame[TISSUE] = frame[TISSUE].astype("object")
    frame.to_parquet(f_obs + ".tmp", index=False)
    os.replace(f_obs + ".tmp", f_obs)

    # 5. the cells before quality control (negative-probe sensitivity)
    pre = store_obs(run.zarr, "table")
    meta_fov = pd.Series(meta["fov"].to_numpy(), index=meta.index)
    pfov, how = preqc_fov(pre, meta_fov, run)
    pre_in = pre.copy()
    pre_in["fov"] = pfov
    # the label of a cell depends on the cell alone, so the cells of the run keep the label attached
    # above and the loader runs on the removed cells only (on all of them if that subset fails its checks)
    removed = ~pre_in.index.isin(meta.index)
    ptissue = pd.Series(tissue.reindex(pre_in.index).to_numpy(), index=pre_in.index, dtype=object)
    if removed.any():
        try:
            ptissue.loc[removed] = attach_tissue(pre_in.loc[removed], run, args.bistro).to_numpy()
            check["preqc_label_rule"] = "loader on the cells removed by quality control"
        except Exception as exc:
            common.log(f"loader on the removed cells failed ({type(exc).__name__}: {exc}); all cells")
            ptissue = attach_tissue(pre_in, run, args.bistro)
            check["preqc_label_rule"] = "loader on all cells before quality control"
    parea = "volume" if run.platform == "MERSCOPE" and "volume" in pre.columns else "area_um2"
    pframe = pd.DataFrame({"cell_key": pre.index.to_numpy(), "fov": pfov.to_numpy(),
                           TISSUE: ptissue.to_numpy().astype(object),
                           "negative": pd.to_numeric(pre["total_counts_Negative"], errors="coerce").to_numpy(float),
                           "area": pd.to_numeric(pre[parea], errors="coerce").to_numpy(float),
                           "in_run": pre.index.isin(meta.index)})
    pframe.to_parquet(f_pre + ".tmp", index=False)
    os.replace(f_pre + ".tmp", f_pre)
    check["preqc"] = {"n_cells": int(len(pframe)), "n_cells_in_run": int(pframe["in_run"].sum()),
                      "n_removed_by_qc": int((~pframe["in_run"]).sum()),
                      "n_removed_with_fov": int((~pframe["in_run"] & pframe["fov"].notna()).sum()),
                      "n_removed_with_fov_and_label": int((~pframe["in_run"] & pframe["fov"].notna()
                                                           & pframe[TISSUE].notna()).sum()),
                      "fov_rule": how}

    # 6. the per-FOV table
    g = frame.groupby("fov", sort=True)
    tab = pd.DataFrame({"fov": sorted(frame["fov"].unique())})
    tab["fov_rank"] = np.arange(len(tab))
    tab["n_cells"] = g.size().reindex(tab["fov"]).to_numpy()
    # mean_ls is the pipeline's (row sums of the raw matrix of the store); total_counts of the metadata
    # is the quality-control total and can differ from it by the control and filtered features
    tab["mean_ls"] = np.nan
    tab["mean_total_counts"] = g["total_counts"].mean().reindex(tab["fov"]).to_numpy()
    f_sum = run.batch_effect_file("_fov_summary.csv", args.batch_effect_root)
    if f_sum is None:
        check["fov_summary_check"] = "no fov_summary.csv of the batch-effect stage"
    else:
        fsm = pd.read_csv(f_sum).set_index("fov").reindex(tab["fov"])
        tab["mean_ls"] = fsm["mean_ls"].to_numpy(float)
        check["fov_summary_check"] = {
            "file": f_sum,
            "n_cells_equal": bool(np.array_equal(fsm["n_cells"].to_numpy(float),
                                                 tab["n_cells"].to_numpy(float))),
            "mean_ls_minus_mean_total_counts_max_abs": float(np.nanmax(np.abs(
                tab["mean_ls"].to_numpy(float) - tab["mean_total_counts"].to_numpy(float))))}
    per_cell = ["negative", "system", "dapi", "area"] + list(secondary)
    for s in per_cell:
        v = g[s].mean().reindex(tab["fov"]).to_numpy()
        tab[f"mean_{s}"] = v
    for k, v in sem_columns(frame, tab["fov"]).items():
        tab[k] = v
    # signals the export does not allow: NaN, never 0
    if run.platform == "MERSCOPE":
        tab["mean_system"] = np.nan
        tab["sem_system"] = np.nan
    for s in ("negative", "system"):
        if np.nansum(frame[s].to_numpy()) == 0:
            tab[f"mean_{s}"] = np.nan
            tab[f"sem_{s}"] = np.nan
            check[f"{s}_note"] = "no count on the slide: signal not available"
    apath = os.path.join(args.assignment, f"{run.run}_assignment.csv")
    asg = pd.read_csv(apath).set_index("fov")
    tab["assigned_fraction"] = asg["assigned_fraction"].reindex(tab["fov"]).to_numpy()
    tab["assignment_source"] = asg["source"].reindex(tab["fov"]).to_numpy()
    lab = frame.dropna(subset=[TISSUE])
    comp = (lab.groupby(["fov", TISSUE]).size().unstack(fill_value=0))
    comp = comp.div(comp.sum(axis=1), axis=0).reindex(tab["fov"])
    for lev in comp.columns:
        tab[f"tissue_frac__{lev}"] = comp[lev].to_numpy()
    tab["n_cells_labelled"] = lab.groupby("fov").size().reindex(tab["fov"]).fillna(0).to_numpy()
    pg = pframe.dropna(subset=["fov"]).groupby("fov")
    tab["preqc_n_cells"] = pg.size().reindex(tab["fov"]).to_numpy()
    tab["preqc_mean_negative"] = pg["negative"].mean().reindex(tab["fov"]).to_numpy()
    tab.insert(0, "platform", run.platform)
    tab.insert(0, "run", run.run)
    tab.to_csv(f_fov, index=False)
    check.update(n_fov=int(len(tab)), n_tissue_levels=int(comp.shape[1]),
                 per_cell_signals=per_cell, wall_seconds=round(time.time() - t0, 1),
                 peak_rss_gb=round(common.peak_rss_gb(), 2))
    common.write_json(f_chk, check)
    common.log(json.dumps({k: check[k] for k in ("n_fov", "n_tissue_levels", "n_cells_without_label",
                                                 "overview_check", "fov_summary_check", "preqc",
                                                 "wall_seconds", "peak_rss_gb")}, default=str))


def collect(args):
    datasets = common.read_datasets(args.datasets)
    tabs, comps, missing = [], [], []
    for run in datasets["run"]:
        p = os.path.join(args.out, f"{run}_per_fov.csv")
        if not os.path.exists(p):
            missing.append(run)
            continue
        t = pd.read_csv(p)
        if not any(c.startswith("sem_") for c in t.columns):
            frame = pd.read_parquet(os.path.join(args.out, f"{run}_obs_signals.parquet"))
            for k, v in sem_columns(frame, t["fov"]).items():
                t[k] = np.where(t[k.replace("sem_", "mean_")].isna(), np.nan, v) if k.replace("sem_", "mean_") in t else v
        if t["mean_ls"].isna().all():
            f_sum = common.Run(run, args.root, datasets, args.configs).batch_effect_file(
                "_fov_summary.csv", args.batch_effect_root)
            if f_sum is not None:
                t["mean_ls"] = t["fov"].map(pd.read_csv(f_sum).set_index("fov")["mean_ls"]).to_numpy(float)
        tc = [c for c in t.columns if c.startswith("tissue_frac__")]
        long = t.melt(id_vars=["run", "fov"], value_vars=tc, var_name="tissue_level", value_name="fraction")
        long["tissue_level"] = long["tissue_level"].str.replace("tissue_frac__", "", regex=False)
        comps.append(long)
        tabs.append(t.drop(columns=tc))
    if missing:
        common.log(f"runs without a per-FOV table: {missing}")
    allt = pd.concat(tabs, ignore_index=True, sort=False)
    lead = ["run", "platform", "fov", "fov_rank", "n_cells", "mean_ls"]
    allt = allt[lead + [c for c in allt.columns if c not in lead]]
    allt.to_csv(os.path.join(args.out, "per_fov_signals.csv"), index=False)
    pd.concat(comps, ignore_index=True).to_csv(
        os.path.join(args.out, "per_fov_tissue_composition.csv"), index=False)
    common.log(f"per_fov_signals.csv: {len(allt)} FOVs of {len(tabs)} runs")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(p)
    p.add_argument("--bistro", default="", help="BISTRO checkout that provides utils/data_loader.py")
    p.add_argument("--intensity", default="", help="folder of the <run>_cell_intensity.parquet tables")
    p.add_argument("--assignment", default="", help="folder of the <run>_assignment.csv tables")
    p.add_argument("--batch-effect-root", default="",
                   help="folder with <run>/*_fov_summary.csv and *_cell_overview.csv "
                        "(default: evaluation/batch_effect of the run folder)")
    p.add_argument("--collect", action="store_true", help="concatenate the per-run tables of --out")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.collect:
        collect(args)
    else:
        if not (args.bistro and args.intensity and args.assignment):
            raise SystemExit("--bistro, --intensity and --assignment are required per run")
        per_run(args)


if __name__ == "__main__":
    main()
