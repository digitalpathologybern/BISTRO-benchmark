#!/usr/bin/env python
"""Per-FOV transcript assignment fraction: transcripts with a cell identifier over transcripts detected.

    python assignment_fraction.py --run <run> --configs <sample_configs> --out <folder> [--root <cohort root>]

  Xenium            outs/transcripts.parquet, gene transcripts at the vendor's default quality threshold
                    (qv >= 20); the FOV of a transcript is its vendor tile (fov_name) on the slides exported
                    with tile labels and, on the two slides without them, the pseudo-FOV of the grid the
                    pipeline used for the cells (tile size read from norm/fov_info.json of the run).
  CosMx pancreas    Pancreas_tx_file.csv per fov; the vendor's per-FOV unassignedTranscripts is written
                    beside it as the check.
  CosMx colorectal  1 - unassignedTranscripts, the vendor's per-FOV value (source = vendor).
  CosMx liver pair, the vendor's target-call table of each FOV (columns fov, target, CellId; a transcript
  CosMx cortex      outside every cell has CellId 0). The FOV numbering is compared with the run's: the
                    assigned transcripts of a FOV against the total counts of the run's cells of that FOV.
  other slides      no transcript-level file: one row per FOV with NaN, never 0.

Writes <out>/<run>_assignment.csv (run, fov, n_transcripts, n_assigned, assigned_fraction, source and, where
the vendor value exists, vendor_assigned_fraction) and <out>/<run>_assignment_check.json.
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

XENIUM_CONTROL_PREFIXES = ("NegControlProbe_", "NegControlCodeword_", "BLANK_", "UnassignedCodeword_",
                           "DeprecatedCodeword_", "Intergenic_Region_", "antisense_", "Genomic")
COSMX_CONTROL_PREFIXES = ("Neg", "SystemControl", "FalseCode")
QV_MIN = 20.0


def as_str(s):
    if s.dtype == object and len(s) and isinstance(s.iloc[0], bytes):
        return s.str.decode("utf-8")
    return s.astype(str)


def xenium(run, check):
    import pyarrow.parquet as pq
    path = os.path.join(run.src(run.source["outs"]), "transcripts.parquet")
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    has_tile = "fov_name" in names
    has_is_gene = "is_gene" in names
    head = list(pd.read_csv(run.metadata_csv, nrows=0).columns)
    if has_tile:
        m = pd.read_csv(run.metadata_csv, usecols=["fov", "fov_name"])
        pairs = m.drop_duplicates()
        if pairs["fov_name"].duplicated().any() or pairs["fov"].duplicated().any():
            raise SystemExit("fov and fov_name are not one to one in the metadata")
        tile_to_fov = dict(zip(pairs["fov_name"].astype(str), pairs["fov"]))
        source = "transcript table, vendor tile"
    else:
        tile = run.fov_info.get("fov_tile_size_um")
        if not tile:
            raise SystemExit("no fov_name in the transcript table and no tile size in fov_info.json")
        m = pd.read_csv(run.metadata_csv, usecols=["fov", "x_local_um", "y_local_um"])
        m["bx"] = np.floor(m["x_local_um"] / tile[0]).astype(int)
        m["by"] = np.floor(m["y_local_um"] / tile[1]).astype(int)
        pairs = m[["fov", "bx", "by"]].drop_duplicates()
        if pairs["fov"].duplicated().any() or pairs[["bx", "by"]].duplicated().any():
            raise SystemExit("the pseudo-FOV grid does not reproduce the pipeline's fov column")
        tile_to_fov = {(int(a) + 1000) * 100000 + int(b) + 1000: f
                       for f, a, b in pairs.itertuples(index=False)}
        source = f"transcript table, pseudo-FOV grid {tile[0]} by {tile[1]} um"
        check["tile_size_um"] = tile
    cols = ["cell_id", "feature_name", "qv"] + (["fov_name"] if has_tile else ["x_location", "y_location"]) \
        + (["is_gene"] if has_is_gene else [])
    total, assigned = {}, {}
    n_rows = n_gene = n_q = n_notile = 0
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        n_rows += len(df)
        if has_is_gene:
            gene = df["is_gene"].to_numpy(bool)
        else:
            gene = ~as_str(df["feature_name"]).str.startswith(XENIUM_CONTROL_PREFIXES).to_numpy()
        n_gene += int(gene.sum())
        keep = gene & (df["qv"].to_numpy(float) >= QV_MIN)
        n_q += int(keep.sum())
        df = df[keep]
        cid = df["cell_id"]
        if pd.api.types.is_numeric_dtype(cid):
            has_cell = (cid.to_numpy() > 0)
        else:
            has_cell = (as_str(cid) != "UNASSIGNED").to_numpy()
        if has_tile:
            key = as_str(df["fov_name"]).to_numpy()
        else:
            bx = np.floor(df["x_location"].to_numpy(float) / tile[0]).astype(int)
            by = np.floor(df["y_location"].to_numpy(float) / tile[1]).astype(int)
            key = (bx + 1000) * 100000 + by + 1000
        g = pd.DataFrame({"key": key, "a": has_cell}).groupby("key")["a"].agg(["size", "sum"])
        for k, (n, a) in zip(g.index, g.to_numpy()):
            total[k] = total.get(k, 0) + int(n)
            assigned[k] = assigned.get(k, 0) + int(a)
    rows = []
    for k, n in total.items():
        if k in tile_to_fov:
            rows.append((tile_to_fov[k], n, assigned[k]))
        else:
            n_notile += n
    out = pd.DataFrame(rows, columns=["fov", "n_transcripts", "n_assigned"])
    check.update(transcripts=path, n_rows=n_rows, n_gene_rows=n_gene, n_gene_rows_qv20=n_q,
                 gene_rule="is_gene column" if has_is_gene else f"feature_name not starting with {XENIUM_CONTROL_PREFIXES}",
                 qv_min=QV_MIN, n_transcripts_in_tiles_without_cells=n_notile,
                 n_fov_run=int(m["fov"].nunique()), n_fov_with_transcripts=int(len(out)))
    out["source"] = source
    return out


def cosmx_tx(run, check):
    path = run.src(run.source["tx"])
    total, assigned, total_all, assigned_all = {}, {}, {}, {}
    n_rows = 0
    for chunk in pd.read_csv(path, usecols=["fov", "cell_ID", "target"], chunksize=5_000_000):
        n_rows += len(chunk)
        gene = ~chunk["target"].astype(str).str.startswith(COSMX_CONTROL_PREFIXES).to_numpy()
        has_cell = chunk["cell_ID"].to_numpy() > 0
        for mask, tot, ass in ((gene, total, assigned), (np.ones(len(chunk), bool), total_all, assigned_all)):
            g = pd.DataFrame({"fov": chunk["fov"].to_numpy()[mask], "a": has_cell[mask]}).groupby("fov")["a"].agg(["size", "sum"])
            for k, (n, a) in zip(g.index, g.to_numpy()):
                tot[k] = tot.get(k, 0) + int(n)
                ass[k] = ass.get(k, 0) + int(a)
    out = pd.DataFrame({"fov": list(total), "n_transcripts": list(total.values()),
                        "n_assigned": [assigned[k] for k in total],
                        "n_transcripts_all_targets": [total_all[k] for k in total],
                        "n_assigned_all_targets": [assigned_all[k] for k in total]})
    check.update(transcripts=path, n_rows=n_rows,
                 gene_rule=f"target not starting with {COSMX_CONTROL_PREFIXES}")
    out["source"] = "transcript table"
    return out


def cosmx_fov_tables(run, check):
    from pyarrow import csv as pacsv
    from scipy import stats
    files = run.tx_fov_files()
    if not files:
        raise SystemExit(f"no per-FOV transcript table under {run.slide_folder}")
    opts = pacsv.ConvertOptions(include_columns=["fov", "target", "CellId"])
    rows, n_rows = [], 0
    for i, path in enumerate(files):
        df = pacsv.read_csv(path, convert_options=opts).to_pandas()
        if df.empty:
            continue
        n_rows += len(df)
        fov = df["fov"].unique()
        folder = int(re.search(r"FOV(\d+)$", os.path.basename(os.path.dirname(path))).group(1))
        if len(fov) != 1 or int(fov[0]) != folder:
            raise SystemExit(f"{path}: fov column {fov[:5]} does not match the folder")
        gene = ~df["target"].astype(str).str.startswith(COSMX_CONTROL_PREFIXES).to_numpy()
        has_cell = df["CellId"].to_numpy() > 0
        rows.append((folder, int(gene.sum()), int((gene & has_cell).sum()), len(df), int(has_cell.sum())))
        if i % 50 == 0:
            common.log(f"FOV {folder} ({i + 1}/{len(files)}): {len(df)} transcripts")
    out = pd.DataFrame(rows, columns=["fov", "n_transcripts", "n_assigned", "n_transcripts_all_targets",
                                      "n_assigned_all_targets"])
    if out["fov"].duplicated().any():
        raise SystemExit("more than one transcript table for a FOV")
    m = pd.read_csv(run.metadata_csv, usecols=["fov", "total_counts"])
    j = out.set_index("fov")[["n_assigned"]].join(m.groupby("fov")["total_counts"].sum(), how="inner")
    r = float(stats.pearsonr(j["n_assigned"], j["total_counts"])[0]) if len(j) > 2 else float("nan")
    check.update(transcripts=os.path.join(run.slide_folder, run.source["tx_fov"]), n_files=len(files),
                 n_rows=n_rows, gene_rule=f"target not starting with {COSMX_CONTROL_PREFIXES}",
                 fov_numbering_check={
                     "n_fov_run": int(m["fov"].nunique()), "n_fov_with_table": int(len(j)),
                     "pearson_assigned_vs_run_total_counts": r,
                     "median_run_total_counts_over_assigned": float((j["total_counts"] / j["n_assigned"]).median())})
    if not r >= 0.9:
        raise SystemExit(f"the FOV numbering of the transcript tables does not follow the run's "
                         f"(Pearson {r:.3f} between assigned transcripts and total counts per FOV)")
    out["source"] = "transcript table per FOV"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_common_args(p)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run, _ = common.resolve_run(args)
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{run.run}_assignment.csv")
    common.refuse_overwrite(out_path, args.force)
    t0 = time.time()
    check = {"run": run.run, "platform": run.platform, "root": args.root,
             "metadata_csv": run.metadata_csv, "seed": "none (deterministic)",
             "code_commit": common.git_commit(os.path.dirname(os.path.abspath(__file__)))}
    head = list(pd.read_csv(run.metadata_csv, nrows=0).columns)
    fovs = pd.read_csv(run.metadata_csv, usecols=["fov"])["fov"].drop_duplicates().sort_values()
    vendor = None
    if "unassignedTranscripts" in head:
        v = pd.read_csv(run.metadata_csv, usecols=["fov", "unassignedTranscripts"])
        if (v.groupby("fov")["unassignedTranscripts"].nunique() != 1).any():
            raise SystemExit("unassignedTranscripts is not one value per FOV")
        vendor = 1.0 - v.groupby("fov")["unassignedTranscripts"].first()
    if run.platform == "Xenium":
        out = xenium(run, check)
    elif "tx" in run.source:
        out = cosmx_tx(run, check)
    elif "tx_fov" in run.source:
        out = cosmx_fov_tables(run, check)
    elif vendor is not None:
        out = pd.DataFrame({"fov": vendor.index, "n_transcripts": np.nan, "n_assigned": np.nan,
                            "assigned_fraction": vendor.to_numpy(), "source": "vendor"})
    else:
        out = pd.DataFrame({"fov": fovs.to_numpy(), "n_transcripts": np.nan, "n_assigned": np.nan,
                            "assigned_fraction": np.nan,
                            "source": "none (no transcript-level file located)"})
    if "assigned_fraction" not in out:
        out["assigned_fraction"] = out["n_assigned"] / out["n_transcripts"]
    out = pd.DataFrame({"fov": fovs.to_numpy()}).merge(out, on="fov", how="left")
    if vendor is not None:
        out["vendor_assigned_fraction"] = out["fov"].map(vendor)
        if "n_transcripts_all_targets" in out:
            from scipy import stats
            for name, a in (("genes", out["assigned_fraction"]),
                            ("all_targets", out["n_assigned_all_targets"] / out["n_transcripts_all_targets"])):
                d = (a - out["vendor_assigned_fraction"]).abs()
                check[f"vendor_check_{name}"] = {
                    "pearson": float(stats.pearsonr(a, out["vendor_assigned_fraction"])[0]),
                    "max_abs_difference": float(d.max()), "median_abs_difference": float(d.median())}
    out.insert(0, "run", run.run)
    check.update(n_fov=int(len(out)), n_fov_with_value=int(out["assigned_fraction"].notna().sum()),
                 wall_seconds=round(time.time() - t0, 1), peak_rss_gb=round(common.peak_rss_gb(), 2))
    out.to_csv(out_path, index=False)
    common.write_json(os.path.join(args.out, f"{run.run}_assignment_check.json"), check)
    common.log(str(check))


if __name__ == "__main__":
    main()
