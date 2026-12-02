"""Validate per-dataset outputs and write the comparison cohort table."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def finalize(stats_dir, manifest_path, exclusions_path=None):
    stats_dir = Path(stats_dir)
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    excluded = {}
    if exclusions_path:
        excluded = pd.read_csv(exclusions_path, keep_default_na=False).set_index("dataset")["reason"].to_dict()
    unknown = set(excluded) - set(manifest.dataset)
    if unknown:
        raise ValueError(f"Exclusions are absent from the manifest: {sorted(unknown)}")
    rows = []
    expected_files = set()
    for row in manifest.to_dict("records"):
        name = row["dataset"]
        if row["organism"] != "Homo sapiens" or "mouse" in name:
            raise ValueError(f"Nonhuman dataset in comparison manifest: {name}")
        if name in excluded:
            rows.append({**row, "status": "excluded", "reason": excluded[name]})
            continue
        summary_path = stats_dir / "qc" / f"{name}_summary.csv"
        complete_path = stats_dir / "qc" / f"{name}_complete.rds"
        if not complete_path.exists():
            raise ValueError(f"Missing completion record: {name}")
        summary = pd.read_csv(summary_path).iloc[0].to_dict()
        if summary["status"] != "included":
            rows.append({**row, **summary, "reason": "insufficient_retained_features_or_cells"})
            continue
        if summary["genes_after"] < 1000:
            raise ValueError(f"Invalid retained dataset: {name}")
        if summary["mitochondrial_genes"] < 1 and summary["mitochondrial_annotation"] != "unavailable":
            raise ValueError(f"Missing mitochondrial feature provenance: {name}")
        cells = pd.read_csv(stats_dir / "qc" / f"{name}_cells.csv")
        expected_keep = ~cells["discard"] & (cells["sum"] > 20)
        if len(cells) != summary["cells_before"] or int(cells["retained"].sum()) != summary["cells_after"]:
            raise ValueError(f"Inconsistent retained cell counts: {name}")
        if not expected_keep.equals(cells["retained"]):
            raise ValueError(f"Cell retention does not match quality-control criteria: {name}")
        if int(cells["high_subsets_Mito_percent"].sum()) != summary["mitochondrial_outliers"]:
            raise ValueError(f"Inconsistent mitochondrial outlier count: {name}")
        if summary["mitochondrial_annotation"] == "unavailable" and cells["subsets_Mito_percent"].notna().any():
            raise ValueError(f"Unexpected mitochondrial percentages: {name}")
        pairs = []
        for suffix in ["counts_stats", "logcounts_stats"]:
            filename = f"{name}_{suffix}.csv"
            expected_files.add(filename)
            table = pd.read_csv(stats_dir / filename, index_col=0)
            if len(table) != summary["genes_after"] or not table.index.is_unique:
                raise ValueError(f"Inconsistent gene rows: {filename}")
            if not np.isfinite(table[["mean", "variance"]]).all().all():
                raise ValueError(f"Non-finite expression summaries: {filename}")
            if (table["mean"] <= 0).any() or (table["variance"] < 0).any():
                raise ValueError(f"Invalid expression summaries: {filename}")
            if table["pc1"].notna().sum() < 10:
                raise ValueError(f"Insufficient principal-component loadings: {filename}")
            if suffix == "counts_stats":
                if not np.isfinite(table[["mu_fitted", "overdispersion"]]).all().all():
                    raise ValueError(f"Non-finite negative-binomial estimates: {name}")
                if (table["mu_fitted"] <= 0).any() or (table["overdispersion"] < 0).any():
                    raise ValueError(f"Invalid negative-binomial estimates: {name}")
            pairs.append(table)
        if not pairs[0].index.equals(pairs[1].index):
            raise ValueError(f"Raw and log gene sets differ: {name}")
        rows.append({**row, **summary, "reason": ""})
    actual_files = {p.name for p in stats_dir.glob("*_stats.csv")}
    if actual_files != expected_files:
        raise ValueError(f"Unexpected statistics files: {sorted(actual_files ^ expected_files)}")
    cohort = pd.DataFrame(rows)
    cohort.to_csv(stats_dir / "cohort.csv", index=False)
    print(cohort[["dataset", "status", "genes_after", "cells_after", "mitochondrial_outliers"]].to_string(index=False))
    print(f"Included human datasets: {(cohort.status == 'included').sum()}")
    return cohort


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats-dir", required=True)
    parser.add_argument("--manifest", default=str(Path(__file__).with_name("datasets.csv")))
    parser.add_argument("--exclusions")
    args = parser.parse_args()
    finalize(args.stats_dir, args.manifest, args.exclusions)
