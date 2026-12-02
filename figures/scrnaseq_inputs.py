"""Read statistics from a complete human scRNA-seq comparison cohort."""
from pathlib import Path
import pandas as pd


def validate_scrnaseq_inputs(directory):
    directory = Path(directory)
    cohort = pd.read_csv(directory / "cohort.csv")
    retained = cohort.loc[cohort.status == "included"]
    if retained.empty or not retained.organism.eq("Homo sapiens").all():
        raise ValueError("The comparison must contain human datasets.")
    if retained.dataset.str.contains("mouse", case=False).any():
        raise ValueError("Mouse datasets are not part of the comparison.")
    expected = {
        f"{name}_{suffix}.csv"
        for name in retained.dataset
        for suffix in ("counts_stats", "logcounts_stats")
    }
    actual = {p.name for p in directory.glob("*_stats.csv")}
    if expected != actual:
        raise ValueError("Statistics files do not match the comparison cohort table.")
    return retained


def load_scrnaseq_statistics(directory, assay="counts"):
    cohort = validate_scrnaseq_inputs(directory)
    frames = []
    for name in cohort.dataset:
        table = pd.read_csv(Path(directory) / f"{name}_{assay}_stats.csv", index_col=0)
        table["gene"] = table.index
        table["dataset"] = name
        frames.append(table)
    return pd.concat(frames, ignore_index=True)
