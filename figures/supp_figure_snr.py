#!/usr/bin/env python
"""
Supplementary Figure 1: mean signal-to-noise ratio (SNR) per cell before and after
quality control (QC), one panel per slide, for the 21 benchmark slides.

The computation is that of figure_supplementary.ipynb (cell "Supplementary 1"):

  * the store of a slide is the zarrFile of its run configuration; its table
    'table' holds every cell and feature before QC, its table 'filtered' the
    cells and genes that QC kept (the table the pipeline run starts from);
  * a feature flagged Negative in the var table of 'table' is a negative-control
    probe (the noise); features flagged System, AntiSense or Blank are left out;
    every other feature is a target gene (the signal);
  * per cell, SNR = (mean count over the target genes) /
    (mean count over the negative-control probes + 1e-6), drawn as log10(1 + SNR);
  * before QC the signal is the mean over every target gene of 'table'; after QC
    it is the mean over the genes of 'filtered'; the noise of a cell is its
    before-QC negative-control mean in both cases ('filtered' has no control
    features);
  * both boxes of a panel show the same cells, the cells kept by QC, and the
    two conditions are compared by a two-sided paired Wilcoxon signed-rank test
    (zero differences dropped).

Two steps:

  compute  one slide per call (the stores are large: run it through sbatch,
           run_supp_figure_snr.sbatch). Checks the QC table against the completed
           cohort run (cells of norm/*_filtered_metadata.csv, genes of the header of
           norm/*_filtered_counts.csv, control features of
           annotation/control_features.tsv) and writes, under --out,
           <run>.cells.parquet (per-cell values) and <run>.summary.json (counts,
           box statistics, test, checks).
  plot     reads the 21 summaries and writes supp-figure1/supp_fig1.{svg,pdf,png},
           the Source Data (box statistics; tests and QC counts) and the caption.

Usage:
  python supp_figure_snr.py compute --run <run folder name> --out <values folder>
         [--cohort <cohort folder>] [--configs <configs folder>] [--runs <run table>]
  python supp_figure_snr.py plot --values <values folder> --out <figures folder>
         [--svg-text <svg_text.py>]

--cohort defaults to the environment variable BISTRO_OUTPUT_ROOT, --configs to
sample_configs/ of the BISTRO checkout BISTRO_DIR and --runs to datasets.csv of this
repository (a table with the columns run and config; tab separated when its name ends
in .tsv).
"""
import argparse
import importlib.util
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from display_names import PLATFORM_COLORS, PLATFORMS, RUNS, SLIDE_PLATFORM, slide_name  # noqa: E402

# Defaults of compute: the cohort output root, the folder of the run configurations and the run table.
COHORT = os.environ.get("BISTRO_OUTPUT_ROOT") or None
CONFIGS = os.path.join(os.environ["BISTRO_DIR"], "sample_configs") if os.environ.get("BISTRO_DIR") else None
RUNS_TABLE = os.path.join(HERE, os.pardir, "datasets.csv")

EPS = 1e-6
EXCLUDED_FLAGS = ("System", "AntiSense", "Blank")
NOISE_FLAG = "Negative"
CONDITIONS = ("Before QC", "After QC")
COLORS = {"Before QC": "#3C5488", "After QC": "#E64B35"}
TICK_LABELS = {"Before QC": "Before QC", "After QC": "After QC"}

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#52514e"
FONT = ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]


# ---------------------------------------------------------------------------------- compute
def store_of(run, configs, runs_tsv):
    """zarrFile of the run configuration of a slide."""
    table = pd.read_csv(runs_tsv, sep="\t" if runs_tsv.endswith(".tsv") else ",")
    config = table.loc[table["run"] == run, "config"]
    if config.empty:
        raise KeyError(f"{run} not in {runs_tsv}")
    text = open(os.path.join(configs, f"{config.iloc[0]}.config")).read()
    match = re.search(r"^\s*zarrFile\s*=\s*'([^']+)'", text, flags=re.M)
    if match is None:
        raise ValueError(f"no zarrFile in the configuration of {run}")
    return match.group(1)


def flag(var, column):
    if column not in var.columns:
        return np.zeros(len(var), dtype=bool)
    return var[column].astype(str).isin(["True", "true", "1"]).to_numpy()


def read_table(store, name):
    """X, obs and var of one table of a SpatialData zarr store, without the images."""
    import zarr
    try:
        from anndata.io import read_elem
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem
    root = zarr.open(store, mode="r")
    group = root[f"tables/{name}"]
    obs = read_elem(group["obs"])
    var = read_elem(group["var"])
    X = read_elem(group["X"])
    return X, obs, var


def row_sums(X, mask):
    """Per-row sum of X over the columns in mask, without copying the columns."""
    weights = mask.astype(np.float64)
    out = X @ weights
    return np.asarray(out, dtype=np.float64).ravel()


def box_stats(values):
    """Box statistics as matplotlib draws them (whiskers at 1.5 times the IQR), no outliers."""
    from matplotlib.cbook import boxplot_stats
    s = boxplot_stats(np.asarray(values, dtype=np.float64), whis=1.5)[0]
    return {k: float(s[k]) for k in ("q1", "med", "q3", "whislo", "whishi", "mean")}


def stars(p):
    if p is None or not np.isfinite(p):
        return "ns"
    if p <= 0.001:
        return "***"
    if p <= 0.01:
        return "**"
    if p <= 0.05:
        return "*"
    return "ns"


def cohort_checks(run, store, obs_after, var_after, noise_names, excluded_names, cohort):
    """Compare the QC table with what the completed cohort run read from the same store."""
    import glob
    base = os.path.basename(store.rstrip("/"))[:-len(".zarr")]
    folder = os.path.join(cohort, run)
    out = {}
    meta = os.path.join(folder, "norm", f"{base}_filtered_metadata.csv")
    counts = os.path.join(folder, "norm", f"{base}_filtered_counts.csv")
    if os.path.exists(meta):
        ids = pd.read_csv(meta, usecols=[0], dtype=str).iloc[:, 0].astype(str)
        key = obs_after["EntityID"].astype(str) if "EntityID" in obs_after.columns else pd.Series(obs_after.index.astype(str))
        out["cohort_cells"] = int(len(ids))
        out["cohort_cells_match"] = bool(len(ids) == len(key) and set(ids) == set(key.astype(str)))
    else:
        out["cohort_cells"] = None
        out["cohort_cells_match"] = None
    if os.path.exists(counts):
        with open(counts) as handle:
            header = handle.readline().rstrip("\n").split(",")[1:]
        out["cohort_genes"] = len(header)
        out["cohort_genes_match"] = bool(header == [str(g) for g in var_after.index])
    else:
        out["cohort_genes"] = None
        out["cohort_genes_match"] = None
    controls = glob.glob(os.path.join(folder, "annotation", "control_features.tsv"))
    if controls:
        c = pd.read_csv(controls[0], sep="\t")
        out["cohort_controls_match"] = bool(
            set(c.loc[c["class"] == "Negative", "feature"].astype(str)) == set(noise_names)
            and set(c.loc[c["class"] == "System", "feature"].astype(str)) == set(excluded_names))
    else:
        out["cohort_controls_match"] = None
    return out


def compute(args):
    from scipy import stats
    t0 = time.time()
    run = args.run
    store = store_of(run, args.configs, args.runs)
    print(f"{run}: {store}", flush=True)

    X_raw, obs_raw, var_raw = read_table(store, "table")
    print(f"  table    {X_raw.shape} read in {time.time() - t0:.0f} s", flush=True)
    noise = flag(var_raw, NOISE_FLAG)
    excluded = np.zeros(len(var_raw), dtype=bool)
    for column in EXCLUDED_FLAGS:
        excluded |= flag(var_raw, column)
    noise &= ~excluded
    signal = ~noise & ~excluded
    if noise.sum() == 0:
        raise ValueError(f"{run}: no negative-control feature in the raw table")

    sig_sum_b = row_sums(X_raw, signal)
    noise_sum_b = row_sums(X_raw, noise)
    mean_noise_b = noise_sum_b / noise.sum()
    mean_sig_b = sig_sum_b / signal.sum()
    snr_b = np.log10(1.0 + mean_sig_b / (mean_noise_b + EPS))
    raw_ids = pd.Index(obs_raw.index.astype(str))
    if not raw_ids.is_unique:
        raise ValueError(f"{run}: duplicated cell names in the raw table")

    X_aft, obs_aft, var_aft = read_table(store, "filtered")
    print(f"  filtered {X_aft.shape} read in {time.time() - t0:.0f} s", flush=True)
    aft_ids = pd.Index(obs_aft.index.astype(str))
    pos = raw_ids.get_indexer(aft_ids)
    if (pos < 0).any():
        raise ValueError(f"{run}: {(pos < 0).sum()} cells of 'filtered' are not in 'table'")
    if "EntityID" in obs_aft.columns and "EntityID" in obs_raw.columns:
        same = obs_raw["EntityID"].astype(str).to_numpy()[pos] == obs_aft["EntityID"].astype(str).to_numpy()
        if not same.all():
            raise ValueError(f"{run}: EntityID differs between the two tables for {(~same).sum()} cells")
    genes_aft = pd.Index(var_aft.index.astype(str))
    raw_genes = pd.Index(var_raw.index.astype(str))
    gpos = raw_genes.get_indexer(genes_aft)
    controls_after = flag(var_aft, NOISE_FLAG).sum() + sum(flag(var_aft, c).sum() for c in EXCLUDED_FLAGS)
    if (gpos < 0).any() or not signal[gpos].all() or controls_after:
        raise ValueError(f"{run}: the genes of 'filtered' are not a subset of the target genes of 'table'")

    # The counts of 'filtered' equal those of 'table' on the kept cells and genes (checked on a sample).
    rng = np.random.default_rng(0)
    sample = rng.choice(len(aft_ids), size=min(2000, len(aft_ids)), replace=False)
    sample.sort()
    a = X_aft[sample]
    b = X_raw[pos[sample]]
    a = a.toarray() if hasattr(a, "toarray") else np.asarray(a)
    b = b.toarray() if hasattr(b, "toarray") else np.asarray(b)
    max_count_difference = float(np.abs(a - b[:, gpos]).max())

    mean_sig_a = row_sums(X_aft, np.ones(X_aft.shape[1], dtype=bool)) / X_aft.shape[1]
    noise_a = mean_noise_b[pos]
    snr_a = np.log10(1.0 + mean_sig_a / (noise_a + EPS))
    before = snr_b[pos]
    del X_raw, X_aft

    diff = snr_a - before
    nonzero = int(np.count_nonzero(diff))
    if nonzero:
        res = stats.wilcoxon(before, snr_a, alternative="two-sided", zero_method="wilcox")
        w_stat, p_value = float(res.statistic), float(res.pvalue)
    else:
        w_stat, p_value = None, None

    checks = cohort_checks(run, store, obs_aft, var_aft, raw_genes[noise], raw_genes[excluded], args.cohort)
    checks["max_count_difference_filtered_vs_table"] = max_count_difference
    summary = {
        "run": run, "slide": slide_name(run), "platform": SLIDE_PLATFORM[run], "store": store,
        "cells_before_qc": int(len(raw_ids)), "cells_after_qc": int(len(aft_ids)),
        "features_before_qc": int(len(var_raw)), "target_genes_before_qc": int(signal.sum()),
        "negative_control_probes": int(noise.sum()), "excluded_control_features": int(excluded.sum()),
        "genes_after_qc": int(len(genes_aft)), "target_genes_removed": int(signal.sum() - len(genes_aft)),
        "box": {"Before QC": box_stats(before), "After QC": box_stats(snr_a)},
        "wilcoxon_statistic": w_stat, "p_value": p_value, "significance": stars(p_value),
        "cells_with_nonzero_difference": nonzero,
        "median_paired_difference": float(np.median(diff)), "mean_paired_difference": float(np.mean(diff)),
        "fraction_cells_increased": float(np.mean(diff > 0)),
        "fraction_cells_decreased": float(np.mean(diff < 0)),
        "fraction_cells_zero_noise": float(np.mean(noise_a == 0)),
        "checks": checks, "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(args.out, exist_ok=True)
    cells = pd.DataFrame({"cell": aft_ids.to_numpy(), "before_qc": before.astype(np.float32),
                          "after_qc": snr_a.astype(np.float32), "noise_mean": noise_a.astype(np.float32)})
    cells.to_parquet(os.path.join(args.out, f"{run}.cells.parquet"), index=False)
    with open(os.path.join(args.out, f"{run}.summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "box"}, indent=1), flush=True)


# ------------------------------------------------------------------------------------- plot
def load_save_figure(path):
    if not path:
        return lambda figure, target, **kwargs: figure.savefig(target, **kwargs)
    spec = importlib.util.spec_from_file_location("svg_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.save_figure


def layout(ncols=5):
    """Panel slots grouped by platform: the slides of a platform start a new row, in the order of
    Figure 1C. Returns [((platform, first row, last row), [(run, row, column), ...]), ...]."""
    groups, row = [], 0
    for platform in PLATFORMS:
        runs = [r for r in RUNS if SLIDE_PLATFORM[r] == platform]
        slots = [(run, row + i // ncols, i % ncols) for i, run in enumerate(runs)]
        nrows = int(np.ceil(len(runs) / ncols))
        groups.append(((platform, row, row + nrows - 1), slots))
        row += nrows
    return groups


def draw(summaries, width_mm=180.0, ncols=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 7,
        "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.default": "regular",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2,
    })
    groups = layout(ncols)
    nrows = groups[-1][0][2] + 1
    width = width_mm / 25.4
    left, right, top, bottom = 0.62, 0.06, 0.04, 0.20       # inches
    col_gap, row_gap, title_h = 0.30, 0.30, 0.16
    panel_w = (width - left - right - (ncols - 1) * col_gap) / ncols
    panel_h = 0.86
    group_gap = 0.10
    height = top + bottom + nrows * (title_h + panel_h) + (nrows - 1) * row_gap + (len(groups) - 1) * group_gap
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    row_top = {}
    y = height - top
    for (platform, first, last), _ in groups:
        for r in range(first, last + 1):
            row_top[r] = y
            y -= title_h + panel_h + row_gap
        y -= group_gap
    for (platform, first, last), slots in groups:
        y_hi = row_top[first] - title_h
        y_lo = row_top[last] - title_h - panel_h
        x_strip = 0.10
        fig.add_artist(plt.Line2D([x_strip / width] * 2, [y_lo / height, y_hi / height], color=PLATFORM_COLORS[platform],
                                  lw=2.2, solid_capstyle="butt"))
        fig.text((x_strip + 0.09) / width, (y_lo + y_hi) / 2 / height, platform, rotation=90, ha="center", va="center",
                 fontsize=8, fontweight="bold", color=PLATFORM_COLORS[platform])
        for run, r, c in slots:
            s = summaries[run]
            x0 = left + c * (panel_w + col_gap)
            y0 = row_top[r] - title_h - panel_h
            ax = fig.add_axes((x0 / width, y0 / height, panel_w / width, panel_h / height))
            stats = []
            for k, cond in enumerate(CONDITIONS):
                b = s["box"][cond]
                stats.append({"med": b["med"], "q1": b["q1"], "q3": b["q3"], "whislo": b["whislo"],
                              "whishi": b["whishi"], "mean": b["mean"], "fliers": [], "label": TICK_LABELS[cond]})
            parts = ax.bxp(stats, positions=[0, 1], widths=0.5, showfliers=False, patch_artist=True,
                           medianprops=dict(color=INK, lw=0.6), whiskerprops=dict(color=INK, lw=0.45),
                           capprops=dict(color=INK, lw=0.45), boxprops=dict(edgecolor=INK, lw=0.45))
            for patch, cond in zip(parts["boxes"], CONDITIONS):
                patch.set_facecolor(COLORS[cond])
            y_max = max(s["box"][c]["whishi"] for c in CONDITIONS)
            y_rng = y_max if y_max > 0 else 1.0
            yb, h = y_max + 0.05 * y_rng, 0.05 * y_rng
            ax.plot([0, 0, 1, 1], [yb, yb + h, yb + h, yb], lw=0.6, color=INK, clip_on=False)
            ax.text(0.5, yb + h, s["significance"], ha="center", va="bottom", fontsize=7 if s["significance"] != "ns" else 6,
                    color=INK, fontweight="bold" if s["significance"] != "ns" else "normal")
            y_top = y_max + 0.25 * y_rng
            ax.set_ylim(0, y_top)
            ax.set_xlim(-0.5, 1.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(axis="both", labelsize=6, colors=INK2, pad=1.5)
            ax.tick_params(axis="x", length=0)
            # Integer ticks with a fixed step; gridlines only up to the upper whisker, below the bracket.
            step = 2 if y_top >= 4 else 1
            ticks = np.arange(0, y_top + 1e-9, step)
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{t:.0f}" for t in ticks])
            for t in ticks:
                if 0 < t <= y_max:
                    ax.axhline(t, color=GRID, lw=0.5, zorder=0)
            ax.text(0.5, 1.0 + 0.04 / panel_h + title_h / panel_h * 0.5, s["slide"], transform=ax.transAxes, ha="center",
                    va="center", fontsize=7, fontweight="bold", color=INK)
        # One y-axis label per platform block, centred on its strip.
        vertical_label(fig, 0.38 / width, (y_lo + y_hi) / 2 / height,
                       [("log", 7, 0.0), ("10", 5, 1.4), ("(1 + SNR)", 7, 0.0)])
    return fig


def vertical_label(fig, x, y_center, parts):
    """Axis label written bottom to top from separate text pieces (text, size in points, shift
    below the baseline in points), so that a subscript stays plain text in the SVG."""
    from matplotlib.transforms import ScaledTranslation
    renderer = fig.canvas.get_renderer()
    pieces = [fig.text(x, 0, text, fontsize=size, rotation=90, rotation_mode="anchor", ha="left",
                       va="baseline", color=INK) for text, size, _ in parts]
    lengths = [p.get_window_extent(renderer).height / fig.dpi / fig.get_figheight() for p in pieces]
    y = y_center - sum(lengths) / 2
    for piece, length, (_, _, drop) in zip(pieces, lengths, parts):
        piece.set_y(y)
        if drop:
            piece.set_transform(fig.transFigure + ScaledTranslation(drop / 72, 0, fig.dpi_scale_trans))
        y += length


def p_value_text(p):
    """P value as written in the Source Data: '<1e-300' when the normal approximation of the
    test returns 0, a note when every paired difference is zero and no test was run."""
    if p is None or not np.isfinite(p):
        return "not tested (all differences zero)"
    if p == 0:
        return "<1e-300"
    return f"{p:.3g}"


def plot(args):
    summaries = {}
    for run in RUNS:
        path = os.path.join(args.values, f"{run}.summary.json")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        summaries[run] = json.load(open(path))
    save_figure = load_save_figure(args.svg_text)
    out = os.path.join(args.out, "supp-figure1")
    os.makedirs(out, exist_ok=True)
    fig = draw(summaries)
    for ext in ("svg", "pdf", "png"):
        save_figure(fig, os.path.join(out, f"supp_fig1.{ext}"), dpi=300, facecolor="white")
    rows, tests = [], []
    for run in RUNS:
        s = summaries[run]
        for cond in CONDITIONS:
            b = s["box"][cond]
            rows.append({"slide": s["slide"], "platform": s["platform"], "condition": cond, "cells": s["cells_after_qc"],
                         "q1": b["q1"], "median": b["med"], "q3": b["q3"], "whisker_low": b["whislo"],
                         "whisker_high": b["whishi"], "mean": b["mean"]})
        tests.append({
            "slide": s["slide"], "platform": s["platform"], "cells_before_qc": s["cells_before_qc"],
            "cells_after_qc": s["cells_after_qc"], "percent_cells_kept": 100 * s["cells_after_qc"] / s["cells_before_qc"],
            "features_before_qc": s["features_before_qc"], "target_genes_before_qc": s["target_genes_before_qc"],
            "negative_control_probes": s["negative_control_probes"],
            "excluded_control_features": s["excluded_control_features"], "genes_after_qc": s["genes_after_qc"],
            "target_genes_removed": s["target_genes_removed"],
            "percent_target_genes_kept": 100 * s["genes_after_qc"] / s["target_genes_before_qc"],
            "wilcoxon_statistic": s["wilcoxon_statistic"], "p_value": p_value_text(s["p_value"]),
            "significance": s["significance"],
            "cells_with_nonzero_difference": s["cells_with_nonzero_difference"],
            "median_paired_difference": s["median_paired_difference"],
            "mean_paired_difference": s["mean_paired_difference"],
            "fraction_cells_increased": s["fraction_cells_increased"],
            "fraction_cells_decreased": s["fraction_cells_decreased"],
            "fraction_cells_zero_noise": s["fraction_cells_zero_noise"],
        })
    pd.DataFrame(rows).to_csv(os.path.join(out, "supp_fig1_source_data.csv"), index=False)
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(out, "supp_fig1_source_data_tests.csv"), index=False)
    increased = tests[(tests["significance"] != "ns") & (tests["median_paired_difference"] >= 0)
                      & (tests["mean_paired_difference"] > 0)]
    print(f"slides with a significant increase: {len(increased)} of {len(tests)}")
    print(tests[["slide", "target_genes_removed", "p_value", "significance", "median_paired_difference",
                 "mean_paired_difference", "fraction_cells_zero_noise"]].to_string(index=False))
    checks = {run: summaries[run]["checks"] for run in RUNS}
    with open(os.path.join(out, "supp_fig1_manifest.json"), "w") as handle:
        json.dump({"script": os.path.abspath(__file__), "values": os.path.abspath(args.values),
                   "slides_significant_increase": int(len(increased)), "checks": checks}, handle, indent=1)
    if args.caption:
        import shutil
        shutil.copyfile(args.caption, os.path.join(out, "supp_fig1_caption.txt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--run", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--cohort", default=COHORT, required=COHORT is None,
                   help="cohort output root, one folder per run (default: BISTRO_OUTPUT_ROOT)")
    c.add_argument("--configs", default=CONFIGS, required=CONFIGS is None,
                   help="folder of the run configurations (default: <BISTRO_DIR>/sample_configs)")
    c.add_argument("--runs", default=RUNS_TABLE,
                   help="table with the columns run and config (default: datasets.csv of this repository)")
    p = sub.add_parser("plot")
    p.add_argument("--values", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--svg-text", default=os.path.join(HERE, "svg_text.py"))
    p.add_argument("--caption", default=None, help="text file of the legend, copied beside the figure")
    args = parser.parse_args()
    compute(args) if args.step == "compute" else plot(args)


if __name__ == "__main__":
    main()
