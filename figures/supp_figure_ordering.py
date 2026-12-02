#!/usr/bin/env python
"""
Supplementary Figure 7: recovery of a simulated degradation along the field-of-view (FOV)
order under eight candidate FOV orderings.

The analysis is that of figure_supplementary.ipynb (cell "Supplementary 7"):

  * the first 50 simulated slides of each platform (PRODUCTION_RUN_CosMx, _Xenium and
    _MERFISH under the simulation root), each without (sim_<n>_raw_metadata.csv) and
    with (sim_<n>_degraded_metadata.csv) the simulated degradation; the simulator
    drops each count of a cell with a probability that rises linearly from 0 to 15%
    along the raster scan (left to right, top to bottom);
  * for every slide and every candidate ordering: the mean total count per cell of
    each FOV, z-scored within the slide, against the normalized FOV index (rank in
    the ordering divided by the largest rank); a LOWESS fit (span 0.3) evaluated on
    200 points from 0 to 1, and the Spearman correlation rho;
  * the figure shows, per ordering and per arm, the median LOWESS curve over the
    simulations with the 25th to 75th and 5th to 95th percentile bands, and the
    mean rho.

The eight orderings are built from the FOV grid of the slide (row and column of every
FOV, from the FOV centres fov_centerX and fov_centerY), so that each ordering is the
path its schematic draws: row raster and row snake, column raster and column snake,
each starting at the top-left FOV (T→B) or at the bottom-left FOV (B→T). The four row-wise
orderings are checked against the indices the simulator writes (fov_lr_tb, fov_lr_bt,
fov_zz_tl, fov_zz_bl). The rho of the notebook's construction of the orderings (FOV
centres taken as the mean cell position) is computed beside it.

Two steps:

  compute  reads the simulations (run it through sbatch, run_supp_figure_ordering.sbatch)
           and writes, under --out, ordering_curves.csv (one LOWESS curve per slide,
           arm and ordering, with rho), ordering_rho_notebook.csv and
           ordering_checks.json.
  plot     writes supp-figure7/supp_fig7.{svg,pdf,png} and the Source Data.

Usage:
  python supp_figure_ordering.py compute --sims <simulation root> --out <values folder>
         [--n-sims 50] [--workers 8]
  python supp_figure_ordering.py plot --values <values folder> --out <figures folder>
         [--svg-text <svg_text.py>] [--caption <legend text file>]

--sims defaults to the environment variable BISTRO_SIM_ZARR_ROOT (env.example.sh).
"""
import argparse
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

SIM_ROOT = os.environ.get("BISTRO_SIM_ZARR_ROOT") or None
PLATFORM_DIRS = {"CosMx": "PRODUCTION_RUN_CosMx", "Xenium": "PRODUCTION_RUN_Xenium",
                 "MERSCOPE": "PRODUCTION_RUN_MERFISH"}
ARMS = {"raw": "Without degradation", "degraded": "With degradation"}
N_EVAL = 200
X_EVAL = np.linspace(0, 1, N_EVAL)
LOWESS_FRAC = 0.30

ORDERINGS = ["fov_lr_tb", "fov_lr_bt", "fov_zz_tl", "fov_zz_bl",
             "order_col_first_tb", "order_col_first_bt", "order_snake_col_tb", "order_snake_col_bt"]
# Row and column paths, raster (every row or column read in the same direction) or snake
# (direction alternates); T→B starts at the top-left FOV, B→T at the bottom-left FOV.
ROW_LABELS = {
    "fov_lr_tb": "Row raster\nT→B", "fov_lr_bt": "Row raster\nB→T",
    "fov_zz_tl": "Row snake\nT→B", "fov_zz_bl": "Row snake\nB→T",
    "order_col_first_tb": "Column raster\nT→B", "order_col_first_bt": "Column raster\nB→T",
    "order_snake_col_tb": "Column snake\nT→B", "order_snake_col_bt": "Column snake\nB→T",
}
NAMES = {k: v.replace("\n", " ") for k, v in ROW_LABELS.items()}
# Simulator indices the grid orderings must reproduce.
SIMULATOR_COLUMNS = ["fov_lr_tb", "fov_lr_bt", "fov_zz_tl", "fov_zz_bl"]

# Schematic paths on a 4 by 4 grid, (column, row), row 0 at the top.
TRUE_PATH = [(0, 0), (3, 0), (0, 1), (3, 1), (0, 2), (3, 2), (0, 3), (3, 3)]
ORDERING_PATHS = {
    "fov_lr_tb": [(0, 0), (3, 0), (0, 1), (3, 1), (0, 2), (3, 2), (0, 3), (3, 3)],
    "fov_lr_bt": [(0, 3), (3, 3), (0, 2), (3, 2), (0, 1), (3, 1), (0, 0), (3, 0)],
    "fov_zz_tl": [(0, 0), (3, 0), (3, 1), (0, 1), (0, 2), (3, 2), (3, 3), (0, 3)],
    "fov_zz_bl": [(0, 3), (3, 3), (3, 2), (0, 2), (0, 1), (3, 1), (3, 0), (0, 0)],
    "order_col_first_tb": [(0, 0), (0, 3), (1, 0), (1, 3), (2, 0), (2, 3), (3, 0), (3, 3)],
    "order_col_first_bt": [(0, 3), (0, 0), (1, 3), (1, 0), (2, 3), (2, 0), (3, 3), (3, 0)],
    "order_snake_col_tb": [(0, 0), (0, 3), (1, 3), (1, 0), (2, 0), (2, 3), (3, 3), (3, 0)],
    "order_snake_col_bt": [(0, 3), (0, 0), (1, 0), (1, 3), (2, 3), (2, 0), (3, 0), (3, 3)],
}

BLUE = "#4C78A8"
ORANGE = "#F58518"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#52514e"
FONT = ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]


# ---------------------------------------------------------------------------------- compute
def grid_orderings(fov):
    """Rank of every FOV in each ordering, from its row and column on the FOV grid.

    fov: DataFrame indexed by fov_id with the FOV centre (cx, cy); y grows downwards."""
    col = fov["cx"].rank(method="dense").astype(int).to_numpy() - 1
    row = fov["cy"].rank(method="dense").astype(int).to_numpy() - 1
    ncol, nrow = col.max() + 1, row.max() + 1
    if ncol * nrow != len(fov):
        raise ValueError(f"FOV centres do not form a full grid ({nrow} rows, {ncol} columns, {len(fov)} FOVs)")
    up = nrow - 1 - row
    out = {
        "fov_lr_tb": row * ncol + col,
        "fov_lr_bt": up * ncol + col,
        "fov_zz_tl": row * ncol + np.where(row % 2 == 0, col, ncol - 1 - col),
        "fov_zz_bl": up * ncol + np.where(up % 2 == 0, col, ncol - 1 - col),
        "order_col_first_tb": col * nrow + row,
        "order_col_first_bt": col * nrow + up,
        "order_snake_col_tb": col * nrow + np.where(col % 2 == 0, row, up),
        "order_snake_col_bt": col * nrow + np.where(col % 2 == 0, up, row),
    }
    return {k: pd.Series(v, index=fov.index) for k, v in out.items()}, nrow, ncol


def notebook_orderings(cells):
    """The orderings as figure_supplementary.ipynb built them: the simulator's fov_lr_tb,
    fov_lr_bt and fov_zz_tl, and the other five from the mean cell position of each FOV."""
    fc = cells.groupby("fov_id").agg(x=("x", "mean"), y=("y", "mean")).reset_index()
    n = len(fc)

    def rank_by(idx):
        r = np.empty(n, int)
        r[np.asarray(idx)] = np.arange(n)
        return r

    ords = {"order_col_first_tb": rank_by(fc.sort_values(["x", "y"]).index)}
    tmp = fc.assign(_neg_y=-fc["y"])
    ords["order_col_first_bt"] = rank_by(tmp.sort_values(["x", "_neg_y"]).index)
    tmp = fc.assign(_y_rank=fc["y"].rank(method="dense", ascending=False).astype(int) - 1)
    oi = []
    for i, yr in enumerate(sorted(tmp["_y_rank"].unique())):
        oi.extend(tmp[tmp["_y_rank"] == yr].sort_values("x", ascending=(i % 2 == 0)).index.tolist())
    ords["fov_zz_bl"] = rank_by(oi)
    tmp = fc.assign(_x_rank=fc["x"].rank(method="dense").astype(int) - 1)
    for key, asc_even in (("order_snake_col_tb", True), ("order_snake_col_bt", False)):
        oi = []
        for i, xr in enumerate(sorted(tmp["_x_rank"].unique())):
            asc = asc_even if i % 2 == 0 else not asc_even
            oi.extend(tmp[tmp["_x_rank"] == xr].sort_values("y", ascending=asc).index.tolist())
        ords[key] = rank_by(oi)
    out = {k: pd.Series(v, index=fc["fov_id"].to_numpy()) for k, v in ords.items()}
    first = cells.groupby("fov_id")[["fov_lr_tb", "fov_lr_bt", "fov_zz_tl"]].first()
    for k in ("fov_lr_tb", "fov_lr_bt", "fov_zz_tl"):
        out[k] = first[k]
    return out


def trend(order, means):
    """LOWESS curve on the evaluation grid and Spearman rho of the z-scored FOV means
    against the normalized rank of the FOVs in one ordering."""
    from scipy.stats import spearmanr
    from statsmodels.nonparametric.smoothers_lowess import lowess
    o = order.reindex(means.index).to_numpy(dtype=float)
    x = o / o.max()
    y = means.to_numpy(dtype=float)
    y = (y - y.mean()) / y.std()
    fitted = lowess(y, x, frac=LOWESS_FRAC, return_sorted=True)
    curve = np.interp(X_EVAL, fitted[:, 0], fitted[:, 1])
    rho = spearmanr(x, y)[0]
    return curve, float(rho)


def one_slide(task):
    platform, folder, sim = task
    rows, notebook_rows, checks = [], [], []
    for arm in ARMS:
        path = os.path.join(folder, sim, f"{sim}_{arm}_metadata.csv")
        if not os.path.exists(path):
            checks.append({"platform": platform, "sim": sim, "arm": arm, "missing": True})
            continue
        cells = pd.read_csv(path, usecols=["x", "y", "fov_id", "fov_centerX", "fov_centerY", "total_counts",
                                           "fov_lr_tb", "fov_lr_bt", "fov_zz_tl", "fov_zz_bl"])
        fov = cells.groupby("fov_id").agg(cx=("fov_centerX", "first"), cy=("fov_centerY", "first"),
                                          mean_counts=("total_counts", "mean"), cells=("x", "size"))
        sim_index = cells.groupby("fov_id")[SIMULATOR_COLUMNS].first()
        ords, nrow, ncol = grid_orderings(fov)
        same = {k: bool((ords[k] == sim_index[k].reindex(fov.index)).all()) for k in SIMULATOR_COLUMNS}
        checks.append({"platform": platform, "sim": sim, "arm": arm, "missing": False, "fovs": len(fov),
                       "rows": int(nrow), "columns": int(ncol), **{f"{k}_matches_simulator": v for k, v in same.items()}})
        for k in ORDERINGS:
            curve, rho = trend(ords[k], fov["mean_counts"])
            rows.append({"platform": platform, "sim": sim, "arm": arm, "ordering": k, "fovs": len(fov), "rho": rho,
                         **{f"y{i:03d}": v for i, v in enumerate(curve)}})
        nb = notebook_orderings(cells)
        for k in ORDERINGS:
            _, rho = trend(nb[k], fov["mean_counts"])
            notebook_rows.append({"platform": platform, "sim": sim, "arm": arm, "ordering": k, "rho_notebook": rho})
    return rows, notebook_rows, checks


def compute(args):
    tasks = []
    for platform, sub in PLATFORM_DIRS.items():
        folder = os.path.join(args.sims, sub)
        sims = sorted(d for d in os.listdir(folder) if d.startswith("sim_"))[:args.n_sims]
        tasks += [(platform, folder, s) for s in sims]
    rows, notebook_rows, checks = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r, l, c in pool.map(one_slide, tasks, chunksize=2):
            rows += r
            notebook_rows += l
            checks += c
    os.makedirs(args.out, exist_ok=True)
    curves = pd.DataFrame(rows)
    curves.to_csv(os.path.join(args.out, "ordering_curves.csv"), index=False)
    pd.DataFrame(notebook_rows).to_csv(os.path.join(args.out, "ordering_rho_notebook.csv"), index=False)
    checks = pd.DataFrame(checks)
    checks.to_csv(os.path.join(args.out, "ordering_checks.csv"), index=False)
    flags = [c for c in checks.columns if c.endswith("_matches_simulator")]
    summary = {
        "simulation_root": args.sims, "n_sims_per_platform": args.n_sims,
        "slides": curves.groupby(["platform", "arm"])["sim"].nunique().unstack().to_dict(),
        "missing_files": int(checks["missing"].sum()),
        "grid_orderings_match_simulator": {f: bool(checks.loc[~checks["missing"], f].all()) for f in flags},
        "fov_grid_sizes": sorted(int(v) for v in checks.loc[~checks["missing"], "fovs"].unique()),
    }
    with open(os.path.join(args.out, "ordering_checks.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps(summary, indent=1))
    rho = curves.groupby(["arm", "ordering"])["rho"].mean().unstack(0)
    nb = pd.DataFrame(notebook_rows).groupby(["arm", "ordering"])["rho_notebook"].mean().unstack(0)
    print(pd.concat({"grid": rho, "notebook": nb}, axis=1).reindex(ORDERINGS).round(3).to_string())


# ------------------------------------------------------------------------------------- plot
def load_save_figure(path):
    if not path:
        return lambda figure, target, **kwargs: figure.savefig(target, **kwargs)
    spec = importlib.util.spec_from_file_location("svg_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.save_figure


def draw_path(ax, path, color):
    import matplotlib.pyplot as plt
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(3.6, -0.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for r in range(4):
        for c in range(4):
            ax.add_patch(plt.Rectangle((c - 0.38, r - 0.38), 0.76, 0.76, facecolor="#F7F7F7", edgecolor="#D9D9D9",
                                       lw=0.35))
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12", color=color, lw=0.7,
                                    shrinkA=2.5, shrinkB=2.5))
    for spine in ax.spines.values():
        spine.set_visible(False)


def summarise(curves):
    ycols = [c for c in curves.columns if c.startswith("y") and c[1:].isdigit()]
    bands, rho = {}, {}
    for (arm, ordering), g in curves.groupby(["arm", "ordering"]):
        m = g[ycols].to_numpy(float)
        bands[(arm, ordering)] = {
            "median": np.nanmedian(m, axis=0), "p05": np.nanpercentile(m, 5, axis=0),
            "p25": np.nanpercentile(m, 25, axis=0), "p75": np.nanpercentile(m, 75, axis=0),
            "p95": np.nanpercentile(m, 95, axis=0), "n": len(g)}
        rho[(arm, ordering)] = float(np.nanmean(g["rho"]))
    # One y range for every panel, wide enough for the 5th to 95th percentile bands.
    y_abs = max(float(np.nanmax(np.abs(np.r_[b["p05"], b["p95"]]))) for b in bands.values())
    return bands, rho, (-1.05 * y_abs, 1.05 * y_abs)


def draw(bands, rho, ylim, width_mm=180.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2,
    })
    width = width_mm / 25.4
    n = len(ORDERINGS)
    label_w, sch, sch_gap = 0.78, 0.62, 0.08
    trend_gap, col_gap, right = 0.50, 0.36, 0.08
    trend_w = (width - label_w - 2 * sch - sch_gap - trend_gap - col_gap - right) / 2
    row_h, row_gap, header, bottom = 0.62, 0.10, 0.30, 0.40
    height = header + n * row_h + (n - 1) * row_gap + bottom
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    x_sch = [label_w, label_w + sch + sch_gap]
    x_tr = [x_sch[1] + sch + trend_gap, x_sch[1] + sch + trend_gap + trend_w + col_gap]
    head_y = (height - header * 0.45) / height
    for x, w, text, color in ((x_sch[0], sch, "True\norder", ORANGE), (x_sch[1], sch, "Assumed\norder", BLUE),
                              (x_tr[0], trend_w, "Without degradation", INK), (x_tr[1], trend_w, "With degradation", INK)):
        fig.text((x + w / 2) / width, head_y, text, ha="center", va="center", fontsize=7, fontweight="bold",
                 color=color, linespacing=1.0)
    trend_axes = []
    for i, k in enumerate(ORDERINGS):
        y0 = height - header - (i + 1) * row_h - i * row_gap
        side = min(sch, row_h)
        for x, path, color in ((x_sch[0], TRUE_PATH, ORANGE), (x_sch[1], ORDERING_PATHS[k], BLUE)):
            ax = fig.add_axes(((x + (sch - side) / 2) / width, (y0 + (row_h - side) / 2) / height, side / width,
                               side / height))
            draw_path(ax, path, color)
        fig.text(0.06 / width, (y0 + row_h / 2) / height, ROW_LABELS[k], ha="left", va="center", fontsize=6.5,
                 color=INK, linespacing=1.15)
        for j, arm in enumerate(ARMS):
            ax = fig.add_axes((x_tr[j] / width, y0 / height, trend_w / width, row_h / height))
            b = bands[(arm, k)]
            ax.fill_between(X_EVAL, b["p05"], b["p95"], color=BLUE, alpha=0.12, lw=0, zorder=1)
            ax.fill_between(X_EVAL, b["p25"], b["p75"], color=BLUE, alpha=0.30, lw=0, zorder=2)
            ax.plot(X_EVAL, b["median"], color=BLUE, lw=1.2, zorder=3)
            ax.set_xlim(0, 1)
            ax.set_ylim(*ylim)
            r = rho[(arm, k)]
            right_corner = r < -0.3
            value = f"{abs(r):.2f}" if round(r, 2) == 0 else f"{r:.2f}".replace("-", "−")
            ax.text(0.98 if right_corner else 0.02, 0.96, f"ρ = {value}", transform=ax.transAxes,
                    ha="right" if right_corner else "left", va="top", fontsize=6, color=INK)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(AXIS)
            ax.tick_params(labelsize=6, colors=INK2, pad=1.5)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticks([-1, 0, 1])
            ax.yaxis.grid(True, color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            if i == n - 1:
                ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
                ax.set_xlabel("Normalized FOV index", fontsize=7, labelpad=2)
            else:
                ax.set_xticklabels([])
            trend_axes.append(ax)
    y_mid = (bottom + (height - header - bottom) / 2) / height
    fig.text((x_tr[0] - 0.30) / width, y_mid, "Mean counts per FOV (z-score)", rotation=90, ha="center", va="center",
             fontsize=7, color=INK)
    return fig


def plot(args):
    curves = pd.read_csv(os.path.join(args.values, "ordering_curves.csv"))
    bands, rho, ylim = summarise(curves)
    save_figure = load_save_figure(args.svg_text)
    out = os.path.join(args.out, "supp-figure7")
    os.makedirs(out, exist_ok=True)
    fig = draw(bands, rho, ylim)
    for ext in ("svg", "pdf", "png"):
        save_figure(fig, os.path.join(out, f"supp_fig7.{ext}"), dpi=300, facecolor="white")
    rows = []
    for k in ORDERINGS:
        for arm, arm_name in ARMS.items():
            b = bands[(arm, k)]
            for i, x in enumerate(X_EVAL):
                rows.append({"ordering": NAMES[k], "condition": arm_name, "normalized_fov_index": x,
                             "median": b["median"][i], "p05": b["p05"][i], "p25": b["p25"][i], "p75": b["p75"][i],
                             "p95": b["p95"][i], "simulations": b["n"]})
    pd.DataFrame(rows).to_csv(os.path.join(out, "supp_fig7_source_data_trends.csv"), index=False)
    per_sim = curves[["platform", "sim", "arm", "ordering", "fovs", "rho"]].copy()
    per_sim["condition"] = per_sim.pop("arm").map(ARMS)
    per_sim["ordering"] = per_sim["ordering"].map(NAMES)
    per_sim.rename(columns={"sim": "simulation", "fovs": "fov_count", "rho": "spearman_rho"}).to_csv(
        os.path.join(out, "supp_fig7_source_data_rho.csv"), index=False)
    table = pd.DataFrame([{"ordering": NAMES[k], "condition": ARMS[a], "mean_spearman_rho": rho[(a, k)],
                           "simulations": bands[(a, k)]["n"]} for k in ORDERINGS for a in ARMS])
    table.to_csv(os.path.join(out, "supp_fig7_source_data_mean_rho.csv"), index=False)
    print(table.to_string(index=False))
    checks = json.load(open(os.path.join(args.values, "ordering_checks.json")))
    with open(os.path.join(out, "supp_fig7_manifest.json"), "w") as handle:
        json.dump({"script": os.path.abspath(__file__), "values": os.path.abspath(args.values),
                   "y_limits": ylim, "checks": checks}, handle, indent=1)
    if args.caption:
        import shutil
        shutil.copyfile(args.caption, os.path.join(out, "supp_fig7_caption.txt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--sims", default=SIM_ROOT, required=SIM_ROOT is None,
                   help="simulation root, with one PRODUCTION_RUN_<platform> folder per platform "
                        "(default: BISTRO_SIM_ZARR_ROOT)")
    c.add_argument("--out", required=True)
    c.add_argument("--n-sims", type=int, default=50)
    c.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p = sub.add_parser("plot")
    p.add_argument("--values", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--svg-text", default=os.path.join(HERE, "svg_text.py"))
    p.add_argument("--caption", default=None, help="text file of the legend, copied beside the figure")
    args = parser.parse_args()
    compute(args) if args.step == "compute" else plot(args)


if __name__ == "__main__":
    sys.exit(main())
