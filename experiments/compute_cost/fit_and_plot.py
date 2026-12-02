#!/usr/bin/env python
"""
Power-law fits and the four panels of the computational cost figure, with their Source
Data sheets.

The panels cross two distinctions, named in the legend of the figure (the panels carry
only a lower-case letter, no title): the set of runs (all slides, or a single slide
subsampled) and the configuration of BISTRO (full, or lightweight, the profile
``diagnose``).

A. All slides, full configuration: CPU hours of the whole run against the cell count,
   one point per benchmark slide, colour and marker by platform, with the least-squares
   power law on logarithmic axes. Input: the per-run table of the benchmark slides
   (per_run.csv of account_cohort.py). The in-house tissue microarray (TMA), which runs
   without the HVG (highly variable gene) benchmark and without the niche step, is neither
   fitted nor drawn.
B. All slides, full configuration: CPU hours per pipeline step, one point per slide and
   step, a bar at the median, on a logarithmic axis, the rows ordered by their median. The
   eleven normalizations are summed into one row, the two processes of the spatial niche
   step (one task per layer, one task that compares the layers) into another, and the steps
   with a median under OTHER_MAX_MEDIAN CPU hours into "other steps". Input:
   per_run_process.csv of the same profile.
C. Single slide, full configuration: CPU hours against the cell count for the blocks of
   consecutive FOVs (fields of view) of one slide at 300, 1,000, 5,000 and all genes, one run
   per point. The HVG benchmark bootstraps at most CAP_CELLS cells, marked by a dotted line;
   one fitted line per panel size and regime (below and above the cap) where the regime
   holds at least REGIME_MIN_RUNS runs of that panel size. Input: compute_cost_runs.csv of
   collect.py (profile full, completed runs).
D. Single slide, lightweight configuration: the same blocks and panel sizes under the
   profile diagnose, one fitted line per panel size over the whole range (at least
   LINE_MIN_RUNS runs spanning LINE_MIN_SPAN-fold cells). Input: the same table.

The spatial niche step. account_cohort.py counts the step as part of every benchmark run,
so the whole run of A includes it and B has its row. The grid runs of C hold no niche task
(README, "Notes and limitations"): C shows the full configuration without that step. D shows
the lightweight configuration, which does not run it.

Drawing rules. The platforms keep one colour and one marker each in A and B (CosMx green
circles, Xenium blue squares, MERSCOPE orange triangles), keyed in each of the two panels.
The ordered panel sizes of C and D take one green ramp from light to dark, with one marker
each, drawn from the largest shape to the smallest so that a marker over another hides as
little of it as possible. The four axes are square and of equal size. Every key sits inside its axes, at
the first corner where its box covers no marker, no fitted line and no part of the cap line
(place_legend); in C and D the dotted cap line has a key of its own, at a free corner that
the key of the panel sizes leaves. The panels carry no fitted value: exponents, standard
errors and R squared are written to fits.csv and to the Fits sheet.

Source Data: one sheet per panel, named by its lower-case letter, plus the fits and the
per-task tables. A sheet about the benchmark slides names each slide twice: run (the run
folder) and slide (the name of Figure 1C, from figures/display_names.py); the steps of the
sheet "b steps shown" carry the row names of panel B.

CPU hours are allocated CPU hours (reserved cores times elapsed time, what the cluster
charges); used CPU hours are carried in the Source Data and fitted as well. Fits are
ordinary least squares of log10(cost) on log10(cells) (and on log10(cells) and log10(genes)
jointly: across the slides of A, and within one configuration of C and D over all runs
and per regime). fits.csv names for every fit its panel, configuration, panel size, regime
(all, below, above), cost measure and whether its line is drawn.

Seeds: ``--seeds`` (comma separated, default "1") keeps only the grid runs of those seeds in
panels C and D, in every fit, in their Source Data sheets and in the Tasks sheet (the
per-task table given with ``--tasks``, whose rows carry the seed of their run).

Usage:

    python fit_and_plot.py --cohort-per-run per_run.csv [--cohort-per-run-process per_run_process.csv]
        [--cohort-tasks tasks.csv] [--runs compute_cost_runs.csv] [--tasks compute_cost_tasks.csv] [--out output/]
        [--seeds 1]
"""

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

# One colour and one marker per platform (A and B), so that identity never rests on colour alone; one
# green ramp from light to dark for the ordered panel sizes (C and D), again with one marker each.
PLATFORM_STYLE = {"CosMx": ("#32866C", "o"), "Xenium": ("#387DAA", "s"), "MERSCOPE": ("#C67836", "^")}
PANEL_RAMP = {"300": "#62c39a", "1000": "#2ea077", "5000": "#157352", "all": "#084532"}
PROFILE_LABEL = {"full": "full", "diagnose": "lightweight"}
LINE_MIN_RUNS = 4          # a fitted line is drawn for a panel size with at least this many runs
LINE_MIN_SPAN = 10.0       # spanning at least this ratio of cell counts (one decade)
PANEL_ORDER = ["300", "1000", "5000", "all"]
PANEL_LABEL = {"300": "300", "1000": "1,000", "5000": "5,000", "all": "all"}   # entries of the key "gene panel"
PANEL_MARKER = {"300": "o", "1000": "s", "5000": "^", "all": "D"}
MARKER_ZORDER = {"all": 3.1, "1000": 3.2, "300": 3.3, "5000": 3.4}   # the markers of C and D are drawn from the largest
                           # shape to the smallest (diamond and square, then circle, then triangle on top), so that a
                           # marker drawn over another hides as little of it as possible; the key keeps PANEL_ORDER
CAP_CELLS = 50_000         # the HVG benchmark bootstraps at most this many cells per layer and fraction: C and D
                           # mark it with a dotted line, and the full configuration is fitted per regime in C
REGIME_MIN_RUNS = 3        # a per-regime line in C needs at least this many runs of its panel size in that regime
COST_MEASURE = {           # the y of every fit, named in the Fits sheet
    "alloc_cpu_h": "allocated CPU hours (reserved cores times elapsed time, summed over the completed tasks)",
    "used_cpu_h": "used CPU hours (CPU time consumed: sacct TotalCPU, or the Nextflow trace where sacct has none, summed over the completed tasks)"}
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
FS = 8                     # text size in points on the 7.2-inch canvas
MARKER = 30                # marker area in points squared (A, C, D); B uses half of it
PROC_ORDER = ["readZarr", "assignFOV", "control_features", "noneNorm", "cpmNorm", "cp10kNorm", "cp100Norm", "tmmNorm", "scranNorm",
              "deseq2Norm", "areaNorm", "spaNormLog", "spaNormPearson", "scTransformV2", "hvg_selection",
              "hvg_upset_plot", "niche_identification", "niche_pairwise_ari", "pathway_analysis_hvg",
              "insitutype_annotation", "cell_type_to_colormap",
              "batch_effect_evaluation", "transformation_analysis", "hvg_benchmark", "annotation_agreement",
              "generate_report"]


NORMALIZATIONS = ["noneNorm", "cpmNorm", "cp10kNorm", "cp100Norm", "tmmNorm", "scranNorm", "deseq2Norm",
                  "areaNorm", "spaNormLog", "spaNormPearson", "scTransformV2"]
NICHE = ["niche_identification", "niche_pairwise_ari"]   # the two processes of the spatial niche step
STEP_GROUPS = {"__norm": NORMALIZATIONS, "__niche": NICHE}   # processes summed into one row of B
STEP_LABEL = {"hvg_benchmark": "HVG benchmark", "insitutype_annotation": "cell-type annotation",
              "batch_effect_evaluation": "batch-effect evaluation", "hvg_selection": "HVG selection",
              "transformation_analysis": "transformation analysis", "readZarr": "data loading",
              "assignFOV": "FOV assignment", "control_features": "control features", "hvg_upset_plot": "HVG overlap plot",
              "pathway_analysis_hvg": "pathway analysis", "cell_type_to_colormap": "cell-type colours",
              "annotation_agreement": "annotation agreement", "generate_report": "report"}
OTHER_MAX_MEDIAN = 0.1     # steps with a median under this many CPU hours are folded into "other steps"
# Short row names of B; the Source Data keeps the full names.
STEP_TICK = {"__norm": "normalization", "__niche": "spatial niches", "__other": "other steps",
             "hvg_benchmark": "HVG benchmark",
             "insitutype_annotation": "annotation", "batch_effect_evaluation": "batch effect",
             "hvg_selection": "HVG selection", "transformation_analysis": "transformation",
             "readZarr": "data loading", "assignFOV": "FOV assignment", "pathway_analysis_hvg": "pathways",
             "annotation_agreement": "agreement", "generate_report": "report"}
LEGEND_KW = dict(fontsize=FS, frameon=False, handletextpad=0.3, borderaxespad=0.5, labelspacing=0.35,
                 borderpad=0.2)


def panel_colours():
    return dict(PANEL_RAMP)


def with_slide_name(df):
    """The sheet with a column slide (the name the figures print, from figures/display_names.py) after the
    column run (the run folder)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures"))
    from display_names import slide_name
    out = df.copy()
    out.insert(out.columns.get_loc("run") + 1, "slide", out["run"].map(slide_name))
    return out


# ----------------------------------------------------------------------------------------
# Fits
# ----------------------------------------------------------------------------------------

def ols(X, y):
    """OLS with intercept. X: (n, k) predictors, y: (n,). Returns coefficients, standard
    errors, R squared and n (all on the scale given)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    A = np.column_stack([np.ones(n), X])
    k = A.shape[1]
    if n <= k:
        return None
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    sigma2 = ss_res / (n - k)
    cov = sigma2 * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    return {"beta": beta, "se": se, "r2": r2, "n": n}


def fit_power(x, y):
    """log10(y) = a + b log10(x)."""
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if m.sum() < 3:
        return None
    f = ols(np.log10(x[m])[:, None], np.log10(y[m]))
    if f is None:
        return None
    return {"n": f["n"], "intercept": f["beta"][0], "slope": f["beta"][1], "slope_se": f["se"][1], "r2": f["r2"]}


def fit_power2(cells, genes, y):
    """log10(y) = a + b log10(cells) + c log10(genes)."""
    m = np.isfinite(cells) & np.isfinite(genes) & np.isfinite(y) & (cells > 0) & (genes > 0) & (y > 0)
    if m.sum() < 4:
        return None
    f = ols(np.column_stack([np.log10(cells[m]), np.log10(genes[m])]), np.log10(y[m]))
    if f is None:
        return None
    return {"n": f["n"], "intercept": f["beta"][0], "slope_cells": f["beta"][1], "slope_cells_se": f["se"][1],
            "slope_genes": f["beta"][2], "slope_genes_se": f["se"][2], "r2": f["r2"]}


def fmt_fit(f, var="cells"):
    return (rf"cost $\propto$ {var}$^{{{f['slope']:.2f}}}$ (SE {f['slope_se']:.2f}), "
            rf"R$^2$ = {f['r2']:.2f}, n = {f['n']}")


# ----------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------

def load_cohort(per_run_path, per_run_process_path):
    pr = pd.read_csv(per_run_path)
    pr = pr[(pr["attempt_kind"] == "final") & (pr["pipeline_status"] == "completed")].copy()
    pr["is_tma"] = pr["run"].str.contains("in-house", case=False)
    prp = None
    if per_run_process_path and os.path.isfile(per_run_process_path):
        prp = pd.read_csv(per_run_process_path)
        prp = prp[prp["attempt_kind"] == "final"].copy()
        prp = prp[prp["run"].isin(pr.loc[~pr["is_tma"], "run"])]
        prp = prp.merge(pr[["run", "platform", "cells"]], on="run", how="left")
    return pr, prp


def load_runs(path, seeds):
    """The completed grid runs of the given seeds (panels C and D, their fits and sheets)."""
    if not path or not os.path.isfile(path):
        return None
    r = pd.read_csv(path)
    if r.empty:
        return None
    r = r[(r["attempt_kind"] == "final") & (r["pipeline_status"] == "completed")].copy()
    r["genes_panel"] = r["genes_panel"].astype(str)
    n_all = len(r)
    r = r[pd.to_numeric(r["seed"], errors="coerce").isin(seeds)].copy()
    print(f"runs    : {len(r)} completed grid runs of seed(s) {','.join(str(s) for s in seeds)} kept; "
          f"{n_all - len(r)} of other seeds left out")
    return r


# ----------------------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------------------

def style_axes(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=FS, width=0.8, length=3)
    ax.tick_params(which="minor", colors=AXIS, width=0.6, length=2)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def cells_axis(ax):
    """Cell counts on a logarithmic axis: 1, 2 and 5 labelled when the axis spans little more than a decade, 1 and
    3 when it spans more, so the labels never touch."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    def _fmt(v, _pos):
        if v >= 1e6:
            return f"{v / 1e6:g}M"
        if v >= 1e3:
            return f"{v / 1e3:g}k"
        return f"{v:g}"
    lo, hi = ax.get_xlim()
    subs = (1.0, 2.0, 5.0) if hi / lo <= 30 else (1.0, 3.0)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt))
    ax.xaxis.set_minor_formatter(NullFormatter())


def cost_axis(ax):
    """Plain labels on a logarithmic cost axis, no exponents: the decades when the axis spans more than 30-fold,
    the 1, 2 and 5 steps when it spans less."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,) if hi / lo > 30 else (1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def nice_step(v, up):
    """The 1, 2 or 5 times a power of ten nearest to v from above (up True) or from below (up False)."""
    e = math.floor(math.log10(v))
    steps = [m * 10 ** e for m in (1, 2, 5)] + [10 ** (e + 1)]
    return min(t for t in steps if t >= v) if up else max(t for t in steps if t <= v)


def place_legend(ax, handles, labels, points, corners, **kw):
    """A key inside the axes, at the first of `corners` whose box covers none of `points` (data coordinates: the
    markers, samples of the lines, the corners of a label). Returns the corner used and the number of points under
    its box, 0 unless every corner is occupied, in which case the corner with the fewest is kept."""
    fig = ax.figure
    pts = ax.transData.transform(np.asarray(points, dtype=float))
    pad = 0.05 * fig.dpi                      # half a marker around the box
    best = None
    for corner in corners:
        leg = ax.legend(handles, labels, loc=corner, **kw)
        fig.canvas.draw()
        bb = leg.get_window_extent(fig.canvas.get_renderer())
        under = int(((pts[:, 0] >= bb.x0 - pad) & (pts[:, 0] <= bb.x1 + pad)
                     & (pts[:, 1] >= bb.y0 - pad) & (pts[:, 1] <= bb.y1 + pad)).sum())
        if best is None or under < best[1]:
            best = (corner, under)
        if under == 0:
            break
    leg = ax.legend(handles, labels, loc=best[0], **kw)
    if leg.get_title() is not None:
        leg.get_title().set_fontsize(FS)
        leg.get_title().set_color(INK2)
        leg._legend_box.align = "left"
    return best


def panel_a(ax, pr):
    """All slides, full configuration: the whole run of each benchmark slide and their power law."""
    pub = pr[~pr["is_tma"]]
    y = pub["alloc_cpu_h_completed"].to_numpy(float)
    fit = fit_power(pub["cells"].to_numpy(float), y)
    points = []
    for plat, (col, mk) in PLATFORM_STYLE.items():
        d = pub[pub["platform"] == plat]
        if d.empty:
            continue
        ax.scatter(d["cells"], d["alloc_cpu_h_completed"], s=MARKER, marker=mk, color=col, edgecolor=SURFACE,
                   linewidth=0.8, label=plat, zorder=3)
        points += list(zip(d["cells"], d["alloc_cpu_h_completed"]))
    if fit:
        xs = np.logspace(math.log10(pub["cells"].min()), math.log10(pub["cells"].max()), 50)
        ys = 10 ** (fit["intercept"] + fit["slope"] * np.log10(xs))
        ax.plot(xs, ys, color=INK, linewidth=1.3, zorder=2, solid_capstyle="round")
        points += list(zip(xs, ys))
    ax.set_xscale("log")
    ax.set_yscale("log")
    cells_axis(ax)
    # the slides span less than one decade of cost: a 1, 2 or 5 step below and above the data
    ax.set_ylim(nice_step(y.min() / 1.15, up=False), nice_step(y.max() * 1.15, up=True))
    cost_axis(ax)
    ax.set_xlabel("cells per slide", fontsize=FS, color=INK)
    ax.set_ylabel("CPU hours", fontsize=FS, color=INK)
    h, l = ax.get_legend_handles_labels()
    where = place_legend(ax, h, l, points, ("lower right", "upper left", "upper right", "lower left"), **LEGEND_KW)
    return fit, where


def step_table(prp):
    """Per run: the eleven normalizations summed into one row, the two processes of the spatial niche step
    into another (when the table holds them), the steps with a median under OTHER_MAX_MEDIAN CPU hours summed
    into "other steps", the rest kept as they are."""
    d = prp[["run", "platform", "process", "alloc_cpu_h_completed"]].copy()
    group_of = {p: g for g, procs in STEP_GROUPS.items() for p in procs}
    d["step"] = d["process"].map(lambda p: group_of.get(p, p))
    per = d.groupby(["run", "platform", "step"], as_index=False)["alloc_cpu_h_completed"].sum()
    med = per.groupby("step")["alloc_cpu_h_completed"].median()
    small = [p for p in med.index if p not in STEP_GROUPS and med[p] < OTHER_MAX_MEDIAN]
    per["step"] = per["step"].where(~per["step"].isin(small), "__other")
    per = per.groupby(["run", "platform", "step"], as_index=False)["alloc_cpu_h_completed"].sum()
    labels = {"__norm": f"{len(NORMALIZATIONS)} normalizations", "__niche": "spatial niche step",
              "__other": f"other steps ({len(small)})"}
    labels.update({p: STEP_LABEL.get(p, p) for p in per["step"].unique() if p not in labels})
    per["step_label"] = per["step"].map(labels)
    # the row name of B and the pipeline processes summed into the row
    per["step_tick"] = per["step"].map(lambda p: STEP_TICK.get(p, STEP_LABEL.get(p, p)))
    members = dict(STEP_GROUPS, __other=sorted(small, key=lambda p: PROC_ORDER.index(p)
                                               if p in PROC_ORDER else len(PROC_ORDER)))
    per["processes"] = per["step"].map(lambda p: "; ".join(members.get(p, [p])))
    return per, small


def panel_b(ax, prp):
    """All slides, full configuration: the cost of each step, one point per slide, a bar at the median."""
    if prp is None or prp.empty:
        ax.text(0.5, 0.5, "per-step table not available", ha="center", va="center", fontsize=FS, color=MUTED, transform=ax.transAxes)
        ax.set_axis_off()
        return None
    per, small = step_table(prp)
    med = per.groupby("step")["alloc_cpu_h_completed"].median()
    order = [p for p in med.sort_values(ascending=False).index if p != "__other"] + (["__other"] if "__other" in med.index else [])
    ypos = {p: i for i, p in enumerate(order)}
    rng = np.random.default_rng(0)
    points = []
    for plat, (col, mk) in PLATFORM_STYLE.items():
        d = per[(per["platform"] == plat) & (per["alloc_cpu_h_completed"] > 0)]
        if d.empty:
            continue
        y = d["step"].map(ypos).to_numpy(float) + rng.uniform(-0.22, 0.22, len(d))
        ax.scatter(d["alloc_cpu_h_completed"], y, s=MARKER / 2, marker=mk, color=col, edgecolor=SURFACE, linewidth=0.5,
                   zorder=3)
        points += list(zip(d["alloc_cpu_h_completed"], y))
    for p in order:
        ax.vlines(med[p], ypos[p] - 0.36, ypos[p] + 0.36, color=INK, linewidth=1.5, zorder=4)
        points += [(med[p], ypos[p] + dy) for dy in (-0.36, 0.0, 0.36)]
    ax.set_xscale("log")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([per.loc[per["step"] == p, "step_tick"].iloc[0] for p in order], fontsize=FS, color=INK)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(False, axis="y")
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    lo, hi = ax.get_xlim()
    dec = [10.0 ** k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)]
    ax.xaxis.set_major_locator(FixedLocator([d for d in dec if round(math.log10(d)) % 2 == 0]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(1.0,), numticks=20))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(lo, hi)
    ax.set_xlabel("CPU hours per step", fontsize=FS, color=INK)
    # B has its own key: the platform markers at the size drawn here, and the bar
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], marker=mk, color=col, markeredgecolor=SURFACE, markeredgewidth=0.5,
                markersize=math.sqrt(MARKER / 2), linestyle="none") for col, mk in PLATFORM_STYLE.values()]
    h.append(Line2D([0], [0], color=INK, linewidth=1.5, marker="|", markersize=8, linestyle="none"))
    labels = list(PLATFORM_STYLE) + ["median"]
    where = place_legend(ax, h, labels, points, ("lower right", "upper left", "lower left"), **LEGEND_KW)
    return per, small, where


def panel_cd(ax, runs, profile, panels):
    """Single slide. C (profile full): one fitted line per panel size and regime (below and above CAP_CELLS) where
    the regime holds at least REGIME_MIN_RUNS runs of that panel size, else points only. D (profile diagnose, the
    lightweight configuration): one line per panel size over the whole range. Both mark the cap with a dotted line.
    Every fit on cells, and the fits on cells and genes (over all runs and per regime, on allocated and used CPU
    hours), are returned for fits.csv; none is printed on the panel. Returns the fits and the corner of the key."""
    fits = []
    letter = "C" if profile == "full" else "D"
    plabel = PROFILE_LABEL.get(profile, profile)
    per_regime = profile == "full"
    rows = runs[runs["profile"] == profile] if runs is not None else pd.DataFrame()
    if rows.empty:
        ax.text(0.5, 0.5, f"no completed {plabel} runs collected yet", ha="center", va="center", fontsize=FS,
                color=MUTED, transform=ax.transAxes)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("cells per subsample", fontsize=FS, color=INK)
        ax.set_ylabel("CPU hours", fontsize=FS, color=INK)
        return fits, None
    cols = panel_colours()
    drawn = []
    points = []

    def whole_rule(d):
        """A line over the whole range (D only): at least LINE_MIN_RUNS runs spanning LINE_MIN_SPAN-fold cells."""
        x = d["cells"].to_numpy(float)
        return (not per_regime) and len(d) >= LINE_MIN_RUNS and x.max() / x.min() >= LINE_MIN_SPAN

    def record(p, regime, d, draw):
        """Fit this subset on cells (allocated and used CPU hours), record both, return the allocated fit."""
        x = d["cells"].to_numpy(float)
        f = fit_power(x, d["alloc_cpu_h_completed"].to_numpy(float))
        fu = fit_power(x, d["used_cpu_h_completed"].to_numpy(float))
        if f:
            fits.append({"panel": letter, "profile": profile, "genes_panel": p, "regime": regime, "y": "alloc_cpu_h",
                         "x": "cells", "drawn": bool(f) and draw, **f})
        if fu:
            fits.append({"panel": letter, "profile": profile, "genes_panel": p, "regime": regime, "y": "used_cpu_h",
                         "x": "cells", "drawn": False, **fu})
        return f

    def draw_line(d, f, p):
        # the line covers only the cells of its own runs: no extrapolation
        x = d["cells"].to_numpy(float)
        xs = np.logspace(math.log10(x.min()), math.log10(x.max()), 50)
        ys = 10 ** (f["intercept"] + f["slope"] * np.log10(xs))
        ax.plot(xs, ys, color=cols[p], linewidth=1.3, zorder=2, solid_capstyle="round")
        points.extend(zip(xs, ys))

    for p in panels:
        d = rows[rows["genes_panel"] == p]
        x = d["cells"].to_numpy(float)
        f_all = record(p, "all", d, whole_rule(d))
        if per_regime:
            for regime, sel in (("below", x < CAP_CELLS), ("above", x >= CAP_CELLS)):
                dd = d[sel]
                f = record(p, regime, dd, len(dd) >= REGIME_MIN_RUNS)
                if f and len(dd) >= REGIME_MIN_RUNS:
                    draw_line(dd, f, p)
                    drawn.append((p, regime))
        elif f_all and whole_rule(d):
            draw_line(d, f_all, p)
            drawn.append((p, "all"))
        # the markers from the largest shape to the smallest (MARKER_ZORDER), the key in panel order
        ax.scatter(d["cells"], d["alloc_cpu_h_completed"], s=MARKER, marker=PANEL_MARKER[p], color=cols[p],
                   edgecolor=SURFACE, linewidth=0.8, label=PANEL_LABEL[p], zorder=MARKER_ZORDER[p])
        points.extend(zip(d["cells"], d["alloc_cpu_h_completed"]))
    # the fit of cost on cell and gene number, over all runs and per regime, on allocated and used CPU hours
    c = rows["cells"].to_numpy(float)
    for regime, sel in (("all", np.ones(len(rows), bool)), ("below", c < CAP_CELLS), ("above", c >= CAP_CELLS)):
        d = rows[sel]
        for ycol, yname in (("alloc_cpu_h_completed", "alloc_cpu_h"), ("used_cpu_h_completed", "used_cpu_h")):
            f2 = fit_power2(d["cells"].to_numpy(float), d["genes"].to_numpy(float), d[ycol].to_numpy(float))
            if f2:
                fits.append({"panel": letter, "profile": profile, "genes_panel": "all panels", "regime": regime,
                             "y": yname, "x": "cells,genes", "drawn": False, **f2})
    ax.set_xscale("log")
    ax.set_yscale("log")
    cells_axis(ax)
    cost_axis(ax)
    y0, y1 = ax.get_ylim()
    cap_style = dict(color=INK2, linewidth=0.8, linestyle=(0, (1.0, 2.2)))
    ax.axvline(CAP_CELLS, zorder=1.5, **cap_style)
    points.extend(zip([CAP_CELLS] * 40, np.logspace(math.log10(y0), math.log10(y1), 40)))
    ax.set_xlabel("cells per subsample", fontsize=FS, color=INK)
    ax.set_ylabel("CPU hours", fontsize=FS, color=INK)
    h, l = ax.get_legend_handles_labels()
    where = place_legend(ax, h, l, points, ("lower right", "upper left", "upper right", "lower left"),
                         title="gene panel", **LEGEND_KW)
    # the key of the panel sizes stays when the key of the cap line is placed, at a corner clear of both
    key = ax.get_legend()
    ax.add_artist(key)
    ax.figure.canvas.draw()
    bb = key.get_window_extent(ax.figure.canvas.get_renderer())
    inv = ax.transData.inverted()
    points.extend(inv.transform([(bx, by) for bx in np.linspace(bb.x0, bb.x1, 12)
                                 for by in np.linspace(bb.y0, bb.y1, 12)]))
    from matplotlib.lines import Line2D
    place_legend(ax, [Line2D([0], [0], **cap_style)], ["bootstrap cap"], points,
                 ("upper left", "lower right", "upper right", "lower left"), handlelength=1.6, **LEGEND_KW)
    return fits, where


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort-per-run", required=True,
                    help="per_run.csv of the benchmark slides (account_cohort.py): panels A and B")
    ap.add_argument("--cohort-per-run-process", default=None,
                    help="per_run_process.csv of the benchmark slides (default: beside per_run.csv)")
    ap.add_argument("--cohort-tasks", default=None,
                    help="per-task table of the benchmark slides (tasks.csv of account_cohort.py); its rows of the slides "
                         "of panel A become the sheet 'Tasks all slides' of the Source Data")
    ap.add_argument("--runs", default=None, help="compute_cost_runs.csv of collect.py (panels C and D)")
    ap.add_argument("--tasks", default=None, help="compute_cost_tasks.csv of collect.py; its rows of the selected seeds become the Tasks sheet "
                                                   "of the Source Data")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
    ap.add_argument("--stem", default="compute_cost_figure")
    ap.add_argument("--width", type=float, default=7.2, help="figure width in inches (default 7.2, a two-column page)")
    ap.add_argument("--aspect", type=float, default=1.0,
                    help="height of each axes relative to its width (default 1: square axes); the figure height follows")
    ap.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    ap.add_argument("--seeds", default="1",
                    help="comma-separated seeds of the grid runs kept in panels C and D, in every fit and in their "
                         "Source Data sheets (default 1; pass 1,2 to include the replicates of a second seed)")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        sys.exit("--seeds needs at least one seed")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    prp_path = args.cohort_per_run_process or os.path.join(os.path.dirname(args.cohort_per_run), "per_run_process.csv")
    pr, prp = load_cohort(args.cohort_per_run, prp_path)
    runs = load_runs(args.runs, seeds)

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                         "font.size": FS, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE,
                         "mathtext.default": "regular", "pdf.fonttype": 42, "svg.fonttype": "none"})
    # Four axes of equal size, placed in inches: the left margin holds the cost axis of A and C, the gap between the
    # columns the step names of B (and the cost axis of D), the band above each axes its panel letter. The panels
    # carry no title.
    left, gap, right = 0.62, 1.14, 0.12
    top, bottom, vgap = 0.24, 0.46, 0.10
    side = (args.width - left - gap - right) / 2
    tall = side * args.aspect
    height = 2 * (top + tall + bottom) + vgap
    fig = plt.figure(figsize=(args.width, height))
    cell_x = {0: 0.04, 1: left + side + 0.20}                    # left edge of the panel letter of each column
    axes_x = {0: left, 1: left + side + gap}
    axes_y = {0: height - top - tall, 1: bottom}
    axes = {}
    for letter, (row, col) in zip("ABCD", ((0, 0), (0, 1), (1, 0), (1, 1))):
        ax = fig.add_axes((axes_x[col] / args.width, axes_y[row] / height, side / args.width, tall / height))
        style_axes(ax)
        axes[letter] = ax
        fig.text(cell_x[col] / args.width, (axes_y[row] + tall + 0.10) / height, letter.lower(), fontsize=FS,
                 fontweight="bold", color=INK, ha="left", va="baseline")
    fits = []
    keys = {}
    fa, keys["A"] = panel_a(axes["A"], pr)
    if fa:
        pub = pr[~pr["is_tma"]]
        fits.append({"panel": "A", "profile": "full (benchmark slides)", "cost_of": "whole run", "genes_panel": "",
                     "regime": "all", "y": "alloc_cpu_h", "x": "cells", "drawn": True, **fa})
        fu = fit_power(pub["cells"].to_numpy(float), pub["used_cpu_h_completed"].to_numpy(float))
        if fu:
            fits.append({"panel": "A", "profile": "full (benchmark slides)", "cost_of": "whole run", "genes_panel": "",
                         "regime": "all", "y": "used_cpu_h", "x": "cells", "drawn": False, **fu})
        # the same cost on cell and gene number across the slides, on allocated and used CPU hours: recorded, not drawn
        for ycol, yname in (("alloc_cpu_h_completed", "alloc_cpu_h"), ("used_cpu_h_completed", "used_cpu_h")):
            f2 = fit_power2(pub["cells"].to_numpy(float), pub["genes"].to_numpy(float), pub[ycol].to_numpy(float))
            if f2:
                fits.append({"panel": "A", "profile": "full (benchmark slides)", "cost_of": "whole run", "genes_panel": "",
                             "regime": "all", "y": yname, "x": "cells,genes", "drawn": False, **f2})
        # the HVG benchmark step alone across the same slides (its rows of per_run_process.csv, final attempts), on
        # allocated and used CPU hours: recorded in the Fits sheet, not drawn
        hb = prp[prp["process"] == "hvg_benchmark"] if prp is not None else None
        if hb is None or len(hb) != len(pub):
            print(f"A: {0 if hb is None else len(hb)} HVG benchmark rows for {len(pub)} slides; its fits are not recorded",
                  file=sys.stderr)
        else:
            for ycol, yname in (("alloc_cpu_h_completed", "alloc_cpu_h"), ("used_cpu_h_completed", "used_cpu_h")):
                fh = fit_power(hb["cells"].to_numpy(float), hb[ycol].to_numpy(float))
                if fh:
                    fits.append({"panel": "A", "profile": "full (benchmark slides)", "cost_of": "HVG benchmark step",
                                 "genes_panel": "", "regime": "all", "y": yname, "x": "cells", "drawn": False, **fh})
    b_out = panel_b(axes["B"], prp)
    if b_out is not None:
        keys["B"] = b_out[2]
        b_out = b_out[:2]
    fc, keys["C"] = panel_cd(axes["C"], runs, "full", PANEL_ORDER)
    fd, keys["D"] = panel_cd(axes["D"], runs, "diagnose", PANEL_ORDER)
    fits += fc + fd
    for letter in "ABCD":
        if keys.get(letter):
            print(f"key {letter}   : {keys[letter][0]}, {keys[letter][1]} data points under its box")
    # the SVG through figures/svg_text.py when it can be imported (its text then carries explicit Arial attributes)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures"))
    try:
        from svg_text import save_figure
    except ImportError:
        save_figure = None
        print("svg     : figures/svg_text.py not found; the SVG keeps the font list of matplotlib", file=sys.stderr)
    for ext in ("pdf", "png", "svg"):
        path = os.path.join(args.out, f"{args.stem}.{ext}")
        if ext == "svg" and save_figure is not None:
            save_figure(fig, path)
        else:
            fig.savefig(path, dpi=args.dpi if ext == "png" else None)
    plt.close(fig)

    fits_df = pd.DataFrame(fits)
    fits_df["panel"] = fits_df["panel"].str.lower()   # the panel letters as the figure prints them
    # every fit names its cost measure and what the cost is of (the whole run unless a row says otherwise)
    fits_df["cost_measure"] = fits_df["y"].map(COST_MEASURE)
    fits_df["cost_of"] = fits_df["cost_of"].fillna("whole run") if "cost_of" in fits_df.columns else "whole run"
    order = ["panel", "profile", "cost_of", "genes_panel", "regime", "y", "cost_measure", "x", "n", "intercept",
             "slope", "slope_se", "r2", "drawn", "slope_cells", "slope_cells_se", "slope_genes", "slope_genes_se"]
    fits_df = fits_df[[c for c in order if c in fits_df.columns] + [c for c in fits_df.columns if c not in order]]
    fits_df.to_csv(os.path.join(args.out, "fits.csv"), index=False)

    # Source Data: one sheet per panel plus the fits (and the per-task table if given)
    # the A sheet carries what A plots, the 21 benchmark slides (the in-house TMA is neither plotted nor a
    # row), and the cores reserved for a task of their HVG benchmark and, when the table holds the niche step,
    # for one of its layer tasks: the steps whose reservation differs between slides and so enters the
    # allocated CPU hours
    a_rows = pr[~pr["is_tma"]][["run", "platform", "cells", "genes", "fovs", "alloc_cpu_h_completed",
                                "used_cpu_h_completed", "driver_wall_h", "peak_rss_gb", "peak_rss_process"]].rename(
        columns={"alloc_cpu_h_completed": "allocated_cpu_h",
                 "used_cpu_h_completed": "used_cpu_h"}).sort_values("cells")
    if prp is not None and not prp.empty and "alloc_cpus" in prp.columns:
        hb = prp[prp["process"] == "hvg_benchmark"][["run", "alloc_cpus"]].rename(
            columns={"alloc_cpus": "hvg_benchmark_alloc_cpus"})
        a_rows = a_rows.merge(hb, on="run", how="left")
        nl = prp[prp["process"] == "niche_identification"][["run", "alloc_cpus"]].rename(
            columns={"alloc_cpus": "niche_identification_alloc_cpus"})
        if not nl.empty:
            a_rows = a_rows.merge(nl, on="run", how="left")
    sheets = {"a slides": with_slide_name(a_rows)}
    if b_out is not None:
        per, small = b_out
        sheets["b steps shown"] = with_slide_name(per.rename(columns={"alloc_cpu_h_completed": "allocated_cpu_h"})[
            ["run", "platform", "step_tick", "processes", "allocated_cpu_h"]].rename(columns={"step_tick": "step"}))
    if prp is not None and not prp.empty:
        sheets["b steps"] = with_slide_name(prp[["run", "platform", "process", "n_completed", "n_attempts"]
                                + (["alloc_cpus"] if "alloc_cpus" in prp.columns else [])
                                + ["alloc_cpu_h_completed", "used_cpu_h_completed", "maxrss_gb_completed"]].rename(columns={
            "alloc_cpu_h_completed": "allocated_cpu_h", "used_cpu_h_completed": "used_cpu_h",
            "maxrss_gb_completed": "peak_rss_gb"}))
    if runs is not None:
        keep = ["run_id", "profile", "level", "genes_panel", "seed", "cells", "genes", "fovs", "start_rank", "first_fov",
                "last_fov", "annotation_coverage", "n_tasks_completed", "n_attempts_total", "alloc_cpu_h_completed",
                "used_cpu_h_completed", "peak_rss_gb", "peak_rss_process", "driver_wall_h"]
        keep = [c for c in keep if c in runs.columns]
        for letter, profile in (("C", "full"), ("D", "diagnose")):
            d = runs[runs["profile"] == profile][keep].rename(columns={
                "alloc_cpu_h_completed": "allocated_cpu_h", "used_cpu_h_completed": "used_cpu_h"})
            sheets[f"{letter.lower()} {PROFILE_LABEL[profile]} configuration"] = d.sort_values(["genes_panel", "cells", "seed"])
    sheets["Fits"] = fits_df
    if args.cohort_tasks and os.path.isfile(args.cohort_tasks):
        t1 = pd.read_csv(args.cohort_tasks)
        t1 = with_slide_name(t1[t1["run"].isin(a_rows["run"])])
        sheets["Tasks all slides"] = t1
        print(f"tasks   : {len(t1)} per-task rows of the {a_rows['run'].nunique()} slides of panel A")
    if args.tasks and os.path.isfile(args.tasks):
        tasks = pd.read_csv(args.tasks)
        if "seed" in tasks.columns:
            n_all = len(tasks)
            tasks = tasks[pd.to_numeric(tasks["seed"], errors="coerce").isin(seeds)]
            print(f"tasks   : {len(tasks)} per-task rows of seed(s) {','.join(str(s) for s in seeds)} kept; "
                  f"{n_all - len(tasks)} of other seeds left out")
        else:
            print(f"tasks   : {args.tasks} has no seed column; every row copied", file=sys.stderr)
        if "attempt_kind" in tasks.columns:
            n_all = len(tasks)
            tasks = tasks[tasks["attempt_kind"] == "final"]
            print(f"tasks   : {len(tasks)} rows of the final attempts kept; {n_all - len(tasks)} of discarded attempts left out")
        sheets["Tasks"] = tasks
    xlsx = os.path.join(args.out, "source_data.xlsx")
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            for name, df in sheets.items():
                df.to_excel(xw, sheet_name=name[:31], index=False)
    except Exception as exc:
        print(f"xlsx not written ({type(exc).__name__}: {exc}); the CSV sheets are complete", file=sys.stderr)
    for name, df in sheets.items():
        df.to_csv(os.path.join(args.out, "source_data_" + name.replace(" ", "_") + ".csv"), index=False)

    print(f"figure  : {os.path.join(args.out, args.stem)}.pdf/.png/.svg")
    print(f"fits    : {os.path.join(args.out, 'fits.csv')} ({len(fits_df)} rows)")
    print(f"source  : {xlsx} (sheets: {', '.join(sheets)})")
    for f in fits:
        drawn = "drawn" if f.get("drawn") else "     "
        if f["x"] == "cells":
            print(f"  {f['panel']} {f['profile']:28s} {f['genes_panel']:6s} {f['regime']:6s} {f['y']:12s} {drawn} "
                  f"slope {f['slope']:.3f} (SE {f['slope_se']:.3f}) R2 {f['r2']:.3f} n {f['n']}")
        else:
            print(f"  {f['panel']} {f['profile']:28s} {f['genes_panel']:6s} {f['regime']:6s} {f['y']:12s} {drawn} "
                  f"cells {f['slope_cells']:.3f} (SE {f['slope_cells_se']:.3f}) "
                  f"genes {f['slope_genes']:.3f} (SE {f['slope_genes_se']:.3f}) R2 {f['r2']:.3f} n {f['n']}")


if __name__ == "__main__":
    main()
