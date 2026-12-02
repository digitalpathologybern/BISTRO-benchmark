#!/usr/bin/env python
"""Panels F and G of Supplementary Figure 14 from the tables of power_analysis_nested.py.

F: absolute drift slope (ordinary least squares of the per-FOV random intercept u_j on the
   FOV index, raw counts) against the number of FOVs (fields of view) for the benchmark
   slides, coloured by platform, and the in-house TMA (tissue microarray; diamond: the
   within-patient core intercepts of the hierarchical model, with its 95 percent interval);
   black rings mark the slides with a significant drift (Benjamini-Hochberg q < 0.05).
G: power of the TMA drift test against the assumed slope, with the Wilson 95 percent
   interval of every detection rate, for the test as applied (p < 0.05) and for the
   size-corrected threshold (|t| above the 95th percentile of |t| over the datasets
   simulated at a slope of zero); vertical lines at the median and the largest benchmark
   slope, at the minimum detectable slope at 80 percent power of each curve and at the
   slope observed on the TMA; the rejection rate of the test as applied at a slope of
   zero is printed.

Each panel is written as PDF (vector), SVG and PNG (300 dpi) with its Source Data as CSV.
The Source Data of panel F name the slides as datasets.csv does (column dataset_name).
Panel E of the figure (the detection rate in the simulation study) is not drawn here.

Usage: python plot_power.py --in <folder of power_analysis_nested.py> [--out <folder>]
"""
import argparse
import json
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.4,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "ps.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight",
})
# The colours of the figure series (ColorBrewer Dark2, distinguishable under the common
# colour-vision deficiencies); the platforms also differ by marker.
TECH_COLORS = {"CosMx": "#1B9E77", "Xenium": "#D95F02", "MERSCOPE": "#7570B3", "TMA": "#E7298A"}
TECH_MARKERS = {"CosMx": "o", "Xenium": "s", "MERSCOPE": "^"}
CORRECTED_COLOR = "#444444"
ALPHA = 0.05


def sci(x):
    """1.2e-3 as 1.2 x 10^-3 in mathtext."""
    mant, exp = f"{x:.1e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def save(fig, out, name):
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), **kw)
    plt.close(fig)


def panel_f(bench, tma, out, names, logx=False):
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    bench = bench.copy()
    bench["technology"] = bench["technology"].replace({"MERFISH": "MERSCOPE"})
    unknown = sorted(set(bench["technology"]) - set(TECH_MARKERS))
    if unknown:
        raise SystemExit(f"platform(s) without a marker: {unknown}; known: {sorted(TECH_MARKERS)}")
    unnamed = sorted(set(bench["run"]) - set(names))
    if unnamed:
        raise SystemExit(f"run(s) without a dataset_name in the datasets table: {unnamed}")
    bench["dataset"] = bench["run"].map(names)
    bench["abs_slope"] = bench["slope_u_rank"].abs()
    for tech, marker in TECH_MARKERS.items():
        g = bench[bench["technology"] == tech]
        if len(g):
            ax.scatter(g["n_fovs"], g["abs_slope"], s=26 if marker == "^" else 22, marker=marker, color=TECH_COLORS[tech],
                       edgecolor="white", linewidth=0.3, alpha=0.9, label=tech, zorder=3)
    sig = bench[bench["drift_q_bh"] < ALPHA]
    ax.scatter(sig["n_fovs"], sig["abs_slope"], s=42, facecolor="none", edgecolor="black",
               linewidth=0.5, zorder=4, label="q < 0.05")
    d = tma["drift_u_on_fov_index"]
    slope, se, n = abs(d["slope"]), d["se"], tma["n_cores"]
    lo, hi = max(0.0, slope - 1.96 * se), slope + 1.96 * se
    ax.errorbar(n, slope, yerr=[[slope - lo], [hi - slope]], fmt="none", ecolor=TECH_COLORS["TMA"],
                capsize=2.5, linewidth=0.8, zorder=5)
    ax.scatter(n, slope, s=36, marker="D", color=TECH_COLORS["TMA"], edgecolor="black",
               linewidth=0.5, label="TMA (CRC)", zorder=6)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel("Number of FOVs")
    ax.set_ylabel("|Drift slope| (per FOV)")
    ax.set_title("Drift magnitude across datasets", fontsize=7, fontweight="bold", pad=4)
    ax.set_ylim(bottom=0)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3), useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(6)
    ax.legend(loc="upper right", frameon=True, edgecolor="#ccc", fancybox=False)
    save(fig, out, "supp_fig14F_slope_vs_nfov" + ("_logx" if logx else ""))
    if logx:
        return
    src = bench[["dataset", "technology", "n_fovs", "slope_u_rank", "abs_slope", "se_u_rank", "r_u_rank",
                 "p_u_rank", "drift_q_bh"]].copy()
    src["group"] = "benchmark slide"
    row = dict(dataset="in-house TMA", technology="CosMx", n_fovs=n, slope_u_rank=d["slope"], abs_slope=slope,
               se_u_rank=se, r_u_rank=d["r"], p_u_rank=d["p"], drift_q_bh=np.nan,
               group="in-house TMA (within-patient core intercepts)", ci95_lower=lo, ci95_upper=hi)
    pd.concat([src, pd.DataFrame([row])], ignore_index=True).to_csv(
        os.path.join(out, "supp_fig14F_source_data.csv"), index=False)


def panel_g(curve, summary, tma, out):
    c = curve[(curve["axis"] == "rank") & (curve["response"] == "u_j")].sort_values("slope").copy()
    # the Wilson bound is exactly 0 at no detection and exactly 1 when every dataset is detected
    n_ok = c["n_total"] - c["n_failed"]
    c.loc[c["n_detected"] == 0, "wilson_lower"] = 0.0
    c.loc[c["n_detected"] == n_ok, "wilson_upper"] = 1.0
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    yerr = [(c["detection_rate"] - c["wilson_lower"]).clip(lower=0), (c["wilson_upper"] - c["detection_rate"]).clip(lower=0)]
    ax.fill_between(c["slope"], 0, c["detection_rate"], alpha=0.1, color=TECH_COLORS["TMA"], zorder=1)
    ax.errorbar(c["slope"], c["detection_rate"], yerr=yerr, fmt="o-", color=TECH_COLORS["TMA"],
                markersize=3, lw=1.0, elinewidth=0.6, capsize=1.5, zorder=3)
    corrected = "detection_rate_size_corrected" in c.columns
    if corrected:
        c.loc[c["n_detected_size_corrected"] == 0, "wilson_lower_size_corrected"] = 0.0
        c.loc[c["n_detected_size_corrected"] == n_ok, "wilson_upper_size_corrected"] = 1.0
        yerr_c = [(c["detection_rate_size_corrected"] - c["wilson_lower_size_corrected"]).clip(lower=0),
                  (c["wilson_upper_size_corrected"] - c["detection_rate_size_corrected"]).clip(lower=0)]
        ax.errorbar(c["slope"], c["detection_rate_size_corrected"], yerr=yerr_c, fmt="s--", color=CORRECTED_COLOR,
                    markersize=2.6, markerfacecolor="white", markeredgewidth=0.6, lw=0.9, elinewidth=0.6,
                    capsize=1.5, zorder=3)
    xmax = c["slope"].max() * 1.04
    ax.axhline(0.80, color="#888", ls=":", lw=0.5, zorder=2)
    ax.text(xmax * 0.14, 0.815, "80% power", fontsize=5, color="#888", ha="left", va="bottom")
    med, big = summary["benchmark_median_abs_slope"], summary["benchmark_largest_abs_slope"]
    obs = abs(tma["drift_u_on_fov_index"]["slope"])
    ax.axvline(obs, color=TECH_COLORS["TMA"], ls="--", lw=0.6, zorder=2)
    ax.axvline(med, color="#D95F02", ls="--", lw=0.7, zorder=2)
    ax.axvline(big, color="#D95F02", ls=":", lw=0.9, zorder=2)
    handles = [plt.Line2D([], [], color=TECH_COLORS["TMA"], marker="o", markersize=3, lw=1.0,
                          label="Test as applied (p < 0.05)")]
    if corrected:
        handles.append(plt.Line2D([], [], color=CORRECTED_COLOR, marker="s", markersize=2.6, markerfacecolor="white",
                                  markeredgewidth=0.6, ls="--", lw=0.9, label="Size-corrected threshold"))
    handles += [
        plt.Line2D([], [], color=TECH_COLORS["TMA"], ls="--", lw=0.6, label=f"TMA observed, {sci(obs)}"),
        plt.Line2D([], [], color="#D95F02", ls="--", lw=0.7, label=f"Benchmark median, {sci(med)}"),
        plt.Line2D([], [], color="#D95F02", ls=":", lw=0.9, label=f"Benchmark largest, {sci(big)}"),
    ]
    mds = summary.get("minimum_detectable_slope_80")
    if mds:
        ax.axvline(mds["slope"], color="#7570B3", ls="-.", lw=0.8, zorder=2)
        handles.append(plt.Line2D([], [], color="#7570B3", ls="-.", lw=0.8,
                                  label=f"80% power as applied, {sci(mds['slope'])}"))
    mds_c = (summary.get("size_corrected") or {}).get("minimum_detectable_slope_80") if corrected else None
    if mds_c:
        ax.axvline(mds_c["slope"], color=CORRECTED_COLOR, ls="-.", lw=0.8, zorder=2)
        handles.append(plt.Line2D([], [], color=CORRECTED_COLOR, ls="-.", lw=0.8,
                                  label=f"80% power size-corrected, {sci(mds_c['slope'])}"))
    fpr = summary["false_positive_rate"]
    handles.append(plt.Line2D([], [], color="none",
                              label=f"Rejection rate at zero slope: {100 * fpr['rate']:.1f}% "
                                    f"({fpr['n_detected']} of {fpr['n']:,})"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False,
              fontsize=5.5, handlelength=2.4, ncol=1)
    ax.set_xlabel(r"Assumed true |drift slope| per core ($\times10^{-2}$)")
    ax.set_ylabel("Detection rate")
    ax.set_title("TMA empirical power\n(parametric simulation)", fontsize=7, fontweight="bold", pad=4)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(0, xmax)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{100 * v:g}"))
    save(fig, out, "supp_fig14G_tma_power")
    cols = ["slope", "slope_label", "slope_over_median", "slope_over_largest", "n_total", "n_failed",
            "n_detected", "detection_rate", "wilson_lower", "wilson_upper"]
    if corrected:
        cols += ["null_critical_abs_t", "n_detected_size_corrected", "detection_rate_size_corrected",
                 "wilson_lower_size_corrected", "wilson_upper_size_corrected"]
    c[cols].to_csv(os.path.join(out, "supp_fig14G_source_data.csv"), index=False)
    sc = summary.get("size_corrected") or {}
    marks = dict(benchmark_median_abs_slope=med, benchmark_largest_abs_slope=big, tma_observed_abs_slope=obs,
                 minimum_detectable_slope_80=mds["slope"] if mds else None,
                 minimum_detectable_slope_80_size_corrected=mds_c["slope"] if mds_c else None,
                 null_critical_abs_t=sc.get("null_critical_abs_t"),
                 nominal_critical_abs_t=sc.get("nominal_critical_abs_t"),
                 tma_observed_p_against_simulated_null=sc.get("tma_observed_p_against_simulated_null"),
                 rejection_rate_at_zero_slope=fpr["rate"], n_datasets_at_zero_slope=fpr["n"])
    pd.DataFrame([marks]).to_csv(os.path.join(out, "supp_fig14G_source_data_marks.csv"), index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("Usage")[0].strip(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", required=True, help="output folder of power_analysis_nested.py")
    p.add_argument("--out", default=None, help="folder of the panels (default: <in>/figures)")
    p.add_argument("--datasets", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets.csv"),
                   help="datasets.csv: columns run and dataset_name, the names of the Source Data of panel F")
    p.add_argument("--benchmark", default=None,
                   help="benchmark_drift_stats.csv of panel F (default: the one of --in); the table of a later "
                        "--benchmark-only run on the final batch-effect summaries is given here")
    args = p.parse_args()
    out = args.out or os.path.join(args.inp, "figures")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(args.inp, "tma_fit.json")) as fh:
        tma = json.load(fh)
    with open(os.path.join(args.inp, "power_summary.json")) as fh:
        summary = json.load(fh)
    bench = pd.read_csv(args.benchmark or os.path.join(args.inp, "benchmark_drift_stats.csv"))
    if "group" in bench.columns:
        bench = bench[bench["group"] == "benchmark slide"].reset_index(drop=True)
    datasets = pd.read_csv(args.datasets)
    names = dict(zip(datasets["run"].astype(str), datasets["dataset_name"].astype(str)))
    # the platform of a slide is read from the datasets table where the benchmark table has none
    if "platform" in datasets.columns:
        platforms = dict(zip(datasets["run"].astype(str), datasets["platform"].astype(str)))
        bench["technology"] = bench["technology"].astype(object).fillna(bench["run"].astype(str).map(platforms))
    # the simulated slopes sit on the median and the largest slope of the benchmark table of
    # the run; a table given with --benchmark must have the same two values
    for key, value in (("benchmark_median_abs_slope", bench["slope_u_rank"].abs().median()),
                       ("benchmark_largest_abs_slope", bench["slope_u_rank"].abs().max())):
        if not np.isclose(summary[key], value, rtol=1e-6, atol=0):
            raise SystemExit(f"{key}: {summary[key]:.6e} in the run, {value:.6e} in the benchmark table given; "
                             "rerun power_analysis_nested.py with that table (--benchmark-drift) and plot its folder")
    panel_f(bench, tma, out, names)                 # linear FOV axis
    panel_f(bench, tma, out, names, logx=True)      # the same points on a logarithmic FOV axis
    panel_g(pd.read_csv(os.path.join(args.inp, "power_curve.csv")), summary, tma, out)
    print(f"panels and Source Data written to {out}")


if __name__ == "__main__":
    main()
