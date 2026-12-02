"""Mean-variance curves of the human scRNA-seq (single-cell RNA sequencing) datasets, mean over the shared range.

Every dataset curve is a LOWESS (locally weighted scatterplot smoothing) fit evaluated over the full shared
range of means; the line is the arithmetic mean of the curves. One plot for the raw counts (file names with
figure3a), with the Poisson reference y = x and a negative-binomial (NB) reference, and one for the
log-normalized expression (figure3c). Panels 3a and 3c are drawn by figure3_mean_variance.py: the median of
the curves, each within the range of its own dataset.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess
from scrnaseq_inputs import load_scrnaseq_statistics
from svg_text import save_figure


POISSON_STYLE = {"color": "#999999", "linestyle": "--", "linewidth": 0.7}
NB_STYLE = {"color": "#D62728", "linestyle": "-.", "linewidth": 0.9}
NB_ALPHA = 1.886
LOWESS_FRACTION = 0.6
PLOT_SETTINGS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
}


def render_mean_variance(output_dir):
    """Draw the raw-count plot and the log-normalized plot from saved dataset curves and summary tables."""
    output_dir = Path(output_dir)
    with mpl.rc_context(PLOT_SETTINGS):
        for panel in ("a", "c"):
            table = pd.read_csv(output_dir / f"figure3{panel}_dataset_trends.csv")
            summary = pd.read_csv(output_dir / f"figure3{panel}_summary_trend.csv")
            grid = table["mean"].to_numpy()
            if not np.array_equal(grid, summary["mean"].to_numpy()):
                raise ValueError("Dataset curves and summary use different mean grids")
            curves = table.drop(columns="mean")
            fig, ax = plt.subplots(figsize=(89 / 25.4, 65 / 25.4))
            fig.subplots_adjust(left=0.18, right=0.95, bottom=0.20, top=0.92)
            for name in curves:
                ax.plot(grid, curves[name], color="#777777", alpha=0.30,
                        linewidth=0.4, gid=f"dataset_{name}")
            ax.fill_between(grid, summary["percentile_2.5"], summary["percentile_97.5"],
                            color="#9B9B9B", alpha=0.20, linewidth=0,
                            gid="dataset_percentile_range")
            ax.plot(grid, summary["mean_variance"], color="#202020", linewidth=1.15,
                    gid="mean_lowess")
            ax.plot(grid, grid, **POISSON_STYLE, zorder=5, gid="poisson_reference")
            handles = [
                Line2D([], [], color="#777777", alpha=0.5, linewidth=0.4,
                       label="Individual datasets"),
                Line2D([], [], **POISSON_STYLE, label="Poisson reference (y = x)"),
            ]
            if panel == "a":
                ax.plot(grid, grid + NB_ALPHA * grid ** 2, **NB_STYLE,
                        zorder=6, gid="negative_binomial_reference")
                handles.append(Line2D([], [], **NB_STYLE, label=f"NB (α = {NB_ALPHA:g})"))
                ax.set(xscale="log", yscale="log", xlabel="Mean count", ylabel="Count variance")
            else:
                ax.set(xlabel="Mean log-normalized expression",
                       ylabel="Variance of log-normalized expression", ylim=(0, None))
            handles.extend([
                Patch(facecolor="#9B9B9B", alpha=0.20, edgecolor="none",
                      label="95% percentile range"),
                Line2D([], [], color="#202020", linewidth=1.15, label="Mean LOWESS"),
            ])
            ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=5.7,
                      handlelength=2.4, handletextpad=0.6, labelspacing=0.4,
                      borderaxespad=0.45)
            # One plain numeric text object per tick, including logarithmic axes.
            formatter = FuncFormatter(lambda value, position: f"{value:g}")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(formatter)
                axis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="both", labelsize=6)
            ax.set_title(f"Human scRNA-seq (n = {len(curves.columns)})",
                         fontsize=8, loc="left", pad=6)
            save_figure(fig, output_dir / f"figure3{panel}_scrnaseq.svg")
            fig.savefig(output_dir / f"figure3{panel}_scrnaseq.png", dpi=240)
            plt.close(fig)


def plot_mean_variance(stats_dir, output_dir):
    """Average dataset LOWESS curves evaluated over the full shared mean range.

    Evaluation outside each dataset's observed range uses LOWESS extrapolation.
    Every dataset contributes equally at every grid point. The shaded band is
    the pointwise 2.5th to 97.5th percentile range across dataset curves.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for assay, panel in [("counts", "a"), ("logcounts", "c")]:
        table = load_scrnaseq_statistics(stats_dir, assay)
        valid = table.loc[(table["mean"] > 0) & (table["variance"] > 0)]
        raw = assay == "counts"
        lo, hi = valid["mean"].min(), valid["mean"].max()
        grid = np.geomspace(lo, hi, 200) if raw else np.linspace(lo, hi, 200)
        curves = []
        names = []
        ranges = []
        for name, data in valid.groupby("dataset", sort=True):
            x = data["mean"].to_numpy()
            y = data["variance"].to_numpy()
            if raw:
                curve = 10 ** lowess(np.log10(y), np.log10(x), xvals=np.log10(grid),
                                    frac=LOWESS_FRACTION)
            else:
                curve = lowess(y, x, xvals=grid, frac=LOWESS_FRACTION)
            if not np.isfinite(curve).all():
                raise ValueError(f"Non-finite LOWESS values for {name} ({assay})")
            curves.append(curve)
            names.append(name)
            ranges.append({"dataset": name, "min_observed_mean": x.min(),
                           "max_observed_mean": x.max(),
                           "extrapolated_grid_points": int(((grid < x.min()) |
                                                            (grid > x.max())).sum())})
            print(f"Fitted {assay}: {name}", flush=True)
        curves = np.asarray(curves)
        mean = np.mean(curves, axis=0)
        lower, upper = np.percentile(curves, [2.5, 97.5], axis=0)
        pd.DataFrame(curves.T, columns=names).assign(mean=grid).to_csv(
            output_dir / f"figure3{panel}_dataset_trends.csv", index=False)
        pd.DataFrame({"mean": grid, "mean_variance": mean, "percentile_2.5": lower,
                      "percentile_97.5": upper}).to_csv(
            output_dir / f"figure3{panel}_summary_trend.csv", index=False)
        pd.DataFrame(ranges).to_csv(
            output_dir / f"figure3{panel}_observed_ranges.csv", index=False)
        summaries.append({"assay": assay, "datasets": len(names), "min_mean": lo,
                          "max_mean": hi, "orders_of_magnitude": np.log10(hi / lo)})
    pd.DataFrame(summaries).to_csv(output_dir / "scrnaseq_expression_range.csv", index=False)
    render_mean_variance(output_dir)


if __name__ == "__main__":
    import argparse
    from bistro_benchmark_paths import SCRNASEQ_STATS_DIR, figure_path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true",
                        help="Draw from existing curve tables without fitting dataset trends")
    args = parser.parse_args()
    if args.render_only:
        render_mean_variance(figure_path("figure3"))
    else:
        plot_mean_variance(SCRNASEQ_STATS_DIR, figure_path("figure3"))
