"""Source Data of Figure 2, panels m and n, from the refits of the simulated slides.

The refits are the outputs of experiments/batch_effect_stage/sctransform_refit.py, one folder per
normalization layer: <refits>/<layer>[_<tag>]/ with <layer in lower case>_refit_per_simulation.csv (one row
per simulation) and detection_rates.csv. Without the per-simulation table of the raw counts (layer none), or
without a detection table in any layer folder, the script stops and writes nothing.

  figure2M_source_data.csv  one row per simulation with a fit on the raw counts (layer none): condition
                            (raw: no degradation, degraded: 15 percent linear degradation) and
                            estimated_total_degradation = exp((n_fov - 1) * drift_slope) - 1, the drift
                            slope being the regression of the FOV (field of view) random intercepts on
                            the FOV index
  figure2N_source_data.csv  one row per layer and condition: n_simulations, n_detected, detection_rate
                            (FOV random effect detected, boundary-mixture likelihood-ratio test at 0.05)
                            with its Wilson 95 percent interval, shown_as (bar or no data) and, for a
                            layer without a result, the reason: no model is fitted to a layer that gives
                            every cell the same total, and NOT_IN_SIMULATIONS lists the layers that the
                            simulated slides do not hold

The rows are those of the simulations that have a batch-effect summary in the simulation study
(simulation_set simulations_with_simstudy_summary, technology all). figure2MN.py and
figure2_detection_rate.py draw the two tables.

Usage: python figures/figure2_simulation_tables.py --refits DIR [--tag TAG] [--out DIR]
"""
import argparse
import os

import numpy as np
import pandas as pd

from figure2MN import LAYERS

NOT_IN_SIMULATIONS = {"spanorm-pearson": "layer not available in the simulation study"}
NO_MODEL = "constant per-cell total: no model fitted"
COLUMNS = ["layer", "condition", "n_simulations", "n_detected", "detection_rate", "wilson95_lower",
           "wilson95_upper", "shown_as", "reason"]
RATES_FILE = "detection_rates.csv"
PER_SIMULATION_FILE = "none_refit_per_simulation.csv"


def layer_folder(refits, layer, tag=""):
    return os.path.join(refits, f"{layer}_{tag}" if tag else layer)


def degradation_table(sims):
    """Estimated total degradation of every fitted simulation, the simulations without degradation first."""
    d = sims[sims["has_summary_simstudy"].astype(str).str.lower().isin(["true", "1"])].copy()
    d = d[d["fit_status"].astype(str).str.startswith("fitted") | d["drift_slope"].notna()]
    d["total"] = np.exp((d["n_fov"] - 1) * d["drift_slope"]) - 1
    data = [d.loc[d["condition"] == condition, "total"].dropna().values for condition in ("raw", "degraded")]
    return pd.DataFrame({"condition": ["raw"] * len(data[0]) + ["degraded"] * len(data[1]),
                         "estimated_total_degradation": np.concatenate(data)})


def detection_table(rates_of):
    """Rows of figure2N_source_data.csv. rates_of maps a layer to its detection_rates.csv as a table, or to
    None when the layer has no refit."""
    empty = dict(condition="", n_simulations="", n_detected="", detection_rate="", wilson95_lower="",
                 wilson95_upper="", shown_as="no data")
    rows = []
    for layer in LAYERS:
        table = rates_of.get(layer)
        if layer in NOT_IN_SIMULATIONS:
            rows.append(dict(empty, layer=layer, reason=NOT_IN_SIMULATIONS[layer]))
            continue
        if table is None:
            rows.append(dict(empty, layer=layer, reason=NO_MODEL))
            continue
        t = table[(table["simulation_set"] == "simulations_with_simstudy_summary") & (table["technology"] == "all")]
        fitted = t["n_library_size_class"].sum() + t["n_pearson_residual_class"].sum()
        for _, r in t.iterrows():
            if fitted == 0:
                rows.append(dict(empty, layer=layer, condition=r["condition"], n_simulations=int(r["n_simulations"]),
                                 reason=NO_MODEL))
            else:
                rows.append(dict(layer=layer, condition=r["condition"], n_simulations=int(r["n_simulations"]),
                                 n_detected=int(r["n_detected"]), detection_rate=r["detection_rate"],
                                 wilson95_lower=r["wilson95_lower"], wilson95_upper=r["wilson95_upper"],
                                 shown_as="bar", reason=""))
    return pd.DataFrame(rows, columns=COLUMNS)


def read_refits(refits, tag=""):
    """The detection table of every layer (None for a layer without one) and the per-simulation table of the
    raw counts. Stops when the refit folder holds no detection table at all or no per-simulation table."""
    rates_of = {}
    for layer in LAYERS:
        path = os.path.join(layer_folder(refits, layer, tag), RATES_FILE)
        rates_of[layer] = pd.read_csv(path) if os.path.exists(path) else None
    if all(table is None for table in rates_of.values()):
        raise SystemExit(f"no {RATES_FILE} in a layer folder <layer>{'_' + tag if tag else ''} under {refits}: "
                         "nothing written")
    per_simulation = os.path.join(layer_folder(refits, "none", tag), PER_SIMULATION_FILE)
    if not os.path.exists(per_simulation):
        raise SystemExit(f"{per_simulation} not found: nothing written")
    return rates_of, pd.read_csv(per_simulation, low_memory=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refits", required=True, help="folder with one refit folder per layer")
    ap.add_argument("--tag", default="", help="suffix of the refit folders: <layer>_<tag>")
    ap.add_argument("--out", default=None, help="folder of the two tables (default <BISTRO_FIGURES_DIR>/figure2)")
    args = ap.parse_args()
    rates_of, simulations = read_refits(args.refits, args.tag)
    detection = detection_table(rates_of)
    degradation = degradation_table(simulations)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        out = args.out
    else:
        from bistro_benchmark_paths import figure_path
        out = figure_path("figure2")
    detection.to_csv(os.path.join(out, "figure2N_source_data.csv"), index=False)
    degradation.to_csv(os.path.join(out, "figure2M_source_data.csv"), index=False)
    print("layers with bars:", sorted(detection.loc[detection["shown_as"] == "bar", "layer"].unique()),
          "| no data:", sorted(detection.loc[detection["shown_as"] == "no data", "layer"].unique()))
    print(degradation.groupby("condition")["estimated_total_degradation"].agg(["size", "median"]).to_string())


if __name__ == "__main__":
    main()
