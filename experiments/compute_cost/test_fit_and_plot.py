"""Tests of fit_and_plot.py on small synthetic tables (in process, no network; figures are drawn
with the Agg backend into a temporary folder).

Run: python -m pytest -p no:cacheprovider experiments/compute_cost/test_fit_and_plot.py

The per-step table holds three benchmark slides. Per slide and process, CPU hours are a base
value times a factor of the slide (1, 2 or 4); the niche step is niche_identification plus
niche_pairwise_ari, and the whole run of a slide is 3 times the square root of its cell count,
so the power law of panel A has exponent 0.5 exactly. HVG is highly variable gene and FOV
field of view in the process names and row labels.
"""

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

import fit_and_plot as fp

SLIDES = [("CosMx-NormalPancreas-18k", "CosMx", 40_000, 1.0), ("Xenium-Colon-300", "Xenium", 160_000, 2.0),
          ("MERFISH-Brain-1K", "MERSCOPE", 640_000, 4.0)]
BASE = {"readZarr": 0.5, "assignFOV": 0.01, "noneNorm": 2.0, "cpmNorm": 3.0, "hvg_selection": 1.0,
        "niche_identification": 40.0, "niche_pairwise_ari": 0.02, "insitutype_annotation": 4.0,
        "hvg_benchmark": 600.0, "generate_report": 0.03}


def per_step(with_niche=True):
    """The per-step table as fit_and_plot.py holds it after reading: per_run_process.csv joined with the
    platform and the cell count of each run."""
    rows = []
    for run, platform, cells, factor in SLIDES:
        for process, hours in BASE.items():
            if process in fp.NICHE and not with_niche:
                continue
            rows.append({"run": run, "platform": platform, "cells": cells, "process": process,
                         "attempt_kind": "final", "n_completed": 1, "n_attempts": 1,
                         "alloc_cpus": "8" if process == "niche_identification" else "2",
                         "alloc_cpu_h_completed": hours * factor, "used_cpu_h_completed": hours * factor / 2,
                         "maxrss_gb_completed": 1.0})
    return pd.DataFrame(rows)


def write_tables(folder, with_niche=True):
    """per_run.csv and per_run_process.csv with the columns account_cohort.py writes that the figure reads."""
    folder.mkdir()
    per_run().to_csv(folder / "per_run.csv", index=False)
    per_step(with_niche).drop(columns=["platform", "cells"]).to_csv(folder / "per_run_process.csv", index=False)
    return str(folder / "per_run.csv")


def per_run():
    return pd.DataFrame([{"run": run, "attempt_kind": "final", "pipeline_status": "completed", "platform": platform,
                          "cells": cells, "genes": 300, "fovs": 10, "alloc_cpu_h_completed": 3 * math.sqrt(cells),
                          "used_cpu_h_completed": 2 * math.sqrt(cells), "driver_wall_h": 5.0, "peak_rss_gb": 9.0,
                          "peak_rss_process": "noneNorm"} for run, platform, cells, _ in SLIDES])


def test_niche_processes_are_one_row():
    per, small = fp.step_table(per_step())
    niche = per[per["step"] == "__niche"].set_index("run")["alloc_cpu_h_completed"]
    for run, _, _, factor in SLIDES:
        assert niche[run] == pytest.approx((40.0 + 0.02) * factor)
    row = per[per["step"] == "__niche"].iloc[0]
    assert row["step_tick"] == "spatial niches"
    assert row["processes"] == "niche_identification; niche_pairwise_ari"


def test_other_steps_hold_no_niche_process():
    per, small = fp.step_table(per_step())
    assert small == ["assignFOV", "generate_report"]
    other = per[per["step"] == "__other"]
    assert set(other["processes"]) == {"assignFOV; generate_report"}
    assert other.set_index("run")["alloc_cpu_h_completed"]["Xenium-Colon-300"] == pytest.approx(0.04 * 2)


def test_table_without_niche_rows_has_no_niche_row():
    with_step, _ = fp.step_table(per_step())
    without, small = fp.step_table(per_step(with_niche=False))
    assert "__niche" not in set(without["step"])
    assert small == ["assignFOV", "generate_report"]
    rest = with_step[with_step["step"] != "__niche"].reset_index(drop=True)
    pd.testing.assert_frame_equal(rest, without.reset_index(drop=True))


def test_rows_of_panel_b_follow_their_median():
    fig, ax = plt.subplots()
    fp.panel_b(ax, per_step())
    labels = [t.get_text() for t in ax.get_yticklabels()]
    plt.close(fig)
    assert labels == ["HVG benchmark", "spatial niches", "normalization", "annotation", "HVG selection",
                      "data loading", "other steps"]


def test_figure_and_source_data(tmp_path):
    out = tmp_path / "out"
    fp.main(["--cohort-per-run", write_tables(tmp_path / "tables"), "--out", str(out)])
    for name in ("compute_cost_figure.pdf", "compute_cost_figure.png", "compute_cost_figure.svg", "fits.csv",
                 "source_data.xlsx", "source_data_a_slides.csv", "source_data_b_steps_shown.csv",
                 "source_data_b_steps.csv"):
        assert os.path.getsize(out / name) > 0
    fits = pd.read_csv(out / "fits.csv")
    drawn = fits[(fits["panel"] == "a") & (fits["y"] == "alloc_cpu_h") & (fits["x"] == "cells")
                 & (fits["cost_of"] == "whole run")].iloc[0]
    assert drawn["slope"] == pytest.approx(0.5) and drawn["r2"] == pytest.approx(1.0) and drawn["n"] == 3
    shown = pd.read_csv(out / "source_data_b_steps_shown.csv")
    niche = shown[shown["step"] == "spatial niches"]
    assert len(niche) == 3 and set(niche["processes"]) == {"niche_identification; niche_pairwise_ari"}
    slides = pd.read_csv(out / "source_data_a_slides.csv")
    assert list(slides["niche_identification_alloc_cpus"]) == [8, 8, 8]
    assert list(slides["slide"]) == ["NormalPancreas-18k", "HealthyColon-300", "Brain-1k"]


def test_source_data_of_tables_without_the_niche_step(tmp_path):
    out = tmp_path / "out"
    fp.main(["--cohort-per-run", write_tables(tmp_path / "tables", with_niche=False), "--out", str(out)])
    assert "niche_identification_alloc_cpus" not in pd.read_csv(out / "source_data_a_slides.csv").columns
    assert "spatial niches" not in set(pd.read_csv(out / "source_data_b_steps_shown.csv")["step"])
