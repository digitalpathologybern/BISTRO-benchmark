"""Tests of the guard of plot_fov_provenance.py: a final figure is drawn only from the
batch-effect model with layer classes and its bootstrap intervals; a summary without
the class columns is never labelled as that model.

In process, on synthetic files, without network:
  python -m pytest -p no:cacheprovider test_plot_fov_provenance_guard.py
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_fov_provenance as pfp  # noqa: E402
from common import RUNS, PSEUDO_BATCH_DIR  # noqa: E402

LAYERS = ["none", "areaNorm", "deseq2", "spanorm-logpac", "scran", "tmm"]


def plain_summary(shift=0.0):
    """A summary as the model without layer classes writes it."""
    return pd.DataFrame({
        "layer": LAYERS,
        "aic_no_fov": [1000.0 + 10 * i + shift for i in range(len(LAYERS))],
        "var_random_intercept_reml": [0.10, 0.20, 0.08, 0.01, 1e-17, 0.03],
        "var_ci_lower": [0.05, 0.10, 0.04, 0.005, 1e-23, 0.02],
        "var_ci_upper": [0.15, 0.30, 0.12, 0.02, 1e-16, 0.04],
        "ci_method": "bootstrap_cluster",
    })


def class_summary(n_boot=200, aic_shift=2.0):
    """A summary as the model with layer classes writes it; n_boot = 0 is its preview mode."""
    s = plain_summary(aic_shift)
    s["response_class"] = ["library_size"] * 4 + ["constant_sum", "library_size"]
    s["fit_status"] = ["fitted"] * 4 + ["not_applicable_constant_library_size", "fitted"]
    s["code_version"] = "abc1234"
    s["n_boot_ci"] = n_boot
    s["n_cells"] = 1000
    if n_boot == 0:
        s[["var_ci_lower", "var_ci_upper"]] = float("nan")
        s["ci_method"] = "none"
    s.loc[s["layer"] == "scran", ["var_random_intercept_reml", "aic_no_fov"]] = float("nan")
    return s


def cohort(tmp_path, vendor, where="root", skip=()):
    """A pseudo root, a vendor root and an agreement table for the seven slides.
    `vendor` maps a run to its vendor-side summary (one table for all when it is
    a DataFrame)."""
    pseudo_root, root = tmp_path / "pseudo", tmp_path / where
    rows = []
    for run, platform, slide in RUNS:
        d = pseudo_root / run / PSEUDO_BATCH_DIR
        d.mkdir(parents=True)
        plain_summary().to_csv(d / f"{slide}_batch_effect_summary.csv", index=False)
        table = vendor if isinstance(vendor, pd.DataFrame) else vendor.get(run)
        if table is not None and run not in skip:
            d = (root / run / "evaluation" / "batch_effect") if where == "root" else root / run
            d.mkdir(parents=True)
            table.to_csv(d / f"{slide}_batch_effect_summary.csv", index=False)
        rows.append({"run": run, "platform": platform, "slide": slide, "n_pseudo": 20,
                     "n_vendor": 70, "cells_archive": 1000, "cells_current": 1000})
    agreement = tmp_path / "agreement.csv"
    pd.DataFrame(rows).to_csv(agreement, index=False)
    return str(agreement), str(pseudo_root), str(root)


def checked(tmp_path, vendor, **kw):
    agreement, pseudo_root, root = cohort(tmp_path, vendor, **kw)
    table, _, side = pfp.panel_c_table(pd.read_csv(agreement), root, pseudo_root, None)
    return table, side


def run_main(tmp_path, vendor, *extra):
    agreement, pseudo_root, root = cohort(tmp_path, vendor)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as stop:
        pfp.main(["--agreement", agreement, "--pseudo-root", pseudo_root, "--root", root,
                     "--out", str(out), *extra])
    return str(stop.value), out


def test_final_refuses_the_model_without_layer_classes(tmp_path):
    message, out = run_main(tmp_path, plain_summary(), "--tag", "final")
    assert "lacks the columns" in message and pfp.PLAIN_MODEL in message
    assert "response_class" in message
    assert not out.exists()  # nothing written


def test_final_refuses_the_class_model_without_intervals(tmp_path):
    message, out = run_main(tmp_path, class_summary(n_boot=0), "--tag", "final")
    assert "no bootstrap interval" in message
    assert not out.exists()


def test_final_refuses_a_missing_slide(tmp_path):
    table, side = checked(tmp_path, class_summary(), skip=(RUNS[2][0],))
    problems = pfp.final_problems(table, side, True)
    assert len(problems) == 1 and RUNS[2][2] in problems[0]


def test_final_accepts_the_class_model_with_intervals(tmp_path):
    table, side = checked(tmp_path, class_summary())
    assert pfp.final_problems(table, side, True) == []
    assert pfp.vendor_model_of(side) == pfp.CLASS_MODEL
    assert pfp.interval_methods(table) == ["bootstrap_cluster"]
    drawn = table[table["drawn"]]
    assert set(drawn["layer"]) == {"none", "areaNorm", "deseq2", "spanorm-logpac"}
    assert (drawn["layer_check"] == "same").all()  # the AIC differs by the 2 of one parameter


def test_final_needs_a_root(tmp_path):
    agreement, pseudo_root, _ = cohort(tmp_path, class_summary())
    with pytest.raises(SystemExit) as stop:
        pfp.main(["--agreement", agreement, "--pseudo-root", pseudo_root,
                     "--out", str(tmp_path / "out"), "--tag", "final"])
    assert "--root is not given" in str(stop.value)
    table, side = checked(tmp_path / "again", class_summary())
    assert pfp.final_problems(table, side, False) == [pfp.NO_ROOT]


def test_a_tag_is_required():
    with pytest.raises(SystemExit):
        pfp.parse_args(["--agreement", "a.csv", "--out", "o"])


def test_a_preview_cannot_be_tagged_final(tmp_path):
    message, _ = run_main(tmp_path, plain_summary(), "--tag", "final-v2", "--preview")
    assert "preview cannot carry a tag" in message


def test_the_legend_names_the_model_of_the_files(tmp_path):
    _, side = checked(tmp_path, plain_summary())
    assert pfp.vendor_model_of(side) == pfp.PLAIN_MODEL


def test_two_models_are_never_drawn_together(tmp_path):
    vendor = {run: class_summary() for run, _, _ in RUNS}
    vendor[RUNS[0][0]] = plain_summary()
    _, side = checked(tmp_path, vendor)
    with pytest.raises(SystemExit) as stop:
        pfp.vendor_model_of(side)
    assert "two models" in str(stop.value)


def test_a_recomputed_layer_is_flagged(tmp_path):
    vendor = {run: class_summary() for run, _, _ in RUNS}
    other = class_summary()
    other.loc[other["layer"] == "spanorm-logpac", "aic_no_fov"] -= 3721.0
    vendor[RUNS[2][0]] = other
    table, side = checked(tmp_path, vendor)
    flagged = table[table["drawn"] & (table["layer_check"] == "differs")]
    assert list(zip(flagged["run"], flagged["layer"])) == [(RUNS[2][0], "spanorm-logpac")]
    assert pfp.final_problems(table, side, True) == []  # flagged in the figure, not refused


def test_other_cells_are_flagged(tmp_path):
    other = class_summary()
    other["n_cells"] = 990
    table, _ = checked(tmp_path, other)
    assert (table.loc[table["drawn"], "layer_check"] == "differs").all()


def test_the_source_data_of_c_name_every_layer(tmp_path):
    table, _ = checked(tmp_path, class_summary())
    shown = table["drawn"] & (table["layer"] == "none")
    out = pfp.source_data_c(table, shown)
    columns = list(out.columns)
    assert columns[columns.index("layer") + 1] == "normalization"
    names = dict(zip(out["layer"], out["normalization"]))
    assert names["none"] == "Raw counts" and names["areaNorm"] == "Area"
    assert names["deseq2"] == "DESeq2" and names["spanorm-logpac"] == "SpaNorm-logpac"
    assert names["scran"] == "scran"
    assert out["drawn"].sum() == len(RUNS)
    # the values of the table are carried over unchanged
    pd.testing.assert_series_equal(out["tau2_vendor"], table["tau2_vendor"])
