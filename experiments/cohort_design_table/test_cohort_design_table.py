"""In-process tests of the helpers of this folder (no network, no cluster, no file of the cohort)."""
import numpy as np
import pandas as pd
import pytest

from batch_effect_values import bh_qvalues, main as values_main
from build_design_table import disease_state, is_antisense, parse_tile_label, read_config, tex, tile_pitch


def test_bh_matches_hand_computation():
    p = [0.01, 0.04, 0.03, 0.20]
    # sorted: 0.01, 0.03, 0.04, 0.20 -> 0.04, 0.06, 0.0533, 0.20 -> monotone: 0.04, 0.0533, 0.0533, 0.20
    np.testing.assert_allclose(bh_qvalues(p), [0.04, 0.16 / 3, 0.16 / 3, 0.20])


def test_bh_is_capped_and_order_free():
    p = np.array([0.9, 0.001, 0.5, 0.02, 0.8])
    q = bh_qvalues(p)
    assert q.max() <= 1 and np.all(q >= p)
    perm = np.array([3, 0, 4, 1, 2])
    np.testing.assert_allclose(bh_qvalues(p[perm]), q[perm])


def test_tile_labels_count_like_spreadsheet_columns():
    assert parse_tile_label("A1") == (1, 1)
    assert parse_tile_label("Z13") == (26, 13)
    assert parse_tile_label("AA13") == (27, 13)
    assert parse_tile_label("UNASSIGNED") is None


def test_tile_pitch_of_a_regular_grid():
    origins = {}
    for r, row in enumerate(["A", "B", "C"]):
        for c in range(1, 5):
            origins[f"{row}{c}"] = (600.0 * c + 2.0 * r, 720.0 * r + 1.0 * c)
    px, py, n = tile_pitch(origins)
    assert (round(px, 6), round(py, 6), n) == (600.0, 720.0, 12)


def test_read_config_skips_comments(tmp_path):
    f = tmp_path / "x.config"
    f.write_text("// zarrFile = 'no'\nparams.fovMap = '/a/b.csv'\nparams {\n    zarrFile = '/data/x.zarr'\n"
                 "    technology          = 'CosMx'\n    // technology = 'Xenium'\n}\n")
    cfg = read_config(str(f))
    assert cfg == {"fovMap": "/a/b.csv", "zarrFile": "/data/x.zarr", "technology": "CosMx"}


def test_tex_escapes_and_minus():
    assert tex("R&D 50% a_b") == r"R\&D 50\% a\_b"
    assert tex("601.6 × 875.2 µm") == r"601.6 $\times$ 875.2 \textmu{}m"
    assert tex("(r = -0.75)") == "(r = $-$0.75)"
    assert tex("whole-transcriptome") == "whole-transcriptome"


def test_bh_refuses_an_incomplete_family():
    with pytest.raises(ValueError):
        bh_qvalues([0.01, np.nan, 0.2])


def test_antisense_probes_are_not_gene_targets():
    assert is_antisense("antisense_ADCY4") and not is_antisense("ADCY4")


def test_disease_state_is_the_second_item_of_the_tissue_cell():
    assert disease_state("Liver; hepatocellular carcinoma; FFPE") == "hepatocellular carcinoma"
    assert disease_state("Liver") == "not reported"


# ---- batch_effect_values.py on synthetic stage folders
P_TREND = [0.001, 0.002, 0.036, 0.0441, 0.6]  # Benjamini-Hochberg q: 0.005, 0.005, 0.0551, 0.0551, 0.6


def write_stage(tmp_path, edit=None):
    """Five slides with two layers each; edit(run index, frame) may change or drop the frame of a slide."""
    runs = tmp_path / "datasets.csv"
    runs.write_text("run,platform\n" + "".join(f"slide{i},CosMx\n" for i in range(5)))
    stage = tmp_path / "stage"
    for i, p in enumerate(P_TREND):
        d = pd.DataFrame(dict(
            layer=["none", "tmm"], fit_status="fitted", response_class="library_size", lrt_pvalue=[1e-9, 1e-8],
            icc_reml=[0.10, 0.08], drift_pearson_r=[0.3, 0.2], drift_pearson_p=[p, 0.5], drift_axis="rank",
            drift_response="random_intercept", n_fov=50, code_version="abc1234"))
        if edit:
            d = edit(i, d)
        if d is not None:
            (stage / f"slide{i}").mkdir(parents=True)
            d.to_csv(stage / f"slide{i}" / f"slide{i}_batch_effect_summary.csv", index=False)
    return ["--stage-root", str(stage), "--runs", str(runs), "--out", str(tmp_path / "out"), "--label", "test"]


def trend_value(tmp_path):
    v = pd.read_csv(tmp_path / "out" / "batch_effect_values.csv").set_index("quantity")
    return v.loc["slides with a trend along the FOV index", "value"], v.loc["slides with a trend along the FOV index", "status"]


def test_values_count_slides_of_a_complete_family(tmp_path):
    assert values_main(write_stage(tmp_path)) == 0
    assert trend_value(tmp_path) == ("2 of 5", "complete")
    v = pd.read_csv(tmp_path / "out" / "batch_effect_values.csv").set_index("quantity")
    assert v.loc["slides with an unadjusted trend p below the threshold", "value"] == "4 of 5"
    assert v.loc["normalization layers, raw counts excluded", "value"] == "1"


@pytest.mark.parametrize("edit", [
    lambda i, d: None if i == 2 else d,                                                    # no summary
    lambda i, d: d[d.layer != "none"] if i == 2 else d,                                    # no raw-count row
    lambda i, d: pd.concat([d, d[d.layer == "none"]]) if i == 2 else d,                    # raw-count row twice
    lambda i, d: d.assign(drift_pearson_p=np.nan) if i == 2 else d,                        # trend p missing
    lambda i, d: d.assign(fit_status="failed") if i == 2 else d,                           # raw counts not fitted
    lambda i, d: d.assign(drift_response="relative_bias") if i == 2 else d,                # trend of another response
    lambda i, d: d.assign(drift_axis="fov_id") if i == 2 else d,                           # trend along another axis
    lambda i, d: d.drop(columns="drift_response") if i == 2 else d,                        # response not stated
])
def test_values_write_no_count_when_a_slide_cannot_enter(tmp_path, edit):
    assert values_main(write_stage(tmp_path, edit)) == 1
    value, status = trend_value(tmp_path)
    assert value == "not computable" and status.startswith("not computable: 1 of 5 slides") and "slide2" in status
