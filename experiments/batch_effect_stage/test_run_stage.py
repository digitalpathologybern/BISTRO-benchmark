"""Tests of run_stage.py on a small synthetic checkout and run folder (in process, no network,
no cluster; the command of the stage is built and never executed).

Run: python -m pytest -p no:cacheprovider experiments/batch_effect_stage/test_run_stage.py
"""

import argparse
import os

import pytest

import run_stage

CONFIG = """params {{
    zarrFile            = '{zarr}'
    tissueAnnotation    = '{tissue}'
    heAlignmentPath     = ''
    // FOV (field of view) order file
    fovOrderPath        = {fov_order}
    pixelSize     = 0.12
    datasetName   = 'toy'
    technology    = 'cosmx'
}}
"""


def make_inputs(tmp_path, fov_order_line, order_file=True):
    """A checkout with one sample config and its FOV order table, the inputs the config names and a
    run folder; returns the arguments of run_stage.build_command."""
    checkout = tmp_path / "BISTRO"
    (checkout / "bin" / "evaluation").mkdir(parents=True)
    (checkout / "bin" / "evaluation" / "batch_effect.py").write_text("")
    (checkout / "sample_configs" / "fov_order").mkdir(parents=True)
    if order_file:
        (checkout / "sample_configs" / "fov_order" / "toy_fov_order.csv").write_text("fov,order\n1,1\n")
    zarr = tmp_path / "data" / "toy.zarr"
    zarr.mkdir(parents=True)
    tissue = tmp_path / "data" / "toy.geojson"
    tissue.write_text("{}")
    (checkout / "sample_configs" / "toy.config").write_text(
        CONFIG.format(zarr=zarr, tissue=tissue, fov_order=fov_order_line))
    (tmp_path / "cohort" / "toy-run" / "norm").mkdir(parents=True)
    (tmp_path / "cohort" / "toy-run" / "norm" / "toy_metadata.csv").write_text("cell\n")
    return argparse.Namespace(
        run="toy-run", root=str(tmp_path / "cohort"), out=str(tmp_path / "out"), bistro=str(checkout),
        config=str(checkout / "sample_configs" / "toy.config"), datasets=None, fov_order=None,
        n_boot_ci=0, save_models="light", diagnostic_fov_ols=False, cpus=1, expect_layers=None)


def fov_order_argument(cmd):
    return cmd[cmd.index("--fov_order") + 1]


def test_resolve_project_dir_replaces_both_spellings():
    assert run_stage.resolve_project_dir("${projectDir}/sample_configs/fov_order/a.csv", "/x/BISTRO") \
        == "/x/BISTRO/sample_configs/fov_order/a.csv"
    assert run_stage.resolve_project_dir("$projectDir/a.csv", "/x/BISTRO/") == "/x/BISTRO/a.csv"


def test_resolve_project_dir_leaves_other_values():
    assert run_stage.resolve_project_dir("/data/order.csv", "/x/BISTRO") == "/data/order.csv"
    assert run_stage.resolve_project_dir("", "/x/BISTRO") == ""


def test_fov_order_of_the_config_points_into_the_checkout(tmp_path):
    args = make_inputs(tmp_path, '"${projectDir}/sample_configs/fov_order/toy_fov_order.csv"')
    cmd, _env, _out, _config, cfg, _n_boot, fov_order = run_stage.build_command(args)
    expected = os.path.join(args.bistro, "sample_configs", "fov_order", "toy_fov_order.csv")
    assert cfg["fovOrderPath"] == "${projectDir}/sample_configs/fov_order/toy_fov_order.csv"
    assert fov_order == expected and os.path.isfile(fov_order)
    assert fov_order_argument(cmd) == expected


def test_fov_order_option_wins_over_the_config(tmp_path):
    args = make_inputs(tmp_path, '"${projectDir}/sample_configs/fov_order/toy_fov_order.csv"')
    other = tmp_path / "other_order.csv"
    other.write_text("fov,order\n1,1\n")
    args.fov_order = str(other)
    cmd = run_stage.build_command(args)[0]
    assert fov_order_argument(cmd) == str(other)


def test_empty_fov_order_adds_no_argument(tmp_path):
    args = make_inputs(tmp_path, "''")
    cmd = run_stage.build_command(args)[0]
    assert "--fov_order" not in cmd


def test_missing_fov_order_table_stops_before_the_command(tmp_path):
    args = make_inputs(tmp_path, '"${projectDir}/sample_configs/fov_order/toy_fov_order.csv"', order_file=False)
    with pytest.raises(SystemExit, match="FOV order file"):
        run_stage.build_command(args)
