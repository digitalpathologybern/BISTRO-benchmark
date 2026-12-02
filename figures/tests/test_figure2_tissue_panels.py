"""Tests of figure2_tissue_panels.py (Figure 2a, 2d and 2g) on a synthetic slide cache written by the test.

In process, without network:
    python -m pytest -p no:cacheprovider figures/tests/test_figure2_tissue_panels.py
The tests that measure text or draw a panel need Arial and are skipped where it is not installed.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure2_tissue_panels as tissue  # noqa: E402

needs_arial = pytest.mark.skipif(not tissue.arial_installed(), reason="Arial is not installed")
PIXEL_UM = 10.0
EXTENT = [0.0, 4000.0, 0.0, 3000.0]              # x0, x1, y0, y1 of the image, micrometres
REGION = (2000.0, 2600.0, 1000.0, 1700.0)


@pytest.fixture(autouse=True)
def default_style():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        yield
        plt.close("all")


def he_image():
    """Glass of level 240 around a block of tissue, with a bright hole inside the tissue that is too small to
    count as open glass."""
    rgb = np.full((300, 400, 3), 240, np.uint8)
    rgb[60:240, 80:330] = (200, 120, 170)
    rgb[100:104, 100:104] = 238
    return rgb


def write_cache(folder, run, kind, labels, n_cells=3000, seed=0):
    rng = np.random.default_rng(seed)
    target = Path(folder) / run
    target.mkdir(parents=True)
    if kind == "xenium_he":
        rgb = he_image()
        alpha = np.full(rgb.shape[:2], 255, np.uint8)
    else:
        rgb = np.zeros((300, 400, 3), np.uint8)
        rgb[60:240, 80:330] = rng.integers(20, 255, (180, 250, 3))
        alpha = np.zeros(rgb.shape[:2], np.uint8)
        alpha[40:260, 60:350] = 255
    np.savez(target / "image.npz", rgba=np.dstack([rgb, alpha]), extent=np.array(EXTENT))
    cells = pd.DataFrame({"x_um": rng.uniform(800, 3300, n_cells), "y_um": rng.uniform(600, 2400, n_cells),
                          "r_um": rng.uniform(4, 8, n_cells), "label": rng.choice(labels, n_cells)})
    cells.loc[::50, "label"] = None
    cells.to_parquet(target / "cells.parquet")
    meta = dict(run=run, name="Slide", platform="Xenium" if kind == "xenium_he" else "MERSCOPE",
                annotation_source="pathologist" if kind == "xenium_he" else "published",
                image=dict(kind=kind, channels=[] if kind == "xenium_he" else [["DAPI", "#00FFFF"]]),
                image_info=dict(pixel_um=PIXEL_UM))
    (target / "slide.json").write_text(json.dumps(meta))
    return cells


def test_whiten_glass_changes_the_open_glass_only():
    rgb = he_image()
    out, glass = tissue.whiten_glass(rgb, PIXEL_UM, **tissue.WHITEN)
    assert (out[glass] == 255).all()
    assert glass[:50].all() and glass[:, :70].all()
    assert not glass[60:240, 80:330].any()
    np.testing.assert_array_equal(out[60:240, 80:330], rgb[60:240, 80:330])
    np.testing.assert_array_equal(out[~glass], rgb[~glass])


def test_block_mean_repeats_the_last_row_and_column():
    rgb = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    out = tissue.block_mean(rgb, 2)
    assert out.shape == (3, 4, 3)
    np.testing.assert_array_equal(out[0, 0], np.rint(rgb[:2, :2].reshape(-1, 3).mean(axis=0)))
    np.testing.assert_array_equal(out[2, 3], rgb[4, 6])


@needs_arial
def test_key_rows_use_one_line_when_it_fits_and_two_otherwise():
    labels = ["Fat", "Inflammation", "Necrosis", "Stroma/Fibrotic"]
    rows, need, widths = tissue.key_rows(labels, None, 200.0)
    assert rows == [labels] and need == pytest.approx(tissue.row_mm(labels, widths))
    rows, need, _ = tissue.key_rows(labels, None, 30.0)
    assert len(rows) == 2 and rows[0] + rows[1] == labels
    assert need < tissue.row_mm(labels, widths)
    numbered = ["1", "2", "10", "11"]
    rows, need, widths = tissue.key_rows(numbered, "Niche", 12.0)
    assert len(set(widths.values())) == 1
    assert need == pytest.approx(tissue.text_mm("Niche") + tissue.KEY_LEAD_GAP
                                 + max(tissue.row_mm(row, widths) for row in rows))


@needs_arial
@pytest.mark.parametrize("kind", ["xenium_he", "merscope_mosaic"])
def test_panel_from_a_synthetic_cache(tmp_path, kind):
    labels = ["Fat", "Necrosis", "Inflammation"] if kind == "xenium_he" else ["1", "2", "3", "4"]
    cells = write_cache(tmp_path / "cache", "Slide-run", kind, labels)
    spec = dict(run="Slide-run", region=REGION, overview="band", key_lead=None if kind == "xenium_he" else "Niche")
    out = tmp_path / "panels"
    out.mkdir()
    record = tissue.draw_panel("d", spec, str(tmp_path / "cache"), str(out))
    for suffix in (".pdf", ".svg", ".png"):
        assert (out / f"figure2d{suffix}").stat().st_size > 0
    image = plt.imread(out / "figure2d.png")
    assert image.shape[1] == pytest.approx(88.0 / 25.4 * 300, abs=1)
    assert image.shape[0] == pytest.approx(43.0 / 25.4 * 300, abs=1)
    assert image[..., 3][:, :int(tissue.LEFT_EMPTY * 300 / 25.4)].max() == 0
    assert json.loads((out / "figure2d_region.json").read_text()) == json.loads(json.dumps(record))
    rx0, rx1, ry0, ry1 = REGION
    inside = cells[(cells.x_um >= rx0) & (cells.x_um <= rx1) & (cells.y_um >= ry0) & (cells.y_um <= ry1)]
    assert record["canvas_mm"] == [88.0, 43.0]
    assert record["magnified"]["cells_in_region"] == len(inside)
    assert record["magnified"]["discs_drawn"] >= len(inside)
    assert sum(record["magnified"]["cells_per_class"].values()) == len(inside)
    assert record["magnified"]["background"] == ("white" if kind == "xenium_he" else "black")
    assert record["overview"]["block_mean"] == 1
    assert record["key"]["lead"] == spec["key_lead"]
    svg = (out / "figure2d.svg").read_text()
    assert svg.count("<image") == 1 and "image-rendering" not in svg
    if kind == "xenium_he":
        assert record["overview"]["image_pixels"] == [400, 300]
        assert record["overview"]["glass_to_white"]["pixels_changed_outside_the_glass"] == 0
    else:
        assert record["overview"]["image_pixels"] == [290, 220]
        assert record["overview"]["pixels_outside_imaged_area_not_black"] == 0
        assert tissue.box_is_rgb_black(str(out / "figure2d.pdf"))


@needs_arial
def test_image_resolution_options(tmp_path):
    write_cache(tmp_path / "cache", "Slide-run", "xenium_he", ["Fat", "Necrosis"])
    spec = dict(run="Slide-run", region=REGION, overview="band")
    out = tmp_path / "panels"
    out.mkdir()
    full = tissue.draw_panel("d", spec, str(tmp_path / "cache"), str(out))["overview"]
    blocks = tissue.draw_panel("d", dict(spec, image_dpi=full["image_dpi"] / 2), str(tmp_path / "cache"), str(out))
    assert blocks["overview"]["block_mean"] == 2 and blocks["overview"]["image_pixels"] == [200, 150]
    resampled = tissue.draw_panel("d", dict(spec, resample_dpi=100.0), str(tmp_path / "cache"), str(out))
    assert resampled["overview"]["block_mean"] == 1
    assert resampled["overview"]["image_dpi"] == pytest.approx(100.0, abs=1.0)
    every_pixel = tissue.draw_panel("d", dict(spec, resample_dpi=100.0), str(tmp_path / "cache"), str(out),
                                    resample_dpi=0)
    assert every_pixel["overview"]["image_pixels"] == [400, 300]


@needs_arial
def test_region_outside_the_image_stops(tmp_path):
    write_cache(tmp_path / "cache", "Slide-run", "xenium_he", ["Fat"])
    spec = dict(run="Slide-run", region=(3500.0, 4500.0, 1000.0, 1700.0), overview="band")
    with pytest.raises(SystemExit, match="not inside the image"):
        tissue.draw_panel("d", spec, str(tmp_path / "cache"), str(tmp_path))
