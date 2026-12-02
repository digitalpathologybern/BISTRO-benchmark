"""Geometry of the panels of the niche figure that are drawn alone (supp_figure_niches.py --panel)."""
import io
import math

import numpy as np
import pytest

import supp_figure_niches as fig
from supp_figure_niches import Normalize, ScalarMappable, plt, to_rgb

KEY_WIDTHS = [17.6, 15.0, 5.8, 9.7, 11.7, 15.9]   # text widths of six key entries, mm
SPAN = (9000.0, 6200.0)                            # extent of a slide, micrometres


def test_key_columns_one_row():
    em = fig.FS_SMALL * fig.PT
    width, rows = fig.key_columns([10.0, 20.0, 30.0], 3)
    assert rows == 1
    assert width == pytest.approx(60.0 + 3 * 1.4 * em + 2 * 1.2 * em)


def test_key_columns_fills_the_first_columns_first():
    em = fig.FS_SMALL * fig.PT
    # five entries in three columns: two, two and one entries
    width, rows = fig.key_columns([10.0, 20.0, 5.0, 6.0, 30.0], 3)
    assert rows == 2
    assert width == pytest.approx(20.0 + 6.0 + 30.0 + 3 * 1.4 * em + 2 * 1.2 * em)


def test_key_columns_more_columns_than_entries():
    em = fig.FS_SMALL * fig.PT
    width, rows = fig.key_columns([10.0, 20.0], 4)
    assert rows == 1
    assert width == pytest.approx(30.0 + 2 * 1.4 * em + 1.2 * em)


@pytest.mark.parametrize('size', [(118.0, 46.0), (182.0, 50.0), (130.0, 40.0)])
def test_maps_panel_key_on_the_row_of_the_scale_bar(size):
    width, height = size
    geo = fig.maps_panel_geometry(width, height, *SPAN, KEY_WIDTHS)
    m = fig.PANEL_MARGIN
    assert geo['key'] == 'row'
    # the maps keep the shape of the slide and lie within the page
    assert geo['map_w'] / geo['map_h'] == pytest.approx(SPAN[0] / SPAN[1])
    assert geo['x0'] >= m - 1e-9
    assert geo['x0'] + 3 * geo['map_w'] + 2 * geo['gap'] <= width - m + 1e-9
    assert geo['height'] <= height + 1e-9
    assert geo['height'] == pytest.approx(geo['top'] + geo['map_h'] + geo['bar_row'] + m)
    # the key ends at the right edge of the last map and leaves PANEL_KEY_GAP after the scale bar
    key_w, _ = fig.key_columns(KEY_WIDTHS, len(KEY_WIDTHS))
    bar_end = geo['x0'] + 1000.0 * geo['map_w'] / SPAN[0] + 1.0 + fig.text_mm('1 mm', fig.FS_SMALL)
    key_x0 = geo['x0'] + 3 * geo['map_w'] + 2 * geo['gap'] - key_w
    assert key_x0 - bar_end >= fig.PANEL_KEY_GAP - 1e-9


def test_maps_panel_as_wide_as_the_page_when_the_height_allows():
    geo = fig.maps_panel_geometry(118.0, 46.0, *SPAN, KEY_WIDTHS)
    assert geo['x0'] == pytest.approx(fig.PANEL_MARGIN)
    assert geo['map_w'] == pytest.approx((118.0 - 2 * fig.PANEL_MARGIN - 2 * fig.PANEL_MAP_GAP) / 3)


def test_maps_panel_key_below_on_a_narrow_page():
    width, height = 90.0, 46.0
    geo = fig.maps_panel_geometry(width, height, *SPAN, KEY_WIDTHS)
    assert geo['key'] == 'below'
    key_w, rows = fig.key_columns(KEY_WIDTHS, geo['key_cols'])
    assert key_w <= width - 2 * fig.PANEL_MARGIN
    assert rows > 1
    # one column more would not fit the page
    wider, _ = fig.key_columns(KEY_WIDTHS, geo['key_cols'] + 1)
    assert wider > width - 2 * fig.PANEL_MARGIN
    assert geo['height'] <= height + 1e-9
    assert geo['height'] == pytest.approx(geo['top'] + geo['map_h'] + geo['bar_row'] + 0.8 + rows * fig.KEY_ROW
                                          + fig.PANEL_MARGIN)


def test_maps_panel_limited_by_the_height():
    geo = fig.maps_panel_geometry(182.0, 30.0, *SPAN, KEY_WIDTHS)
    assert geo['height'] == pytest.approx(30.0)
    # centred: the same white space left and right of the maps
    right = 182.0 - (geo['x0'] + 3 * geo['map_w'] + 2 * geo['gap'])
    assert right == pytest.approx(geo['x0'])


@pytest.mark.parametrize('size', [(62.0, 46.0), (70.0, 50.0), (90.0, 40.0)])
def test_enrichment_panel_within_the_page(size):
    width, height = size
    region_w, n = 17.6, 5
    geo = fig.enrichment_panel_geometry(width, height, region_w, n)
    m = fig.PANEL_MARGIN
    angle = math.radians(geo['rotation'])
    x0, x1 = geo['heat_x']
    heat_w = geo['heat_w']
    assert heat_w > 0 and geo['body'] > 0
    # the rotated name of the first region and the niche strip with its axis name start within the page
    assert x0 + heat_w / (2 * n) - region_w * math.cos(angle) >= m - 1e-9
    strip = fig.B_GAP + fig.B_STRIP + 1.5 * fig.PT + fig.line_mm(fig.FS)
    assert x0 - strip >= m - 1e-9
    # the second matrix lies right of the first with room for its strip and axis name
    assert x1 - (x0 + heat_w) >= strip
    # the colour bar lies right of the second matrix, and bar and key end within the page
    assert geo['bar_x'] >= x1 + heat_w + 1.0
    em = fig.FS_SMALL * fig.PT
    key_end = geo['key_x'] + 1.4 * em + fig.text_mm('row maximum', fig.FS_SMALL)
    bar_end = geo['bar_x'] + 1.8 + 2.5 * fig.PT + fig.text_mm('≤ −4', fig.FS_SMALL) + 1.5 * fig.PT + 2 * em
    assert max(key_end, bar_end) <= width - m + 1e-9
    # the axis name below the region names ends within the page
    assert geo['top'] + geo['body'] + geo['label_dy'] <= height - m + 1e-9


def test_enrichment_panel_matrices_grow_with_the_page():
    small = fig.enrichment_panel_geometry(62.0, 46.0, 17.6, 5)
    large = fig.enrichment_panel_geometry(72.0, 50.0, 17.6, 5)
    assert large['heat_w'] > small['heat_w']
    assert large['body'] == pytest.approx(small['body'] + 4.0)


@pytest.fixture
def panel_sizes(monkeypatch):
    """The text sizes of a panel drawn alone."""
    monkeypatch.setattr(fig, 'FS', fig.PANEL_FS)
    monkeypatch.setattr(fig, 'FS_SMALL', fig.PANEL_FS_SMALL)


def test_key_row_follows_the_size_of_the_keys(monkeypatch):
    assert fig.key_row() == pytest.approx(fig.KEY_ROW)
    monkeypatch.setattr(fig, 'FS_SMALL', 2 * fig.KEY_ROW_FS)
    assert fig.key_row() == pytest.approx(2 * fig.KEY_ROW)


@pytest.mark.parametrize('size', [(118.0, 46.0), (132.0, 46.0), (90.0, 46.0), (182.0, 30.0)])
def test_maps_panel_content_centred_over_the_page(size):
    width, height = size
    geo = fig.maps_panel_geometry(width, height, *SPAN, KEY_WIDTHS)
    # the same white space above and below the content, none when the maps are limited by the height
    assert geo['y0'] >= -1e-9
    assert geo['y0'] == pytest.approx((height - geo['height']) / 2)
    assert geo['y0'] + geo['height'] <= height + 1e-9


def test_maps_panel_at_the_panel_text_sizes(panel_sizes):
    width, height = 132.0, 46.0
    widths = [w * fig.PANEL_FS_SMALL / 5.2 for w in KEY_WIDTHS]
    geo = fig.maps_panel_geometry(width, height, *SPAN, widths)
    m = fig.PANEL_MARGIN
    # the label above the maps and the row of the scale bar follow the text sizes
    assert geo['top'] == pytest.approx(m + fig.line_mm(fig.PANEL_FS) + 0.6)
    assert geo['bar_row'] == pytest.approx(1.4 + fig.line_mm(fig.PANEL_FS_SMALL) / 2 + 0.3)
    # the key lies below the scale bar in rows of the height of its text and within the page
    assert geo['key'] == 'below'
    key_w, rows = fig.key_columns(widths, geo['key_cols'])
    assert key_w <= width - 2 * m
    below = geo['bar_row'] + 0.8 + rows * fig.KEY_ROW * fig.PANEL_FS_SMALL / fig.KEY_ROW_FS
    assert geo['height'] == pytest.approx(geo['top'] + geo['map_h'] + below + m)
    assert geo['y0'] + geo['height'] <= height + 1e-9
    assert geo['map_w'] == pytest.approx((width - 2 * m - 2 * fig.PANEL_MAP_GAP) / 3)


def test_enrichment_panel_at_the_panel_text_sizes(panel_sizes):
    width, height = 65.0, 46.0
    region_w, n = 20.3, 5
    geo = fig.enrichment_panel_geometry(width, height, region_w, n)
    m = fig.PANEL_MARGIN
    assert geo['bar_fs'] == fig.PANEL_FS
    assert geo['top'] == pytest.approx(m + fig.line_mm(fig.PANEL_FS) + 0.6)
    assert geo['heat_w'] >= fig.PANEL_B_MIN[0] and geo['body'] >= fig.PANEL_B_MIN[1]
    # the colour bar with its ticks and its name on two lines at the size of the labels, and the key, end
    # within the page
    em = fig.PANEL_FS_SMALL * fig.PT
    key_end = geo['key_x'] + 1.4 * em + fig.text_mm('row maximum', fig.PANEL_FS_SMALL)
    bar_end = geo['bar_x'] + 1.8 + 2.5 * fig.PT + fig.text_mm('≤ −4', fig.PANEL_FS_SMALL) + 1.5 * fig.PT + \
        2 * fig.PANEL_FS * fig.PT
    assert max(key_end, bar_end) <= width - m + 1e-9
    assert geo['top'] + geo['body'] + geo['label_dy'] <= height - m + 1e-9


def pdf_bytes(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format='pdf')
    return buffer.getvalue()


def test_vector_cells_one_rectangle_per_cell():
    colours = np.array([[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                        [(0.0, 0.0, 1.0), (0.5, 0.5, 0.5)],
                        [(0.1, 0.2, 0.3), (0.9, 0.8, 0.7)]])
    figure, ax = plt.subplots()
    cells = fig.vector_cells(ax, colours)
    paths = cells.get_paths()
    assert len(paths) == 6 and not ax.images
    # row by row from the top, each cell centred on its indices
    for k, path in enumerate(paths):
        i, j = divmod(k, 2)
        box = path.get_extents()
        assert (box.x0, box.x1, box.y0, box.y1) == pytest.approx((j - 0.5, j + 0.5, i - 0.5, i + 0.5))
    assert cells.get_facecolor()[:, :3] == pytest.approx(colours.reshape(6, 3))
    assert cells.get_edgecolor()[:, :3] == pytest.approx(colours.reshape(6, 3))
    assert cells.get_linewidth()[0] == pytest.approx(fig.CELL_SEAM)
    # the limits of imshow: the first row at the top
    assert ax.get_xlim() == pytest.approx((-0.5, 1.5))
    assert ax.get_ylim() == pytest.approx((2.5, -0.5))
    plt.close(figure)


def test_vector_cells_and_colour_bar_hold_no_image():
    values = np.array([[-4.0, 0.0, 4.0], [np.nan, 2.0, -2.0]])
    cmap = fig.DIVERGING.copy()
    cmap.set_bad(fig.NO_CELLS)
    norm = Normalize(-fig.ENRICH_LIMIT, fig.ENRICH_LIMIT)
    figure, (ax, cax) = plt.subplots(1, 2)
    cells = fig.vector_cells(ax, cmap(norm(np.ma.masked_invalid(values))))
    # a cell without a value takes the colour of 'no cells', the others the colour of their value
    assert cells.get_facecolor()[3, :3] == pytest.approx(to_rgb(fig.NO_CELLS))
    assert cells.get_facecolor()[2] == pytest.approx(cmap(1.0))
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    assert b'/Subtype /Image' in pdf_bytes(figure)   # the colours of the bar as an image
    fig.vector_colour_bar(bar)
    assert not bar.solids.get_rasterized()
    assert b'/Subtype /Image' not in pdf_bytes(figure)
    plt.close(figure)


def test_image_cells_are_found_in_the_file():
    figure, ax = plt.subplots()
    ax.imshow(np.zeros((2, 2, 3)))
    assert b'/Subtype /Image' in pdf_bytes(figure)
    plt.close(figure)
