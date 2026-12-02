"""Offline numerical checks for the Figure 1C summaries and vector export."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure1_qc import cell_metrics, target_mask
from figure1 import load_slide_metrics, summarize_datasets, export_figure


@pytest.mark.parametrize('encoding', ['csr', 'csc'])
@pytest.mark.parametrize('chunk', [1, 3, 100])
def test_sparse_counts_against_dense_oracle(tmp_path, encoding, chunk):
    # Empty rows/columns, a control column, fractional values and stored zeros.
    dense = np.array([[2, 99, 0, 1, 0], [0, 0, 0, 0, 0],
                      [3, 100, 7, 0, 0], [0, 4, 0, 0, 0],
                      [0, 0, 0, 0, 0], [1.5, 1, 2, 9, 0]])
    matrix = getattr(sp, encoding + '_matrix')(dense)
    matrix.data[0] = 0
    dense[0, 0] = 0
    group = zarr.open_group(str(tmp_path / 'matrix'), mode='w')
    group.attrs.update({'encoding-type': encoding + '_matrix', 'shape': dense.shape})
    for field in ['data', 'indices', 'indptr']:
        group.create_dataset(field, data=getattr(matrix, field))
    keep = np.array([True, False, True, True, True])
    totals, genes = cell_metrics(group, keep, max_entries=chunk)
    np.testing.assert_allclose(totals, dense[:, keep].sum(axis=1))
    np.testing.assert_array_equal(genes, (dense[:, keep] > 0).sum(axis=1))


def test_control_flags_are_unioned(tmp_path):
    table = zarr.open_group(str(tmp_path / 'table'), mode='w')
    var = table.create_group('var')
    var.attrs['_index'] = '_index'
    var.create_dataset('_index', data=np.arange(5))
    var.create_dataset('System', data=np.array([False, True, False, False, False]))
    negative = var.create_group('Negative')
    negative.create_dataset('categories', data=np.array(['False', 'True']))
    negative.create_dataset('codes', data=np.array([0, 1, 1, 0, 0]))
    var.create_dataset('Blank', data=np.array(['0', '0', '0', '1', '0']))
    np.testing.assert_array_equal(target_mask(table), [True, False, False, False, True])


def test_dense_chunked_counts(tmp_path):
    rng = np.random.default_rng(19)
    dense = rng.poisson(2, (17, 11)).astype(float)
    dense[2] = 0
    keep = np.array([True, False, True, False, True, True, False, True, True, True, False])
    matrix = zarr.open_array(str(tmp_path / 'dense'), mode='w', shape=dense.shape, chunks=(5, 3), dtype='float64')
    matrix[:] = dense
    matrix.attrs['encoding-type'] = 'array'
    totals, genes = cell_metrics(matrix, keep, max_entries=30)
    np.testing.assert_allclose(totals, dense[:, keep].sum(axis=1))
    np.testing.assert_array_equal(genes, (dense[:, keep] > 0).sum(axis=1))


def test_multislide_statistics_use_sample_sd():
    records = []
    for i, value in enumerate([10., 20., 90.]):
        row = dict(order=0, dataset_label='Liver · 1k', platform='CosMx', organ='Liver', condition='Healthy')
        for metric in ['n_genes', 'n_cells', 'median_transcripts', 'median_genes']:
            row[metric + '_before'] = value
            row[metric + '_after'] = value / 2
        records.append(row)
    result = summarize_datasets(pd.DataFrame(records)).iloc[0]
    assert result.n_slides == 3
    assert result.median_transcripts_before == 40
    assert result.median_transcripts_before_sd == pytest.approx(np.std([10, 20, 90], ddof=1))
    singleton = summarize_datasets(pd.DataFrame(records[:1])).iloc[0]
    assert np.isnan(singleton.median_transcripts_before_sd)


def test_public_cohort_and_svg(tmp_path):
    slides = load_slide_metrics()
    assert len(slides) == 21
    summary = summarize_datasets(slides)
    assert len(summary) == 14
    assert summary.n_slides.sum() == 21
    assert slides.groupby('platform').size().to_dict() == {'CosMx': 10, 'Xenium': 7, 'MERSCOPE': 4}
    fig = export_figure(summary, tmp_path)
    assert fig.get_figwidth() * 25.4 == pytest.approx(205)
    assert fig.get_figheight() * 25.4 == pytest.approx(115)
    root = ET.parse(tmp_path / 'figure1c.svg').getroot()
    nodes = [n for n in root.iter()]
    ids = [n.attrib.get('id', '') for n in nodes]
    # Two bar columns and two dot columns, two QC (quality control) states in each dataset.
    assert sum(i.startswith('bar-') for i in ids) == 56
    assert sum(i.startswith('dot-') for i in ids) == 56
    assert sum(i.startswith('dataset-') for i in ids) == 14
    assert sum(i.startswith('platform-') for i in ids) == 3
    assert not any(i.startswith('slide-header') for i in ids)
    assert not any(n.tag.endswith('}image') for n in nodes)
    text = [''.join(n.itertext()) for n in nodes if n.tag.endswith('}text')]
    for node in nodes:
        if node.tag.endswith(('}text', '}tspan')):
            assert node.get('font-family') == 'Arial'
            assert 'font:' not in node.get('style', '')
            assert node.get('font-size') is not None
    assert 'Platform' not in text
    assert {'CosMx', 'Xenium', 'MERSCOPE'}.issubset(text)
    assert summary.dataset_label.tolist() == [
        'HealthyLiver-1k', 'CancerLiver-1k', 'PrefrontalCortex-6k',
        'NormalPancreas-18k', 'CancerColon-18k', 'BreastCancer-300',
        'HealthyColon-300', 'BreastCancer-5k', 'CancerOvarian-5k',
        'CancerCervical-5k', 'CancerLiver-500', 'CancerColon-500',
        'CancerLung-500', 'Brain-1k',
    ]
    assert set(summary.dataset_label).issubset(text)
    # Only the two multi-slide datasets can carry SD (standard deviation) whiskers.
    sd_ids = [i for i in ids if i.startswith('sd-')]
    assert sd_ids
    assert all(i.split('-')[1] in ['4', '5'] for i in sd_ids)
