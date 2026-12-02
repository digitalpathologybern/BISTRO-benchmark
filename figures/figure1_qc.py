"""Exact per-slide QC (quality control) summaries for Figure 1C, read from stored counts.

Only public slides in figure1c_sources.csv are read. Matrices are streamed in
bounded blocks; input archives are never changed. The bundled summary lets
the figure notebook run without opening the original archives.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = HERE / 'data' / 'figure1c_sources.csv'
SUMMARY = HERE / 'data' / 'figure1c_slide_metrics.csv'
# Increment when the meaning of a cached statistic changes.
SUMMARY_VERSION = 1
CONTROL_FLAGS = ('control', 'System', 'Negative', 'AntiSense', 'Intergenic', 'Blank', 'Deprecated', 'Unassigned')


def read_vector(node):
    """Read a numeric/string vector or an AnnData categorical encoding."""
    if hasattr(node, 'array_keys'):
        codes = np.asarray(node['codes'])
        categories = np.asarray(node['categories'])
        if np.any(codes < 0):
            raise ValueError('Missing values in a control-feature annotation')
        return categories[codes]
    return np.asarray(node)


def target_mask(table):
    var = table['var']
    n = len(var[var.attrs['_index']])
    controls = np.zeros(n, dtype=bool)
    found = False
    for key in CONTROL_FLAGS:
        if key not in var:
            continue
        found = True
        flags = read_vector(var[key])
        if flags.dtype.kind in 'bifu':
            assert np.all(np.isin(flags, [0, 1])), key
            controls |= flags.astype(bool)
        else:
            values = np.char.lower(flags.astype(str))
            assert np.all(np.isin(values, ['true', 'false', '1', '0'])), key
            controls |= np.isin(values, ['true', '1'])
    if not found:
        raise ValueError('No control-feature annotations; target definition must be supplied explicitly')
    return ~controls


def cell_metrics(matrix, keep, max_entries=2_000_000):
    """Return row sums and positive-entry counts, excluding control columns.

    Handles dense arrays and canonical CSR and CSC matrices, including empty
    rows and stored zeros. Each gene occurs at most once per sparse matrix row.
    """
    encoding = matrix.attrs['encoding-type']
    if encoding == 'array':
        n_cells, n_features = matrix.shape
        if len(keep) != n_features:
            raise ValueError('Feature mask does not match the count matrix')
        totals = np.zeros(n_cells, dtype=np.float64)
        detected = np.zeros(n_cells, dtype=np.int64)
        row_chunk, col_chunk = matrix.chunks
        # Align reads with on-disk chunks to avoid repeatedly decompressing them.
        col_step = max(1, max_entries // (row_chunk * col_chunk)) * col_chunk
        for row in range(0, n_cells, row_chunk):
            stop = min(row + row_chunk, n_cells)
            for col in range(0, n_features, col_step):
                end = min(col + col_step, n_features)
                values = np.asarray(matrix[row:stop, col:end], dtype=np.float64)
                if not np.all(np.isfinite(values)) or np.any(values < 0):
                    raise ValueError('Counts contain negative or non-finite values')
                values = values[:, keep[col:end]]
                totals[row:stop] += values.sum(axis=1)
                detected[row:stop] += (values > 0).sum(axis=1)
        return totals, detected
    n_cells, n_features = matrix.attrs['shape']
    if len(keep) != n_features:
        raise ValueError('Feature mask does not match the count matrix')
    if encoding not in ('csr_matrix', 'csc_matrix'):
        raise ValueError(f'Expected CSR or CSC counts, found {encoding}')
    indptr = np.asarray(matrix['indptr'], dtype=np.int64)
    totals = np.zeros(n_cells, dtype=np.float64)
    detected = np.zeros(n_cells, dtype=np.int64)
    major = n_cells if encoding == 'csr_matrix' else n_features
    start = 0
    while start < major:
        stop = min(major, max(start + 1, int(np.searchsorted(indptr, indptr[start] + max_entries, side='right') - 1)))
        lo, hi = int(indptr[start]), int(indptr[stop])
        if hi == lo:
            start = stop
            continue
        values = np.asarray(matrix['data'][lo:hi], dtype=np.float64)
        indices = np.asarray(matrix['indices'][lo:hi], dtype=np.int64)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError('Counts contain negative or non-finite values')
        ptr = indptr[start:stop + 1] - lo
        if encoding == 'csr_matrix':
            valid = keep[indices] & (values > 0)
            prefix = np.empty(len(values) + 1, dtype=np.float64)
            prefix[0] = 0
            np.cumsum(np.where(valid, values, 0), out=prefix[1:])
            totals[start:stop] = np.diff(prefix[ptr])
            nzprefix = np.empty(len(values) + 1, dtype=np.int64)
            nzprefix[0] = 0
            np.cumsum(valid, dtype=np.int64, out=nzprefix[1:])
            detected[start:stop] = np.diff(nzprefix[ptr])
        else:
            valid = np.repeat(keep[start:stop], np.diff(ptr)) & (values > 0)
            rows = indices[valid]
            totals += np.bincount(rows, weights=values[valid], minlength=n_cells)
            detected += np.bincount(rows, minlength=n_cells)
        start = stop
    return totals, detected


def summarize_table(table):
    keep = target_mask(table)
    counts, genes = cell_metrics(table['X'], keep)
    return {
        'n_cells': len(counts), 'n_genes': int(keep.sum()),
        'median_transcripts': float(np.median(counts)),
        'median_genes': float(np.median(genes)),
    }


def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2) + '\n')
    temp.replace(path)


def source_signature(path):
    """Record compact array metadata and chunk modification times for resumption."""
    h = hashlib.sha256()
    for name in ['table', 'filtered']:
        table = path / 'tables' / name
        for directory in [table / 'X', table / 'var']:
            for file in sorted(directory.rglob('*')):
                if file.is_file():
                    st = file.stat()
                    h.update(str(file.relative_to(path)).encode())
                    h.update(f'{st.st_size}:{st.st_mtime_ns}'.encode())
    return h.hexdigest()


def collect(data_root, output=SUMMARY, cache=None):
    import zarr
    rows = list(csv.DictReader(SOURCES.open()))
    assert len(rows) == 21 and len({r['run'] for r in rows}) == 21
    cache = Path(cache or output.parent / '.figure1c-cache')
    cache.mkdir(parents=True, exist_ok=True)
    result, provenance = [], []
    for i, row in enumerate(rows, 1):
        archive = Path(data_root) / row['zarr_path']
        signature = source_signature(archive)
        saved = cache / (row['run'] + '.json')
        record = json.loads(saved.read_text()) if saved.exists() else None
        if (record is None or record['signature'] != signature
                or record.get('summary_version', 1) != SUMMARY_VERSION):
            tables = zarr.open_group(str(archive), mode='r')['tables']
            metrics = dict(row)
            for state, key in [('before', 'table'), ('after', 'filtered')]:
                metrics.update({k + '_' + state: v for k, v in summarize_table(tables[key]).items()})
            if metrics['n_cells_after'] > metrics['n_cells_before'] or metrics['n_genes_after'] > metrics['n_genes_before']:
                raise ValueError(f'QC increased cells or genes: {row["run"]}')
            if source_signature(archive) != signature:
                raise RuntimeError(f'Source changed while being read: {row["run"]}; rerun to resume')
            record = {'signature': signature, 'summary_version': SUMMARY_VERSION, 'metrics': metrics}
            atomic_json(saved, record)
        # Labels can be edited independently of the cached numerical results.
        result.append({**record['metrics'], **row})
        provenance.append({'run': row['run'], 'archive': row['zarr_path'], 'signature': signature})
        print(f'{i:02d}/21 {row["run"]}: {record["metrics"]["n_cells_before"]:,} -> {record["metrics"]["n_cells_after"]:,} cells', flush=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    temp.replace(output)
    atomic_json(output.with_suffix('.json'), {
        'summary_version': SUMMARY_VERSION,
        'definition': 'Per-cell sums and positive gene counts recomputed from X, excluding all annotated control features. Before: tables/table. After: tables/filtered. No inherited obs QC metrics are used.',
        'source_table_sha256': hashlib.sha256(SOURCES.read_bytes()).hexdigest(),
        'summary_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'slides': provenance,
    })
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=os.environ.get('BISTRO_DATA_ROOT'))
    parser.add_argument('--output', type=Path, default=SUMMARY)
    parser.add_argument('--cache', type=Path)
    args = parser.parse_args()
    if not args.data_root:
        parser.error('Supply --data-root or BISTRO_DATA_ROOT')
    collect(args.data_root, args.output, args.cache)
