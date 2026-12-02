"""Figure 1C: public cohort, before and after quality control.

Native vector marks and original organ illustrations; no external artwork.
Run figure1.ipynb or `python figures/figure1.py` to export the panel.
"""
from pathlib import Path
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

from figure1_icons import draw_icon
from figure1_qc import SOURCES, SUMMARY, SUMMARY_VERSION

QC_COLORS = {'before': '#3279B7', 'after': '#319875'}
PLATFORM_COLORS = {'CosMx': '#32866C', 'Xenium': '#387DAA', 'MERSCOPE': '#C67836'}
INK, MUTED = '#29343C', '#66737C'
METRICS = ['n_genes', 'n_cells', 'median_transcripts', 'median_genes']
CAPTION = (
    'Figure 1c | Public datasets before and after quality control (QC). '
    'The 21 slides are grouped into 14 datasets. Blue and green denote before and '
    'after QC, respectively. Panel size is the number of gene features present in '
    'the count matrix, excluding annotated controls. Cell counts are per slide. '
    'For each slide, median transcripts and median detected genes per cell are '
    'recomputed from the corresponding count matrix, excluding controls. Bars and '
    'points show the mean of the slide-level values within each dataset; whiskers '
    'show ±1 sample standard deviation (SD) across slides. No whisker is drawn for '
    'a dataset with one slide. All four scales are linear. Dataset labels give '
    'nominal panel sizes; plotted panel sizes reflect the stored gene features. '
    'Displayed values are rounded; the accompanying source tables retain exact values.'
)


def load_slide_metrics(path=SUMMARY):
    """Load the frozen summary and verify its source mapping and checksum."""
    path = Path(path)
    provenance = json.loads(path.with_suffix('.json').read_text())
    if provenance.get('summary_version') != SUMMARY_VERSION:
        raise ValueError('Summary definition changed; rebuild the summary')
    for actual, expected, name in [
        (hashlib.sha256(path.read_bytes()).hexdigest(), provenance['summary_sha256'], 'metrics'),
        (hashlib.sha256(SOURCES.read_bytes()).hexdigest(), provenance['source_table_sha256'], 'sources'),
    ]:
        if actual != expected:
            raise ValueError(f'Figure 1C {name} checksum mismatch; rebuild the summary')
    data, sources = pd.read_csv(path), pd.read_csv(SOURCES)
    if data['run'].duplicated().any() or set(data['run']) != set(sources['run']):
        raise ValueError('The summary must contain every public slide exactly once')
    columns = list(sources.columns)
    pd.testing.assert_frame_equal(
        data[columns].sort_values('run').reset_index(drop=True),
        sources.sort_values('run').reset_index(drop=True),
    )
    values = data[[f'{m}_{s}' for m in METRICS for s in QC_COLORS]].to_numpy()
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError('Missing or invalid slide-level statistics')
    for metric in ['n_genes', 'n_cells']:
        if (data[f'{metric}_after'] > data[f'{metric}_before']).any():
            raise ValueError(f'QC increased {metric}')
    return data


def summarize_datasets(slides):
    """Equal weight per slide; sample SD across slides (undefined for n=1)."""
    result = []
    for order, group in slides.groupby('order', sort=True):
        record = {'order': order, 'n_slides': len(group)}
        for name in ['dataset_label', 'platform', 'organ', 'condition']:
            if group[name].nunique() != 1:
                raise ValueError(f'Inconsistent {name} within dataset {order}')
            record[name] = group[name].iloc[0]
        for metric in METRICS:
            for state in QC_COLORS:
                values = group[f'{metric}_{state}']
                record[f'{metric}_{state}'] = values.mean()
                record[f'{metric}_{state}_sd'] = values.std(ddof=1)
        result.append(record)
    return pd.DataFrame(result)


def _scale_max(value):
    exponent = 10 ** math.floor(math.log10(value))
    return next(step * exponent for step in [1, 2, 2.5, 5, 7.5, 10] if step * exponent >= value)


def _number(value, metric):
    if metric == 'n_cells':
        return f'{value / 1000:,.1f}k'
    if metric == 'n_genes':
        return f'{value:,.0f}'
    return f'{value:,.0f}' if value == round(value) else f'{value:,.1f}'


def _tick(value):
    if value >= 1_000_000:
        return f'{value / 1_000_000:g}M'
    if value >= 1000:
        return f'{value / 1000:g}k'
    return f'{value:g}'


def render_figure(summary):
    """Return an editable 205 x 115 mm panel with checked text placement."""
    settings = {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 6.5, 'text.color': INK,
        'svg.fonttype': 'none', 'svg.hashsalt': 'bistro-figure1c',
        'pdf.fonttype': 42, 'axes.unicode_minus': False,
    }
    width, height = np.array([205, 115]) / 25.4 * 72
    margin, top = 3, 42
    row_height = (height - top - margin) / len(summary)
    # Physical points throughout, so type and stroke widths survive SVG export.
    metadata_widths = [18, 76, 29, 49, 40]
    metric_width = (width - 2 * margin - sum(metadata_widths)) / 4
    widths = metadata_widths + [metric_width] * 4
    edges = np.r_[margin, margin + np.cumsum(widths)]
    records = []
    with plt.rc_context(settings):
        fig = plt.figure(figsize=(width / 72, height / 72), facecolor='white')
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        ax.set_axis_off()

        def label(x, y, text, *, size=6.5, weight='normal', color=INK,
                  ha='center', va='center', bounds=None, gid=None, **kwargs):
            artist = ax.text(x, y, text, ha=ha, va=va, fontsize=size, weight=weight,
                             color=color, zorder=8, gid=gid, **kwargs)
            if bounds is not None:
                records.append((artist, bounds))
            return artist

        for i in range(len(summary)):
            if i % 2 == 0:
                ax.add_patch(Rectangle((edges[1], top + i * row_height),
                                      edges[-1] - edges[1], row_height,
                                      fc='#F2F5F5', ec='none', zorder=0))

        for platform, color in PLATFORM_COLORS.items():
            positions = np.flatnonzero(summary.platform.to_numpy() == platform)
            if not len(positions):
                continue
            if not np.all(np.diff(positions) == 1):
                raise ValueError('Platform rows must be contiguous')
            y, h = top + positions[0] * row_height, len(positions) * row_height
            ax.add_patch(Rectangle((edges[0], y), widths[0] - 2, h, fc=color,
                                  ec='none', gid=f'platform-{platform}'))
            label(edges[0] + (widths[0] - 2) / 2, y + h / 2, platform,
                  size=6.8, weight='bold', color='white', rotation=90,
                  bounds=(edges[0], y + 2, edges[1] - 2, y + h - 2),
                  gid=f'label-{platform}')
        for col, text in enumerate(['', 'Dataset', 'N Slides', 'Organ', 'Condition']):
            if not text:
                continue
            center = (edges[col] + edges[col + 1]) / 2
            label(center, 12, text, size=6.5, weight='bold')

        titles = [('Panel size', '(genes)'), ('N Cells', 'per slide'),
                  ('Median transcripts', '(±SD)'), ('Median genes', '(±SD)')]
        scale_max = {}
        for k, metric in enumerate(METRICS):
            col = k + 5
            left, right = edges[col] + 31, edges[col + 1] - 5
            center = (edges[col] + edges[col + 1]) / 2
            label(center, 7, titles[k][0], size=6.7, weight='bold')
            label(center, 16, titles[k][1], size=5.8, color=MUTED)
            for state, offset, key in [('before', 0, 'Before QC'), ('after', metric_width / 2, 'After QC')]:
                xx = edges[col] + 5 + offset
                if k < 2:
                    ax.add_patch(Rectangle((xx, 26 - 1.5), 3, 3, fc=QC_COLORS[state], ec='none'))
                else:
                    ax.add_patch(Circle((xx + 1.5, 26), 1.6, fc=QC_COLORS[state], ec='none'))
                label(xx + 5, 26, key, size=5.6, ha='left')

            upper = max((summary[f'{metric}_{s}'] + summary[f'{metric}_{s}_sd'].fillna(0)).max()
                        for s in QC_COLORS)
            limit = _scale_max(upper * 1.035)
            scale_max[metric] = limit
            for value in [0, limit / 2, limit]:
                xx = left + value / limit * (right - left)
                if k >= 2:
                    ax.plot([xx, xx], [top, top + len(summary) * row_height],
                            color='#DCE2E4', lw=0.4, ls=(0, (1, 3)), zorder=1)
                label(xx, 36, _tick(value), size=5.2, color=MUTED,
                      ha='left' if value == 0 else ('right' if value == limit else 'center'))

        for i, row in summary.reset_index(drop=True).iterrows():
            y = top + i * row_height
            box = (edges[1] + 2, y, edges[2] - 2, y + row_height)
            label(edges[1] + 4, y + row_height / 2, row.dataset_label, size=6.3, ha='left', bounds=box,
                  gid=f'dataset-{i}')
            label((edges[2] + edges[3]) / 2, y + row_height / 2, str(row.n_slides), size=7)
            draw_icon(ax, row.organ, edges[3] + 11, y + row_height / 2, size=21,
                      gid=f'organ-{i}-{row.organ.lower()}')
            label(edges[3] + 23, y + row_height / 2, row.organ, size=5.4, color=MUTED, ha='left',
                  bounds=(edges[3] + 22, y, edges[4], y + row_height))
            condition = 'Alzheimer’s\ndisease' if row.condition == 'Alzheimer’s' else row.condition
            label((edges[4] + edges[5]) / 2, y + row_height / 2, condition, size=6,
                  bounds=(edges[4], y, edges[5], y + row_height), linespacing=1.15)
            for k, metric in enumerate(METRICS):
                col = k + 5
                left, right = edges[col] + 31, edges[col + 1] - 5
                scale = (right - left) / scale_max[metric]
                for state, lane in [('before', 0), ('after', 1)]:
                    value, sd = row[f'{metric}_{state}'], row[f'{metric}_{state}_sd']
                    yy = y + row_height * (0.27 + lane * 0.46)
                    xx = left + value * scale
                    # A separate value column keeps labels clear of every mark and whisker.
                    label(edges[col] + 4, yy, _number(value, metric), size=5.8, ha='left',
                          bounds=(edges[col] + 3, yy - 3.8, left - 3, yy + 3.8),
                          gid=f'value-{i}-{metric}-{state}')
                    if k < 2:
                        ax.add_patch(FancyBboxPatch((left, yy - 1.35), value * scale, 2.7,
                            boxstyle=f'round,pad=0,rounding_size={min(0.8, value * scale / 3)}',
                            fc=QC_COLORS[state], ec='none', zorder=3, gid=f'bar-{i}-{metric}-{state}'))
                    if np.isfinite(sd) and sd > 0:
                        lo, hi = left + (value - sd) * scale, left + (value + sd) * scale
                        ax.plot([lo, hi], [yy, yy], color='#3E454B', lw=0.45, zorder=5,
                                gid=f'sd-{i}-{metric}-{state}')
                        ax.plot([lo, lo], [yy - 1.5, yy + 1.5], color='#3E454B', lw=0.4, zorder=5)
                        ax.plot([hi, hi], [yy - 1.5, yy + 1.5], color='#3E454B', lw=0.4, zorder=5)
                    if k >= 2:
                        ax.add_patch(Circle((xx, yy), 1.65, fc=QC_COLORS[state], ec='white',
                                           lw=0.3, zorder=6, gid=f'dot-{i}-{metric}-{state}'))

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist, bounds in records:
            bbox = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
            x0, x1 = sorted([bbox.x0, bbox.x1])
            y0, y1 = sorted([bbox.y0, bbox.y1])
            left, top_bound, right, bottom = bounds
            if x0 < left - 0.3 or x1 > right + 0.3 or y0 < top_bound - 0.3 or y1 > bottom + 0.3:
                raise ValueError(f'Text exceeds its cell: {artist.get_text()!r}, {(x0,y0,x1,y1)}, {bounds}')
        fig._figure1_settings = settings
        fig._figure1_scale_max = scale_max
    return fig


def set_svg_arial(path):
    """Write explicit Arial text attributes for vector-editor import.

    Matplotlib's CSS font shorthand and fallback list are replaced by SVG
    presentation attributes. Text, positioning and artwork remain unchanged.
    Local previews may use the configured fallback if Arial is not installed.
    """
    namespaces = {
        '': 'http://www.w3.org/2000/svg',
        'xlink': 'http://www.w3.org/1999/xlink',
        'dc': 'http://purl.org/dc/elements/1.1/',
        'cc': 'http://creativecommons.org/ns#',
        'rdf': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
    }
    for prefix, uri in namespaces.items():
        ET.register_namespace(prefix, uri)
    tree = ET.parse(path)
    for node in tree.getroot().iter():
        if node.tag not in {f'{{{namespaces[""]}}}text', f'{{{namespaces[""]}}}tspan'}:
            continue
        styles = dict(part.strip().split(':', 1) for part in node.get('style', '').split(';') if part.strip())
        styles = {key: value.strip() for key, value in styles.items()}
        if 'font' in styles:
            match = re.fullmatch(r'(?:(normal|bold|[1-9]00)\s+)?([\d.]+(?:px|pt))\s+.+', styles.pop('font'))
            if match is None:
                raise ValueError('Unsupported SVG font shorthand')
            node.set('font-weight', match[1] or '400')
            node.set('font-size', match[2])
        for key in ['font-size', 'font-weight', 'font-style']:
            if key in styles:
                node.set(key, styles.pop(key))
        styles.pop('font-family', None)
        node.set('font-family', 'Arial')
        if styles:
            node.set('style', '; '.join(f'{key}: {value}' for key, value in styles.items()))
        else:
            node.attrib.pop('style', None)
    tree.write(path, encoding='utf-8', xml_declaration=True)


def export_figure(summary, output):
    """Export editable SVG, a viewing PNG, exact source values and caption."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig = render_figure(summary)
    with plt.rc_context(fig._figure1_settings):
        fig.savefig(output / 'figure1c.svg', format='svg', metadata={
            'Date': None, 'Title': 'BISTRO Figure 1c: public datasets before and after QC',
            'Description': CAPTION, 'Creator': 'BISTRO-benchmark',
        })
        fig.savefig(output / 'figure1c.png', dpi=240)
    set_svg_arial(output / 'figure1c.svg')
    summary.to_csv(output / 'figure1c_source_data.csv', index=False)
    (output / 'figure1c_caption.txt').write_text(CAPTION + '\n')
    svg = ET.parse(output / 'figure1c.svg').getroot()
    ns = {'s': 'http://www.w3.org/2000/svg'}
    if svg.findall('.//s:image', ns) or not svg.findall('.//s:text', ns):
        raise ValueError('The figure must contain editable text and no raster artwork')
    ids = [node.attrib['id'] for node in svg.iter() if 'id' in node.attrib]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate SVG element IDs')
    return fig


if __name__ == '__main__':
    from bistro_benchmark_paths import figure_path
    data = summarize_datasets(load_slide_metrics())
    out = Path(figure_path('figure1'))
    export_figure(data, out)
    print(out / 'figure1c.svg')
