#!/usr/bin/env python
"""
Build the benchmark reference table for BISTRO's decision summary.

The BISTRO report opens with a decision summary that positions the dataset's
diagnostics against the same quantities on the benchmark slides. Those
benchmark values are this table: one row per slide, metric and, where it
applies, layer, transformation and HVG (highly variable gene) fraction, with the columns

    dataset, platform, layer, transformation, hvg_fraction, metric, value,
    ci_lower, ci_upper, bistro_commit, cohort_date

The quantities are computed by the same function the report uses on a single
run (collect_run_metrics in bin/report/generate_report.py of the BISTRO
repository), so the dataset and the benchmark never come from two
implementations. The in-house tissue microarray is never part of the
reference: it is positioned against it. Alongside the CSV (comma separated
values) table a sidecar JSON (JavaScript Object Notation) file stamps the
pipeline commits the runs were produced with, the cohort, the number of
slides, the slides still pending and the status of the table (--status:
provisional for a table built before every slide of the cohort is in, final
for the complete cohort).

Usage
-----
    python build_reference.py \\
        --per_run /path/to/per_run.csv \\
        --output_root "/path/to/nextflow_output" \\
        --bistro_dir /path/to/BISTRO \\
        --out reference/benchmark_reference_2026-12-01.csv \\
        --cohort 2026-11-11=03b7316 --status final \\
        --stage_commit batch_effect=f4e6587 \\
        --stage_commit niche=29008ab --niche_root /path/to/niche_output \\
        --niche_hvg_threshold 0.75 \\
        --niche_regions_not_reported CosMx-Colon-18k-11 \\
        --niche_regions_not_reported CosMx-Colon-18k-12 \\
        --niche_regions_not_reported CosMx-Colon-18k-21 \\
        --niche_regions_not_reported CosMx-Colon-18k-22 \\
        --niche_regions_not_reported CosMx-Colon-18k-23 \\
        --niche_regions_not_reported CosMx-Colon-18k-24

This is the command of benchmark_reference_2026-12-01.csv, the table of the 21
benchmark slides: the cohort launched on 2026-11-11 at commit 03b7316 of the
BISTRO repository, the rows of the batch-effect evaluation and of the spatial
niche step computed with commits f4e6587 and 29008ab, and the
region-conditioned niche metrics left out for the six CosMx colon slides,
whose region codes have no published legend. The options are described below.

per_run.csv is the per-run accounting table of the benchmark (one row per
pipeline run, columns run, pipeline_status, attempt_kind, platform,
driver_start among others). Only rows with pipeline_status "completed" (and
attempt_kind "final" when the column exists) whose run is not excluded are
read; the run folder is output_root/<run> and nothing else under output_root
is touched. The flag of the pathway neutrality metric (z_flag) is read from
bin/report/decision_bands.json of the same BISTRO checkout, the constants file
the report reads, so that the reference and a new dataset share one threshold.
The sidecar records, per metric, how many slides have a value (not every
slide has every metric).

Stages computed with another commit
-----------------------------------
The rows of a stage can come from another commit of BISTRO than the other
rows of a cohort. --stage_commit GROUP=COMMIT stamps the rows of that input
group of collect_run_metrics ('batch_effect', 'hvg_benchmark', 'pathway',
'annotation_agreement', 'niche') with that commit instead of the commit of
the cohort; the rows of a group are those that disappear when the group is
skipped.

--niche_root DIR reads the spatial niche step from DIR/<run>/ (the files the
pipeline publishes in evaluation/niche/: <dataset>_niche_summary_<layer>.csv
and <dataset>_niche_mean_ari.csv, the mean adjusted Rand index, ARI, between
the niches of each layer and those of the other layers) for run folders without
evaluation/niche/, with the same collect_run_metrics.
--niche_hvg_threshold is the HVG fraction the niche step used (recorded in
hvg_fraction, as the pipeline does). --niche_regions_not_reported RUN leaves
out the region-conditioned niche metrics of that run, for a slide whose
region labels are not documented:

    niche_nmi_region      normalized mutual information (NMI) between niche
                          and region
    niche_max_enrichment  mean over the regions of the largest log2
                          enrichment of a niche in the region
    niche_nmi_fov_region  NMI between niche and field of view (FOV) within
                          the regions that span at least two FOVs, averaged
                          over those regions weighted by their number of
                          cells
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import date

import pandas as pd

GROUPS = ('batch_effect', 'hvg_benchmark', 'pathway', 'annotation_agreement',
          'niche')
REGION_NICHE_METRICS = ('niche_nmi_region', 'niche_max_enrichment',
                        'niche_nmi_fov_region')


def parse_args():
    p = argparse.ArgumentParser(
        description='Build benchmark_reference_<date>.csv for the BISTRO '
                    'decision summary',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--per_run', required=True,
                   help='per-run table of the benchmark (CSV with columns run, '
                        'pipeline_status, attempt_kind, platform, driver_start)')
    p.add_argument('--output_root', required=True,
                   help='pipeline output root: one folder per run, named as '
                        'the run column of per_run')
    p.add_argument('--bistro_dir', required=True,
                   help='checkout of the BISTRO repository whose '
                        'bin/report/generate_report.py computes the metrics')
    p.add_argument('--out', required=True,
                   help='output CSV; the sidecar JSON takes the same name')
    p.add_argument('--cohort', action='append', required=True,
                   metavar='DATE=COMMIT',
                   help='a launch cohort: its date and the BISTRO commit it ran '
                        'on. A run belongs to the latest cohort whose date is '
                        'not after its driver_start. Repeatable')
    p.add_argument('--status', default='provisional',
                   help='status word stamped in cohort_date and in the sidecar')
    p.add_argument('--pending', action='append', default=[],
                   help='benchmark slide not yet in the table (repeatable)')
    p.add_argument('--exclude', action='append', default=['in-house-tma'],
                   help='run names never read, repeatable; the in-house TMA (tissue microarray) is '
                        'excluded by default and is never part of the reference')
    p.add_argument('--n_benchmark_slides', type=int, default=21,
                   help='size of the full benchmark, for the sidecar')
    p.add_argument('--stage_commit', action='append', default=[],
                   metavar='GROUP=COMMIT',
                   help='input group whose rows were computed with another BISTRO '
                        'commit than the cohort, and that commit (repeatable); groups: '
                        + ', '.join(GROUPS))
    p.add_argument('--niche_root', default='',
                   help='folder with one subfolder per run holding the files '
                        'of the spatial niche step, for run folders without '
                        'evaluation/niche/')
    p.add_argument('--niche_hvg_threshold', type=float, default=None,
                   help='HVG fraction of the genes the niche step clustered '
                        '(recorded in hvg_fraction of the niche rows)')
    p.add_argument('--niche_regions_not_reported', action='append', default=[],
                   help='run whose region-conditioned niche metrics are left '
                        'out (repeatable)')
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def niche_metrics(collect, folder, dataset, threshold):
    """Niche rows of one run read from a folder of niche-step files, through a
    temporary evaluation tree whose niche/ links to that folder."""
    with tempfile.TemporaryDirectory() as tmp:
        results_dir = os.path.join(tmp, 'evaluation')
        os.makedirs(results_dir)
        os.symlink(os.path.abspath(folder), os.path.join(results_dir, 'niche'))
        skipped = {g: 'read from the run folder' for g in GROUPS if g != 'niche'}
        metrics, inputs = collect(results_dir, pathway_dir=tmp,
                                  dataset_name=dataset, skipped=skipped,
                                  hvg_threshold=threshold)
    info = inputs.get('niche', {})
    if not info.get('found'):
        return None, info.get('reason') or 'no niche summary'
    metrics = metrics[metrics['metric'].str.match(
        r'^(n_niches|niche_[a-z_]+)\[')].copy()
    return metrics, None


def git_short_head(repo):
    try:
        out = subprocess.run(['git', '-C', repo, 'rev-parse', '--short', 'HEAD'],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main():
    args = parse_args()
    cohort_map = []
    for item in args.cohort:
        d, c = item.split('=', 1)
        cohort_map.append((pd.Timestamp(d), d, c))
    cohort_map.sort()
    stage_commits = {}
    for item in args.stage_commit:
        g, c = item.split('=', 1)
        if g not in GROUPS:
            sys.exit(f'--stage_commit: unknown group {g}; one of {", ".join(GROUPS)}')
        stage_commits[g] = c
    if args.niche_root and 'niche' not in stage_commits:
        sys.exit('--niche_root needs --stage_commit niche=<commit of the niche step>')

    report_dir = os.path.join(args.bistro_dir, 'bin', 'report')
    utils_dir = os.path.join(args.bistro_dir, 'utils')
    for d in (report_dir, utils_dir):
        if not os.path.isdir(d):
            sys.exit(f'not a BISTRO checkout: {args.bistro_dir} lacks {d}')
    sys.path.insert(0, utils_dir)
    sys.path.insert(0, report_dir)
    from generate_report import collect_run_metrics, REFERENCE_COLUMNS, load_bands
    z_flag = float(load_bands().get('pathway_neutrality', {}).get('z_flag', 1.5))

    per_run = pd.read_csv(args.per_run)
    keep = per_run['pipeline_status'].astype(str).str.lower() == 'completed'
    if 'attempt_kind' in per_run.columns:
        keep &= per_run['attempt_kind'].astype(str).str.lower() == 'final'
    runs = per_run[keep].copy()
    runs = runs[~runs['run'].isin(args.exclude)]
    runs = runs.drop_duplicates(subset=['run'], keep='last')

    frames, slides, missing, skipped = [], [], {}, []
    niche_sources = {}
    for _, row in runs.iterrows():
        run = str(row['run'])
        folder = os.path.join(args.output_root, run)
        results_dir = os.path.join(folder, 'evaluation')
        pathway_dir = os.path.join(folder, 'pathway')
        if not os.path.isdir(results_dir):
            skipped.append({'run': run, 'reason': f'no evaluation tree at {results_dir}'})
            continue
        metrics, inputs = collect_run_metrics(results_dir, pathway_dir=pathway_dir,
                                              z_flag=z_flag)
        if metrics.empty:
            skipped.append({'run': run, 'reason': 'no metric could be read'})
            continue
        dataset = metrics['dataset'].iloc[0] or run
        platform = metrics['platform'].iloc[0] or row.get('platform')
        start = pd.Timestamp(row['driver_start']) if 'driver_start' in row and pd.notna(row['driver_start']) else None
        cohort_date, commit = cohort_map[0][1], cohort_map[0][2]
        if start is not None:
            for ts, d, c in cohort_map:
                if ts <= start.normalize():
                    cohort_date, commit = d, c
        metrics['bistro_commit'] = commit
        # rows of a group named by --stage_commit carry that commit
        for group, stage_commit in stage_commits.items():
            if group == 'niche' or not inputs.get(group, {}).get('found'):
                continue
            without, _ = collect_run_metrics(results_dir, pathway_dir=pathway_dir,
                                             z_flag=z_flag,
                                             skipped={group: 'stamped'})
            own = ~metrics['metric'].isin(set(without['metric']))
            metrics.loc[own, 'bistro_commit'] = stage_commit
        n_niche = 0
        if args.niche_root and os.path.isdir(os.path.join(args.niche_root, run)):
            if inputs.get('niche', {}).get('found'):
                sys.exit(f'{run}: niche files both in the run folder and under --niche_root')
            niche, reason = niche_metrics(collect_run_metrics,
                                          os.path.join(args.niche_root, run),
                                          dataset, args.niche_hvg_threshold)
            if niche is None:
                sys.exit(f'{run}: --niche_root folder unreadable ({reason})')
            if run in args.niche_regions_not_reported:
                base = niche['metric'].str.split('[').str[0]
                niche = niche[~base.isin(REGION_NICHE_METRICS)]
            niche['bistro_commit'] = stage_commits['niche']
            n_niche = int(len(niche))
            metrics = pd.concat([metrics, niche], ignore_index=True)
            inputs['niche'] = {'found': True, 'reason': None}
            niche_sources[run] = os.path.abspath(os.path.join(args.niche_root, run))
        metrics['dataset'] = dataset
        metrics['platform'] = platform
        metrics['cohort_date'] = f'{cohort_date} {args.status}'.strip()
        frames.append(metrics[REFERENCE_COLUMNS])
        not_found = {k: v['reason'] for k, v in inputs.items() if not v['found']}
        if not_found:
            missing[run] = not_found
        slides.append({'run': run, 'dataset': dataset, 'platform': platform,
                       'cohort_date': cohort_date, 'bistro_commit': commit,
                       'n_rows': int(len(metrics)), 'n_niche_rows': n_niche})
        print(f'{run}: {len(metrics)} rows'
              + (f' ({n_niche} niche rows from --niche_root)' if n_niche else '')
              + (f', missing inputs: {", ".join(not_found)}' if not_found else ''))

    if not frames:
        sys.exit('no run could be read; nothing written')
    ref = pd.concat(frames, ignore_index=True)
    ref = ref.sort_values(['dataset', 'metric', 'layer', 'transformation',
                           'hvg_fraction'], na_position='last',
                          kind='mergesort').reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    ref.to_csv(args.out, index=False)

    cohort_label = ' plus '.join(d for _, d, _ in cohort_map
                                 if any(s['cohort_date'] == d for s in slides))
    if args.status == 'provisional':
        status_note = 'Provisional: built from the runs completed so far.'
    else:
        status_note = (f'{args.status.capitalize()}: built from the '
                       f'{len(slides)} benchmark slides of the cohort '
                       f'{cohort_label}.')
    notes = [
        status_note,
        'The in-house tissue microarray is never part of the reference.',
        'Values are computed by collect_run_metrics of the BISTRO report '
        'generator, the same function that computes them for a new dataset.',
    ]
    if stage_commits:
        notes.append('The rows of the input groups named in stage_commits were '
                     'computed with the commit given there, which '
                     'bistro_commit records.')
    if niche_sources:
        notes.append('Niche rows of the slides in niche_sources are read from '
                     'the outputs of the spatial niche step of these slides.')
    sidecar = {
        'table': os.path.basename(args.out),
        'status': args.status,
        'built': date.today().isoformat(),
        'builder': 'BISTRO-benchmark/reference/build_reference.py',
        'bistro_commit_at_build': git_short_head(args.bistro_dir),
        'pipeline_commits': {d: c for _, d, c in cohort_map
                             if any(s['cohort_date'] == d for s in slides)},
        'stage_commits': stage_commits,
        'cohort': cohort_label,
        'n_slides': len(slides),
        'n_benchmark_slides': args.n_benchmark_slides,
        'pending': args.pending,
        'excluded': args.exclude,
        'per_run_sha256': sha256(args.per_run),
        'niche_sources': sorted(niche_sources),
        'niche_hvg_threshold': args.niche_hvg_threshold if niche_sources else None,
        'niche_regions_not_reported': [r for r in args.niche_regions_not_reported
                                       if r in niche_sources],
        'slides': slides,
        'skipped': skipped,
        'inputs_missing': missing,
        'metrics': sorted(ref['metric'].unique().tolist()),
        'slides_per_metric': {m: int(n) for m, n in
                              ref.groupby('metric')['dataset'].nunique().items()},
        'n_rows': int(len(ref)),
        'columns': REFERENCE_COLUMNS,
        'notes': notes,
    }
    with open(os.path.splitext(args.out)[0] + '.json', 'w') as fh:
        json.dump(sidecar, fh, indent=2)
    print(f'wrote {args.out}: {len(ref)} rows, {len(slides)} slides, '
          f'{ref["metric"].nunique()} metrics; pending: {args.pending or "none"}; '
          f'skipped: {[s["run"] for s in skipped] or "none"}')


if __name__ == '__main__':
    main()
