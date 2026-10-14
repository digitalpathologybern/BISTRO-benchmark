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
reference: it is positioned against it. Alongside the CSV (comma separated values) table a sidecar JSON (JavaScript Object Notation) file
stamps the pipeline commits the runs were produced with, the cohort, the
number of slides, the slides still pending and the status of the table
(provisional until the cohort is relaunched on the current pipeline code).

Usage
-----
    python build_reference.py \\
        --per_run /path/to/per_run.csv \\
        --output_root "/path/to/nextflow_output" \\
        --bistro_dir /path/to/BISTRO \\
        --out reference/benchmark_reference_2026-10-11.csv \\
        --cohort 2026-09-17=b4d3f86 --cohort 2026-10-06=37eb65d \\
        --status provisional --pending CosMx-Colon-18k-12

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
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import date

import pandas as pd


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
    p.add_argument('--cohort', action='append', default=[],
                   metavar='DATE=COMMIT',
                   help='a launch cohort: its date and the BISTRO commit it ran '
                        'on. A run belongs to the latest cohort whose date is '
                        'not after its driver_start. Repeatable; the default '
                        'is 2026-09-17=b4d3f86 and 2026-10-06=37eb65d')
    p.add_argument('--status', default='provisional',
                   help='status word stamped in cohort_date and in the sidecar')
    p.add_argument('--pending', action='append', default=[],
                   help='benchmark slide not yet in the table (repeatable)')
    p.add_argument('--exclude', action='append', default=['in-house-tma'],
                   help='run names never read, repeatable; the in-house TMA (tissue microarray) is '
                        'excluded by default and is never part of the reference')
    p.add_argument('--n_benchmark_slides', type=int, default=21,
                   help='size of the full benchmark, for the sidecar')
    return p.parse_args()


def git_short_head(repo):
    try:
        out = subprocess.run(['git', '-C', repo, 'rev-parse', '--short', 'HEAD'],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main():
    args = parse_args()
    cohorts = args.cohort or ['2026-09-17=b4d3f86', '2026-10-06=37eb65d']
    cohort_map = []
    for item in cohorts:
        d, c = item.split('=', 1)
        cohort_map.append((pd.Timestamp(d), d, c))
    cohort_map.sort()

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
        metrics['dataset'] = dataset
        metrics['platform'] = platform
        metrics['bistro_commit'] = commit
        metrics['cohort_date'] = f'{cohort_date} {args.status}'.strip()
        frames.append(metrics[REFERENCE_COLUMNS])
        not_found = {k: v['reason'] for k, v in inputs.items() if not v['found']}
        if not_found:
            missing[run] = not_found
        slides.append({'run': run, 'dataset': dataset, 'platform': platform,
                       'cohort_date': cohort_date, 'bistro_commit': commit,
                       'n_rows': int(len(metrics))})
        print(f'{run}: {len(metrics)} rows'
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
    sidecar = {
        'table': os.path.basename(args.out),
        'status': args.status,
        'built': date.today().isoformat(),
        'builder': 'BISTRO-benchmark/reference/build_reference.py',
        'bistro_commit_at_build': git_short_head(args.bistro_dir),
        'pipeline_commits': {d: c for _, d, c in cohort_map
                             if any(s['cohort_date'] == d for s in slides)},
        'cohort': cohort_label,
        'n_slides': len(slides),
        'n_benchmark_slides': args.n_benchmark_slides,
        'pending': args.pending,
        'excluded': args.exclude,
        'slides': slides,
        'skipped': skipped,
        'inputs_missing': missing,
        'metrics': sorted(ref['metric'].unique().tolist()),
        'slides_per_metric': {m: int(n) for m, n in
                              ref.groupby('metric')['dataset'].nunique().items()},
        'n_rows': int(len(ref)),
        'columns': REFERENCE_COLUMNS,
        'notes': [
            'Provisional: built from the runs completed so far; regenerated '
            'after the cohort is relaunched on the current pipeline code.',
            'The in-house tissue microarray is never part of the reference.',
            'Values are computed by collect_run_metrics of the BISTRO report '
            'generator, the same function that computes them for a new dataset.',
        ],
    }
    with open(os.path.splitext(args.out)[0] + '.json', 'w') as fh:
        json.dump(sidecar, fh, indent=2)
    print(f'wrote {args.out}: {len(ref)} rows, {len(slides)} slides, '
          f'{ref["metric"].nunique()} metrics; pending: {args.pending or "none"}; '
          f'skipped: {[s["run"] for s in skipped] or "none"}')


if __name__ == '__main__':
    main()
