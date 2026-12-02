#!/usr/bin/env python
"""
Aggregate the outputs of the niche module over the runs of the experiment.

Reads the per-run folders written by run_niches.py (one or several output
roots) and writes, in --dest:

  niche_summary.csv        one row per run, layer and setting: n_niches, chaos,
                           nmi_region, max_enrichment, nmi_fov_region,
                           mean_ari_vs_others, each also as the difference
                           from the non-spatial baseline (lambda 0) of the
                           same layer and resolution
  niche_pairwise_ari.csv   long table of the layer-by-layer ARI per run and setting
  niche_enrichment.csv     long table of n_kr and log2 E_kr per run, layer and setting
  niche_stability.csv      ARI between adjacent settings of the same layer
  niche_seed_replicates.csv ARI between two Leiden seeds of the same layer and setting
  niche_fov_nmi.csv        NMI(niche, FOV) per region
  niche_rankings.csv       rank of the layers per run and setting by each diagnostic,
                           with the spatial coherence of the HVG benchmark beside it
  niche_rank_agreement.csv Spearman correlation, per run and setting, between the
                           ranking by each niche diagnostic and by spatial coherence
  niche_timing.csv         wall time and peak memory per step (the module's own record)
  niche_jobs.csv           SLURM accounting per array task (sacct), with --sacct
  reference_rows_niche.csv rows for the benchmark reference table (block 7 of the
                           decision summary), in its column layout

Nothing is averaged across slides: every row is one slide, layer and setting.
"""

import argparse
import glob
import io
import os
import re
import subprocess

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DIAGNOSTICS = ['chaos', 'nmi_region', 'max_enrichment', 'nmi_fov_region']
# direction in which a diagnostic is "better" for the rankings (rank 1 first)
ASCENDING = {'chaos': True, 'nmi_region': False, 'max_enrichment': False,
             'nmi_fov_region': True, 'mean_ari_vs_others': False}
SETTING = re.compile(r"_lambda(?P<lam>[0-9.]+)_res(?P<res>[0-9.]+)\.csv$")


def run_folders(roots):
    """{run: folder}; a run present in several roots is taken from the last one."""
    found = {}
    for root in roots:
        for folder in sorted(glob.glob(os.path.join(root, '*'))):
            if glob.glob(os.path.join(folder, '*_niche_summary_*.csv')):
                found[os.path.basename(folder)] = folder
    return found


def concat(paths, **kwargs):
    frames = [pd.read_csv(p, **kwargs) for p in paths]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parse_mem_gb(text):
    if not isinstance(text, str) or not text:
        return np.nan
    match = re.match(r"([0-9.]+)([KMGT]?)", text)
    if not match:
        return np.nan
    return float(match[1]) * {'K': 1 / 1024 ** 2, 'M': 1 / 1024, 'G': 1.0, 'T': 1024.0, '': 1 / 1024 ** 3}[match[2]]


def parse_elapsed(text):
    if not isinstance(text, str) or not text:
        return np.nan
    days, _, rest = text.partition('-') if '-' in text else ('0', '', text)
    parts = [float(p) for p in rest.split(':')]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return int(days) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def sacct_table(registries):
    """One row per array task of the jobs listed in the jobs.tsv registries."""
    jobs = concat(registries, sep='\t', dtype=str)
    if not len(jobs):
        return pd.DataFrame()
    ids = ','.join(jobs['job_id'].unique())
    out = subprocess.run(
        ['sacct', '-j', ids, '-P', '--noconvert', '-o',
         'JobID,JobName,State,Elapsed,MaxRSS,ReqMem,AllocCPUS,TotalCPU,NodeList,Submit,Start,End'],
        capture_output=True, text=True, check=True).stdout
    raw = pd.read_csv(io.StringIO(out), sep='|', dtype=str)
    raw['task'] = raw['JobID'].str.replace(r"\.(batch|extern)$", '', regex=True)
    rows = []
    for task, group in raw.groupby('task'):
        main = group[group['JobID'] == task]
        batch = group[group['JobID'].str.endswith('.batch')]
        if not len(main):
            continue
        main = main.iloc[0]
        max_rss = batch['MaxRSS'].map(parse_mem_gb).max() if len(batch) else np.nan
        array_id = task.split('_')[0]
        registry = jobs[jobs['job_id'] == array_id]
        rows.append({
            'job_id': task, 'array_job': array_id, 'name': main['JobName'], 'state': main['State'],
            'elapsed_s': parse_elapsed(main['Elapsed']), 'max_rss_gb': max_rss,
            'req_mem_gb': parse_mem_gb(main['ReqMem']), 'cpus': main['AllocCPUS'],
            'total_cpu_s': parse_elapsed(main['TotalCPU']), 'node': main['NodeList'],
            'submit': main['Submit'], 'start': main['Start'], 'end': main['End'],
            'run': registry['run'].iloc[0] if len(registry) else '',
            'kind': registry['kind'].iloc[0] if len(registry) else '',
            'root': registry['root'].iloc[0] if len(registry) else ''})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', nargs='+', required=True,
                        help='output root(s) of run_niches.py; later roots take precedence')
    parser.add_argument('--dest', required=True, help='folder for the aggregated tables')
    parser.add_argument('--datasets_csv', default=os.path.join(HERE, '..', '..', 'datasets.csv'))
    parser.add_argument('--hvg_benchmark_csv', default='',
                        help='aggregate/output/hvg_benchmark.csv, for the spatial coherence '
                             'ranking (optional)')
    parser.add_argument('--hvg_fraction', type=float, default=0.75)
    parser.add_argument('--default_lambda', type=float, default=0.8)
    parser.add_argument('--default_resolution', type=float, default=0.8)
    parser.add_argument('--status', default='preview',
                        help='written in every table: preview or final')
    parser.add_argument('--sacct', action='store_true', help='query sacct for the job costs')
    args = parser.parse_args()
    os.makedirs(args.dest, exist_ok=True)

    slides = pd.read_csv(os.path.join(HERE, 'slides.csv')).fillna('')
    datasets = pd.read_csv(args.datasets_csv)
    folders = run_folders(args.out)
    if not folders:
        raise SystemExit(f"no niche outputs under {args.out}")

    summaries, ari_long, enrichment, stability, fov_nmi, timing, mean_ari = [], [], [], [], [], [], []
    seed_reps = []
    for run, folder in folders.items():
        g = lambda pattern: sorted(glob.glob(os.path.join(folder, pattern)))  # noqa: E731
        frame = concat(g('*_niche_summary_*.csv'))
        frame.insert(0, 'run', run)
        summaries.append(frame)
        for name, bucket in (('*_niche_stability_*.csv', stability),
                             ('*_niche_fov_nmi_*.csv', fov_nmi),
                             ('*_niche_timing_*.csv', timing),
                             ('*_niche_seed_replicates_*.csv', seed_reps),
                             ('*_niche_mean_ari.csv', mean_ari)):
            table = concat(g(name))
            if len(table):
                table.insert(0, 'run', run)
                bucket.append(table)
        for path in g('*_niche_pairwise_ari_*.csv'):
            match = SETTING.search(path)
            matrix = pd.read_csv(path, index_col=0)
            long = matrix.rename_axis(index='layer_a', columns='layer_b').stack().rename('ari').reset_index()
            long.insert(0, 'resolution', float(match['res']))
            long.insert(0, 'lambda', float(match['lam']))
            long.insert(0, 'run', run)
            ari_long.append(long)
        for path in g('*_niche_enrichment_*.csv'):
            match = re.search(r"_niche_enrichment_(?P<layer>.+)_lambda(?P<lam>[0-9.]+)_res(?P<res>[0-9.]+)\.csv$", path)
            log2e = pd.read_csv(path, index_col=0)
            counts = pd.read_csv(path.replace('_niche_enrichment_', '_niche_counts_'), index_col=0)
            long = log2e.rename_axis(index='niche', columns='region').stack().rename('log2_enrichment').reset_index()
            long['n_cells'] = counts.rename_axis(index='niche', columns='region').stack().to_numpy()
            long.insert(0, 'resolution', float(match['res']))
            long.insert(0, 'lambda', float(match['lam']))
            long.insert(0, 'layer', match['layer'])
            long.insert(0, 'run', run)
            enrichment.append(long)

    summary = pd.concat(summaries, ignore_index=True)
    for column in ('ari_seed_replicate', 'n_seed_replicates'):
        if column not in summary.columns:
            summary[column] = np.nan
    keys = ['run', 'layer', 'lambda', 'resolution']
    if mean_ari:
        mean_ari = pd.concat(mean_ari, ignore_index=True)
        summary = summary.merge(mean_ari[keys + ['mean_ari_vs_others', 'n_other_layers']],
                                on=keys, how='left')
    else:
        summary['mean_ari_vs_others'] = np.nan
        summary['n_other_layers'] = np.nan
    # differences from the non-spatial baseline of the same layer and resolution
    baseline = summary[summary['lambda'] == 0.0].set_index(['run', 'layer', 'resolution'])
    index = pd.MultiIndex.from_frame(summary[['run', 'layer', 'resolution']])
    for column in DIAGNOSTICS + ['n_niches']:
        base = baseline[column].reindex(index).to_numpy() if len(baseline) else np.nan
        summary[f"{column}_minus_baseline"] = summary[column] - base
    summary = summary.merge(slides, on='run', how='left')
    summary = summary.merge(datasets[['run', 'platform']], on='run', how='left')
    summary['status'] = args.status
    summary = summary.sort_values(keys).reset_index(drop=True)
    summary.to_csv(os.path.join(args.dest, 'niche_summary.csv'), index=False)

    def write(frames, name, columns):
        table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
        table['status'] = args.status
        table.to_csv(os.path.join(args.dest, name), index=False)
        return table

    write(ari_long, 'niche_pairwise_ari.csv', ['run', 'lambda', 'resolution', 'layer_a', 'layer_b', 'ari'])
    write(enrichment, 'niche_enrichment.csv',
          ['run', 'layer', 'lambda', 'resolution', 'niche', 'region', 'log2_enrichment', 'n_cells'])
    write(stability, 'niche_stability.csv', ['run', 'dataset', 'layer', 'comparison', 'ari'])
    write(fov_nmi, 'niche_fov_nmi.csv', ['run', 'dataset', 'layer', 'lambda', 'resolution', 'region'])
    write(timing, 'niche_timing.csv', ['run', 'layer', 'step', 'wall_seconds', 'peak_rss_gb'])
    write(seed_reps, 'niche_seed_replicates.csv',
          ['run', 'dataset', 'layer', 'lambda', 'resolution', 'seed_main', 'seed_replicate', 'ari'])

    # rankings of the layers within each run and setting
    coherence = None
    if args.hvg_benchmark_csv and os.path.exists(args.hvg_benchmark_csv):
        bench = pd.read_csv(args.hvg_benchmark_csv,
                            usecols=['run', 'layer', 'hvg_fraction', 'spatial_coherence'])
        bench = bench[np.isclose(bench['hvg_fraction'], args.hvg_fraction)]
        coherence = bench.groupby(['run', 'layer'])['spatial_coherence'].first()
    ranked = summary[keys + DIAGNOSTICS + ['mean_ari_vs_others', 'n_niches']].copy()
    if coherence is not None:
        ranked['spatial_coherence'] = coherence.reindex(
            pd.MultiIndex.from_frame(ranked[['run', 'layer']])).to_numpy()
    else:
        ranked['spatial_coherence'] = np.nan
    group = ranked.groupby(['run', 'lambda', 'resolution'])
    for column in DIAGNOSTICS + ['mean_ari_vs_others']:
        ranked[f"rank_{column}"] = group[column].rank(ascending=ASCENDING[column], method='min')
    ranked['rank_spatial_coherence'] = group['spatial_coherence'].rank(ascending=False, method='min')
    ranked['status'] = args.status
    ranked.to_csv(os.path.join(args.dest, 'niche_rankings.csv'), index=False)

    agreement = []
    for (run, lam, res), sub in ranked.groupby(['run', 'lambda', 'resolution']):
        for column in DIAGNOSTICS:
            pair = sub[[f"rank_{column}", 'rank_spatial_coherence']].dropna()
            rho = pair.corr(method='spearman').iloc[0, 1] if len(pair) >= 3 else np.nan
            agreement.append({'run': run, 'lambda': lam, 'resolution': res, 'diagnostic': column,
                              'n_layers': len(pair), 'spearman_rho_vs_spatial_coherence': rho})
    agreement = pd.DataFrame(agreement)
    agreement['status'] = args.status
    agreement.to_csv(os.path.join(args.dest, 'niche_rank_agreement.csv'), index=False)

    # rows for the benchmark reference table (block 7), layout of reference/benchmark_reference_*.csv
    commit = ''
    registries = [os.path.join(root, 'jobs.tsv') for root in args.out
                  if os.path.exists(os.path.join(root, 'jobs.tsv'))]
    if registries:
        jobs = concat(registries, sep='\t', dtype=str)
        commit = ','.join(sorted(jobs['bistro_commit'].dropna().unique()))
    names = {'n_niches': 'n_niches', 'chaos': 'niche_chaos', 'nmi_region': 'niche_nmi_region',
             'max_enrichment': 'niche_max_enrichment', 'nmi_fov_region': 'niche_nmi_fov_region',
             'mean_ari_vs_others': 'niche_mean_ari_vs_others'}
    meta = datasets.set_index('run')
    rows = []
    for _, row in summary.iterrows():
        for column, metric in names.items():
            if pd.isna(row[column]):
                continue
            rows.append({'dataset': row['dataset'], 'platform': meta.loc[row['run'], 'platform'],
                         'layer': row['layer'], 'transformation': '',
                         'hvg_fraction': args.hvg_fraction,
                         'metric': f"{metric}[l{row['lambda']},r{row['resolution']}]",
                         'value': row[column], 'ci_lower': '', 'ci_upper': '',
                         'bistro_commit': commit,
                         'cohort_date': f"{meta.loc[row['run'], 'cohort_date']} {args.status}"})
    pd.DataFrame(rows).to_csv(os.path.join(args.dest, 'reference_rows_niche.csv'), index=False)

    if args.sacct and registries:
        try:
            sacct_table(registries).to_csv(os.path.join(args.dest, 'niche_jobs.csv'), index=False)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"sacct could not be queried ({error}): niche_jobs.csv not written")

    done = summary.groupby('run')['layer'].nunique()
    print(f"{len(summary)} rows, {summary['run'].nunique()} runs; layers per run:")
    print(done.to_string())
    print(f"tables in {args.dest}")


if __name__ == '__main__':
    main()
