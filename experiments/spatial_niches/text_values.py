#!/usr/bin/env python
"""
Summary values of the niche analysis, computed from the aggregated tables.

Reads the tables written by aggregate_niches.py (and, if present, those of
adjusted_information.py) and writes one row per value: its key, the exact
value, the file it comes from and how it is computed. Nothing is fitted here.

Conventions
-----------
  default setting      lambda 0.8, Leiden resolution 0.8
  spatial settings     lambda 0.2 and 0.8 at the three resolutions
  region runs          runs whose regions are pathologist annotations
                       (slides.csv), minus those given with --exclude_region_runs
  scaling-factor layers none, cpm, cp10k, cp100, tmm, scran, deseq2, areaNorm
  model-based layers    scTransform, spanorm-logpac, spanorm-pearson

    python text_values.py --tables <out>/tables --out_root <out> [<out> ...] [--exclude_region_runs RUN ...]
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = (0.8, 0.8)
SCALING = ['none', 'cpm', 'cp10k', 'cp100', 'tmm', 'scran', 'deseq2', 'areaNorm']
MODEL = ['scTransform', 'spanorm-logpac', 'spanorm-pearson']
APART = 'spanorm-pearson'
UNLABELLED = 'None'


class Values:
    def __init__(self):
        self.rows = []

    def add(self, key, exact, source, how):
        if isinstance(exact, (np.floating, np.integer)):
            exact = exact.item()
        self.rows.append({'key': key, 'exact': exact, 'source': source, 'how': how})


def at(frame, setting):
    return frame[np.isclose(frame['lambda'], setting[0]) & np.isclose(frame['resolution'], setting[1])]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tables', required=True, help='folder of the aggregated tables')
    parser.add_argument('--out_root', nargs='+', required=True,
                        help='output root(s) of run_niches.py (region files); later roots take precedence')
    parser.add_argument('--exclude_region_runs', nargs='*', default=[],
                        help='runs left out of the region diagnostics')
    parser.add_argument('--dest', default=None, help='output folder (default: <tables>/text_values)')
    args = parser.parse_args()
    dest = args.dest or os.path.join(args.tables, 'text_values')
    os.makedirs(dest, exist_ok=True)

    def path(name):
        return os.path.join(args.tables, name)

    v = Values()
    summary = pd.read_csv(path('niche_summary.csv'))
    slides = pd.read_csv(os.path.join(HERE, 'slides.csv')).fillna('')
    present = set(summary['run'])
    region_runs = [r for r in slides.loc[slides['regions'] == 'pathologist', 'run']
                   if r in present and r not in args.exclude_region_runs]
    runs = [r for r in slides['run'] if r in present]

    def region_file(run):
        found = [f for root in args.out_root for f in glob.glob(os.path.join(root, run, '*_cell_regions.csv'))]
        return found[-1]
    s_sum = path('niche_summary.csv')

    # scope of the analysis
    v.add('n_runs', summary['run'].nunique(), s_sum, 'distinct run')
    v.add('n_layers', summary['layer'].nunique(), s_sum, 'distinct layer')
    v.add('n_settings', summary[['lambda', 'resolution']].drop_duplicates().shape[0], s_sum,
          'distinct (lambda, resolution)')
    v.add('n_partitions', len(summary), s_sum, 'rows (run x layer x setting)')
    v.add('n_region_runs', len(region_runs), os.path.join(HERE, 'slides.csv'),
          'regions == pathologist, minus --exclude_region_runs')

    # cells, labelled cells, FOVs of the region runs
    for run in region_runs:
        regions = pd.read_csv(region_file(run), dtype=str, keep_default_na=False)
        src = region_file(run)
        n = len(regions)
        lab = int((regions['region'] != UNLABELLED).sum())
        v.add(f'n_cells[{run}]', n, src, 'rows')
        v.add(f'pct_unlabelled[{run}]', 100 * (n - lab) / n, src, "100 x share of cells with region 'None'")
        v.add(f'n_regions[{run}]', regions.loc[regions['region'] != UNLABELLED, 'region'].nunique(), src,
              'distinct region among labelled cells')

    d = at(summary, DEFAULT)
    # number of niches
    v.add('n_niches_default_min', d['n_niches'].min(), s_sum, 'min n_niches at the default setting, all runs')
    v.add('n_niches_default_max', d['n_niches'].max(), s_sum, 'max n_niches at the default setting, all runs')
    big = [r for r in runs if r.startswith('Xenium') and r.endswith('5K')]
    sub = d[d['run'].isin(big)]
    v.add('n_niches_default_apart_xenium5k_min', sub.loc[sub['layer'] == APART, 'n_niches'].min(), s_sum,
          f'{APART}, runs {",".join(big)}')
    v.add('n_niches_default_apart_xenium5k_max', sub.loc[sub['layer'] == APART, 'n_niches'].max(), s_sum,
          f'{APART}, runs {",".join(big)}')
    rest = sub[sub['layer'] != APART]
    v.add('n_niches_default_others_xenium5k_min', rest['n_niches'].min(), s_sum, 'other layers, same runs')
    v.add('n_niches_default_others_xenium5k_max', rest['n_niches'].max(), s_sum, 'other layers, same runs')

    # (i) enrichment: NMI with the regions, per region run
    reg = d[d['run'].isin(region_runs)]
    best_counts = {}
    for run in region_runs:
        x = reg[reg['run'] == run].sort_values('nmi_region', ascending=False)
        best_counts[x['layer'].iloc[0]] = best_counts.get(x['layer'].iloc[0], 0) + 1
        v.add(f'nmi_region_best_layer[{run}]', x['layer'].iloc[0], s_sum, 'layer with the largest nmi_region, default')
        v.add(f'nmi_region_best[{run}]', x['nmi_region'].iloc[0], s_sum, 'its nmi_region')
        v.add(f'nmi_region_worst_layer[{run}]', x['layer'].iloc[-1], s_sum, 'layer with the smallest nmi_region')
        v.add(f'nmi_region_worst[{run}]', x['nmi_region'].iloc[-1], s_sum, 'its nmi_region')
        o = x[x['layer'] != APART]
        v.add(f'nmi_region_others_min[{run}]', o['nmi_region'].min(), s_sum, f'min over layers other than {APART}')
        v.add(f'nmi_region_others_max[{run}]', o['nmi_region'].max(), s_sum, f'max over layers other than {APART}')
        v.add(f'nmi_region_apart[{run}]', x.loc[x['layer'] == APART, 'nmi_region'].iloc[0], s_sum, APART)
    v.add('nmi_region_max_runs_best_by_one_layer', max(best_counts.values()), s_sum,
          'largest number of region runs on which one layer has the largest nmi_region, default')
    v.add('nmi_region_n_distinct_best_layers', len(best_counts), s_sum, 'distinct best layers over region runs')

    # largest enrichment per region against its upper bound log2(N / n_r)
    enr = at(pd.read_csv(path('niche_enrichment.csv')), DEFAULT)
    n_pairs, n_sat, n_layer_all = 0, 0, 0
    for run in region_runs:
        regions = pd.read_csv(region_file(run),
                              dtype=str, keep_default_na=False)
        counts = regions.loc[regions['region'] != UNLABELLED, 'region'].value_counts()
        bound = np.log2(counts.sum() / counts)
        for layer, x in enr[enr['run'] == run].groupby('layer'):
            top = x.groupby('region')['log2_enrichment'].max().reindex(bound.index)
            sat = np.isclose(top.to_numpy(), bound.to_numpy(), atol=1e-9)
            n_pairs += len(sat)
            n_sat += int(sat.sum())
            n_layer_all += int(sat.all())
    v.add('max_enrichment_regions_at_bound', n_sat, path('niche_enrichment.csv'),
          'region x layer pairs of the region runs, default setting, whose largest log2 enrichment equals log2(N/n_r)')
    v.add('max_enrichment_region_layer_pairs', n_pairs, path('niche_enrichment.csv'), 'all such pairs')
    v.add('max_enrichment_pct_at_bound', 100 * n_sat / n_pairs, path('niche_enrichment.csv'), 'ratio x 100')
    v.add('max_enrichment_layers_all_regions_at_bound', n_layer_all, path('niche_enrichment.csv'),
          'layer x run pairs in which every region is at its bound')

    # (ii) CHAOS
    bests, apart_last, spreads = {}, 0, []
    for run in runs:
        x = d[d['run'] == run].sort_values('chaos')
        bests[run] = x['layer'].iloc[0]
        apart_last += int(x['layer'].iloc[-1] == APART)
        o = x[x['layer'] != APART]
        spreads.append(100 * (o['chaos'].max() / o['chaos'].min() - 1))
        v.add(f'chaos_best_layer[{run}]', x['layer'].iloc[0], s_sum, 'layer with the lowest CHAOS, default')
    v.add('chaos_n_distinct_best_layers', len(set(bests.values())), s_sum, 'distinct lowest-CHAOS layers over runs')
    v.add('chaos_apart_highest_n_runs', apart_last, s_sum, f'runs on which {APART} has the highest CHAOS, default')
    v.add('chaos_spread_others_pct_min', min(spreads), s_sum,
          f'100 x (max/min - 1) of CHAOS over layers other than {APART}, min over runs')
    v.add('chaos_spread_others_pct_max', max(spreads), s_sum, 'same, max over runs')
    rho_n = []
    for run in runs:
        x = d[d['run'] == run]
        rho_n.append(spearmanr(x['chaos'], x['n_niches']).statistic)
    v.add('chaos_vs_n_niches_rho_min', min(rho_n), s_sum, 'Spearman rho of CHAOS and n_niches over layers, per run, min')
    v.add('chaos_vs_n_niches_rho_max', max(rho_n), s_sum, 'same, max')
    v.add('chaos_vs_n_niches_rho_median', float(np.median(rho_n)), s_sum, 'same, median')

    # agreement with the spatial coherence of the HVG benchmark
    ranks = at(pd.read_csv(path('niche_rankings.csv')), DEFAULT)
    for diag, sign, scope in [('chaos', -1, runs), ('nmi_region', 1, region_runs)]:
        rho, p = [], []
        for run in scope:
            x = ranks[ranks['run'] == run].dropna(subset=['spatial_coherence'])
            test = spearmanr(sign * x[diag], x['spatial_coherence'])
            rho.append(test.statistic)
            p.append(test.pvalue)
        src = path('niche_rankings.csv')
        how = (f'Spearman rho over the 11 layers of {"-" if sign < 0 else ""}{diag} against spatial_coherence, '
               'per run, default setting')
        v.add(f'rho_{diag}_vs_coherence_min', min(rho), src, how + ', min')
        v.add(f'rho_{diag}_vs_coherence_max', max(rho), src, how + ', max')
        v.add(f'rho_{diag}_vs_coherence_min_p', min(p), src, 'smallest two-sided p value of those tests')
        v.add(f'rho_{diag}_vs_coherence_n_runs', len(rho), src, 'runs tested')

    # (iii) pairwise ARI and the seed replicates
    ari = at(pd.read_csv(path('niche_pairwise_ari.csv')), DEFAULT)
    ari = ari[ari['layer_a'] < ari['layer_b']]
    seeds = at(pd.read_csv(path('niche_seed_replicates.csv')), DEFAULT)
    src_a, src_s = path('niche_pairwise_ari.csv'), path('niche_seed_replicates.csv')
    v.add('ari_layers_n_pairs', len(ari), src_a, 'unordered layer pairs x runs, default setting')
    v.add('ari_layers_median', ari['ari'].median(), src_a, 'median')
    v.add('ari_layers_min', ari['ari'].min(), src_a, 'min')
    v.add('ari_layers_max', ari['ari'].max(), src_a, 'max')
    v.add('ari_seed_n', len(seeds), src_s, 'layer x run, default setting, seed 1234 against 1235')
    v.add('ari_seed_median', seeds['ari'].median(), src_s, 'median')
    v.add('ari_seed_min', seeds['ari'].min(), src_s, 'min')
    v.add('ari_seed_max', seeds['ari'].max(), src_s, 'max')
    below = sum(ari.loc[ari['run'] == r, 'ari'].median() < seeds.loc[seeds['run'] == r, 'ari'].median()
                for r in runs)
    v.add('ari_runs_layers_below_seed', below, src_a + ' ; ' + src_s,
          'runs on which the median ARI between layers is below the median ARI between seeds')
    above = np.mean([(ari.loc[ari['run'] == r, 'ari'] > seeds.loc[seeds['run'] == r, 'ari'].median()).mean()
                     for r in runs])
    v.add('ari_pct_pairs_above_seed_median', 100 * above, src_a + ' ; ' + src_s,
          'mean over runs of the share of layer pairs above the median seed ARI of the run, x 100')
    apart_low, lowest_other = 0, {}
    for run in runs:
        x = d[d['run'] == run].sort_values('mean_ari_vs_others')
        if x['layer'].iloc[0] == APART:
            apart_low += 1
        else:
            lowest_other[run] = x['layer'].iloc[0]
    v.add('mean_ari_apart_lowest_n_runs', apart_low, s_sum, f'runs on which {APART} has the lowest mean_ari_vs_others')
    v.add('mean_ari_lowest_on_other_runs', ';'.join(f'{k}:{w}' for k, w in lowest_other.items()), s_sum,
          'the lowest layer on the remaining runs')
    sp = summary[summary['lambda'] > 0]
    low = [g.sort_values('mean_ari_vs_others')['layer'].iloc[0] == APART
           for _, g in sp.groupby(['run', 'lambda', 'resolution'])]
    v.add('mean_ari_apart_lowest_n_run_settings', int(np.sum(low)), s_sum, 'same over the spatial settings')
    v.add('mean_ari_n_run_settings', len(low), s_sum, 'runs x spatial settings')
    v.add('mean_ari_apart_min', d.loc[d['layer'] == APART, 'mean_ari_vs_others'].min(), s_sum, f'{APART}, default')
    v.add('mean_ari_apart_max', d.loc[d['layer'] == APART, 'mean_ari_vs_others'].max(), s_sum, f'{APART}, default')
    v.add('mean_ari_others_min', d.loc[d['layer'] != APART, 'mean_ari_vs_others'].min(), s_sum, 'other layers')
    v.add('mean_ari_others_max', d.loc[d['layer'] != APART, 'mean_ari_vs_others'].max(), s_sum, 'other layers')

    # scaling-factor against model-based layers
    def group(row):
        a, b = row['layer_a'] in SCALING, row['layer_b'] in SCALING
        return 'within_scaling' if a and b else ('within_model' if not a and not b else 'between')
    fam = ari.assign(group=ari.apply(group, axis=1))
    for label, frame in [('', fam), ('_without_apart', fam[(fam['layer_a'] != APART) & (fam['layer_b'] != APART)])]:
        for g, x in frame.groupby('group'):
            v.add(f'ari_{g}{label}_median', x['ari'].median(), src_a,
                  f'median ARI of the layer pairs {g}{" excluding " + APART if label else ""}, all runs, default')
            v.add(f'ari_{g}{label}_n', len(x), src_a, 'pairs')

    # (iv) NMI between niche and FOV within regions
    for setting, tag in [(DEFAULT, 'default'), ((0.0, 0.8), 'lambda0')]:
        x = at(summary, setting)
        x = x[x['run'].isin(region_runs)]
        a, o = x[x['layer'] == APART], x[x['layer'] != APART]
        v.add(f'nmi_fov_{tag}_apart_min', a['nmi_fov_region'].min(), s_sum, f'{APART}, region runs, lambda {setting[0]}, resolution {setting[1]}')
        v.add(f'nmi_fov_{tag}_apart_max', a['nmi_fov_region'].max(), s_sum, 'same, max')
        v.add(f'nmi_fov_{tag}_others_min', o['nmi_fov_region'].min(), s_sum, 'other layers, min')
        v.add(f'nmi_fov_{tag}_others_max', o['nmi_fov_region'].max(), s_sum, 'other layers, max')
        for run in region_runs:
            v.add(f'nmi_fov_{tag}_apart[{run}]', a.loc[a['run'] == run, 'nmi_fov_region'].iloc[0], s_sum, APART)
    adj = sorted(glob.glob(path(os.path.join('adjusted_information', 'niche_adjusted_information_*.csv'))))
    if adj:
        info = pd.concat([pd.read_csv(f) for f in adj], ignore_index=True)
        info = info[info['run'].isin(region_runs)]
        src = path('adjusted_information/niche_adjusted_information_<run>.csv')
        v.add('nmi_minus_ami_fov_max', (info['nmi_fov_region'] - info['ami_fov_region']).max(), src,
              'largest NMI minus AMI, niche against FOV within regions, all settings')
        v.add('nmi_minus_ami_region_max', (info['nmi_region'] - info['ami_region']).max(), src,
              'largest NMI minus AMI, niche against region, all settings')
        refs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(
            path(os.path.join('adjusted_information', 'niche_fov_reference_*.csv'))))], ignore_index=True)
        for _, row in refs[refs['run'].isin(region_runs)].iterrows():
            v.add(f'nmi_fov_grid_vs_region[{row["run"]}]', row['nmi_fov_vs_region'],
                  path('adjusted_information/niche_fov_reference_<run>.csv'),
                  'NMI between the FOV partition and the regions, labelled cells')
            v.add(f'n_fovs[{row["run"]}]', row['n_fovs'],
                  path('adjusted_information/niche_fov_reference_<run>.csv'), 'distinct FOV')
    first = region_runs[0]
    x = d[d['run'] == first]
    v.add(f'n_niches_default_apart[{first}]', x.loc[x['layer'] == APART, 'n_niches'].iloc[0], s_sum, APART)
    v.add(f'n_niches_default_others_min[{first}]', x.loc[x['layer'] != APART, 'n_niches'].min(), s_sum, 'other layers')
    v.add(f'n_niches_default_others_max[{first}]', x.loc[x['layer'] != APART, 'n_niches'].max(), s_sum, 'other layers')

    # spatial term against the non-spatial baseline (lambda 0, same resolution)
    v.add('chaos_lower_than_baseline_n', int((d['chaos_minus_baseline'] < 0).sum()), s_sum,
          'layer x run with CHAOS below its lambda 0 value, default setting')
    v.add('chaos_baseline_n', len(d), s_sum, 'layer x run')
    rel = d['chaos_minus_baseline'] / (d['chaos'] - d['chaos_minus_baseline'])
    v.add('chaos_change_vs_baseline_pct_median', 100 * rel.median(), s_sum, 'median relative change x 100')
    v.add('chaos_not_lower_than_baseline', ';'.join(d.loc[d['chaos_minus_baseline'] >= 0, 'run'] + ':' +
                                                    d.loc[d['chaos_minus_baseline'] >= 0, 'layer']), s_sum,
          'the exceptions')
    r = d[d['run'].isin(region_runs)]
    v.add('nmi_region_above_baseline_n', int((r['nmi_region_minus_baseline'] > 0).sum()), s_sum,
          'layer x region run with nmi_region above its lambda 0 value, default')
    v.add('nmi_region_baseline_n', len(r), s_sum, 'layer x region run')
    v.add('nmi_region_minus_baseline_median', r['nmi_region_minus_baseline'].median(), s_sum, 'median difference')
    o = r[r['layer'] != APART]
    v.add('nmi_fov_others_above_baseline_n', int((o['nmi_fov_region_minus_baseline'] > 0).sum()), s_sum,
          f'layers other than {APART}, region runs, default against lambda 0')
    v.add('nmi_fov_others_baseline_n', len(o), s_sum, 'layer x region run')

    # parameter-stability profile
    st = pd.read_csv(path('niche_stability.csv'))
    for comp, x in st.groupby('comparison'):
        v.add(f'ari_{comp}_median', x['ari'].median(), path('niche_stability.csv'), f'median ARI, {comp}, all runs and layers')
        v.add(f'ari_{comp}_min', x['ari'].min(), path('niche_stability.csv'), 'min')
        v.add(f'ari_{comp}_max', x['ari'].max(), path('niche_stability.csv'), 'max')

    # cost of the layer tasks
    jobs = pd.read_csv(path('niche_jobs.csv'))
    lay = jobs[(jobs['kind'] == 'layers') & (jobs['state'] == 'COMPLETED')]
    src = path('niche_jobs.csv')
    v.add('cost_layer_tasks', len(lay), src, 'completed layer tasks (one per run and layer)')
    v.add('cost_alloc_cpu_h', (lay['elapsed_s'] * lay['cpus']).sum() / 3600, src, 'sum of elapsed x CPUs, hours')
    v.add('cost_used_cpu_h', lay['total_cpu_s'].sum() / 3600, src, 'sum of total CPU time, hours')
    v.add('cost_elapsed_median_min', lay['elapsed_s'].median() / 60, src, 'median elapsed per task, minutes')
    v.add('cost_elapsed_max_min', lay['elapsed_s'].max() / 60, src, 'max elapsed per task, minutes')
    timing = pd.read_csv(path('niche_timing.csv'))
    v.add('cost_peak_gb_max', timing['peak_rss_gb'].max(), path('niche_timing.csv'), 'largest peak resident memory recorded by the module')
    v.add('cost_peak_gb_run', timing.loc[timing['peak_rss_gb'].idxmax(), 'run'], path('niche_timing.csv'), 'its run')

    table = pd.DataFrame(v.rows)
    table.to_csv(os.path.join(dest, 'niche_text_values.csv'), index=False)
    print(table.to_string(max_colwidth=60))


if __name__ == '__main__':
    main()
