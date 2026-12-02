#!/usr/bin/env python
"""
Chance-adjusted companions of the two information-based niche diagnostics.

The normalized mutual information (NMI) between two partitions grows with the
number of clusters even when the partitions are unrelated. The layers give
between tens and hundreds of niches on the same slide, so this script
recomputes, from the label files written by run_niches.py, both NMI-based
diagnostics together with their adjusted mutual information (AMI, expected
value 0 for unrelated partitions, arithmetic normalization as the NMI):

  niche against FOV within each region spanning at least two FOVs, summarized
  across regions weighted by their number of cells (the layout of the module's
  own diagnostic);
  niche against region on the labelled cells.

It also writes, per slide, the same two quantities for the FOV partition
itself taken as if it were a set of niches: the value a partition that follows
the FOVs would reach against the regions.

Only the runs whose regions are pathologist annotations (slides.csv) are read.

Outputs in --dest:
  niche_adjusted_information.csv  one row per run, layer and setting
  niche_fov_reference.csv         one row per run

    python adjusted_information.py --out <out> --root <cohort root> --dest <tables> [--runs RUN ...]
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score

HERE = os.path.dirname(os.path.abspath(__file__))
UNLABELLED = 'None'
LABELS = re.compile(r"_niche_labels_(?P<layer>.+)_lambda(?P<lam>[0-9.]+)_res(?P<res>[0-9.]+)\.csv$")


def within_regions(niche, fov, region):
    """Cell-weighted mean over the eligible regions of NMI and AMI between niche and FOV."""
    frame = pd.DataFrame({'niche': niche, 'fov': fov, 'region': region})
    nmi, ami, weight = [], [], []
    for _, sub in frame.groupby('region', sort=True):
        if sub['fov'].nunique() < 2:
            continue
        nmi.append(normalized_mutual_info_score(sub['fov'], sub['niche']))
        ami.append(adjusted_mutual_info_score(sub['fov'], sub['niche']))
        weight.append(len(sub))
    if not weight:
        return np.nan, np.nan, 0
    return float(np.average(nmi, weights=weight)), float(np.average(ami, weights=weight)), len(weight)


def one_run(run, out_root, cohort_root):
    folder = os.path.join(out_root, run)
    regions_path = glob.glob(os.path.join(folder, '*_cell_regions.csv'))
    meta_path = glob.glob(os.path.join(cohort_root, run, 'norm', '*_metadata.csv'))
    if not regions_path or not meta_path:
        raise SystemExit(f"{run}: region file or metadata file not found")
    regions = pd.read_csv(regions_path[0], dtype=str, keep_default_na=False).set_index('cell_ID')['region']
    head = pd.read_csv(meta_path[0], nrows=0)
    meta = pd.read_csv(meta_path[0], usecols=[head.columns[0], 'fov'], dtype={head.columns[0]: str})
    fov = meta.set_index(head.columns[0])['fov'].reindex(regions.index)
    if fov.isna().any():
        raise SystemExit(f"{run}: {int(fov.isna().sum())} cells without a FOV")
    labelled = (regions != UNLABELLED).to_numpy()
    region_l = regions.to_numpy()[labelled]
    fov_l = pd.factorize(fov.to_numpy()[labelled])[0]

    reference = {'run': run, 'n_cells': int(len(regions)), 'n_labelled_cells': int(labelled.sum()),
                 'n_fovs': int(fov.nunique()), 'n_regions': int(pd.unique(region_l).size),
                 'nmi_fov_vs_region': float(normalized_mutual_info_score(region_l, fov_l)),
                 'ami_fov_vs_region': float(adjusted_mutual_info_score(region_l, fov_l))}

    rows = []
    for path in sorted(glob.glob(os.path.join(folder, '*_niche_labels_*.csv'))):
        match = LABELS.search(path)
        niche = pd.read_csv(path, dtype={'cell_ID': str}).set_index('cell_ID')['niche'].reindex(regions.index)
        if niche.isna().any():
            raise SystemExit(f"{path}: {int(niche.isna().sum())} cells without a niche")
        niche_l = niche.to_numpy()[labelled]
        nmi_fov, ami_fov, n_eligible = within_regions(niche_l, fov_l, region_l)
        rows.append({'run': run, 'layer': match['layer'], 'lambda': float(match['lam']),
                     'resolution': float(match['res']), 'n_niches': int(niche.nunique()),
                     'nmi_fov_region': nmi_fov, 'ami_fov_region': ami_fov,
                     'n_regions_eligible': n_eligible,
                     'nmi_region': float(normalized_mutual_info_score(region_l, niche_l)),
                     'ami_region': float(adjusted_mutual_info_score(region_l, niche_l))})
        print(f"{run} {match['layer']} lambda {match['lam']} resolution {match['res']}: "
              f"NMI with FOV {nmi_fov:.4f}, AMI {ami_fov:.4f}", flush=True)
    return pd.DataFrame(rows), reference


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True, help='output root of run_niches.py')
    parser.add_argument('--root', required=True, help='cohort output root (metadata of each run)')
    parser.add_argument('--dest', required=True, help='folder for the two tables')
    parser.add_argument('--runs', nargs='*', default=None, help='subset of the runs (default: all)')
    parser.add_argument('--suffix', default='', help='appended to the file names, e.g. one task per run')
    args = parser.parse_args()
    os.makedirs(args.dest, exist_ok=True)

    slides = pd.read_csv(os.path.join(HERE, 'slides.csv')).fillna('')
    runs = [r for r in slides.loc[slides['regions'] == 'pathologist', 'run']
            if args.runs is None or r in args.runs]
    tables, references = [], []
    for run in runs:
        table, reference = one_run(run, args.out, args.root)
        tables.append(table)
        references.append(reference)
    suffix = f"_{args.suffix}" if args.suffix else ''
    pd.concat(tables, ignore_index=True).to_csv(
        os.path.join(args.dest, f"niche_adjusted_information{suffix}.csv"), index=False)
    pd.DataFrame(references).to_csv(os.path.join(args.dest, f"niche_fov_reference{suffix}.csv"), index=False)
    print(f"{len(runs)} runs; tables in {args.dest}")


if __name__ == '__main__':
    main()
