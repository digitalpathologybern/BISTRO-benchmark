#!/usr/bin/env python
"""
Run the BISTRO niche module over the normalized layers of a run folder.

One SLURM array task per layer calls bin/evaluation/niche_identification.py of
the BISTRO repository on the files the run already holds (norm/, hvg/, the
metadata CSV) and on the region annotation of the run's sample config; one
dependent job computes the pairwise ARI between the layers. Nothing is written
into the run folder: the outputs go to <out>/<run>/.

    python run_niches.py --run Xenium-Colon-300 --root <cohort root> --out <out> \
        --bistro_repo <BISTRO checkout> --mem 12G --time 01:00:00 --submit

Without --submit the job scripts are written and the sbatch commands printed.
--root defaults to the environment variable BISTRO_OUTPUT_ROOT; another --root with
a new --out runs the analysis on another cohort. --account, --partition and --qos
write the scheduler options of the site into the job scripts (default: none, so that
sbatch takes them from SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS). The jobs call
the interpreter named by BISTRO_PYTHON (default: python on PATH), which must be the
one of the pipeline's Python environment.
With --after_ok the layer tasks wait for other jobs to end successfully, and
with --defer_inputs the files of the run folder are not required to exist at
submission: every task locates its layer, the metadata and the HVG mask when
it starts.
"""

import argparse
import csv
import datetime
import glob
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.environ.get("BISTRO_OUTPUT_ROOT") or None
ALL_LAYERS = ['none', 'cpm', 'cp10k', 'cp100', 'tmm', 'scran', 'deseq2', 'areaNorm',
              'scTransform', 'spanorm-logpac', 'spanorm-pearson']
REGISTRY_HEADER = ('submitted\tjob_id\tname\trun\tkind\tn_tasks\tcpus\tmem\ttime\t'
                   'root\tbistro_commit\tscript\tpurpose\n')


def read_table(path):
    with open(path, newline='') as handle:
        return list(csv.DictReader(handle))


def config_param(text, name, default=''):
    """The value of `name = '...'` (or a bare number) in a Nextflow sample config."""
    match = re.search(rf"^\s*{name}\s*=\s*(?:'([^']*)'|\"([^\"]*)\"|([0-9.]+))", text, re.M)
    if not match:
        return default
    return next(v for v in match.groups() if v is not None)


def resolve_inputs(args):
    slides = {row['run']: row for row in read_table(os.path.join(HERE, 'slides.csv'))}
    datasets = {row['run']: row for row in read_table(args.datasets_csv)}
    if args.run not in slides:
        sys.exit(f"{args.run} is not in slides.csv (the slide set of the experiment)")
    if args.run not in datasets:
        sys.exit(f"{args.run} is not in {args.datasets_csv}")
    config_path = os.path.join(args.bistro_repo, 'sample_configs',
                               datasets[args.run]['config'] + '.config')
    with open(config_path) as handle:
        config = handle.read()
    run_dir = os.path.join(args.root, args.run)
    threshold = config_param(config, 'hvgThreshold', '0.75')
    inputs = {
        'run_dir': run_dir,
        'config': config_path,
        'dataset_name': datasets[args.run]['dataset_name'],
        'hvg_mask': os.path.join(run_dir, 'hvg', f"top_{threshold}_selected_hvg_per_method.csv"),
        'tissue_annotation': config_param(config, 'tissueAnnotation'),
        'he_alignment': config_param(config, 'heAlignmentPath'),
        'pixel_size': config_param(config, 'pixelSize', '0.2125'),
        'regions_are_computational': slides[args.run]['regions'] == 'computational',
    }
    layers = ALL_LAYERS if args.layers == 'all' else args.layers.split(',')
    inputs['layers'] = [l for l in layers if l not in args.exclude_layers.split(',')]
    if not inputs['regions_are_computational']:
        for key in ('tissue_annotation', 'he_alignment'):
            if inputs[key] and not os.path.exists(inputs[key]):
                sys.exit(f"missing input: {inputs[key]}")
    if args.defer_inputs:
        return inputs
    # the files of the run folder, as every task locates them when it starts
    metadata = glob.glob(os.path.join(run_dir, 'norm', '*_metadata.csv'))
    if len(metadata) != 1:
        sys.exit(f"expected one metadata CSV in {run_dir}/norm, found {len(metadata)}")
    for layer in inputs['layers']:
        found = glob.glob(os.path.join(run_dir, 'norm', f"*_counts_{layer}.csv"))
        if len(found) != 1:
            sys.exit(f"expected one layer CSV for {layer} in {run_dir}/norm, found {len(found)}")
    if not os.path.exists(inputs['hvg_mask']):
        sys.exit(f"missing input: {inputs['hvg_mask']}")
    return inputs


ENVIRONMENT = """set -euo pipefail
PY="${BISTRO_PYTHON:-python}"
unset PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
"""


def sbatch_header(args, name, log_dir, mem, time, cpus, array=None):
    lines = ['#!/bin/bash', f"#SBATCH --job-name={name}"]
    lines += [f"#SBATCH --{option}={value}" for option, value in
              (('account', args.account), ('partition', args.partition), ('qos', args.qos)) if value]
    lines += ['#SBATCH --nodes=1',
              f"#SBATCH --cpus-per-task={cpus}",
              f"#SBATCH --mem={mem}",
              f"#SBATCH --time={time}",
              '#SBATCH --requeue',
              f"#SBATCH --output={log_dir}/%x_%A_%a.out" if array is not None
              else f"#SBATCH --output={log_dir}/%x_%j.out"]
    if array is not None:
        lines.append(f"#SBATCH --array={array}")
    return '\n'.join(lines) + '\n'


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, help='run folder name under --root')
    parser.add_argument('--root', default=DEFAULT_ROOT, required=DEFAULT_ROOT is None,
                        help='cohort output root (default: BISTRO_OUTPUT_ROOT)')
    parser.add_argument('--out', required=True, help='output root; <out>/<run>/ is written')
    parser.add_argument('--bistro_repo', required=True,
                        help='BISTRO checkout holding bin/evaluation/niche_identification.py '
                             'and sample_configs/')
    parser.add_argument('--datasets_csv', default=os.path.join(HERE, '..', '..', 'datasets.csv'))
    parser.add_argument('--layers', default='all')
    parser.add_argument('--exclude_layers', default='')
    parser.add_argument('--lambdas', default='0.2,0.8')
    parser.add_argument('--resolutions', default='0.5,0.8,1.0')
    parser.add_argument('--k_geom', default='15')
    parser.add_argument('--n_pcs', default='20')
    parser.add_argument('--max_m', default='1')
    parser.add_argument('--seed', default='1234')
    parser.add_argument('--engine', default='lean', choices=['lean', 'pybanksy'])
    parser.add_argument('--seed_replicates', default='1',
                        help='further Leiden seeds per setting (reproducibility of the clustering)')
    parser.add_argument('--no_baseline', action='store_true',
                        help='skip the non-spatial baseline (lambda 0)')
    parser.add_argument('--mem', required=True, help='memory per layer task, e.g. 12G')
    parser.add_argument('--time', required=True, help='time limit per layer task')
    parser.add_argument('--cpus', default='4')
    parser.add_argument('--ari_mem', default='8G')
    parser.add_argument('--ari_time', default='01:00:00')
    parser.add_argument('--account', default=None, help='SLURM account of the jobs (default: none written)')
    parser.add_argument('--partition', default=None, help='SLURM partition of the jobs (default: none written)')
    parser.add_argument('--qos', default=None, help='SLURM QOS of the jobs (default: none written)')
    parser.add_argument('--name_prefix', default='niches')
    parser.add_argument('--purpose', default='')
    parser.add_argument('--after', default='',
                        help='job ids (comma separated) the layer tasks wait for (afterany)')
    parser.add_argument('--after_ok', default='',
                        help='job ids (comma separated) that must end successfully before the '
                             'layer tasks start (afterok)')
    parser.add_argument('--defer_inputs', action='store_true',
                        help='do not require the files of the run folder at submission')
    parser.add_argument('--pairwise_after', default='',
                        help='further job ids the pairwise job waits for (afterany), e.g. the '
                             'array of the other layers when one layer is run alone')
    parser.add_argument('--submit', action='store_true')
    return parser


def main(argv=None):
    """Write the job scripts of one run; with --submit, return (array job id, pairwise job id)."""
    args = build_parser().parse_args(argv)
    inputs = resolve_inputs(args)
    out_dir = os.path.join(os.path.abspath(args.out), args.run)
    job_dir, log_dir = os.path.join(out_dir, 'jobs'), os.path.join(out_dir, 'logs')
    for folder in (out_dir, job_dir, log_dir):
        os.makedirs(folder, exist_ok=True)
    script = os.path.join(args.bistro_repo, 'bin', 'evaluation', 'niche_identification.py')
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    layer_table = os.path.join(job_dir, f"layers_{stamp}.txt")
    with open(layer_table, 'w') as handle:
        handle.write(''.join(f"{layer}\n" for layer in inputs['layers']))

    q = shlex.quote
    name = f"{args.name_prefix}_{args.run}"
    array_script = os.path.join(job_dir, f"niches_{stamp}.sbatch")
    with open(array_script, 'w') as handle:
        handle.write(sbatch_header(args, name, log_dir, args.mem, args.time, args.cpus,
                                   array=f"0-{len(inputs['layers']) - 1}"))
        handle.write(ENVIRONMENT)
        handle.write(f"""
# the one file a pattern of the run folder matches
one_file() {{
    if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
        echo "expected one file, found: $*" >&2
        return 1
    fi
    printf '%s' "$1"
}}
RUN_DIR={q(inputs['run_dir'])}
LAYER=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {q(layer_table)})
NORM_CSV=$(one_file "$RUN_DIR"/norm/*_counts_"$LAYER".csv)
METADATA_CSV=$(one_file "$RUN_DIR"/norm/*_metadata.csv)
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): {args.run} / $LAYER"
"$PY" {q(script)} \\
    --norm_csv "$NORM_CSV" --layer "$LAYER" \\
    --hvg_mask {q(inputs['hvg_mask'])} \\
    --metadata_csv "$METADATA_CSV" \\
    --tissue_annotation {q(inputs['tissue_annotation'])} \\
    --he_alignment {q(inputs['he_alignment'])} \\
    --pixel_size {q(inputs['pixel_size'])} \\
    --regions_are_computational {'true' if inputs['regions_are_computational'] else 'false'} \\
    --lambdas {q(args.lambdas)} --resolutions {q(args.resolutions)} \\
    --k_geom {q(args.k_geom)} --n_pcs {q(args.n_pcs)} --max_m {q(args.max_m)} \\
    --nonspatial_baseline {'false' if args.no_baseline else 'true'} \\
    --seed {q(args.seed)} --seed_replicates {q(args.seed_replicates)} --engine {args.engine} \\
    --output_dir {q(out_dir)} --dataset_name {q(inputs['dataset_name'])}
""")

    ari_script = os.path.join(job_dir, f"pairwise_{stamp}.sbatch")
    with open(ari_script, 'w') as handle:
        handle.write(sbatch_header(args, f"{args.name_prefix}_ari_{args.run}", log_dir,
                                   args.ari_mem, args.ari_time, '1'))
        handle.write(ENVIRONMENT)
        handle.write(f"""
"$PY" {q(script)} --pairwise --labels_dir {q(out_dir)} --dataset_name {q(inputs['dataset_name'])}
""")

    print(f"run        : {args.run} ({inputs['dataset_name']})")
    print(f"inputs     : {inputs['run_dir']}")
    print(f"layers     : {', '.join(inputs['layers'])}")
    print(f"regions    : {inputs['tissue_annotation']} "
          f"({'computational' if inputs['regions_are_computational'] else 'pathologist'})")
    print(f"outputs    : {out_dir}")
    print(f"array      : sbatch {array_script}")
    print(f"pairwise   : sbatch --dependency=afterok:<array job> {ari_script}")
    if not args.submit:
        print("dry run: nothing submitted (add --submit)")
        return None

    array_command = ['sbatch', '--parsable']
    waits = [f"afterok:{j}" for j in args.after_ok.split(',') if j]
    waits += [f"afterany:{j}" for j in args.after.split(',') if j]
    if waits:
        array_command.append('--dependency=' + ','.join(waits))
    array_id = subprocess.run(array_command + [array_script], check=True,
                              capture_output=True, text=True).stdout.strip().split(';')[0]
    dependency = f"afterok:{array_id}"
    if args.pairwise_after:
        dependency += ''.join(f",afterany:{j}" for j in args.pairwise_after.split(','))
    ari_id = subprocess.run(['sbatch', '--parsable', f"--dependency={dependency}",
                             ari_script], check=True, capture_output=True,
                            text=True).stdout.strip().split(';')[0]
    commit = subprocess.run(['git', '-C', args.bistro_repo, 'rev-parse', '--short', 'HEAD'],
                            capture_output=True, text=True).stdout.strip() or 'unknown'
    registry = os.path.join(os.path.abspath(args.out), 'jobs.tsv')
    new = not os.path.exists(registry)
    with open(registry, 'a') as handle:
        if new:
            handle.write(REGISTRY_HEADER)
        handle.write('\t'.join([stamp, array_id, name, args.run, 'layers',
                                str(len(inputs['layers'])), args.cpus, args.mem, args.time,
                                args.root, commit, array_script, args.purpose]) + '\n')
        handle.write('\t'.join([stamp, ari_id, f"{args.name_prefix}_ari_{args.run}", args.run,
                                'pairwise', '1', '1', args.ari_mem, args.ari_time,
                                args.root, commit, ari_script, args.purpose]) + '\n')
    print(f"submitted  : array {array_id} ({len(inputs['layers'])} tasks), pairwise {ari_id}")
    return array_id, ari_id


if __name__ == '__main__':
    main()
