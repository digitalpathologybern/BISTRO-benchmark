#!/usr/bin/env python
"""
Launch the niche module on every slide of the experiment (slides.csv), with the
memory, time and CPUs of resources.csv, and the jobs that follow it: the
aggregated tables and the figure.

    python launch_all.py --out <out> --bistro_repo <BISTRO checkout> --root <cohort root>
        [--runs a,b] [--skip_runs c] [--waiters <tsv>] [--collect] [--status final] [--submit]

--waiters       a tab-separated table with the columns run, driver_jobid and
                waiter_jobid, for a cohort that is still being computed. The
                layer tasks of a run start once its waiter job has ended
                successfully (the normalized layers, the metadata and the HVG
                masks of the run are then in --root) and locate their inputs
                at that moment.
--collect       after the pairwise job of every run, submit aggregate_niches.py
                (tables in <out>/tables), then figures/supp_figure_niches.py
                (figure in <out>/figures). The rankings carry the spatial coherence of the
                HVG benchmark of --root; with --waiters that table is only read
                in a second pass of aggregate_niches.py, submitted to run once
                the driver jobs of the runs have ended.
--collect_only  submit only the jobs of --collect, on the outputs already in <out>.

Every other option is passed on to run_niches.py. Without --submit the job
scripts are written and nothing is submitted.
"""

import argparse
import csv
import datetime
import os
import shlex
import subprocess
import sys

import run_niches

HERE = os.path.dirname(os.path.abspath(__file__))
AGGREGATE_RUNS = os.path.normpath(os.path.join(HERE, '..', '..', 'aggregate', 'aggregate_runs.py'))
FIGURE = os.path.normpath(os.path.join(HERE, '..', '..', 'figures', 'supp_figure_niches.py'))


def collect_script(shared, out, status, coherence):
    """The body of the job that writes the aggregated tables."""
    q = shlex.quote
    tables = os.path.join(out, 'tables')
    lines = []
    command = (f"\"$PY\" {q(os.path.join(HERE, 'aggregate_niches.py'))} --out {q(out)} "
               f"--dest {q(tables)} --status {q(status)} --sacct")
    if coherence:
        bench = os.path.join(tables, 'hvg_benchmark')
        lines.append(f"\"$PY\" {q(AGGREGATE_RUNS)} --output-root {q(shared.root)} "
                     f"--runs {q(os.path.join(HERE, 'slides.csv'))} --out {q(bench)} "
                     "--tables hvg_benchmark")
        command += f" --hvg_benchmark_csv {q(os.path.join(bench, 'hvg_benchmark.csv'))}"
    lines.append(command)
    return '\n'.join(lines) + '\n'


def figure_script(shared, out, hidden):
    """The body of the job that draws the figure."""
    q = shlex.quote
    command = (f"\"$PY\" {q(FIGURE)} --tables {q(os.path.join(out, 'tables'))} "
               f"--out {q(out)} --root {q(shared.root)} --dest {q(os.path.join(out, 'figures'))} "
               "--stem supp_figure_niches")
    runs = [r for r in hidden.split(',') if r]
    if runs:
        command += ' --exclude_region_runs ' + ' '.join(q(r) for r in runs)
    return command + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', default='', help='comma separated subset of runs')
    parser.add_argument('--skip_runs', default='')
    parser.add_argument('--waiters', default='')
    parser.add_argument('--collect', action='store_true')
    parser.add_argument('--collect_only', action='store_true')
    parser.add_argument('--status', default='preview', help='written in every table: preview or final')
    parser.add_argument('--hide_region_diagnostics', default='',
                        help='runs (comma separated) whose region diagnostics the figure does not draw')
    parser.add_argument('--collect_mem', default='8G')
    parser.add_argument('--collect_time', default='01:00:00')
    args, passed = parser.parse_known_args()
    shared = run_niches.build_parser().parse_args(passed + ['--run', '', '--mem', '', '--time', ''])
    out = os.path.abspath(shared.out)

    with open(os.path.join(HERE, 'resources.csv'), newline='') as handle:
        resources = list(csv.DictReader(handle))
    waiters = {}
    if args.waiters:
        with open(args.waiters, newline='') as handle:
            waiters = {row['run']: row for row in csv.DictReader(handle, delimiter='\t')}
    keep = set(args.runs.split(',')) if args.runs else None
    skip = set(args.skip_runs.split(',')) if args.skip_runs else set()

    pairwise, drivers = [], []
    for row in resources:
        if args.collect_only or (keep is not None and row['run'] not in keep) or row['run'] in skip:
            continue
        command = ['--run', row['run'], '--mem', row['mem'], '--time', row['time'],
                   '--cpus', row['cpus']] + passed
        if waiters:
            if row['run'] not in waiters:
                sys.exit(f"{row['run']} is not in {args.waiters}")
            command += ['--after_ok', waiters[row['run']]['waiter_jobid'], '--defer_inputs']
            drivers.append(waiters[row['run']]['driver_jobid'])
        print('# run_niches.py', ' '.join(shlex.quote(c) for c in command), flush=True)
        ids = run_niches.main(command)
        if ids:
            pairwise.append(ids[1])
    if not (args.collect or args.collect_only):
        return

    job_dir, log_dir = os.path.join(out, 'jobs'), os.path.join(out, 'logs')
    for folder in (job_dir, log_dir):
        os.makedirs(folder, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    # (kind, body, dependency on the jobs submitted before it)
    plan = [('collect', collect_script(shared, out, args.status, coherence=not waiters),
             lambda ids: 'afterok:' + ':'.join(pairwise) if pairwise else ''),
            ('figure', figure_script(shared, out, args.hide_region_diagnostics),
             lambda ids: f"afterok:{ids['collect']}")]
    if waiters:
        plan.append(('collect_coherence', collect_script(shared, out, args.status, coherence=True),
                     lambda ids: f"afterany:{ids['figure']}"
                     + (',afterany:' + ':'.join(drivers) if drivers else '')))
    ids, rows = {}, []
    for kind, body, dependency in plan:
        name = f"{shared.name_prefix}_{kind}"
        script = os.path.join(job_dir, f"{kind}_{stamp}.sbatch")
        with open(script, 'w') as handle:
            handle.write(run_niches.sbatch_header(shared, name, log_dir, args.collect_mem,
                                                  args.collect_time, '1'))
            handle.write(run_niches.ENVIRONMENT + '\n' + body)
        if not shared.submit:
            print(f"{kind:18s}: sbatch {script}")
            continue
        command = ['sbatch', '--parsable']
        wait = dependency(ids)
        if wait:
            command.append(f"--dependency={wait}")
        ids[kind] = subprocess.run(command + [script], check=True, capture_output=True,
                                   text=True).stdout.strip().split(';')[0]
        rows.append([stamp, ids[kind], name, 'all', kind, '1', '1', args.collect_mem,
                     args.collect_time, shared.root, '', script, shared.purpose])
        print(f"submitted  : {kind} {ids[kind]}" + (f" ({wait})" if wait else ''))
    if rows:
        registry = os.path.join(out, 'jobs.tsv')
        new = not os.path.exists(registry)
        with open(registry, 'a') as handle:
            if new:
                handle.write(run_niches.REGISTRY_HEADER)
            handle.write(''.join('\t'.join(row) + '\n' for row in rows))


if __name__ == '__main__':
    main()
