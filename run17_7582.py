#!/usr/bin/env python3
"""Run the original Analysis17 branches against a successful expanded C3 run."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
C3_CV = Path('/data02/linzhenzong/GB2/Pan-neuro/C3_CV')
SOURCE_RUN = C3_CV/'results_c3_7582/run_20261213_154153'
ENTRIES = ('cv12', 'fixed9', 'union13')
STAGES = ('audit', 'pilot', 'run', 'cv', 'spatial', 'show')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entry', nargs='?', choices=('all', *ENTRIES), default='all')
    parser.add_argument('stage', nargs='?', choices=STAGES, default='audit')
    parser.add_argument('show_stage', nargs='?', choices=STAGES[:-1], default='run')
    parser.add_argument('--source-run', type=Path, default=SOURCE_RUN, help='Successful 7,582-subject run from script 34.')
    parser.add_argument('--pipeline-status', type=Path, help='Explicit successful fit pipeline_status.json from this run.')
    parser.add_argument('--legacy-root', type=Path, default=C3_CV, help='Original C3_CV directory containing 15e and fdc_nt_cv_sas.')
    parser.add_argument('--legacy-ref', type=Path, help='Original frozen C3 result directory referenced by 15e.')
    parser.add_argument('--script16', type=Path, help='Path to the validated original 16a script if stored in another directory.')
    parser.add_argument('--cv-code-dir', type=Path, help='Original CV engine, or the directory unpacked from the successful script 34 code bundle.')
    parser.add_argument('--run15', type=Path, help='Completed original GB2 15e directory. Otherwise use RUN15 or legacy discovery.')
    parser.add_argument('--atlas', type=Path, help='Original standard 4S156 NIfTI label image.')
    parser.add_argument('--confirm-4s156', action='store_true', help='Use the legacy option for already verified, unavailable 4S156 NIfTI.')
    parser.add_argument('--c3-fdc-roi', type=Path, help='Expanded C3 FDC_SIGNED_ROI_mean_4S156.csv for fixed9 and union13.')
    parser.add_argument('--output-root', type=Path, help='Result directory. Defaults to analysis17_4S156 inside the source run.')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261212, help='Historical Analysis17 resampling seed. Fold numbers come from the source run.')
    parser.add_argument('--detail', action='store_true', help='Print detailed results with show.')
    args = parser.parse_args()
    if args.jobs < 1 or args.seed < 0:
        parser.error('--jobs must be positive and --seed must be nonnegative.')
    active_stage = args.show_stage if args.stage == 'show' else args.stage
    if args.entry == 'cv12' and active_stage in ('cv', 'spatial'):
        parser.error('cv12 uses audit, pilot or run.')
    return args


def resolved(path):
    return path.expanduser().resolve()


def environment(args):
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1',
           'ANALYSIS17_LEGACY_ROOT': str(resolved(args.legacy_root))}
    for path, key in ((args.legacy_ref, 'ANALYSIS17_LEGACY_REF'), (args.script16, 'ANALYSIS17_16A'),
                      (args.cv_code_dir, 'ANALYSIS17_CV_CODE')):
        if path is not None:
            env[key] = str(resolved(path))
    return env


def options(args, source, output):
    arguments = ['--stage', args.stage, '--jobs', str(args.jobs), '--seed', str(args.seed),
                 '--source-run', str(source), '--output-root', str(output)]
    run15 = args.run15 or (Path(os.environ['RUN15']) if os.environ.get('RUN15') else None)
    for flag, value in (('--pipeline-status', args.pipeline_status), ('--run15', run15),
                        ('--atlas', args.atlas), ('--c3-fdc-roi', args.c3_fdc_roi)):
        if value is not None:
            arguments.extend([flag, str(resolved(value))])
    if args.confirm_4s156:
        arguments.append('--confirm-4s156')
    return arguments


def run_with_log(command, env, path):
    with path.open('w', encoding='utf-8') as log:
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace') as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            return process.wait()


def run(args):
    os.umask(0o077)
    source = resolved(args.source_run)
    output = resolved(args.output_root or source/'analysis17_4S156')
    active_stage = args.show_stage if args.stage == 'show' else args.stage
    entries = ENTRIES if args.entry == 'all' else (args.entry,)
    if active_stage in ('cv', 'spatial'):
        entries = tuple(name for name in entries if name != 'cv12')
    env = environment(args)
    python = [sys.executable, '-B', '-u']

    if args.stage == 'show':
        flags = ['--output-root', str(output), *(['--detail'] if args.detail else [])]
        status = [subprocess.run([*python, str(HERE/'summary17.py'), name, active_stage, *flags],
                                 env=env, check=False).returncode for name in entries]
        return 2 if any(status) else 0

    required = [source/'inputs/input_manifest.json', source/'cv/run_manifest.json', source/'cv/fold_assignments.csv']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('Source run inputs not found: ' + ', '.join(missing))
    legacy = resolved(args.legacy_root)
    if not (legacy/'15e_gb2_14cov.py').is_file() or not (legacy/'fdc_nt_cv_sas').is_dir():
        raise FileNotFoundError(f'{legacy}: specify the original C3_CV directory with --legacy-root.')
    if output == resolved(legacy/'results_17_4S156'):
        raise ValueError('Choose a separate output root for the expanded cohort.')

    print(f'C3 source run: {source}\nAnalysis17 outputs: {output}', flush=True)
    invocation = output/'launch_logs'/f'{args.stage}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    invocation.mkdir(parents=True, exist_ok=False)
    manifest = {'source_run': str(source), 'output_root': str(output),
                'legacy_root': str(legacy), 'stage': args.stage, 'entries': {}}
    status_path = invocation/'analysis17_status.json'
    switches = options(args, source, output)
    for name in entries:
        print(f'\n===== {name} {args.stage} =====', flush=True)
        log_path = invocation/f'{name}.log'
        command = [*python, str(HERE/'17_run.py'), name, *switches]
        code = run_with_log(command, env, log_path)
        record = dict(returncode=code, log=str(log_path))
        marker = output/name/f'latest_{args.stage}.json'
        if code == 0 and marker.is_file():
            record.update(json.loads(marker.read_text(encoding='utf-8-sig')))
        elif code == 0:
            record.update(returncode=2, status='missing_completion_marker')
        manifest['entries'][name] = record
        pending = status_path.with_suffix('.tmp')
        pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        pending.replace(status_path)
    print(f'Launch status: {status_path}', flush=True)
    return 2 if any(record['returncode'] for record in manifest['entries'].values()) else 0


if __name__ == '__main__':
    try:
        sys.exit(run(parse_args()))
    except (OSError, ValueError) as exc:
        print(f'Analysis17 7582: {exc}', file=sys.stderr)
        sys.exit(2)
