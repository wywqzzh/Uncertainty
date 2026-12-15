"""Run five-condition joint F8-8 fits, then audit, simulate and plot."""

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from uncertainty.experiments.registry import ensure_writable_destination, output_root
from uncertainty.experiments.jobs import jobs, completed_fit
from uncertainty.paths import ROOT

MODULES = {"fit.py": "uncertainty.training.diffusion", "analyze.py": "analysis.evidence.analyze"}

import joblib

from uncertainty.data.datasets import GROUPS, SUBJECTS, group_datasets
from uncertainty.experiments.artifacts import DATA_DIR, FIGURE_DIR
from uncertainty.experiments.diffusion import checkpoint_path


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def preserve_results(destination):
    """Keep files in place, with a manifest covering every completed old artifact."""
    manifest = destination / 'preserved_results.json'
    if not manifest.exists():
        files = {}
        for folder in (DATA_DIR, FIGURE_DIR):
            for path in sorted(folder.rglob('*')):
                if not path.is_file():
                    continue
                files[str(path.relative_to(ROOT))] = file_hash(path)
        write_json(manifest, files)
    files = json.loads(manifest.read_text())
    changed = [
        name
        for name, digest in files.items()
        if not (ROOT / name).exists() or file_hash(ROOT / name) != digest
    ]
    if changed:
        raise RuntimeError(f'Preserved baseline results changed: {changed}')
    return len(files)


def run_cli(script, arguments, log):
    command = [sys.executable, '-m', MODULES[script], *arguments]
    with log.open('a', buffering=1) as stream:
        print(shlex.join(command), file=stream, flush=True)
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def fit_candidate(group, forgetting, args, mark):
    variant = 'forgetting'
    path = checkpoint_path(args.output, group, forgetting)
    spec = next(j for j in jobs(2) if SUBJECTS[j.monkey] == group)
    if completed_fit(spec, path, args.max_epochs):
        mark(group, forgetting, 'fitted', reused=True)
        return
    arguments = [
        '--group',
        group,
        '--output',
        str(args.output),
        '--device',
        args.device,
        '--max-epochs',
        str(args.max_epochs),
    ]
    if forgetting:
        arguments.append('--forgetting')
    if (path.parent / 'training_state.pt').exists():
        arguments.append('--resume')
    mark(group, forgetting, 'fitting')
    run_cli('fit.py', arguments, args.output / 'batch/logs' / f'{group}_{variant}_fit.log')
    record = joblib.load(path)
    if record['stop_reason'] not in ('max_epochs', 'patience'):
        raise RuntimeError(f"Fit stopped with {record['stop_reason']}; do not automatically open TEST.")
    mark(group, forgetting, 'fitted', best_epoch=record['best_epoch'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=output_root(2))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-workers', type=int, default=3)
    parser.add_argument('--max-epochs', type=int, default=1500)
    parser.add_argument('--finalize-test', action='store_true')
    args = parser.parse_args()
    ensure_writable_destination(args.output)
    batch = args.output / 'batch'
    (batch / 'logs').mkdir(parents=True, exist_ok=True)
    process_lock = (batch / 'run.lock').open('a')
    fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = [(group, forgetting) for group in GROUPS for forgetting in (True,)]
    report = dict(
        stage='preparing',
        pid=os.getpid(),
        started=datetime.now(timezone.utc).isoformat(),
        device=args.device,
        max_workers=args.max_workers,
        max_epochs=args.max_epochs,
        datasets={group: group_datasets(group) for group in GROUPS},
        jobs={},
    )
    for group, forgetting in jobs:
        variant = 'forgetting'
        report['jobs'][f'{group}/{variant}'] = dict(stage='pending')
    lock = Lock()

    def mark(group, forgetting, stage, **values):
        variant = 'forgetting'
        with lock:
            report['jobs'][f'{group}/{variant}'].update(stage=stage, **values)
            report['updated'] = datetime.now(timezone.utc).isoformat()
            write_json(batch / 'status.json', report)
            print(json.dumps(dict(group=group, variant=variant, stage=stage, **values)), flush=True)

    write_json(batch / 'status.json', report)
    write_json(
        batch / 'run.json',
        dict(
            report,
            training_seed=1234,
            simulation_seeds=[1234, 1235, 1236],
            parameters=dict(forgetting=1002),
            condition_weight='equal, including the reference condition',
        ),
    )
    try:
        report['stage'] = 'preserving_baseline_results'
        write_json(batch / 'status.json', report)
        report['preserved_files'] = preserve_results(batch)
        report['stage'] = 'fitting'
        failed = set()
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(fit_candidate, group, forgetting, args, mark): (group, forgetting)
                for group, forgetting in jobs
            }
            for future in as_completed(futures):
                group, forgetting = futures[future]
                try:
                    future.result()
                except Exception as error:
                    failed.add((group, forgetting))
                    mark(group, forgetting, 'failed', error=str(error))
        report['stage'] = 'evaluation' if args.finalize_test else 'validation_only'
        for group, forgetting in jobs:
            if not args.finalize_test or (group, forgetting) in failed:
                continue
            mark(group, forgetting, 'audit_test_simulation')
            arguments = [
                '--group',
                group,
                '--output',
                str(args.output),
                '--device',
                args.device,
                '--finalize',
            ]
            variant = 'forgetting'
            if forgetting:
                arguments.append('--forgetting')
            try:
                run_cli('analyze.py', arguments, batch / 'logs' / f'{group}_{variant}_analysis.log')
                mark(group, forgetting, 'complete')
            except Exception as error:
                failed.add((group, forgetting))
                mark(group, forgetting, 'failed', error=str(error))
        report.update(stage='failed' if failed else 'complete', preserved_files=preserve_results(batch))
    except Exception as error:
        report.update(stage='failed', error=str(error))
    report['ended'] = datetime.now(timezone.utc).isoformat()
    write_json(batch / 'status.json', report)
    print(json.dumps(report), flush=True)
    return int(report['stage'] != 'complete')


if __name__ == '__main__':
    raise SystemExit(main())
