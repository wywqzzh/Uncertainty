"""Read-only health checks for the twelve 500-epoch choice fits.

Never changes training settings or starts/restarts a fit. Save snapshots and
alert transitions; stop the monitor timer once all fits and reports complete.
"""

import argparse
import json
import math
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib

from uncertainty.experiments.registry import output_root

OUTPUT = output_root(4)
SERVICE = 'uncertainty-choice-standard-500.service'
TIMER = 'uncertainty-choice-standard-monitor.timer'


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=20)
    return result.stdout.strip()


def process_matches(pid, monkey, partition, variant):
    try:
        arguments = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, ProcessLookupError):
        return False
    parts = [p.decode(errors='replace') for p in arguments if p]
    return any(
        p.endswith('/choice_observation.py')
        or p in ('choice_observation.py', 'analysis.comparison.standard_pipeline')
        for p in parts
    ) and all(
        flag in parts and parts.index(flag) + 1 < len(parts) and parts[parts.index(flag) + 1] == value
        for flag, value in [('--monkey', monkey), ('--partition', partition), ('--variant', variant)]
    )


def inspect_job(folder, state, now, max_epochs):
    result, alerts = dict(stage=state['stage']), []
    monkey, partition, variant = folder.parts[-3:]
    if state['stage'] == 'queued':
        return result, alerts
    if state['stage'] == 'running':
        result['pid'] = state['pid']
        result['process_alive'] = process_matches(state['pid'], monkey, partition, variant)
        if not result['process_alive']:
            alerts.append('worker process missing')
    if state['stage'] == 'failed':
        alerts.append(f"worker exit code {state.get('exit_code')}")
    final, progress = folder / 'fit.joblib', folder / 'fit.progress.joblib'
    # During resumed fitting a previous final checkpoint can coexist with newer progress.
    available = [p for p in (final, progress) if p.exists()]
    checkpoint = max(available, key=lambda p: p.stat().st_mtime) if available else None
    if checkpoint is None:
        if now - state.get('started_unix', now) > 900:
            alerts.append('no checkpoint after 15 minutes')
    else:
        try:
            record = joblib.load(checkpoint)
            epoch = record['epochs']
            result.update(
                epoch=epoch,
                best_epoch=record['best_epoch'],
                checkpoint_age_seconds=round(now - checkpoint.stat().st_mtime),
                validation_best=record['validation']['mean'],
                validation_latest=next(
                    r['validation'] for r in reversed(record['history']) if 'validation' in r
                ),
            )
            recent = record['history'][-10:]
            mean_seconds = sum(r['seconds'] for r in recent) / len(recent)
            result['seconds_per_epoch'] = mean_seconds
            result['estimated_remaining_minutes'] = max(0, max_epochs - epoch) * mean_seconds / 60
            if record['config']['training']['max_epochs'] != max_epochs:
                alerts.append('epoch setting differs from scheduled budget')
            if (
                record.get('evaluation_stage') != 'validation_only'
                or record.get('stop_enabled') is not True
                or record.get('normalize_values') is not True
            ):
                alerts.append('unexpected evaluation or STOP configuration')
            if [r['epoch'] for r in record['history']] != list(range(1, epoch + 1)):
                alerts.append('training history is not contiguous')
            if not all(math.isfinite(v) for v in result['validation_latest'].values()):
                alerts.append('nonfinite validation metric')
            if not all(
                math.isfinite(r['train_objective']) and math.isfinite(r['gradient_norm_mean'])
                for r in recent
            ):
                alerts.append('nonfinite loss or gradient norm')
            stall_seconds = max(900.0, 20 * mean_seconds)
            if state['stage'] == 'running' and result['checkpoint_age_seconds'] > stall_seconds:
                alerts.append(f'checkpoint not updated for {result["checkpoint_age_seconds"]} seconds')
            if state['stage'] == 'complete' and epoch != max_epochs:
                alerts.append(f'completed below epoch budget: {epoch}')
            state_file = folder / 'training_state.pt'
            if state_file.exists():
                with zipfile.ZipFile(state_file) as archive:
                    bad = archive.testzip()
                if bad is not None:
                    alerts.append(f'training state CRC error: {bad}')
            else:
                alerts.append('resumable training state missing')
        except Exception as error:
            alerts.append(f'checkpoint read failure: {type(error).__name__}: {error}')
    log = folder / 'run.log'
    if log.exists():
        lines = log.read_text(errors='replace').splitlines()
        errors = [
            line
            for line in lines
            if any(
                term in line
                for term in (
                    'Traceback (most recent call last)',
                    'CUDA out of memory',
                    'FloatingPointError:',
                    'OSError: [Errno 28]',
                )
            )
        ]
        result['log_errors'] = errors[-3:]
        if errors and state['stage'] in ('running', 'failed'):
            alerts.append('exception recorded in worker log')
    if state['stage'] == 'complete' and not (folder / 'analysis.json').exists():
        alerts.append('completed worker missing analysis manifest')
    return result, alerts


def inspect(output, service_name=SERVICE):
    now = datetime.now(timezone.utc)
    status = json.loads((output / 'status.json').read_text())
    service = command(
        [
            'systemctl',
            '--user',
            'show',
            service_name,
            '-p',
            'LoadState',
            '-p',
            'ActiveState',
            '-p',
            'SubState',
            '-p',
            'Result',
        ]
    )
    gpu = command(
        [
            'nvidia-smi',
            '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
            '--format=csv,noheader,nounits',
        ]
    )
    free_gb = shutil.disk_usage(output).free / 1024**3
    snapshot = dict(
        time_utc=now.isoformat(),
        stage=status['stage'],
        service=service,
        gpu=gpu,
        disk_free_gb=free_gb,
        jobs={},
        alerts=[],
    )
    if free_gb < 5:
        snapshot['alerts'].append('free disk space below 5 GiB')
    for name, state in status['jobs'].items():
        row, alerts = inspect_job(output / name, state, now.timestamp(), status['max_epochs'])
        snapshot['jobs'][name] = row
        snapshot['alerts'].extend(f'{name}: {message}' for message in alerts)
    snapshot['completed'] = sum(j['stage'] == 'complete' for j in snapshot['jobs'].values())
    snapshot['running'] = sum(
        j['stage'] == 'running' and j.get('process_alive', False) for j in snapshot['jobs'].values()
    )
    if snapshot['running'] > 3:
        snapshot['alerts'].append('more than three fitting workers')
    if status['stage'] == 'running' and 'ActiveState=active' not in service:
        snapshot['alerts'].append('scheduler is inactive while jobs remain')
    if status['stage'] == 'failed':
        snapshot['alerts'].append('scheduler reported failure')
    expected = [
        output / 'summary' / name
        for name in [
            'validation_means.csv',
            'validation_conditions.csv',
            '1_xixi_accuracy.png',
            '1_yaya_accuracy.png',
        ]
    ]
    snapshot['finished'] = (
        snapshot['completed'] == 12
        and status['stage'] == 'complete'
        and 'ActiveState=active' not in service
        and ('Result=success' in service or 'LoadState=not-found' in service)
        and all(p.exists() for p in expected)
        and not snapshot['alerts']
    )
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--stop-timer-on-complete', action='store_true')
    parser.add_argument('--service', default=SERVICE)
    parser.add_argument('--timer', default=TIMER)
    args = parser.parse_args()
    folder = args.output / 'monitoring'
    folder.mkdir(parents=True, exist_ok=True)
    previous = json.loads((folder / 'latest.json').read_text()) if (folder / 'latest.json').exists() else {}
    try:
        snapshot = inspect(args.output, args.service)
    except Exception as error:
        snapshot = dict(
            time_utc=datetime.now(timezone.utc).isoformat(),
            finished=False,
            alerts=[f'monitor failure: {type(error).__name__}: {error}'],
        )
    temporary = folder / 'latest.tmp'
    temporary.write_text(json.dumps(snapshot, indent=2) + '\n')
    temporary.replace(folder / 'latest.json')
    with (folder / 'history.jsonl').open('a') as handle:
        handle.write(json.dumps(snapshot) + '\n')
    if snapshot['alerts'] != previous.get('alerts', []) or snapshot.get('finished') != previous.get(
        'finished', False
    ):
        with (folder / 'events.jsonl').open('a') as handle:
            handle.write(json.dumps(snapshot) + '\n')
    print(json.dumps(snapshot), flush=True)
    if snapshot.get('finished') and args.stop_timer_on_complete:
        subprocess.run(['systemctl', '--user', 'stop', args.timer], check=True)


if __name__ == '__main__':
    main()
