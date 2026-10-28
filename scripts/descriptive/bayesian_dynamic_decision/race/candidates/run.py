"""Queue three independent candidate fits; TEST is opt-in after all fits finish."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import torch
import joblib
from scripts.descriptive.bayesian_dynamic_decision.race.candidates.common import CANDIDATES, OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import GROUPS, checkpoint_path

SCRIPTS = Path(__file__).resolve().parent


def command(script, args, candidate, device):
    result = [sys.executable, str(SCRIPTS/script), '--candidate', candidate,
              '--group', args.group, '--output', str(args.output), '--device', device]
    if script == 'fit.py':
        result += ['--max-epochs', str(args.max_epochs), '--patience', str(args.patience)]
        if args.resume:
            result += ['--resume']
        if args.smoke_test:
            result += ['--smoke-test']
    else:
        result += ['--finalize']
    return result


def execute(command, log):
    environment = dict(os.environ, PYTHONPATH=str(ROOT/'src')+os.pathsep+str(ROOT),
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with log.open('a', buffering=1) as stream:
        print(shlex.join(command), file=stream, flush=True)
        subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--devices', nargs='+', help='Explicit devices; otherwise cycle over available GPUs.')
    parser.add_argument('--max-workers', type=int, default=3)
    parser.add_argument('--max-epochs', type=int, default=1500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--finalize', action='store_true', help='After all fits finish, audit then evaluate TEST, simulate and plot.')
    args = parser.parse_args()
    if args.smoke_test and (args.finalize or args.resume):
        parser.error('Smoke tests neither resume official runs nor finalize TEST.')
    devices = args.devices or [f'cuda:{i}' for i in range(torch.cuda.device_count())]
    if not devices:
        parser.error('No GPU available; specify --devices cpu to run on CPU.')
    folder = args.output/'batch'/args.group
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = folder/'status.json'
    status = dict(stage='fitting', jobs={c: dict(stage='pending', device=devices[i%len(devices)])
                                       for i,c in enumerate(CANDIDATES)})

    def save_status():
        status_path.write_text(json.dumps(status, indent=2)+'\n')

    save_status()
    try:
        for script, stage in [('fit.py', 'fitted'), *([('analyze.py','complete')] if args.finalize else [])]:
            status['stage'] = 'fitting' if script == 'fit.py' else 'finalizing'
            save_status()
            with ThreadPoolExecutor(max_workers=min(3,args.max_workers)) as pool:
                jobs = {}
                for candidate in CANDIDATES:
                    path = checkpoint_path(args.output/candidate, args.group, False)
                    if script == 'fit.py' and path.exists() and not args.smoke_test:
                        saved = joblib.load(path)
                        finished = not path.with_suffix('.progress.joblib').exists() and saved['stop_reason'] != 'running'
                        if finished and (not args.resume or saved['evaluation_stage'] == 'test_finalized'):
                            status['jobs'][candidate]['stage'] = 'fitted'
                            continue
                    job = pool.submit(execute, command(script,args,candidate,status['jobs'][candidate]['device']),
                                      folder/f'{candidate}_{script[:-3]}.log')
                    jobs[job] = candidate
                for future in as_completed(jobs):
                    candidate = jobs[future]
                    future.result()
                    status['jobs'][candidate]['stage'] = stage
                    save_status()
            if script == 'fit.py' and not args.smoke_test:
                execute([sys.executable, str(SCRIPTS/'compare.py'), '--output', str(args.output),
                         '--group', args.group], folder/'comparison.log')
        status['stage'] = 'complete' if args.finalize else ('smoke_complete' if args.smoke_test else 'validation_complete')
        if args.finalize and not args.smoke_test:
            execute([sys.executable, str(SCRIPTS/'compare.py'), '--output', str(args.output), '--group', args.group,
                     *(['--test'] if args.finalize else [])], folder/'comparison.log')
    except Exception as error:
        status.update(stage='failed', error=str(error))
        save_status()
        raise
    save_status()
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()


if __name__ == '__main__':
    main()
