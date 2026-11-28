"""Schedule independent 500-epoch fits and analyses; never launch duplicates."""

import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from gaussian_decision.config import configuration
from gaussian_decision.data import atomic_json
from gaussian_decision.model import VARIANTS


def worker(args):
    import torch
    from gaussian_decision.training import fit
    from gaussian_decision.analysis import analyze
    torch.set_num_threads(1)
    folder = ROOT/'results/fits'/args.monkey/args.partition/args.variant
    config = configuration(args.monkey, args.partition, args.variant, epochs=args.epochs,
                           integration_points=args.integration_points)
    fit(config, folder, ROOT/'results/splits', args.device, resume=(folder/'last.pt').exists())
    analyze(folder, ROOT/'results/splits', args.device)


def stage(jobs, args):
    running, failed = [], []
    queue = list(jobs)
    while queue or running:
        for item in list(running):
            status = item['process'].poll()
            if status is not None:
                item['stream'].close(); running.remove(item)
                if status:
                    failed.append(dict(job=item['job'], exit_code=status))
                print(dict(finished=item['job'], exit_code=status), flush=True)
        if failed:
            # Existing peers finish their authorized work; do not launch new jobs after a failure.
            queue.clear()
        while queue and len(running) < args.parallel:
            candidate = next((j for j in queue if j[2] != 'posterior' or
                               not any(r['job'][2] == 'posterior' for r in running)), None)
            if candidate is None:
                break
            queue.remove(candidate)
            monkey, partition, variant = candidate
            folder = ROOT/'results/fits'/monkey/partition/variant
            status_file = folder/'status.json'
            if status_file.exists():
                saved = json.loads(status_file.read_text())
                if saved.get('stage') == 'complete' and saved['epoch'] >= args.epochs:
                    print(dict(skipped=candidate), flush=True); continue
            folder.mkdir(parents=True, exist_ok=True)
            stream = (folder/'run.log').open('a')
            command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--monkey', monkey,
                '--partition', partition, '--variant', variant, '--epochs', str(args.epochs),
                '--integration-points', str(args.integration_points), '--device', args.device]
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                       env={**os.environ, 'PYTHONUNBUFFERED':'1'})
            running.append(dict(job=candidate, process=process, stream=stream))
            print(dict(started=candidate, pid=process.pid), flush=True)
        atomic_json(ROOT/'results/monitoring/scheduler.json', dict(
            running=[dict(job=r['job'], pid=r['process'].pid) for r in running],
            queued=queue, failed=failed, updated_unix=time.time()))
        if running:
            time.sleep(10)
    if failed:
        raise RuntimeError(f'Failed jobs: {failed}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parallel', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--integration-points', type=int, default=256)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--monkey', choices=('xixi','yaya'))
    parser.add_argument('--partition', choices=('mask','no_mask'))
    parser.add_argument('--variant', choices=VARIANTS)
    args = parser.parse_args()
    if args.worker:
        worker(args); return
    if not 1 <= args.parallel <= 3:
        parser.error('Use one to three independent GPU processes.')
    audit = json.loads((ROOT/'results/audit/posterior.json').read_text())
    if not audit['gradient_ok'] or audit['selected_points'] is None or args.integration_points < audit['selected_points']:
        raise ValueError('Posterior numerical audit has not passed at this integration resolution.')
    lock_path = ROOT/'results/monitoring/run.lock'; lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage([('xixi','mask',v) for v in VARIANTS], args)
        stage([(m,p,v) for m,p in [('xixi','no_mask'),('yaya','mask'),('yaya','no_mask')]
               for v in VARIANTS], args)
        from gaussian_decision.analysis import summarize
        summarize(ROOT/'results')
        atomic_json(ROOT/'results/monitoring/scheduler.json', dict(stage='complete', fits=16,
                                                                  updated_unix=time.time()))


if __name__ == '__main__':
    main()
