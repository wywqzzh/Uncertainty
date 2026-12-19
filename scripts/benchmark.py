"""Time one graph-captured batch on frozen weights without writing any results."""

from argparse import ArgumentParser
from time import perf_counter

if not __package__:
    import _bootstrap  # noqa: F401

import joblib
import numpy as np
import torch

from uncertainty.data.datasets import prepare_conditions
from uncertainty.experiments.jobs import PAIRED, jobs
from uncertainty.training.bayesian import build_model
from uncertainty.training.checkpoint import load_weights
from uncertainty.training.cuda_graph import make_update


def benchmark(number):
    record = joblib.load(next(jobs(number, 'xixi', 'low')).archive)
    model = build_model(record['config']).cuda()
    load_weights(model, record)
    model.fast_cuda = record.get('fast_cuda', False)
    cfg = record['config']['training'].copy()
    _, data = prepare_conditions(record, ('validation',), 'cuda')
    batches = [part['validation'] for part in data.values()]
    batch = cfg['batch_size']
    indices = [np.arange(batch) for _ in batches]
    cfg['capacities'] = [int((d.lengths[:batch] + 1).sum()) for d in batches]

    # Include optimizer overhead while holding every parameter fixed.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0, fused=True)
    rng = torch.Generator(device='cuda').manual_seed(99)
    step = make_update(model, batches, optimizer, rng, cfg, True)
    for _ in range(10):
        step(indices)
    elapsed = []
    for _ in range(7):
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(40):
            stats = step(indices)
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000 / 40)
    for key, param in model.named_parameters():
        np.testing.assert_array_equal(param.detach().cpu().numpy(), record['state_dict'][key])
    return np.median(elapsed), *stats.tolist()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        '--model-id', type=int, nargs='+', choices=tuple(PAIRED), default=list(PAIRED)
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for number in args.model_id:
        ms, loss, norm = benchmark(number)
        print(
            f'Model {number}  {ms:.5f} ms  loss={loss:.15g}  gradient_norm={norm:.15g}', flush=True
        )


if __name__ == '__main__':
    main()
