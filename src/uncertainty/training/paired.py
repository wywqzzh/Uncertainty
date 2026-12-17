"""Fit paired sampled and expected updates using TRAIN and VALIDATION only."""

import json
import math
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from uncertainty.config import paired_training, settings
from uncertainty.data.datasets import prepare_conditions
from uncertainty.data.splits import input_hashes
from uncertainty.evaluation.validation import evaluate
from uncertainty.experiments.artifacts import save_result, state_copy
from uncertainty.experiments.integrity import state_digest
from uncertainty.experiments.paired import initialize, load_weights
from uncertainty.experiments.registry import (
    CHOICES,
    GROUPS,
    METHODS,
    MONKEYS,
    PAIRED,
    SEED,
    output_root,
    paired_run_dir,
    validation_path,
)
from uncertainty.training.batching import balanced_indices
from uncertainty.training.checkpoint import guard_training, resume_path
from uncertainty.training.cuda_graph import capacities, make_update, resume_progress, save_progress


def fit(args):
    folder = paired_run_dir(
        args.output, args.method, args.monkey, args.group, args.choice, args.unit_weights,
        getattr(args, "gaze", "belief"),
    )
    fit_dataset(args, folder, prepare_conditions)


def fit_dataset(args, folder, prepare_data, *, initializer=initialize):
    """Run the same paired protocol on frozen animal trials or a synthetic replicate."""
    torch.set_num_threads(1)
    path = folder / 'fit.joblib'
    progress = resume_path(path, 'paired')
    if not args.smoke_test:
        guard_training(path, progress, resume=args.resume)
        if path.exists() or (folder / 'last.pt').exists():
            raise FileExistsError(folder)
        folder.mkdir(exist_ok=True, parents=True)
    model, rec = initializer(
        args.monkey, args.group, args.method, args.seed, args.choice, args.unit_weights,
        gaze=getattr(args, "gaze", "belief"),
    )
    model.to(args.device)
    seed = args.seed
    epochs = 2 if args.smoke_test else args.epochs
    cfg = rec['config']['training']
    sampled = args.method == 'sampled'
    cfg.update(paired_training(sampled, smoke=args.smoke_test), max_epochs=epochs)
    graph = torch.device(args.device).type == 'cuda' and not args.eager
    model.fast_cuda = graph and args.unit_weights and not args.reference_kernels
    rec.update(cuda_graph=graph, device=args.device, fast_cuda=model.fast_cuda)
    prepared, tensors = prepare_data(
        rec, ('train', 'validation'), args.device, trial_limit=16 if args.smoke_test else None
    )
    if not args.smoke_test:
        rec['input_sha256'] = input_hashes(prepared)
        for name, d in prepared.items():
            for key in ('train', 'validation'):
                np.testing.assert_array_equal(
                    np.sort(d['subsets'][key]['trials'].trial_ids), np.sort(rec['split'][name][key])
                )
    trains = [d['train'] for d in tensors.values()]
    sizes = [len(d.lengths) for d in trains]
    rng = np.random.default_rng(seed)
    sampler = torch.Generator(device=args.device).manual_seed(seed + 1000)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], fused=graph)

    cfg['train_mean_fixations'] = [float(d.lengths.double().mean()) for d in trains]
    cfg['capacities'] = capacities(trains, cfg['batch_size'], seed, epochs)
    if args.resume:
        rec = resume_progress(progress, rec, model, optimizer, rng, sampler)
    else:
        base, _, _ = evaluate(model, prepared, tensors, rec)
        rec['initial_validation'] = base
        print(
            json.dumps(dict(epoch=0, train_draws=cfg['train_draws'], **base, **rec['initial'])),
            flush=True,
        )
    update = make_update(model, trains, optimizer, sampler, cfg, graph)
    save_interval = settings("training/paired")["save_interval"]
    start, elapsed = perf_counter(), rec['fit_seconds']
    best = rec.get('validation', {}).get('score', math.inf)
    for epoch in range(rec['epochs'] + 1, epochs + 1):
        begin = perf_counter()
        loss, norm = (
            torch.stack([update(ix) for ix in balanced_indices(sizes, cfg['batch_size'], rng)])
            .mean(0)
            .tolist()
        )
        if not math.isfinite(loss + norm):
            raise FloatingPointError(f'Nonfinite objective or gradient at epoch {epoch}')
        row = dict(epoch=epoch, train_loss=loss, mean_grad_norm=norm)
        check = epoch in (1, epochs) or epoch % cfg['validation_interval'] == 0
        if check:
            mean, rows, _ = evaluate(model, prepared, tensors, rec)
            if not math.isfinite(mean['score']):
                raise FloatingPointError(f'Nonfinite validation NLL at epoch {epoch}')
            row.update(mean, **model.settings())
            if mean['score'] < best:
                best = mean['score']
                rec.update(
                    best_epoch=epoch,
                    state_dict=state_copy(model),
                    validation=mean,
                    parameters=model.settings(),
                    condition_validation=rows,
                )
                rec['state_sha256'] = state_digest(rec['state_dict'])
        row.update(seconds=perf_counter() - begin)
        rec['history'].append(row)
        rec.update(epochs=epoch, fit_seconds=elapsed + perf_counter() - start)
        if check:
            print(
                json.dumps(dict(best=rec['best_epoch'], elapsed=rec['fit_seconds'], **row)), flush=True
            )
        requested = not args.smoke_test and (folder / 'STOP').exists() and epoch < epochs
        if not args.smoke_test and (
            requested or epoch == 1 or epoch % save_interval == 0 or epoch == epochs
        ):
            save_progress(progress, rec, model, optimizer, rng, sampler)
        if requested:
            print(f"Interrupted at epoch {epoch}. Remove STOP and resume from {progress}.", flush=True)
            return
    load_weights(model, rec)
    # Always compute the final validation metrics with the original PyTorch implementation.
    model.fast_cuda = False
    mean, rows, pred = evaluate(model, prepared, tensors, rec, final=True)
    print(json.dumps(dict(final=True, epoch=epochs, best=rec['best_epoch'], **mean)), flush=True)
    if not args.smoke_test:
        if not math.isfinite(mean['score']):
            raise FloatingPointError('Nonfinite final validation NLL')
        rec.update(final_validation=mean, final_by_condition=rows)
        for name, data in pred.items():
            save_result(validation_path(folder, name), data)
        save_result(path, rec)
        progress.replace(folder / 'last.pt')


def main():
    p = ArgumentParser(description=__doc__)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument('--method', choices=METHODS)
    select.add_argument(
        '--model-id', type=int, choices=tuple(PAIRED), help='Use a registered paired experiment'
    )
    p.add_argument('--choice', choices=CHOICES)
    p.add_argument('--monkey', required=True, choices=MONKEYS)
    p.add_argument('--group', required=True, choices=GROUPS)
    p.add_argument('--epochs', type=int, default=settings("training/paired")["max_epochs"])
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path)
    p.add_argument(
        '--unit-weights', action='store_true', help='Set terminal STOP and choice weights to 1'
    )
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--eager', action='store_true')
    p.add_argument(
        '--reference-kernels', action='store_true', help='Use PyTorch even in unit-weight CUDA fits'
    )
    args = p.parse_args()
    if args.model_id is not None:
        if args.choice is not None or args.unit_weights:
            p.error('--model-id already specifies choice and both loss weights')
        spec = PAIRED[args.model_id]
        args.method, args.choice = spec.update, spec.choice
        args.unit_weights = spec.terminal_weight == 1
        args.output = args.output or output_root(args.model_id)
    args.choice = args.choice or 'path'
    if args.output is None:
        if args.unit_weights:
            args.output = output_root(14 if args.method == "expected" else 11)
        else:
            args.output = output_root(7 if args.method == "expected" else 8)
    if args.epochs < 1 or args.seed < 0 or (args.resume and args.smoke_test):
        p.error('Invalid epoch count, seed or resume mode')
    fit(args)


if __name__ == '__main__':
    main()
