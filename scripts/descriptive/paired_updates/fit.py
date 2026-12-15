"""Fit paired sampled and expected updates using TRAIN and VALIDATION only."""

from argparse import ArgumentParser
from copy import deepcopy
import json
import math
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import ROOT, save_result
from scripts.descriptive.bayesian_dynamic_decision.race.common import state_copy
from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import balanced_indices
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import prepare_conditions
from uncertainty.bayesian_dynamic_decision.paired_updates import PairedUpdateModel
from uncertainty.task import make_geometry

OUTPUT = ROOT / 'exploration/paired_belief_updates'
UNIT_OUTPUT = ROOT / 'exploration/paired_belief_updates_unit'
EXPECTED_OUTPUT = ROOT / 'exploration/paired_belief_updates_expected_unit'
REFERENCE = ROOT / 'exploration/bayesian_dynamic_decision_choice_confirmation_standard'
GROUPS = ('no_mask', 'c1', 'low')
METHODS = ('sampled', 'expected')
CHOICES = ('path', 'depth', 'node')
SEED = 1234


def build_model(cfg):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        return PairedUpdateModel(cfg, make_geometry(**cfg['task']))


def initialize(monkey, group, method, seed=SEED, choice='path', unit_weights=False):
    scope = 'no_mask' if group == 'no_mask' else 'mask'
    source = REFERENCE / monkey / scope / 'path_entropy/fit.joblib'
    ref = joblib.load(source)
    cfg = deepcopy(ref['config'])
    joint = cfg['model']['joint_contrast']
    sl = slice(1, 4) if group == 'low' else slice(0, 1)
    names = joint['datasets'][sl]
    contrasts = joint['contrasts'][sl]
    assert contrasts == {'low': ['0.25', '0.125', '0.0625'], 'c1': ['1'], 'no_mask': ['reference']}[group]
    rng = np.random.default_rng([seed, 1])
    gammas = rng.uniform(3.0, 7.0, size=len(joint['datasets']))[sl]
    belief = cfg['model']['belief']
    belief['initial'].update(q_near=1.0, a_far=0.0, gamma=float(gammas[0]))
    belief['memory_retention'] = rng.uniform(0.95, 0.999)
    init = dict(
        gamma=gammas.tolist(),
        alpha=rng.uniform(5.0, 10.0),
        penalty=rng.uniform(0.5, 1.5),
        stop_bias=rng.uniform(-1.5, -0.5),
        policy_confirmation_weight=rng.uniform(0.5, 1.5),
        path_confirmation_weight=rng.uniform(0.5, 1.5),
    )
    cfg.update(
        seed=seed,
        model=dict(
            kind=method,
            belief=belief,
            initial=init,
            joint_contrast=dict(datasets=names, contrasts=contrasts),
            fixation_bias=False,
            count_floor=1e-6,
            fixed_observation={'q_near': 1.0, 'a_far': 0.0},
        ),
    )
    if choice != 'path':
        cfg['model']['choice_scope'] = choice
    cfg['training'] = dict(
        learning_rate=0.001,
        gradient_clip=5.0,
        validation_interval=5,
        terminal_weight=1.0 if unit_weights else 2.0,
        choice_weight=1.0 if unit_weights else 2.0,
        objective=(
            'normalized_gaze_stop_choice' if unit_weights else 'normalized_gaze_continue_double_stop_choice'
        ),
        selection='equal_condition_gaze_per_event_stop_and_choice_per_trial',
    )
    model = build_model(cfg)
    count = sum(p.numel() for p in model.parameters())
    assert count == 603 + 5 * len(names) + {'path': 2, 'depth': 6, 'node': 28}[choice]
    offset = (100000 if monkey == 'xixi' else 200000) + (200000 if group == 'no_mask' else 0)
    seeds = {name: [offset + seed + 3 * joint['datasets'].index(name) + j for j in (1, 2)] for name in names}
    rec = dict(
        schema_version='paired-belief-updates-v1',
        monkey=monkey,
        group=group,
        method=method,
        config=cfg,
        source_split=str(source),
        init_seed=seed,
        replay_seeds=seeds,
        split={n: {p: ref['split'][n][p] for p in ('train', 'validation')} for n in names},
        epochs=0,
        history=[],
        fit_seconds=0.0,
        parameter_count=count,
        initial=model.settings(),
        initial_state_dict=state_copy(model),
        selection_seed=seed + 10000 + joint['datasets'].index(names[0]),
        evaluation_stage='validation_only',
    )
    return model, rec


def load_weights(model, record):
    model.load_state_dict({k: torch.as_tensor(v) for k, v in record['state_dict'].items()})


def validation_metrics(logp, trials):
    active = np.arange(trials.max_fixations)[None] < trials.lengths[:, None]
    targets = trials.fixations[active] - 1
    active_logp = logp[active]
    order = np.argsort(-active_logp, axis=-1, kind='stable')[:, :2]
    return dict(
        fixation_nll=float(-active_logp[np.arange(len(targets)), targets].mean()),
        fixation_top1=float((order[:, 0] == targets).mean()),
        fixation_top2=float((order == targets[:, None]).any(1).mean()),
    )


def choice_metrics(lp, labels):
    torch.testing.assert_close(lp.logsumexp(-1), torch.zeros_like(lp[:, 0]), atol=1e-10, rtol=0)
    order = torch.argsort(lp, dim=-1, descending=True, stable=True)
    hits = order[:, :2] == labels[:, None]
    return dict(
        top1=float(hits[:, 0].double().mean()),
        top2=float(hits.any(-1).double().mean()),
        nll=float(-lp.gather(1, labels[:, None]).mean()),
    )


def stop_metrics(logp, lengths):
    t = torch.arange(logp.size(1), device=lengths.device)[None, :]
    continuing = t < lengths[:, None]
    terminal = t == lengths[:, None]
    correct = (logp.argmax(-1) == terminal.long()) & (continuing | terminal)
    nll = -(logp[..., 0][continuing].sum() + logp[..., 1][terminal].sum()) / len(lengths)
    return dict(
        stopping_time_nll=float(nll),
        stop_top1=float(correct.sum().double() / (lengths + 1).sum()),
        terminal_stop_top1=float(correct[terminal].double().mean()),
        continue_top1=float(correct[continuing].sum().double() / lengths.sum().clamp_min(1)),
    )


@torch.no_grad()
def replay(model, data, condition, seeds, draws):
    """Pool independent histories before conditioning on observed events."""
    device = data.fixations.device
    if model.method == "expected":
        seeds, draws = seeds[:1], 1
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    b, t = data.fixations.shape
    fx = torch.full((b, t, 14), -math.log(14.0), dtype=torch.float64, device=device)
    choice = fx.new_empty(b, 8)
    ess = fx.new_empty(b)
    stop = fx.new_full((b, t + 1, 2), -math.log(2.0))
    if len(seeds) == 1:
        groups = [(torch.arange(b, device=device), t, min(256, 8192 // draws))]
    else:
        groups = [
            (torch.where(data.lengths == n)[0], n, min(256, 300_000 // ((n + 1) * draws), 32768 // draws))
            for n in data.lengths.unique().tolist()
        ]
    for rows, length, chunk in groups:
        if len(seeds) > 1:
            chunk = min(chunk, 65536 // ((length + 1) * draws * len(seeds)))
        for ix in rows.split(max(1, chunk)):
            shape = (len(ix), length + 1, 14, draws)
            u = (
                None
                if model.method == "expected"
                else torch.cat(
                    [torch.rand(shape, device=device, dtype=torch.float64, generator=r) for r in rngs], -1
                )
            )
            pred = model.predict(
                data.value_indices[ix], data.fixations[ix, :length], data.lengths[ix], u, condition
            )
            fx[ix, :length], choice[ix], ess[ix], stop[ix, : length + 1] = pred
    active = torch.arange(t, device=device)[None, :] < data.lengths[:, None]
    fx.masked_fill_(~active[..., None], -math.log(14.0))
    stop[:, 1:].masked_fill_(~active[..., None], -math.log(2.0))
    return fx.cpu().numpy(), choice, ess.cpu().numpy(), stop


def evaluate(model, prepared, tensors, record, *, final=False):
    train = record['config']['training']
    rows, predictions = {}, {}
    for j, (name, parts) in enumerate(tensors.items()):
        trials = prepared[name]['subsets']['validation']['trials']
        d = parts['validation']
        seeds = record['replay_seeds'][name] if final else [record['selection_seed'] + j]
        draws = train['final_draws'] if final else train['selection_draws']
        fx, lp, ess, stop = replay(model, d, j, seeds, draws)
        row = validation_metrics(fx, trials)
        row.update({'choice_' + k: v for k, v in choice_metrics(lp, d.choices).items()})
        row.update(stop_metrics(stop, d.lengths))
        row['score'] = row['choice_nll'] + row['fixation_nll'] + row['stopping_time_nll']
        rows[name] = row
        if final:
            predictions[name] = dict(
                trial_ids=trials.trial_ids,
                fixation_log_probabilities=fx,
                choice_log_probabilities=lp.cpu().numpy(),
                choice=d.choices.cpu().numpy(),
                ess=ess,
                stop_log_probabilities=stop.cpu().numpy(),
                lengths=d.lengths.cpu().numpy(),
            )
    mean = {k: float(np.mean([row[k] for row in rows.values()])) for k in next(iter(rows.values()))}
    if not np.isfinite(mean['score']):
        raise FloatingPointError(mean)
    return mean, rows, predictions


def capacities(trains, batch, seed, epochs):
    # Compute a safe static packing size for all batches in the predeclared shuffle.
    rng = np.random.default_rng(seed)
    sizes = [len(d.lengths) for d in trains]
    lengths = [d.lengths.cpu().numpy() + 1 for d in trains]
    caps = [0] * len(trains)
    for _ in range(epochs):
        indices = np.stack(list(balanced_indices(sizes, batch, rng)), axis=1)
        for j, ix in enumerate(indices):
            caps[j] = max(caps[j], int(lengths[j][ix].sum(1).max()))
    return caps


def make_update(model, trains, optimizer, sampler, config, use_graph):
    batch = config['batch_size']
    device = trains[0].lengths.device
    caps = config['capacities']
    mean_lengths = config['train_mean_fixations']
    idx = torch.zeros((len(trains), batch), dtype=torch.long, device=device)
    uniforms = (
        [None] * len(trains)
        if model.method == "expected"
        else [
            torch.full(
                (batch, d.fixations.size(1) + 1, 14, config['train_draws']),
                0.5,
                dtype=torch.float64,
                device=device,
            )
            for d in trains
        ]
    )

    def backward():
        optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        for j, train in enumerate(trains):
            d = train.select(idx[j])
            part = model(d, uniforms[j], j, mean_lengths[j], caps[j]) / len(trains)
            part.backward()
            loss = loss + part.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
        return torch.stack((loss, norm))

    if use_graph:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            stats = backward()

    def update(indices):
        idx.copy_(torch.from_numpy(np.stack(indices)), non_blocking=True)
        for u in uniforms:
            if u is not None:
                u.uniform_(generator=sampler)
        if use_graph:
            graph.replay()
            result = stats.clone()
        else:
            result = backward()
        optimizer.step()
        model.project()
        return result

    return update


def fit_dir(root, method, monkey, group, choice='path'):
    name = method if choice == 'path' else f'{method}_{choice}'
    return root / name / monkey / group


def fit(args):
    torch.set_num_threads(1)
    folder = fit_dir(args.output, args.method, args.monkey, args.group, args.choice)
    path, progress = folder / 'fit.joblib', folder / 'progress.pt'
    if not args.smoke_test:
        if path.exists() or (folder / 'last.pt').exists() or (progress.exists() and not args.resume):
            raise FileExistsError(folder)
        folder.mkdir(exist_ok=True, parents=True)
    model, rec = initialize(args.monkey, args.group, args.method, args.seed, args.choice, args.unit_weights)
    model.to(args.device)
    seed = args.seed
    epochs = 2 if args.smoke_test else args.epochs
    cfg = rec['config']['training']
    sampled = args.method == 'sampled'
    cfg.update(
        max_epochs=epochs,
        train_draws=8 if sampled else 0,
        batch_size=8 if args.smoke_test else 128,
        selection_draws=(8 if args.smoke_test else 64) if sampled else 0,
        final_draws=(16 if args.smoke_test else 1024) if sampled else 0,
    )
    graph = torch.device(args.device).type == 'cuda' and not args.eager
    model.fast_cuda = graph and args.unit_weights and not args.reference_kernels
    rec.update(cuda_graph=graph, device=args.device, fast_cuda=model.fast_cuda)
    prepared, tensors = prepare_conditions(
        rec, ('train', 'validation'), args.device, trial_limit=16 if args.smoke_test else None
    )
    if not args.smoke_test:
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
        saved = torch.load(progress, map_location='cpu', weights_only=False)
        for key in ('schema_version', 'split', 'config', 'device', 'cuda_graph', 'replay_seeds'):
            if rec[key] != saved['record'][key]:
                raise ValueError(f'Resume mismatch: {key}')
        if model.fast_cuda != saved['record'].get('fast_cuda', False):
            raise ValueError('Resume mismatch: fast_cuda')
        rec = saved['record']
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['rng']
        sampler.set_state(saved['sampler'])
    else:
        base, _, _ = evaluate(model, prepared, tensors, rec)
        rec['initial_validation'] = base
        print(json.dumps(dict(epoch=0, train_draws=cfg['train_draws'], **base, **rec['initial'])), flush=True)
    update = make_update(model, trains, optimizer, sampler, cfg, graph)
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
        row.update(seconds=perf_counter() - begin)
        rec['history'].append(row)
        rec.update(epochs=epoch, fit_seconds=elapsed + perf_counter() - start)
        if check:
            print(json.dumps(dict(best=rec['best_epoch'], elapsed=rec['fit_seconds'], **row)), flush=True)
        if not args.smoke_test and (epoch == 1 or epoch % 25 == 0 or epoch == epochs):
            torch.save(
                dict(
                    record=rec,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    rng=rng.bit_generator.state,
                    sampler=sampler.get_state(),
                ),
                progress.with_suffix('.tmp'),
            )
            progress.with_suffix('.tmp').replace(progress)
    load_weights(model, rec)
    # Always compute the final validation metrics with the original PyTorch implementation.
    model.fast_cuda = False
    mean, rows, pred = evaluate(model, prepared, tensors, rec, final=True)
    print(json.dumps(dict(final=True, epoch=epochs, best=rec['best_epoch'], **mean)), flush=True)
    if not args.smoke_test:
        rec.update(final_validation=mean, final_by_condition=rows)
        for name, data in pred.items():
            save_result(folder / 'validation' / name / 'predictions.joblib', data)
        save_result(path, rec)
        progress.replace(folder / 'last.pt')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--method', required=True, choices=METHODS)
    p.add_argument('--choice', choices=CHOICES, default='path')
    p.add_argument('--monkey', required=True, choices=('xixi', 'yaya'))
    p.add_argument('--group', required=True, choices=GROUPS)
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path)
    p.add_argument('--unit-weights', action='store_true', help='Set terminal STOP and choice weights to 1')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--eager', action='store_true')
    p.add_argument(
        '--reference-kernels', action='store_true', help='Use PyTorch even in unit-weight CUDA fits'
    )
    args = p.parse_args()
    unit_root = EXPECTED_OUTPUT if args.method == 'expected' else UNIT_OUTPUT
    args.output = args.output or (unit_root if args.unit_weights else OUTPUT)
    if args.epochs < 1 or args.seed < 0 or (args.resume and args.smoke_test):
        p.error('Invalid epoch count, seed or resume mode')
    fit(args)


if __name__ == '__main__':
    main()
