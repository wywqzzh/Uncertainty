"""Fit the sampled update model (A3) with K=1 and condition-specific STOP. TRAIN and VALIDATION only."""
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
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import CONTRASTS, prepare_conditions
from uncertainty.bayesian_dynamic_decision.sampled_gaze import SampledGaze, observation_constraints
from uncertainty.bayesian_dynamic_decision.joint_sampled_stop import JointSampledStop, PathPolicy
from uncertainty.task import make_geometry

PATH_ENTROPY_FITS = ROOT / 'exploration/bayesian_dynamic_decision_choice_confirmation_standard'
A3_ROOT = (ROOT / 'exploration/tree_history_search_joint_gaze_stop_choice'
           / 'k1_m1_stop_history' / 'count_by_condition')
INDEPENDENT_ROOT = A3_ROOT.parent / 'independent'
LOW_JOINT_ROOT = A3_ROOT.parent / 'low_contrast_joint'
LOW_CONTRASTS = ('0.25', '0.125', '0.0625')
VERSION = 'k1-joint-gaze-stop-choice-random-v1'
REPLAY_SEEDS = {
    ('xixi', 'mask'): 101235,
    ('yaya', 'mask'): 201235,
    ('xixi', 'no_mask'): 301235,
    ('yaya', 'no_mask'): 401235,
}


def setup_joint(monkey, scope):
    source = PATH_ENTROPY_FITS / monkey / scope / 'path_entropy/fit.joblib'
    reference = joblib.load(source)
    config = deepcopy(reference['config'])
    names = config['model']['joint_contrast']['datasets']
    fixed = observation_constraints(scope)
    config['model'].update(sampled_observation='categorical', samples_per_look=1, fixed_observation=fixed)
    initial = config['model']['belief']['initial']
    initial.update(fixed)
    split = {name: {part: reference['split'][name][part] for part in ('train', 'validation')}
             for name in names}
    seed = REPLAY_SEEDS[monkey, scope]
    return dict(monkey=monkey, scope=scope, config=config, split=split, sources=[str(source)],
                replay_seeds={name: [seed+3*i, seed+3*i+1] for i, name in enumerate(names)},
                epochs=0, fit_seconds=0., history=[], evaluation_stage='validation_only')


def a3_state(state):
    """The retained Yaya No mask fit stores its one STOP head as scalars."""
    if np.ndim(state['count_weight']) == 0:
        state = {key.replace('stop.', 'stop.0.', 1) if key.startswith('stop.') else key: value
                 for key, value in state.items()}
        state['count_weight'] = state['count_weight'].reshape(1)
    return {key: torch.as_tensor(x) for key, x in state.items()}


def load_weights(model, record):
    model.load_state_dict(a3_state(record['state_dict']))


def restore_training(saved, rec, model, optimizer, rng, sampler, *, extend=False):
    """Resume the final iterate, keeping the best validation checkpoint separately."""
    old = saved['record']
    if extend:
        training = old['config']['training']
        if old['epochs'] != training['max_epochs'] or old['epochs'] >= rec['config']['training']['max_epochs']:
            raise ValueError('Extension requires a completed fit and a higher epoch limit')
        old['continued_from_epoch'] = old['epochs']
        for key in ('max_epochs', 'patience'):
            training[key] = rec['config']['training'][key]
    if old['scope'] == 'no_mask' and old['config']['model']['stop_terms'] == 'count':
        # The first Yaya No mask run saved the only STOP head as scalar parameters.
        # The optimizer keeps its step scalar but its moments follow the parameter.
        old['config']['model']['stop_terms'] = 'count_by_condition'
        for row in (old['initial'], old['parameters']):
            for key in ('count_weight', 'stop_bias', 'policy_confirmation_weight', 'path_confirmation_weight'):
                row[key] = [row[key]]
        for key in ('initial_state_dict', 'state_dict'):
            old[key] = {name: value.numpy() for name, value in a3_state(old[key]).items()}
        index = list(dict(model.named_parameters())).index('count_weight')
        param_id = saved['optimizer']['param_groups'][0]['params'][index]
        moments = saved['optimizer']['state'][param_id]
        for key in ('exp_avg', 'exp_avg_sq'):
            moments[key] = moments[key].reshape(1)
    for key in ('schema_version', 'config', 'initial', 'replay_seeds', 'split', 'device',
                'cuda_graph', 'init_seed', 'selection_seed', 'parameter_count', 'monkey', 'scope'):
        if old[key] != rec[key]:
            raise ValueError(f'Resume mismatch {key}')
    model.load_state_dict(a3_state(saved['model']))
    optimizer.load_state_dict(saved['optimizer'])
    rng.bit_generator.state = saved['rng']
    sampler.set_state(saved['sampler'])
    return old


def validation_metrics(logp, trials):
    active = np.arange(trials.max_fixations)[None] < trials.lengths[:, None]
    targets = trials.fixations[active] - 1
    active_logp = logp[active]
    order = np.argsort(-active_logp, axis=-1, kind='stable')[:, :2]
    return dict(fixation_nll=float(-active_logp[np.arange(len(targets)), targets].mean()),
                fixation_top1=float((order[:, 0] == targets).mean()),
                fixation_top2=float((order == targets[:, None]).any(1).mean()))


def choice_metrics(lp, labels):
    torch.testing.assert_close(lp.logsumexp(-1), torch.zeros_like(lp[:, 0]), atol=1e-10, rtol=0)
    order = torch.argsort(lp, dim=-1, descending=True, stable=True)
    hits = order[:, :2] == labels[:, None]
    return dict(top1=float(hits[:, 0].double().mean()), top2=float(hits.any(-1).double().mean()),
                nll=float(-lp.gather(1, labels[:, None]).mean()))


def initialize_a3(monkey, scope, seed=1234, *, contrast=None, low_joint=False):
    """Use the original study configuration and splits, with new random initial values."""
    if (contrast is not None or low_joint) and scope != 'mask':
        raise ValueError('No mask is already a single condition')
    if contrast is not None and low_joint:
        raise ValueError('Select either a single contrast or the joint low-contrast fit')
    rec = setup_joint(monkey, scope)
    cfg = rec['config']
    options = cfg['model']
    options['kind'] = 'sampled_gaze_stop_choice'
    # Keep parameter initialization independent of minibatch and sensory draws.
    rng = np.random.default_rng([seed, 1])
    belief = options['belief']
    if scope == 'no_mask':
        belief['initial'].update(a_far=rng.uniform(.1, .4), gamma=rng.uniform(3., 7.))
    else:
        # Mask keeps a_far=0. Give every contrast its own random starting gamma.
        group = options['joint_contrast']
        gammas = rng.uniform(3., 7., size=len(group['datasets']))
        if contrast is not None or low_joint:
            # Preserve the random initial values and validation seed of each
            # selected condition without taking any weights from a previous fit.
            selected = list(LOW_CONTRASTS) if low_joint else [contrast]
            start = group['contrasts'].index(selected[0])
            keep = slice(start, start + len(selected))
            if group['contrasts'][keep] != selected:
                raise ValueError('Unexpected contrast order in the reference configuration')
            names = group['datasets'][keep]
            gammas = gammas[keep]
            options['joint_contrast'] = dict(contrasts=selected, datasets=names)
            rec['source_index'] = start
            for key in ('split', 'replay_seeds'):
                rec[key] = {name: rec[key][name] for name in names}
            if low_joint:
                rec['low_joint'] = True
            else:
                rec['contrast'] = contrast
        belief['initial']['gamma'] = float(gammas[0])
    belief['memory_retention'] = rng.uniform(.95, .999)
    alpha, penalty = rng.uniform(5., 10.), rng.uniform(.5, 1.5)
    stop = dict(stop_bias=rng.uniform(-1.5, -.5),
                policy_confirmation_weight=rng.uniform(.5, 1.5),
                path_confirmation_weight=rng.uniform(.5, 1.5))
    options['path_entropy_choice'].update(choice_temperature=1./alpha, entropy_weight=penalty/alpha,
                                          stop_confirmation=stop)
    geometry = make_geometry(**cfg['task'])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        gaze = SampledGaze(cfg, geometry)
        if scope == 'mask':
            with torch.no_grad():
                gaze.belief.log_gamma.copy_(torch.from_numpy(gammas).log())
        # Draw the affine layer directly in the normalized feature coordinates.
        gaze.fixation_head.reset_parameters()
    policy = PathPolicy(gaze, geometry.paths, alpha, penalty)
    options['stop_terms'] = 'count_by_condition'
    model = JointSampledStop(policy, geometry.paths, **stop)
    rec.update(schema_version=VERSION, init_seed=seed,
               initial_state_dict=state_copy(model), initial=model.settings(),
               parameter_count=sum(p.numel() for p in model.parameters()))
    return model, rec


def stop_metrics(logp, lengths):
    t = torch.arange(logp.size(1), device=lengths.device)[None, :]
    continuing = t < lengths[:, None]
    terminal = t == lengths[:, None]
    correct = (logp.argmax(-1) == terminal.long()) & (continuing | terminal)
    nll = -(logp[..., 0][continuing].sum() + logp[..., 1][terminal].sum()) / len(lengths)
    return dict(stopping_time_nll=float(nll),
                stop_top1=float(correct.sum().double() / (lengths + 1).sum()),
                terminal_stop_top1=float(correct[terminal].double().mean()),
                continue_top1=float(correct[continuing].sum().double() / lengths.sum().clamp_min(1)))


@torch.no_grad()
def replay(model, data, condition, seeds, draws):
    """Pool independent histories before conditioning on observed events."""
    device = data.fixations.device
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    b, t = data.fixations.shape
    fx = torch.full((b, t, 14), -math.log(14.), dtype=torch.float64, device=device)
    choice = fx.new_empty(b, 8)
    ess = fx.new_empty(b)
    stop = fx.new_full((b, t+1, 2), -math.log(2.))
    if len(seeds) == 1:
        groups = [(torch.arange(b, device=device), t, min(256, 8192 // draws))]
    else:
        groups = [(torch.where(data.lengths == n)[0], n,
                   min(256, 300_000 // ((n+1)*draws), 32768 // draws))
                  for n in data.lengths.unique().tolist()]
    for rows, length, chunk in groups:
        if len(seeds) > 1:
            chunk = min(chunk, 65536 // ((length+1) * draws * len(seeds)))
        for ix in rows.split(max(1, chunk)):
            shape = (len(ix), length+1, 14, draws)
            u = torch.cat([torch.rand(shape, device=device, dtype=torch.float64, generator=r) for r in rngs], -1)
            pred = model.predict(data.value_indices[ix], data.fixations[ix, :length], data.lengths[ix], u, condition)
            fx[ix, :length], choice[ix], ess[ix], stop[ix, :length+1] = pred
    active = torch.arange(t, device=device)[None, :] < data.lengths[:, None]
    fx.masked_fill_(~active[..., None], -math.log(14.))
    stop[:, 1:].masked_fill_(~active[..., None], -math.log(2.))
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
            predictions[name] = dict(trial_ids=trials.trial_ids, fixation_log_probabilities=fx,
                                     choice_log_probabilities=lp.cpu().numpy(),
                                     choice=d.choices.cpu().numpy(), ess=ess,
                                     stop_log_probabilities=stop.cpu().numpy(), lengths=d.lengths.cpu().numpy())
    mean = {k: float(np.mean([row[k] for row in rows.values()])) for k in next(iter(rows.values()))}
    if not np.isfinite(mean['score']):
        raise FloatingPointError(mean)
    return mean, rows, predictions


def make_update(model, trains, optimizer, sampler, config, use_graph):
    if config['train_draws'] != 1:
        raise ValueError('Joint training requires exactly one sensory history per trial')
    batch = config['batch_size']
    device = trains[0].lengths.device
    mean_lengths = [float(d.lengths.double().mean()) for d in trains]
    idx = torch.zeros((len(trains), batch), dtype=torch.long, device=device)
    uniforms = [torch.full((batch, d.fixations.size(1)+1, 14, config['train_draws']),
                           .5, dtype=torch.float64, device=device) for d in trains]

    def backward():
        optimizer.zero_grad(set_to_none=True)
        loss = 0.
        for j, train in enumerate(trains):
            d = train.select(idx[j])
            part = model(d.value_indices, d.fixations, d.lengths, d.choices, uniforms[j],
                         j, mean_lengths[j]) / len(trains)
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


def fit(args):
    torch.set_num_threads(1)
    folder = args.output / args.monkey / (f'c{args.contrast}' if args.contrast else args.scope)
    path, progress = folder / 'fit.joblib', folder / 'progress.pt'
    if not args.smoke_test:
        if path.exists() or (folder / 'last.pt').exists() or (progress.exists() and not args.resume):
            raise FileExistsError(folder)
        folder.mkdir(exist_ok=True, parents=True)
    model, rec = initialize_a3(args.monkey, args.scope, args.seed, contrast=args.contrast,
                               low_joint=args.low_joint)
    model.to(args.device)
    seed = rec['config']['seed']
    epochs = 2 if args.smoke_test else args.epochs
    cfg = rec['config']['training']
    cfg.update(max_epochs=epochs, patience=epochs+1, train_draws=1,
               selection_draws=8 if args.smoke_test else 64, final_draws=16 if args.smoke_test else 1024,
               batch_size=8 if args.smoke_test else 128,
               objective='single_history_causal_fixation_plus_stopping_time_plus_choice',
               selection='equal_condition_validation_fixation_nll_per_event_plus_stopping_time_and_choice_nll_per_trial')
    graph = torch.device(args.device).type == 'cuda' and not args.eager
    rec.update(selection_seed=seed+10000+rec.get('source_index', 0), cuda_graph=graph, device=args.device)
    prepared, tensors = prepare_conditions(rec, ('train','validation'), args.device,
                                          trial_limit=16 if args.smoke_test else None)
    if not args.smoke_test:
        for name, d in prepared.items():
            for key in ('train','validation'):
                np.testing.assert_array_equal(np.sort(d['subsets'][key]['trials'].trial_ids),
                                              np.sort(rec['split'][name][key]))
    trains = [d['train'] for d in tensors.values()]
    sizes = [len(d.lengths) for d in trains]
    rng = np.random.default_rng(seed)
    sampler = torch.Generator(device=args.device).manual_seed(seed+1000)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], fused=graph)
    if args.resume or args.extend_from:
        source = progress if args.resume else args.extend_from / args.monkey / folder.name / 'last.pt'
        saved = torch.load(source, map_location='cpu', weights_only=False)
        rec = restore_training(saved, rec, model, optimizer, rng, sampler, extend=bool(args.extend_from))
        print(json.dumps(dict(restored_epoch=rec['epochs'], best=rec['best_epoch'],
                              target=epochs, source=str(source))), flush=True)
    else:
        base, _, _ = evaluate(model, prepared, tensors, rec)
        rec['initial_validation'] = base
        print(json.dumps(dict(epoch=0, train_draws=cfg['train_draws'], **base, **rec['initial'])), flush=True)
    update = make_update(model, trains, optimizer, sampler, cfg, graph)
    start, elapsed = perf_counter(), rec['fit_seconds']
    best = rec.get('validation', {}).get('score', math.inf)
    for epoch in range(rec['epochs']+1, epochs+1):
        begin = perf_counter()
        loss, norm = torch.stack([update(ix) for ix in balanced_indices(sizes, cfg['batch_size'], rng)]).mean(0).tolist()
        if not math.isfinite(loss + norm):
            raise FloatingPointError(f'Nonfinite objective or gradient at epoch {epoch}')
        row = dict(epoch=epoch, train_loss=loss, mean_grad_norm=norm)
        check = epoch in (1,epochs) or epoch % cfg['validation_interval'] == 0
        if check:
            mean, rows, _ = evaluate(model, prepared, tensors, rec)
            row.update(mean, **model.settings())
            if mean['score'] < best:
                best = mean['score']
                rec.update(best_epoch=epoch, state_dict=state_copy(model), validation=mean,
                           parameters=model.settings(), condition_validation=rows)
        row.update(seconds=perf_counter()-begin)
        rec['history'].append(row)
        rec.update(epochs=epoch, fit_seconds=elapsed+perf_counter()-start)
        if check:
            print(json.dumps(dict(best=rec['best_epoch'], elapsed=rec['fit_seconds'], **row)), flush=True)
        if not args.smoke_test and (epoch == 1 or epoch % 25 == 0 or epoch == epochs):
            torch.save(dict(record=rec, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            rng=rng.bit_generator.state, sampler=sampler.get_state()), progress.with_suffix('.tmp'))
            progress.with_suffix('.tmp').replace(progress)
    load_weights(model, rec)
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
    p.add_argument('--monkey', required=True, choices=('xixi','yaya'))
    p.add_argument('--scope', required=True, choices=('mask','no_mask'))
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--contrast', choices=CONTRASTS,
                           help='Fit all parameters independently for one Mask condition')
    selection.add_argument('--low-joint', action='store_true',
                           help='Jointly fit Mask contrasts 0.25, 0.125 and 0.0625 only')
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--seed', type=int, default=1234, help='Parameter initialization seed')
    p.add_argument('--output', type=Path)
    continuation = p.add_mutually_exclusive_group()
    continuation.add_argument('--resume', action='store_true')
    continuation.add_argument('--extend-from', type=Path, help='Continue a completed run under a separate --output root')
    p.add_argument('--eager', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    if args.seed < 0:
        p.error('Initialization seed must be nonnegative')
    if (args.contrast or args.low_joint) and args.scope != 'mask':
        p.error('--contrast and --low-joint require --scope mask')
    if args.extend_from and (args.output is None or args.smoke_test):
        p.error('--extend-from requires --output and cannot be used with --smoke-test')
    if args.output is None:
        if args.scope == 'no_mask' or args.contrast == '1' or args.low_joint:
            root = LOW_JOINT_ROOT
        else:
            root = INDEPENDENT_ROOT if args.contrast else A3_ROOT
        args.output = root / f'seed{args.seed}'
    if args.epochs < 1 or (args.resume and args.smoke_test):
        p.error('Invalid epochs or smoke/resume combination')
    fit(args)


if __name__ == '__main__':
    main()
