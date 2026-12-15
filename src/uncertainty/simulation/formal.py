"""Closed-loop validation simulations and the length-matched tree baseline."""

import csv
from pathlib import Path

import numpy as np

from uncertainty.data.datasets import DATASETS, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import ensure_writable_destination
from uncertainty.experiments.replay import load_job
from uncertainty.models.tree_search import NODES, TARGETS, history_features, next_logp
from uncertainty.paths import FITS, ROOT
from uncertainty.simulation.paired import simulate
from uncertainty.training.tree import tree_fit

OUTPUT = ROOT / 'data' / 'simulation'


def first_gaze_distribution(train_parts):
    """Average training first-fixation frequencies equally across a fit's conditions."""
    distributions = []
    for trials in train_parts:
        valid = trials.lengths > 0
        if not valid.any():
            raise ValueError('Missing training first fixations')
        counts = np.bincount(trials.fixations[valid, 0], minlength=len(NODES) + 1)[1:]
        distributions.append(counts / counts.sum())
    return np.mean(distributions, axis=0)


def simulate_tree(state, first_probs, lengths, repeats, seed):
    """Only the horizon is supplied by the observed trial. All positions are sampled."""
    rng = np.random.default_rng(seed)
    horizons = np.tile(lengths, repeats)
    n, width = len(horizons), int(horizons.max(initial=0))
    seq = np.full((n, width), -1, dtype=np.int8)
    last = np.full((n, len(NODES) + 1), -1, dtype=int)
    active = np.flatnonzero(horizons > 0)
    if width:
        seq[active, 0] = rng.choice(NODES, size=len(active), p=first_probs)
    for t in range(1, width):
        active = active[horizons[active] > t]
        current = seq[active, t - 1]
        last[active, current] = t - 1
        features = history_features(current, last[active], np.full(len(active), t - 1))
        logp = next_logp(current, features, state['baseline'], state['history'])
        cdf = np.exp(logp).cumsum(axis=1)
        cdf[:, -1] = 1.0
        col = (cdf <= rng.random((len(active), 1))).sum(axis=1)
        seq[active, t] = TARGETS[current - 1, col]
    return dict(
        fixations=seq.reshape(repeats, len(lengths), width),
        lengths=horizons.reshape(repeats, len(lengths)),
        first_probs=first_probs,
    )


def simulate_belief(model, values, condition, repeats, seed, cap):
    """Use the fitted policy for every decision, including the initial STOP decision."""
    draws = simulate(model, values.repeat(repeats, 1), condition, seed, cap)
    result = {k: v.unflatten(0, (repeats, len(values))).cpu().numpy() for k, v in draws.items()}
    # Retain all observed simulated steps, omitting only common trailing padding.
    width = int(result['lengths'].max(initial=0))
    result['fixations'] = result['fixations'][..., :width].astype(np.int8)
    return result


def validate_draws(result, *, observed_lengths=None):
    lengths = result['lengths']
    seq = result['fixations']
    valid = np.arange(seq.shape[-1]) < lengths[..., None]
    if np.any(lengths < 0) or np.any(lengths > seq.shape[-1]):
        raise ValueError('Invalid simulation lengths')
    if not np.all(np.where(valid, (seq >= 1) & (seq <= 14), seq == -1)):
        raise ValueError('Invalid simulated node or padding')
    if observed_lengths is not None:
        np.testing.assert_array_equal(lengths, np.broadcast_to(observed_lengths, lengths.shape))
        if np.any(valid[..., 1:] & (seq[..., 1:] == seq[..., :-1])):
            raise ValueError('Tree sampled the current node')
    else:
        choice = result['choice']
        if not np.all(np.where(result['truncated'], choice == -1, (choice >= 0) & (choice < 8))):
            raise ValueError('Invalid choice or truncation')


def save_draws(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def run(output: Path = OUTPUT, *, repeats=128, seed=1234, cap=128, device='cuda', hybrid_only=False):
    if repeats < 1 or seed < 0 or cap < 1:
        raise ValueError('Expected positive repeats, positive cap and nonnegative seed')
    ensure_writable_destination(output)
    summary = output / 'hybrid' / 'summary.csv' if hybrid_only else output / 'summary.csv'
    models = ('hybrid',) if hybrid_only else ('tree_history', 'belief_search', 'hybrid')
    for path in [
        summary,
        *(
            output / model / f'{name}.npz'
            for name in DATASETS
            for model in models
        ),
    ]:
        if path.exists():
            raise FileExistsError(f'{path} already exists. Choose another --output.')
    rows = []
    for job in jobs(17 if hybrid_only else 15):
        tree = tree_fit(job.monkey, job.group, verify_only=True)
        model, record = load_job(job, device, FITS)
        if hybrid_only:
            hybrid, hybrid_record = model, record
        else:
            hybrid, hybrid_record = load_job(next(jobs(17, job.monkey, job.group)), device, FITS)
        for key in ('monkey', 'group', 'split', 'input_sha256'):
            if record[key] != tree[key] or hybrid_record[key] != tree[key]:
                raise ValueError(f'Mismatched {key}')
        subsets = ('validation',) if hybrid_only else ('train', 'validation')
        data, tensors = validation_inputs(record, device, subsets=subsets)
        if not hybrid_only:
            first = first_gaze_distribution(p['subsets']['train']['trials'] for p in data.values())
        for i, (name, part) in enumerate(data.items()):
            trials = part['subsets']['validation']['trials']
            b_seed, t_seed, h_seed = map(
                int, np.random.SeedSequence([seed, DATASETS.index(name)]).generate_state(3)
            )
            values = tensors[name]['validation'].value_indices
            control = simulate_belief(hybrid, values, i, repeats, h_seed, cap)
            validate_draws(control)
            seq = control['fixations']
            if np.any((seq[..., 1:] > 0) & (seq[..., 1:] == seq[..., :-1])):
                raise ValueError('Hybrid sampled the current node')
            common = dict(
                dataset=name,
                monkey=job.monkey,
                group=job.group,
                split='validation',
                trial_ids=trials.trial_ids,
                node_values=trials.node_values,
                paths=part['geometry'].paths,
                repeats=repeats,
                base_seed=seed,
                input_sha256=record['input_sha256'][name]['validation'],
            )
            save_draws(
                output / 'hybrid' / f'{name}.npz',
                dict(**common, **control, model='hybrid', seed=h_seed, cap=cap,
                     state_sha256=hybrid_record['state_sha256']),
            )
            row = dict(
                monkey=job.monkey,
                group=job.group,
                dataset=name,
                trials=trials.trial_count,
                repeats=repeats,
                draws_per_model=control['lengths'].size,
                observed_mean=trials.lengths.mean(),
                hybrid_mean=control['lengths'].mean(),
                hybrid_max=control['lengths'].max(),
                hybrid_truncated=control['truncated'].sum(),
            )
            rows.append(row)
            if hybrid_only:
                print(name, 'Hybrid', row['draws_per_model'], 'truncated', row['hybrid_truncated'], flush=True)
                continue
            belief = simulate_belief(model, values, i, repeats, b_seed, cap)
            validate_draws(belief)
            baseline = simulate_tree(tree['state_dict'], first, trials.lengths, repeats, t_seed)
            validate_draws(baseline, observed_lengths=trials.lengths)
            save_draws(
                output / 'belief_search' / f'{name}.npz',
                dict(
                    **common,
                    **belief,
                    model='belief_search',
                    seed=b_seed,
                    cap=cap,
                    state_sha256=record['state_sha256'],
                ),
            )
            save_draws(
                output / 'tree_history' / f'{name}.npz',
                dict(
                    **common,
                    **baseline,
                    model='tree_history',
                    seed=t_seed,
                    state_sha256=tree['state_sha256'],
                ),
            )
            row.update(
                belief_search_mean=belief['lengths'].mean(),
                tree_history_mean=baseline['lengths'].mean(),
                belief_search_max=belief['lengths'].max(),
                truncated=belief['truncated'].sum(),
            )
            print(
                name,
                'draws per model',
                row['draws_per_model'],
                'truncated',
                row['truncated'],
                flush=True,
            )
    if sorted(row['dataset'] for row in rows) != sorted(DATASETS):
        raise ValueError('Incomplete validation simulation')
    with summary.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
