"""Closed-loop validation simulations for the two three-stage models."""

import csv
from pathlib import Path

import numpy as np
import torch

from uncertainty.data.datasets import DATASETS, contrast_group, validation_inputs
from uncertainty.evaluation.prediction import condition_view
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.paths import FITS, ROOT, ensure_writable_destination
from uncertainty.simulation.baseline import simulate_batch
from uncertainty.simulation.bayesian import simulate
from uncertainty.simulation.diffusion import simulate_adaptive_race
from uncertainty.training.integrity import state_digest

OUTPUT = ROOT / 'data' / 'simulation'


def simulate_belief(model, values, condition, repeats, seed, cap):
    """Use the fitted policy for every decision, including the initial STOP decision."""
    draws = simulate(model, values.repeat(repeats, 1), condition, seed, cap)
    result = {k: v.reshape(repeats, len(values), *v.shape[1:]) for k, v in draws.items()}
    # Retain all observed simulated steps, omitting only common trailing padding.
    width = int(result['lengths'].max(initial=0))
    result['fixations'] = result['fixations'][..., :width].astype(np.int8)
    return result


def validate_draws(result):
    lengths = result['lengths']
    seq = result['fixations']
    valid = np.arange(seq.shape[-1]) < lengths[..., None]
    if np.any(lengths < 0) or np.any(lengths > seq.shape[-1]):
        raise ValueError('Invalid simulation lengths')
    if not np.all(np.where(valid, (seq >= 1) & (seq <= 14), seq == -1)):
        raise ValueError('Invalid simulated node or padding')
    choice = result['choice']
    if not np.all(np.where(result['truncated'], choice == -1, (choice >= 0) & (choice < 8))):
        raise ValueError('Invalid choice or truncation')


def save_draws(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def run(
    output: Path = OUTPUT,
    *,
    repeats=128,
    seed=1234,
    cap=128,
    device='cuda',
    hybrid_only=False,
    belief_only=False,
    dataset=None,
):
    if repeats < 1 or seed < 0 or cap < 1 or (hybrid_only and belief_only):
        raise ValueError('Invalid simulation options')
    ensure_writable_destination(output)
    selected = [dataset] if dataset else list(DATASETS)
    # Reserve the middle stream to preserve archived Hybrid simulations.
    policies = [(15, 'belief_search', 0), (17, 'hybrid', 2)]
    if hybrid_only:
        policies = policies[1:]
    if belief_only:
        policies = policies[:1]
    summary = (output / policies[0][1] if len(policies) == 1 else output) / 'summary.csv'
    for path in [
        summary,
        *(output / model / f'{name}.npz' for _, model, _ in policies for name in selected),
    ]:
        if path.exists():
            raise FileExistsError(f'{path} already exists. Choose another --output.')
    rows = {}
    fingerprints = {}
    for number, model_name, stream in policies:
        for job in jobs(number):
            if dataset and dataset not in contrast_group(job.monkey, job.group):
                continue
            model, record = load_job(job, device, FITS)
            data, tensors = validation_inputs(record, device)
            for i, (name, part) in enumerate(data.items()):
                if name not in selected:
                    continue
                trials = part['subsets']['validation']['trials']
                draw_seed = int(
                    np.random.SeedSequence([seed, DATASETS.index(name)]).generate_state(3)[stream]
                )
                result = simulate_belief(
                    model, tensors[name]['validation'].value_indices, i, repeats, draw_seed, cap
                )
                validate_draws(result)
                seq = result['fixations']
                if number == 17 and np.any((seq[..., 1:] > 0) & (seq[..., 1:] == seq[..., :-1])):
                    raise ValueError('Hybrid sampled the current node')
                digest = record['input_sha256'][name]['validation']
                row = rows.setdefault(
                    name,
                    dict(
                        monkey=job.monkey,
                        group=job.group,
                        dataset=name,
                        trials=trials.trial_count,
                        repeats=repeats,
                        draws_per_model=result['lengths'].size,
                        observed_mean=trials.lengths.mean(),
                    ),
                )
                if fingerprints.setdefault(name, digest) != digest or row['group'] != job.group:
                    raise ValueError(f'Mismatched simulation tasks for {name}')
                save_draws(
                    output / model_name / f'{name}.npz',
                    dict(
                        **result,
                        dataset=name,
                        monkey=job.monkey,
                        group=job.group,
                        split='validation',
                        trial_ids=trials.trial_ids,
                        node_values=trials.node_values,
                        paths=part['geometry'].paths,
                        repeats=repeats,
                        base_seed=seed,
                        input_sha256=digest,
                        model=model_name,
                        seed=draw_seed,
                        cap=cap,
                        state_sha256=record['state_sha256'],
                    ),
                )
                row[model_name + '_mean'] = result['lengths'].mean()
                row[model_name + '_max'] = result['lengths'].max()
                row['truncated' if number == 15 else 'hybrid_truncated'] = result['truncated'].sum()
    if sorted(rows) != sorted(selected) or any(
        m + '_mean' not in row for _, m, _ in policies for row in rows.values()
    ):
        raise ValueError('Incomplete validation simulation')
    with summary.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    return list(rows.values())


@torch.no_grad()
def simulate_validation(job, model, record, device, *, seed, cap, limit=None):
    """One independent simulated trajectory per validation layout, in recorded order."""
    if cap < 1:
        raise ValueError("Expected a positive fixation cap")
    prepared, tensors = validation_inputs(record, device, limit=limit)
    digest = state_digest(record["state_dict"])
    for index, (name, parts) in enumerate(tensors.items()):
        item = prepared[name]
        view, condition = condition_view(job, model, record["config"], item['geometry'], index)
        values = parts['validation'].value_indices
        if job.spec['family'] == "paired":
            result = simulate(view, values, condition, seed, cap)
        elif job.spec['family'] == "ddm":
            result = simulate_adaptive_race(
                view, values, max_fixations=cap, seed=seed, record_states=False
            )
        else:
            result = simulate_batch(view, values, max_fixations=cap, seed=seed)
        yield (
            name,
            dict(
                result,
                trial_ids=item['subsets']['validation']['trials'].trial_ids,
                seed=seed,
                cap=cap,
                state_sha256=digest,
                model_id=job.number,
            ),
        )
