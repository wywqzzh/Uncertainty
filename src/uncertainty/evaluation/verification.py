"""Read-only regression checks against saved validation predictions and simulations."""

import joblib
import numpy as np
import torch

from uncertainty.config import SEED
from uncertainty.data.datasets import prepare_conditions, validation_inputs
from uncertainty.evaluation.metrics import matched_transitions, score_predictions
from uncertainty.evaluation.prediction import (
    evaluate,
    replay_scores,
)
from uncertainty.experiments.records import (
    check_paired,
    load_job,
    stored_scores,
    validate_record,
)
from uncertainty.paths import FITS, validation_path
from uncertainty.simulation.bayesian import simulate
from uncertainty.training.checkpoint import load_weights
from uncertainty.training.integrity import state_digest


def verify_predictions(pred, trials, labels, metrics):
    np.testing.assert_array_equal(pred['trial_ids'], trials.trial_ids)
    np.testing.assert_array_equal(pred['lengths'], trials.lengths)
    np.testing.assert_array_equal(pred['choice'], labels)
    for key in ('fixation', 'stop', 'choice'):
        p = pred[key + '_log_probabilities']
        np.testing.assert_allclose(np.exp(p).sum(-1), 1.0, atol=1e-10, rtol=0)
    measured = score_predictions(
        pred['fixation_log_probabilities'],
        torch.as_tensor(pred['choice_log_probabilities']),
        torch.as_tensor(pred['stop_log_probabilities']),
        trials,
        torch.as_tensor(labels),
        torch.tensor(trials.lengths),
    )
    for key, x in measured.items():
        np.testing.assert_allclose(x, metrics[key], atol=1e-10, rtol=0)


@torch.no_grad()
def verify(job, replay, device="cuda"):
    """Replay formal fits against their own frozen records and sampled fits on the saved device."""
    if job.spec["family"] != "paired":
        return verify_legacy(job, replay, device)
    if job.spec['root'] == FITS:
        rows = verify_model(job, device if replay else "cpu", replay_predictions=replay)
        return sum(row["validation_trials"] for row in rows)
    return verify_sampled(job, replay)


def verify_sampled(job, replay):
    path, spec = job.archive, job.spec
    record = joblib.load(path)
    model = check_paired(
        record,
        job.monkey,
        job.group,
        spec['update'],
        SEED,
        job.epochs,
        check_data=True,
    )
    device = record['device'] if replay else 'cpu'
    load_weights(model, record)
    model.to(device).eval()
    prepared, tensors = prepare_conditions(record, ('validation',), device)
    if replay:
        _, _, predictions = evaluate(model, prepared, tensors, record, final=True)
    digest = state_digest(record["state_dict"])
    trials_seen = 0
    for j, (name, parts) in enumerate(tensors.items()):
        folder = path.parent / 'validation' / name
        data = parts['validation']
        trials = prepared[name]['subsets']['validation']['trials']
        trials_seen += trials.trial_count
        expected = joblib.load(folder / 'predictions.joblib')
        verify_predictions(expected, trials, data.choices.cpu().numpy(), record['final_by_condition'][name])
        if replay:
            for key, value in predictions[name].items():
                np.testing.assert_array_equal(value, expected[key], err_msg=f'{folder}: {key}')
        verify_simulation(folder / 'simulation.npz', model, j, trials, data, digest, replay)
    return trials_seen


def verify_simulation(path, model, condition, trials, data, digest, replay):
    """Check the archived sampled model's simulation protocol and optional exact replay."""
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['trial_ids'], trials.trial_ids)
        if 'state_sha256' in saved and saved['state_sha256'].item() != digest:
            raise ValueError(f"Simulation does not match checkpoint: {path}")
        repeats = saved['lengths'].shape[0]
        if (repeats, int(saved["cap"]), int(saved["seed"])) != (128, 30, SEED):
            raise ValueError(f"Invalid simulation protocol: {path}")
        if not replay:
            return
        values = data.value_indices.repeat(repeats, 1)
        simulated = simulate(model, values, condition, int(saved['seed']), int(saved['cap']))
        for key, value in simulated.items():
            target = saved[key]
            np.testing.assert_array_equal(
                value.reshape(target.shape), target, err_msg=f'{path}: {key}'
            )


@torch.no_grad()
def verify_model(job, device, *, replay_predictions=True, record=None):
    """Check input identity, event support, selected weights and validation predictions."""
    if job.number not in (15, 17):
        raise ValueError("Expected Belief-Guided Search or Hybrid")
    prefix = "hybrid" if job.number == 17 else "belief_search"
    path = job.path()
    if record is None:
        record = joblib.load(path)
    model = validate_record(job, record, check_data=True)
    load_weights(model, record)
    model.to(device).eval()
    prepared, tensors = validation_inputs(record, device)
    if replay_predictions:
        _, _, replay = evaluate(model, prepared, tensors, record, final=True)
    for name, data in prepared.items():
        trials = data['subsets']['validation']['trials']
        saved = joblib.load(validation_path(path.parent, name))
        metrics = record['final_by_condition'][name]
        verify_predictions(saved, trials, tensors[name]['validation'].choices.cpu().numpy(), metrics)
        if replay_predictions:
            for key, actual in replay[name].items():
                np.testing.assert_allclose(
                    actual, saved[key], atol=1e-10, rtol=1e-9, err_msg=f'{name}: {key}'
                )
        matched = matched_transitions(trials, saved['fixation_log_probabilities'])
        if matched['events'] != np.maximum(trials.lengths - 1, 0).sum():
            raise ValueError(f'Unmatched transitions: {name}')
        row = dict(
            monkey=job.monkey,
            group=job.group,
            dataset=name,
            train_trials=len(record['split'][name]['train']),
            validation_trials=trials.trial_count,
            transitions=matched['events'],
        )
        row['best_epoch' if job.number == 15 else 'hybrid_best_epoch'] = record['best_epoch']
        for key in ('top1', 'top2', 'nll'):
            row[prefix + '_transition_' + key] = matched[key]
        row.update({prefix + '_' + key: value for key, value in metrics.items()})
        yield row


def verify_pair(main, hybrid, device, *, replay_predictions=True):
    """Require matching tasks and data identity before combining validation rows."""
    if (main.number, hybrid.number) != (15, 17):
        raise ValueError('Expected models 15 and 17')
    a, b = joblib.load(main.path()), joblib.load(hybrid.path())
    for key in ('monkey', 'group', 'split', 'input_sha256'):
        if a[key] != b[key]:
            raise ValueError(f'Models disagree on {key}')
    main_rows = verify_model(main, device, replay_predictions=replay_predictions, record=a)
    hybrid_rows = verify_model(hybrid, device, replay_predictions=replay_predictions, record=b)
    for row, other in zip(main_rows, hybrid_rows, strict=True):
        if any(row[k] != other[k] for k in row.keys() & other.keys()):
            raise ValueError(f"Mismatched validation results for {row['dataset']}")
        yield {**row, **other}


def verify_legacy(job, replay, device):
    model, record = load_job(job, device if replay else 'cpu')
    if replay:
        scores = replay_scores(job, model, record, device)
    else:
        prepared, _ = validation_inputs(record, 'cpu')
    count = 0
    for name, saved in stored_scores(job, record).items():
        if replay:
            actual = scores[name]
            for key in (
                'fixation_top1',
                'fixation_top2',
                'stop_top1',
                'terminal_stop_top1',
                'choice_top1',
                'choice_top2',
                'selection_score',
                'trial_fixation_nll',
                'trial_stop_nll',
                'trial_choice_nll',
            ):
                np.testing.assert_allclose(
                    actual[key], saved[key], rtol=1e-9, atol=1e-10, err_msg=f"{name} {key}"
                )
            ids = actual['trial_ids']
        else:
            ids = prepared[name]['subsets']['validation']['trials'].trial_ids
        np.testing.assert_array_equal(ids, saved['trial_ids'])
        count += len(ids)
    return count
