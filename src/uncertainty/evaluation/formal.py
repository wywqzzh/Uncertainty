"""Matched validation of each three-stage model against Tree + History."""

import joblib
import numpy as np
import torch
from scipy.special import log_softmax

from uncertainty.data.datasets import validation_inputs
from uncertainty.evaluation.validation import audit, evaluate
from uncertainty.experiments.jobs import validate_record
from uncertainty.experiments.paired import load_weights
from uncertainty.experiments.registry import validation_path
from uncertainty.models.tree_search import TARGETS, build_choices
from uncertainty.training.tree import sequences, transition_metrics


def matched_transitions(trials, fixation_logp):
    """Condition on the observed first fixation and exclude immediate repeats, as in the tree."""
    events = build_choices(sequences(trials))
    rows = fixation_logp[events.trial, events.step - 1]
    legal = np.take_along_axis(rows, TARGETS[events.current - 1] - 1, axis=1)
    return transition_metrics(log_softmax(legal, axis=1), events.choice)


@torch.no_grad()
def verify_pair(job, tree, device, *, replay_predictions=True):
    """Check full group identity and replay the best model before comparing the same events."""
    if job.number not in (15, 17):
        raise ValueError("Expected Belief-Guided Search or Hybrid")
    prefix = "hybrid" if job.number == 17 else "belief_search"
    path = job.path()
    record = joblib.load(path)
    for key in ('monkey', 'group', 'split', 'input_sha256'):
        if record[key] != tree[key]:
            raise ValueError(f"Tree and {prefix} disagree on {key}")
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
        audit(saved, trials, tensors[name]['validation'].choices.cpu().numpy(), metrics)
        if replay_predictions:
            for key, actual in replay[name].items():
                np.testing.assert_allclose(
                    actual, saved[key], atol=1e-10, rtol=1e-9, err_msg=f'{name}: {key}'
                )
        matched = matched_transitions(trials, saved['fixation_log_probabilities'])
        baseline = tree['validation'][name]
        if matched['events'] != baseline['events']:
            raise ValueError(f'Unmatched transitions: {name}')
        row = dict(
            monkey=job.monkey,
            group=job.group,
            dataset=name,
            train_trials=len(tree['split'][name]['train']),
            validation_trials=trials.trial_count,
            transitions=matched['events'],
        )
        row['best_epoch' if job.number == 15 else 'hybrid_best_epoch'] = record['best_epoch']
        for key in ('top1', 'top2', 'nll'):
            row['tree_transition_' + key] = baseline[key]
            row[prefix + '_transition_' + key] = matched[key]
        row.update({prefix + '_' + key: value for key, value in metrics.items()})
        yield row
