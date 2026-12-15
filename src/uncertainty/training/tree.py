"""Fit Tree + History on the same condition groups and frozen trials as Belief-Guided Search."""

import joblib
import numpy as np

from uncertainty.config import default_config
from uncertainty.data.datasets import contrast_group, frozen_split, load_dataset
from uncertainty.data.splits import input_hashes
from uncertainty.experiments.artifacts import save_result
from uncertainty.experiments.integrity import state_digest
from uncertainty.experiments.registry import ensure_writable_destination, group_dir
from uncertainty.models.tree_search import (
    HISTORY_TERMS,
    N_STATIC,
    TARGETS,
    build_choices,
    clustered_covariance,
    fit_history,
    fit_static,
    history_logp,
    transition_counts,
)
from uncertainty.paths import FITS

TREE_ROOT = FITS / 'tree_history'
PSEUDOCOUNT = 0.5


def sequences(trials):
    return [seq[:n] for seq, n in zip(trials.fixations, trials.lengths, strict=True)]


def training_events(parts):
    """Equalize total weight per condition without changing overall pseudocount strength."""
    sequences_by_condition = [sequences(p['trials']) for p in parts]
    counts = np.array([sum(max(len(seq) - 1, 0) for seq in seqs) for seqs in sequences_by_condition])
    if np.any(counts == 0):
        raise ValueError('Each condition needs at least one training transition')
    events = build_choices(seq for seqs in sequences_by_condition for seq in seqs)
    event_weights = np.repeat(counts.mean() / counts, counts)
    sessions = np.concatenate([p['sessions'] for p in parts])[events.trial]
    unit, keys = ('session', sessions) if len(np.unique(sessions)) > 1 else ('trial', events.trial)
    _, clusters = np.unique(keys, return_inverse=True)
    return events, event_weights, unit, clusters, counts


def transition_metrics(logp, target):
    if len(target) == 0:
        raise ValueError('No observed transitions')
    np.testing.assert_allclose(np.exp(logp).sum(axis=1), 1.0, atol=1e-10, rtol=0)
    top = np.argsort(-logp, axis=1, kind='stable')[:, :2]
    return dict(
        events=len(target),
        top1=float((top[:, 0] == target).mean()),
        top2=float((top == target[:, None]).any(axis=1).mean()),
        nll=float(-logp[np.arange(len(target)), target].mean()),
    )


def score_tree(state, trials):
    events = build_choices(sequences(trials))
    logp = history_logp(events, state['baseline'], state['history'])
    return transition_metrics(logp, events.choice)


def tree_fit(monkey, group, *, root=TREE_ROOT, verify_only=False):
    path = group_dir(root, monkey, group) / 'fit.joblib'
    ensure_writable_destination(path)
    if verify_only and not path.is_file():
        raise FileNotFoundError(path)
    config = default_config()
    split, data = {}, {}
    for name in contrast_group(monkey, group):
        ids = frozen_split(name)
        split[name] = {key: ids[key] for key in ('train', 'validation')}
        prepared = load_dataset(name, config, split=split[name])
        for key, part in prepared['subsets'].items():
            np.testing.assert_array_equal(np.sort(part['trials'].trial_ids), np.sort(ids[key]))
        data[name] = prepared
    metadata = dict(
        schema_version='tree-history-grouped-v1',
        monkey=monkey,
        group=group,
        task=config['task'],
        data=config['data'],
        split_seed=config['seed'],
        datasets=list(data),
        split=split,
        input_sha256=input_hashes(data),
        evaluation_stage='validation_only',
        history_terms=HISTORY_TERMS,
        targets=TARGETS.tolist(),
        pseudocount=PSEUDOCOUNT,
        weighting='equal_condition_transition_means',
        parameter_count=N_STATIC + len(HISTORY_TERMS),
    )
    if path.exists():
        record = joblib.load(path)
        for key, expected in metadata.items():
            if record.get(key) != expected:
                raise ValueError(f'{path}: unexpected {key}')
        state = record['state_dict']
        if state_digest(state) != record['state_sha256']:
            raise ValueError(f'{path}: changed weights')
        for name, prepared in data.items():
            actual = score_tree(state, prepared['subsets']['validation']['trials'])
            for key, value in actual.items():
                np.testing.assert_allclose(value, record['validation'][name][key], rtol=0, atol=1e-10)
        return record

    events, w, unit, clusters, counts = training_events([p['subsets']['train'] for p in data.values()])
    initial, _ = fit_static(transition_counts(events, w), PSEUDOCOUNT)
    baseline, history, grad = fit_history(events, initial, PSEUDOCOUNT, w)
    cov, df = clustered_covariance(events, baseline, history, clusters, PSEUDOCOUNT, w)
    state = dict(baseline=baseline, history=history)
    if not all(np.isfinite(a).all() for a in (baseline, history, cov)):
        raise ValueError('Nonfinite tree fit')
    validation = {
        name: score_tree(state, p['subsets']['validation']['trials']) for name, p in data.items()
    }
    record = dict(
        **metadata,
        state_dict=state,
        state_sha256=state_digest(state),
        max_gradient=grad,
        train_events=dict(zip(data, counts.tolist())),
        validation=validation,
        cluster_unit=unit,
        cluster_df=df,
        history_covariance=cov,
    )
    save_result(path, record)
    return record
