"""Comparable, equally weighted validation scores across the registered models."""

import numpy as np

from uncertainty.data.datasets import DATASETS

ACCURACIES = (
    'fixation_top1',
    'fixation_top2',
    'stop_top1',
    'terminal_stop_top1',
    'choice_top1',
    'choice_top2',
)
LIKELIHOODS = ('fixation_nll', 'stopping_time_nll', 'choice_nll')


def condition_scores(row):
    """Older records store both totals and per-event or per-trial means."""
    result = {k: float(row[k]) for k in ACCURACIES}
    for k in LIKELIHOODS:
        result[k] = float(row[k + '_mean'] if k + '_mean' in row else row[k])
    result['score'] = float(row['selection_score'] if 'selection_score' in row else row['score'])
    if not np.isclose(result['score'], sum(result[k] for k in LIKELIHOODS)):
        raise ValueError("Validation score does not match the NLL components")
    return result


def macro_average(rows):
    if set(rows) != set(DATASETS):
        raise ValueError("Need the same ten primary validation conditions for every model")
    return {k: float(np.mean([rows[name][k] for name in DATASETS])) for k in rows[DATASETS[0]]}
