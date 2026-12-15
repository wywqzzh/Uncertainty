"""Validation summaries for all normalized confirmation readouts."""

import numpy as np

from uncertainty.evaluation.metrics import evaluate_prediction as evaluate_stop_prediction
from uncertainty.evaluation.prediction import predict as predict_stop

METRICS = (
    'fixation_top1',
    'fixation_top2',
    'choice_top1',
    'choice_top2',
    'fixation_nll_mean',
    'choice_nll_mean',
    'selection_score',
    'stop_top1',
    'continue_top1',
    'terminal_stop_top1',
    'balanced_stop_top1',
    'stopping_time_nll_mean',
)


def model_prediction(model, tensors, batch_size, condition):
    return predict_stop(model, tensors, batch_size, condition=condition, save_beliefs=False)


def prediction_metrics(prediction, trials, geometry, sessions):
    return evaluate_stop_prediction(prediction, trials, geometry, sessions)


def evaluate_experiment(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        prediction = model_prediction(
            model, tensors[dataset][subset], config['training']['batch_size'], condition
        )
        part = data['subsets'][subset]
        metrics[dataset] = prediction_metrics(
            prediction, part['trials'], data['geometry'], part['sessions']
        )
    return dict(
        mean={key: float(np.mean([m[key] for m in metrics.values()])) for key in METRICS},
        conditions=metrics,
    )
