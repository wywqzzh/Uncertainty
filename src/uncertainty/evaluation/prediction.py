"""Prediction, event and per-trial scoring for validation and reports."""

from types import SimpleNamespace

import numpy as np
import torch

from uncertainty.data.tensors import TrialTensors

from .metrics import evaluate_prediction


@torch.no_grad()
def predict(model, tensors: TrialTensors, batch_size: int, *, condition=None, save_beliefs=True):
    model.eval()
    n, steps = tensors.fixations.shape
    log_fixation = np.empty((n, steps, 14), dtype=np.float64)
    log_stop = np.empty((n, steps + 1, 2), dtype=np.float64)
    log_choice = np.empty((n, 8), dtype=np.float64)
    beliefs = np.empty((n, steps + 1, 14, 6), dtype=np.float64) if save_beliefs else None
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        batch = tensors.select(slice(start, stop))
        args = () if condition is None else (condition,)
        fixations, stops, choices, belief = model(
            batch.value_indices, batch.fixations, batch.lengths, *args
        )
        log_fixation[start:stop] = fixations.log_softmax(-1).cpu().numpy()
        log_stop[start:stop] = stops.log_softmax(-1).cpu().numpy()
        log_choice[start:stop] = choices.log_softmax(-1).cpu().numpy()
        if save_beliefs:
            beliefs[start:stop] = belief.cpu().numpy()
    return SimpleNamespace(
        fixation_probabilities=np.exp(log_fixation),
        stop_probabilities=np.exp(log_stop),
        choice_probabilities=np.exp(log_choice),
        fixation_log_probabilities=log_fixation,
        stop_log_probabilities=log_stop,
        choice_log_probabilities=log_choice,
        beliefs=beliefs,
    )


def evaluate_model(model, tensors: TrialTensors, part: dict, geometry, batch_size: int) -> dict:
    prediction = predict(model, tensors, batch_size)
    return evaluate_prediction(prediction, part["trials"], geometry, part["sessions"])
