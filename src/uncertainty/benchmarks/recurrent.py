"""Small float64 decision benchmarks on externally prepared causal inputs.

No data loading, feature construction, fitting loop or random-seed management
lives here. Call torch.manual_seed before make_network; use log_softmax on the
returned logits for exact evaluation NLLs.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _validate_lengths(lengths, batch_size, device):
    if lengths.shape != (batch_size,) or lengths.dtype != torch.int64:
        raise ValueError("lengths must be an int64 tensor of shape (N,).")
    if lengths.device != device:
        raise ValueError("lengths and inputs/logits must be on the same device.")


def validate_batch(inputs, lengths, targets, choices):
    """Optional one-time preflight on prepared data, preferably before GPU transfer.

    Unlike forward/loss, this scans tensor contents. All subsequent batches
    must preserve these ranges, finite valid inputs, and aligned trial order.
    """
    if inputs.ndim != 3 or inputs.shape[0] == 0 or inputs.shape[1] < 1 or inputs.shape[2] < 1:
        raise ValueError("inputs must have shape (N,T+1,D), with N,D > 0.")
    if inputs.dtype != torch.float64:
        raise TypeError("inputs must use float64.")
    batch_size, states, _ = inputs.shape
    _validate_lengths(lengths, batch_size, inputs.device)
    if torch.any(lengths < 0) or torch.any(lengths >= states):
        raise ValueError("lengths must be in [0,T], excluding the extra terminal input.")
    if targets.shape != (batch_size, states - 1) or targets.dtype != torch.int64:
        raise ValueError("targets must be int64 with shape (N,T).")
    if choices.shape != (batch_size,) or choices.dtype != torch.int64:
        raise ValueError("choices must be int64 with shape (N,).")
    if targets.device != inputs.device or choices.device != inputs.device:
        raise ValueError("inputs and target tensors must be on the same device.")
    times = torch.arange(states, device=inputs.device)[None, :]
    active_targets = targets[times[:, :-1] < lengths[:, None]]
    if torch.any(active_targets < 0) or torch.any(active_targets >= 14):
        raise ValueError("active eye targets must be in [0,13].")
    if torch.any(choices < 0) or torch.any(choices >= 8):
        raise ValueError("choice targets must be in [0,7].")
    if not torch.isfinite(inputs[times <= lengths[:, None]]).all():
        raise ValueError("eye and terminal inputs must be finite.")


class Predictor(nn.Module):
    """Direct linear, tanh MLP or GRU readout, with eye and path heads.

    forward(inputs, lengths) accepts float64 (N,T+1,D) inputs and int64 (N,)
    fixation counts. Input at index lengths[n] is that trial's terminal belief
    feature. Returns (N,T,14) eye logits and (N,8) terminal choice logits.
    Eye logits at/after lengths[n] are zero placeholders, not predictions.
    Call validate_batch once upstream to check value ranges and finiteness.
    """

    def __init__(self, kind: str, input_size: int, hidden_size: int = 16):
        super().__init__()
        if kind not in ("linear", "gru", "mlp"):
            raise ValueError("kind must be 'linear', 'gru' or 'mlp'.")
        for name, size in (("input_size", input_size), ("hidden_size", hidden_size)):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self.kind = kind
        self.input_size = input_size
        self.hidden_size = hidden_size
        if kind == "gru":
            self.encoder = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True,
                                  bidirectional=False, dropout=0., dtype=torch.float64)
        elif kind == "mlp":
            self.encoder = nn.Sequential(nn.Linear(input_size, hidden_size, dtype=torch.float64), nn.Tanh())
        else:
            self.encoder = nn.Identity()
        head_size = input_size if kind == "linear" else hidden_size
        self.eye_head = nn.Linear(head_size, 14, dtype=torch.float64)
        self.choice_head = nn.Linear(head_size, 8, dtype=torch.float64)

    def forward(self, inputs, lengths):
        if (inputs.ndim != 3 or inputs.shape[0] == 0 or inputs.shape[1] < 1
                or inputs.shape[2] != self.input_size):
            raise ValueError("inputs must have shape (N,T+1,input_size), with N > 0.")
        if inputs.dtype != torch.float64:
            raise TypeError("inputs must use float64.")
        batch_size, states, _ = inputs.shape
        _validate_lengths(lengths, batch_size, inputs.device)
        times = torch.arange(states, device=inputs.device)[None, :]
        valid_inputs = times <= lengths[:, None]
        # Discard padding before either encoder, including NaN padding, so it
        # cannot contaminate parameter gradients through unused hidden states.
        clean_inputs = inputs.masked_fill(~valid_inputs[..., None], 0.)
        if self.kind == "gru":
            initial = inputs.new_zeros((1, batch_size, self.hidden_size))
            hidden, _ = self.encoder(clean_inputs, initial)
        else:
            hidden = self.encoder(clean_inputs)
        eye_logits = self.eye_head(hidden[:, :-1])
        valid_eyes = times[:, :-1] < lengths[:, None]
        eye_logits = eye_logits.masked_fill(~valid_eyes[..., None], 0.)
        terminal = hidden[torch.arange(batch_size, device=inputs.device), lengths]
        return eye_logits, self.choice_head(terminal)


def make_network(kind: str, input_size: int, hidden_size: int = 16) -> Predictor:
    """Construct in float64 on CPU; callers own seeding and device placement."""
    return Predictor(kind, input_size, hidden_size)


def sequence_loss(outputs, targets, lengths, choices, train_mean_length,
                  choice_lambda=.3, accuracy_lambda=2., tau=.02):
    """Return the differentiable fixed-training-scale mini-batch objective.

    targets: int64 (N,T), active values 0..13; padding is ignored.
    choices: int64 (N,), values 0..7, including zero-fixation trials.
    Eye NLL and sigmoid error sums divide by N * train_mean_length, never
    this batch's fixation count. Choice NLL divides by N. Frozen gamma
    regularization is a reporting constant, deliberately absent here. Tensor
    values must be prevalidated; no GPU content reductions run in this check.
    """
    if not math.isfinite(train_mean_length) or train_mean_length <= 0.:
        raise ValueError("train_mean_length must be finite and positive.")
    if not math.isfinite(tau) or tau <= 0.:
        raise ValueError("tau must be finite and positive.")
    for name, value in (("choice_lambda", choice_lambda), ("accuracy_lambda", accuracy_lambda)):
        if not math.isfinite(value) or value < 0.:
            raise ValueError(f"{name} must be finite and nonnegative.")
    eye_logits, choice_logits = outputs
    if eye_logits.ndim != 3 or eye_logits.shape[0] == 0 or eye_logits.shape[2] != 14:
        raise ValueError("eye_logits must have shape (N,T,14), with N > 0.")
    batch_size, steps, _ = eye_logits.shape
    if choice_logits.shape != (batch_size, 8):
        raise ValueError("choice_logits must have shape (N,8).")
    if eye_logits.dtype != torch.float64 or choice_logits.dtype != torch.float64:
        raise TypeError("logits must use float64.")
    _validate_lengths(lengths, batch_size, eye_logits.device)
    if targets.shape != (batch_size, steps) or targets.dtype != torch.int64:
        raise ValueError("targets must be int64 with shape (N,T).")
    if choices.shape != (batch_size,) or choices.dtype != torch.int64:
        raise ValueError("choices must be int64 with shape (N,).")
    if any(tensor.device != eye_logits.device for tensor in (choice_logits, targets, choices)):
        raise ValueError("logits and target tensors must be on the same device.")
    mask = torch.arange(steps, device=eye_logits.device)[None, :] < lengths[:, None]
    clean_logits = eye_logits.masked_fill(~mask[..., None], 0.)
    safe_targets = targets.masked_fill(~mask, 0)
    eye_loss = clean_logits.sum() * 0.
    if steps:
        eye_nll = F.cross_entropy(clean_logits.reshape(-1, 14), safe_targets.reshape(-1), reduction="none")
        eye_loss = eye_nll.reshape(batch_size, steps).masked_fill(~mask, 0.).sum()
        if accuracy_lambda:
            target_logits = clean_logits.gather(2, safe_targets[..., None]).squeeze(2)
            wrong_logits = clean_logits.scatter(2, safe_targets[..., None], -torch.inf)
            # max(dim=...) routes ties to the first (smallest) wrong node.
            competitor = wrong_logits.max(dim=2).values
            accuracy = torch.sigmoid((competitor - target_logits) / tau).masked_fill(~mask, 0.).sum()
            eye_loss = eye_loss + accuracy_lambda * accuracy
    choice_loss = F.cross_entropy(choice_logits, choices, reduction="sum")
    return eye_loss / (batch_size * train_mean_length) + choice_lambda * choice_loss / batch_size


__all__ = ["Predictor", "make_network", "sequence_loss", "validate_batch"]
