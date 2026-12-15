"""Sequence, single-state and packed-history gaze readouts."""

import torch
from torch.nn import functional as F


def packed_log_probs(weight, x, previous):
    # Index the one-hot part once per state, shared by all chains.
    return (F.linear(x, weight[:, :28]) + weight[:, 28:].T[previous][:, None]).log_softmax(-1)


def features(belief_filter, beliefs, fixations, lengths):
    """Raw means, normalized entropy and previous-node one-hot; zero padding."""
    means, entropy = belief_filter.statistics(beliefs)
    active = torch.arange(beliefs.shape[1], device=beliefs.device)[None, :] <= lengths[:, None]
    previous = torch.cat((fixations.new_zeros((fixations.shape[0], 1)), fixations), dim=1)
    previous = previous.masked_fill(~active, 0)
    one_hot = F.one_hot(previous, num_classes=15).to(beliefs.dtype)
    return torch.cat((means, entropy, one_hot), dim=-1).masked_fill(~active[..., None], 0.0)


def state_features(belief_filter, beliefs, previous_fixations):
    """Features for one belief state; previous_fixations uses 0 for center."""
    if beliefs.ndim == 2:
        beliefs = beliefs.unsqueeze(0)
    previous_fixations = torch.as_tensor(
        previous_fixations, dtype=torch.long, device=beliefs.device
    ).reshape(-1)
    if previous_fixations.numel() == 1 and beliefs.shape[0] > 1:
        previous_fixations = previous_fixations.expand(beliefs.shape[0])
    means, entropy = belief_filter.statistics(beliefs)
    one_hot = F.one_hot(previous_fixations, num_classes=15).to(beliefs.dtype)
    return torch.cat((means, entropy, one_hot), dim=-1)
