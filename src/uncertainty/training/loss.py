"""Training objective for separate fixation, STOP and choice logits."""

import torch
from torch.nn import functional as F


def joint_loss(
    fixation_logits,
    stop_logits,
    choice_logits,
    fixations,
    lengths,
    choices,
    train_mean_length,
    observation_penalty,
):
    """Joint masked objective; train_mean_length is positive and fixed by TRAIN."""
    batch_size, steps, _ = fixation_logits.shape
    active = torch.arange(steps, device=fixation_logits.device)[None, :] < lengths[:, None]
    logits = fixation_logits[active]
    targets = fixations[active] - 1
    fixation = F.cross_entropy(logits, targets, reduction="sum")

    states = torch.arange(stop_logits.shape[1], device=stop_logits.device)[None, :]
    continue_mask = states < lengths[:, None]
    terminal_mask = states == lengths[:, None]
    stop_log_probability = stop_logits.log_softmax(-1)
    stop = (
        -(
            stop_log_probability[..., 0][continue_mask].sum()
            + stop_log_probability[..., 1][terminal_mask].sum()
        )
        / batch_size
    )
    choice = F.cross_entropy(choice_logits, choices, reduction="sum")
    return fixation / (batch_size * train_mean_length) + stop + choice / batch_size + observation_penalty
