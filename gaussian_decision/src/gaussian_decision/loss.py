"""Complete stopping-time likelihood; no class or terminal weighting."""

import torch
from torch.nn import functional as F


def components(prediction, fixations, lengths, choices, train_mean_length):
    if train_mean_length <= 0:
        raise ValueError('TRAIN must contain at least one fixation.')
    batch = len(lengths)
    times = torch.arange(prediction.stop_logits.shape[1], device=lengths.device)[None]
    active = times[:, :-1] < lengths[:, None]
    fixation_sum = F.cross_entropy(prediction.fixation_logits[active], fixations[active]-1, reduction='sum')
    log_stop = prediction.stop_logits.log_softmax(-1)
    stop_sum = -(log_stop[..., 0][times < lengths[:, None]].sum()
                 +log_stop[..., 1][times == lengths[:, None]].sum())
    choice_sum = F.nll_loss(prediction.choice_log_probs, choices, reduction='sum')
    return dict(fixation=fixation_sum/(batch*train_mean_length), stop=stop_sum/batch,
                choice=choice_sum/batch)


def objective(*args):
    return sum(components(*args).values())
