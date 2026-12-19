"""Policy-weighted node certainty and maximum path certainty."""

import torch


def confirmations(policy, node_entropy, path_entropy):
    return (policy * (1.0 - node_entropy)).sum(-1), 1.0 - path_entropy.amin(-1)


def confirmation_logit(bias, node_weight, path_weight, node_certainty, path_certainty):
    return bias + node_weight * (node_certainty - 0.5) + path_weight * (path_certainty - 0.5)


def timed_stop(log_fixation, node_entropy, path_entropy, t, bias, log_certainty, slope):
    node, path = confirmations(log_fixation.exp(), node_entropy, path_entropy)
    a, p = log_certainty.exp().unbind()
    s = confirmation_logit(bias, a, p, node, path) + slope * t[:, None]
    return torch.stack((torch.zeros_like(s), s), -1).log_softmax(-1)
