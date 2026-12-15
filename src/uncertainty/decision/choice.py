"""Path scores. Preserve the different parameterizations of fitted families."""

from torch.nn import functional as F

from uncertainty.belief.statistics import entropy, path_value


def path_score(pmf, levels, hp, alpha, penalty):
    return alpha * path_value(pmf @ levels) - penalty * hp


def node_scores(means, entropy, path_nodes, alpha, penalty, scope):
    if scope == 'node':
        alpha, penalty = alpha[path_nodes], penalty[path_nodes]
    return (means[..., path_nodes] * alpha - entropy[..., path_nodes] * penalty).sum(-1)


def packed_node_scores(x, h, membership, alpha, penalty, depths=None):
    if depths is not None:
        alpha, penalty = alpha[depths], penalty[depths]
    return F.linear(alpha * x[..., :14] - penalty * h, membership)


def path_logits(pmf, levels, entropy_weight, temperature):
    # Create the mean branch first to preserve gradient accumulation order.
    mean = path_value(pmf @ levels)
    return (mean - entropy_weight * entropy(pmf)) / temperature
