"""Exact expectation over the six possible observations at each node."""


def expected_posterior(belief, value_indices, kernels):
    """Average observation-conditioned posteriors using the true-value kernel."""
    joint = belief.unsqueeze(-2) * kernels
    denominator = joint.sum(-1, keepdim=True)
    weights = kernels.gather(-1, value_indices[..., None, None].expand(-1, -1, 6, 1))
    # Impossible observations have zero weight. Avoid 0/0 without perturbing
    # positive denominators or adding a probability floor to the belief.
    safe = denominator.masked_fill(denominator == 0, 1.0)
    posterior = (weights * joint / safe).sum(-2)
    return posterior / posterior.sum(-1, keepdim=True)


def symmetric_update(prior, likelihood, off, weight):
    """Special case Q(o|v) = off + weight I[o=v], before renormalization."""
    denom = off + weight * prior
    ratio = likelihood / denom.masked_fill(denom == 0.0, 1.0)
    return prior * (off * ratio.sum(-1, keepdim=True) + weight * ratio)
