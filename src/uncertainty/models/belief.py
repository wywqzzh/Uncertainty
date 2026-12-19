"""Observation, memory, expected and sampled belief updates, and path distributions."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def entropy(p):
    return -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1) / math.log(p.size(-1))


def node_value(mean):
    return (mean - 3.5) / 2.5


def path_value(mean):
    return (mean - 10.5) / 7.5


def path_buffers(paths):
    """Fixed tensors for path sums. Keep the path.* keys in fitted state dictionaries."""
    path = nn.Module()
    levels = torch.arange(6)
    pairs = levels[:, None] + levels[None, :]
    totals = levels[:, None] + torch.arange(11)[None, :]
    path.register_buffer("path_nodes", torch.tensor(paths.copy(), dtype=torch.long) - 1)
    path.register_buffer("pair_kernel", F.one_hot(pairs, 11).double().reshape(36, 11))
    path.register_buffer("sum_kernel", F.one_hot(totals, 16).double().reshape(66, 16))
    return path


def _convolve(left, right, kernel):
    return (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(-2) @ kernel


def path_distribution(beliefs, path, *, fast_cuda=False):
    """Exact three-node reward probabilities on 3..18."""
    if fast_cuda:
        from uncertainty.kernels.path import PathPMF

        return PathPMF.apply(beliefs, path.path_nodes)
    nodes = beliefs[..., path.path_nodes, :]
    pair = _convolve(nodes[..., 0, :], nodes[..., 1, :], path.pair_kernel)
    return _convolve(nodes[..., 2, :], pair, path.sum_kernel)


class Belief(nn.Module):
    """Six-level node beliefs. A scalar gamma denotes a single-condition filter.

    forward enumerates the full observation kernel. For fixed endpoints (1, 0),
    sequence uses the symmetric kernel for expected or sampled histories.
    """

    def __init__(
        self,
        *,
        value_levels,
        prior,
        confusion,
        distances,
        initial,
        bounds,
        memory_retention=None,
        fixed_endpoints=False,
    ):
        super().__init__()
        levels = torch.tensor(value_levels, dtype=torch.float64)
        prior = torch.tensor(prior, dtype=torch.float64)
        confusion = torch.tensor(confusion, dtype=torch.float64)
        distances = torch.tensor(distances, dtype=torch.float64)
        # Fixed task shape; distances come from TaskGeometry.
        if levels.shape != (6,) or prior.shape != (6,):
            raise ValueError("value_levels and prior must each have six entries.")
        if confusion.shape != (6, 6) or distances.shape != (15, 15):
            raise ValueError("Expected confusion (6,6) and task distances (15,15).")
        if not torch.isfinite(levels).all() or not torch.all(levels[1:] > levels[:-1]):
            raise ValueError("Value levels must be finite and strictly increasing.")
        if not torch.all(prior > 0):
            raise ValueError("Prior probabilities must be positive.")
        if not torch.isclose(prior.sum(), prior.new_tensor(1.0), atol=1e-12, rtol=0.0):
            raise ValueError("Prior probabilities must sum to one.")
        if not torch.all(confusion >= 0):
            raise ValueError("Confusion probabilities must be nonnegative.")
        if not torch.all(confusion.diag().abs() <= 1e-14):
            raise ValueError("Confusion diagonal must be zero.")
        if not torch.all((confusion.sum(0) - 1.0).abs() <= 1e-12):
            raise ValueError("Each confusion column must sum to one.")

        q_min = float(confusion.max() / (1.0 + confusion.max()))
        lower, upper = bounds["q_near"]
        if not q_min <= lower < upper <= 1.0:
            raise ValueError("q_near bounds must favor the true category and stay within [0,1].")
        lower, upper = bounds["a_far"]
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError("a_far bounds must lie within [0,1].")
        lower, upper = bounds["gamma"]
        if not 0.0 < lower < upper or not math.isfinite(upper):
            raise ValueError("gamma bounds must be positive and finite.")
        names = ("q_near", "a_far", "gamma")
        limits = torch.tensor([bounds[name] for name in names], dtype=torch.float64)
        near = levels.new_tensor(initial["q_near"])
        far = levels.new_tensor(initial["a_far"])
        gamma = levels.new_tensor(initial["gamma"])
        if gamma.ndim > 1 or gamma.numel() == 0:
            raise ValueError("Expected a scalar gamma or one gamma per condition.")
        for value, (lower, upper) in zip((near, far, gamma), limits):
            if not ((lower <= value) & (value <= upper)).all():
                raise ValueError("Initial observation parameters must lie within their bounds.")

        limits[2] = limits[2].log()
        self.register_buffer("bounds", limits)
        self.register_buffer("value_levels", levels)
        self.register_buffer("prior", prior)
        self.register_buffer("confusion", confusion)
        self.register_buffer("identity", torch.eye(6, dtype=torch.float64))
        base = (1.0 - distances[:, 1:] / distances.max()).clamp(0.0, 1.0)
        self.register_buffer("positive_base", base > 0)
        # Evaluate log only on positive bases; 0**gamma is exactly zero for gamma > 0.
        self.register_buffer("log_base", base.masked_fill(base == 0, 1.0).log())

        # Preserve the checkpoint order of fixed buffers and trainable parameters.
        self.fixed_endpoints = fixed_endpoints
        if fixed_endpoints:
            if near != 1 or far != 0:
                raise ValueError("Symmetric updates require q_near=1 and a_far=0.")
            self.register_buffer("q_near", near)
            self.register_buffer("a_far", far)
        else:
            self.q_near = nn.Parameter(near)
            self.a_far = nn.Parameter(far)
        self.log_gamma = nn.Parameter(gamma.log())
        self.memory_retention = (
            None
            if memory_retention is None
            else nn.Parameter(torch.tensor(memory_retention, dtype=torch.float64))
        )

    @property
    def gamma(self):
        return self.log_gamma.exp()

    def foveal_kernel(self):
        """Observation kernel at zero eccentricity."""
        q_near = self.q_near
        return q_near * self.identity + (1.0 - q_near) * self.confusion

    def observation_decay(self, gamma):
        return (gamma * self.log_base).exp().masked_fill(~self.positive_base, 0.0)

    def observation_kernels(self, condition=None):
        if self.log_gamma.ndim == 0:
            if condition is not None:
                raise ValueError("A single-condition view already has a fixed condition.")
            gamma = self.gamma
        else:
            if condition is None:
                raise ValueError("Select a condition for the joint model.")
            gamma = self.log_gamma[condition].exp()
        decay = self.observation_decay(gamma)
        weight = self.a_far + (1.0 - self.a_far) * decay
        near = self.foveal_kernel()
        return weight[..., None, None] * near + (1.0 - weight[..., None, None]) / 6.0

    def forget(self, belief):
        if self.memory_retention is None:
            return belief
        return self.memory_retention * belief + (1.0 - self.memory_retention) * self.prior

    def step(self, belief, value_indices, kernels):
        joint = self.forget(belief).unsqueeze(-2) * kernels
        denominator = joint.sum(-1, keepdim=True)
        weights = kernels.gather(-1, value_indices[..., None, None].expand(-1, -1, 6, 1))
        # Impossible observations have zero weight. Avoid 0/0 without perturbing
        # positive denominators or adding a probability floor to the belief.
        safe = denominator.masked_fill(denominator == 0, 1.0)
        posterior = (weights * joint / safe).sum(-2)
        return posterior / posterior.sum(-1, keepdim=True)

    def forward(self, value_indices, fixations, lengths, condition=None):
        """Return (B,T+1,14,6); state 0 is AFTER the center observation.

        State lengths[i] is the choice state. Later padding repeats that state.
        Inputs have been validated at the task/data boundary.
        """
        kernels = self.observation_kernels(condition)
        batch_size = value_indices.shape[0]
        belief = self.prior.expand(batch_size, 14, 6)
        belief = self.step(belief, value_indices, kernels[0].expand(batch_size, -1, -1, -1))
        states = [belief]
        for time in range(fixations.shape[1]):
            active = time < lengths
            source = fixations[:, time].masked_fill(~active, 0)
            updated = self.step(belief, value_indices, kernels[source])
            belief = torch.where(active[:, None, None], updated, belief)
            states.append(belief)
        return torch.stack(states, dim=1)

    def statistics(self, beliefs):
        means = (beliefs * self.value_levels).sum(-1)
        return means, entropy(beliefs)

    @torch.no_grad()
    def project_parameters_(self):
        for parameter, limits in zip((self.q_near, self.a_far, self.log_gamma), self.bounds):
            parameter.clamp_(limits[0], limits[1])
        if self.memory_retention is not None:
            self.memory_retention.clamp_(0.0, 1.0)

    def features(self, beliefs, fixations, lengths):
        """Raw means, normalized entropy and previous-node one-hot; zero padding."""
        active = torch.arange(beliefs.shape[1], device=beliefs.device)[None, :] <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((fixations.shape[0], 1)), fixations), dim=1)
        previous = previous.masked_fill(~active, 0)
        return self.state_features(beliefs, previous).masked_fill(~active[..., None], 0.0)

    def state_features(self, beliefs, previous_fixations):
        """One 43-element vector per state. Index 0 denotes the center."""
        if beliefs.ndim == 2:
            beliefs = beliefs.unsqueeze(0)
        previous_fixations = torch.as_tensor(
            previous_fixations, dtype=torch.long, device=beliefs.device
        ).expand(beliefs.shape[:-2])
        means, uncertainty = self.statistics(beliefs)
        one_hot = F.one_hot(previous_fixations, num_classes=15).to(beliefs.dtype)
        return torch.cat((means, uncertainty, one_hot), dim=-1)

    @staticmethod
    def expected_update(prior, likelihood, off, weight):
        """Special case Q(o|v) = off + weight I[o=v], before renormalization."""
        denom = off + weight * prior
        ratio = likelihood / denom.masked_fill(denom == 0.0, 1.0)
        return prior * (off * ratio.sum(-1, keepdim=True) + weight * ratio)

    @staticmethod
    def sampled_update(w, off, levels, truth, u, active):
        with torch.no_grad():
            cdf = off[..., None] * (levels + 1) + w[..., None] * (levels >= truth)
            sampled = torch.searchsorted(cdf, u, right=True).clamp_max(5)
        log_draw = (off[..., None] + w[..., None] * (sampled == truth)).clamp_min(1e-300).log()
        log_draw = (log_draw * active[..., None, None]).sum((1, 2))
        evidence = sampled.transpose(2, 3)[..., None] == levels
        return evidence, log_draw

    def sequence(self, method, values, previous, active, u, condition, initial, fast_cuda):
        """B x (T+1) x histories x nodes x values. First source is the center."""
        if not self.fixed_endpoints or self.log_gamma.ndim != 1:
            raise ValueError(
                "Packed histories require fixed endpoints and condition-specific gamma."
            )
        k = 1 if method == 'expected' else u.size(-1)
        w = self.observation_decay(self.gamma[condition])[previous]
        off = (1.0 - w) / 6.0
        levels = torch.arange(6, device=w.device)
        truth = values[:, None, :, None]
        if method == 'sampled':
            evidence, log_draw = self.sampled_update(w, off, levels, truth, u, active)
        else:
            log_draw = None
            evidence = (truth == levels).unsqueeze(2)
        w, off = w[:, :, None, :, None], off[:, :, None, :, None]
        likelihood = off + w * evidence
        b = self.prior.expand(len(values), k, 14, 6) if initial is None else initial
        if fast_cuda and initial is None:
            from uncertainty.kernels.belief import BeliefRecursion

            decay = w if method == 'expected' else None
            return BeliefRecursion.apply(
                likelihood, self.prior, self.memory_retention, active, decay
            ), log_draw
        states = []
        for t, y in enumerate(likelihood.unbind(1)):
            prior = self.forget(b)
            if method == 'sampled':
                raw = prior * y
            else:
                raw = self.expected_update(prior, y, off[:, t], w[:, t])
            updated = raw / raw.sum(-1, keepdim=True)
            b = torch.where(active[:, t, None, None, None], updated, b)
            states.append(b)
        return torch.stack(states, 1), log_draw
