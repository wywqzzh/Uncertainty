"""Float64 observation kernels and enumerated Bayesian belief recursion."""

import math

import torch
from torch import nn


class BeliefFilter(nn.Module):
    """Learn q_near, a_far and log_gamma; all task structure is fixed.

    Kernel axes are (source, node, observation, value). Forward uses observed
    fixations, starting with a center observation. No sampled latent variables.
    """

    def __init__(self, *, value_levels, prior, confusion, distances, initial, bounds,
                 fixed_q_near=None):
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
        if not torch.isclose(prior.sum(), prior.new_tensor(1.), atol=1e-12, rtol=0.):
            raise ValueError("Prior probabilities must sum to one.")
        if not torch.all(confusion >= 0):
            raise ValueError("Confusion probabilities must be nonnegative.")
        if not torch.all(confusion.diag().abs() <= 1e-14):
            raise ValueError("Confusion diagonal must be zero.")
        if not torch.all((confusion.sum(0) - 1.).abs() <= 1e-12):
            raise ValueError("Each confusion column must sum to one.")

        q_min = float(confusion.max() / (1. + confusion.max()))
        lower, upper = bounds["q_near"]
        if not q_min <= lower < upper <= 1.:
            raise ValueError("q_near bounds must favor the true category and stay within [0,1].")
        lower, upper = bounds["a_far"]
        if not 0. <= lower < upper <= 1.:
            raise ValueError("a_far bounds must lie within [0,1].")
        lower, upper = bounds["gamma"]
        if not 0. < lower < upper or not math.isfinite(upper):
            raise ValueError("gamma bounds must be positive and finite.")
        names = ("q_near", "a_far", "gamma")
        limits = torch.tensor([bounds[name] for name in names], dtype=torch.float64)
        start = torch.tensor([initial[name] for name in names], dtype=torch.float64)
        if fixed_q_near is not None:
            start[0] = fixed_q_near
        if not torch.all((start >= limits[:, 0]) & (start <= limits[:, 1])):
            raise ValueError("Initial observation parameters must lie within their bounds.")
        if fixed_q_near is None:
            self.q_near = nn.Parameter(start[0].clone())
        else:
            self.register_buffer("q_near", start[0].clone())
        self.a_far = nn.Parameter(start[1].clone())
        self.log_gamma = nn.Parameter(start[2].log())
        limits[2] = limits[2].log()
        self.register_buffer("bounds", limits)
        self.register_buffer("value_levels", levels)
        self.register_buffer("prior", prior)
        self.register_buffer("confusion", confusion)
        self.register_buffer("identity", torch.eye(6, dtype=torch.float64))
        base = (1. - distances[:, 1:] / distances.max()).clamp(0., 1.)
        self.register_buffer("positive_base", base > 0)
        # Evaluate log only on positive bases; 0**gamma is exactly zero for gamma > 0.
        self.register_buffer("log_base", base.masked_fill(base == 0, 1.).log())

    @property
    def gamma(self):
        return self.log_gamma.exp()

    def foveal_kernel(self):
        """The shared observation kernel at zero eccentricity."""
        return self.q_near * self.identity + (1. - self.q_near) * self.confusion

    def observation_kernels(self, *, gamma=None):
        gamma = self.gamma if gamma is None else gamma
        decay = (gamma * self.log_base).exp().masked_fill(~self.positive_base, 0.)
        weight = self.a_far + (1. - self.a_far) * decay
        near = self.foveal_kernel()
        return weight[..., None, None] * near + (1. - weight[..., None, None]) / 6.

    def step(self, belief, value_indices, kernels):
        """Average observation-conditioned posteriors using the true-value kernel."""
        joint = belief.unsqueeze(-2) * kernels
        denominator = joint.sum(-1, keepdim=True)
        weights = kernels.gather(-1, value_indices[..., None, None].expand(-1, -1, 6, 1))
        # Impossible observations have zero weight. Avoid 0/0 without perturbing
        # positive denominators or adding a probability floor to the belief.
        safe = denominator.masked_fill(denominator == 0, 1.)
        posterior = (weights * joint / safe).sum(-2)
        return posterior / posterior.sum(-1, keepdim=True)

    def forward(self, value_indices, fixations, lengths, *, kernels=None):
        """Return (B,T+1,14,6); state 0 is AFTER the center observation.

        State lengths[i] is the choice state. Later padding repeats that state.
        Inputs have been validated at the task/data boundary.
        """
        kernels = self.observation_kernels() if kernels is None else kernels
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
        safe = beliefs.clamp_min(torch.finfo(beliefs.dtype).tiny)
        entropy = -(beliefs * safe.log()).sum(-1) / math.log(6.)
        return means, entropy

    @torch.no_grad()
    def project_parameters_(self):
        for parameter, limits in zip((self.q_near, self.a_far, self.log_gamma), self.bounds):
            parameter.clamp_(limits[0], limits[1])


class ForgettingBeliefFilter(BeliefFilter):
    """Decay node memory toward the prior before each observation update."""

    def __init__(self, *, memory_retention=.99, **kwargs):
        super().__init__(**kwargs)
        self.memory_retention = nn.Parameter(torch.tensor(memory_retention, dtype=torch.float64))

    def forget(self, belief):
        return self.memory_retention * belief + (1. - self.memory_retention) * self.prior

    def step(self, belief, value_indices, kernels):
        return super().step(self.forget(belief), value_indices, kernels)

    @torch.no_grad()
    def project_parameters_(self):
        super().project_parameters_()
        self.memory_retention.clamp_(0., 1.)
