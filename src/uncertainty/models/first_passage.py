"""First-passage probability solver for the retained eight-path DDM.

Within each fixation interval, drifts are constant and diffusion variance is one.
The killed Gaussian kernel integrates *continuous* boundary crossings, including
crossings followed by a return below the boundary. Only the spatial density and
the integral over the winning time are discretized.
"""

import math

import numpy as np
import torch
from torch import nn


class FirstPassageRace(nn.Module):
    """Propagate eight independent diffusions conditional on all surviving.

    Coordinates are distance below the upper boundary: a = B - E > 0.
    A positive drift reduces a. The finite lower tail is a numerical truncation,
    not a reflecting boundary; ``tail_mass`` reports the omitted probability.
    """

    def __init__(self, grid_size=129, max_distance=40.0, quadrature_order=24):
        super().__init__()
        if grid_size < 3 or grid_size % 2 != 1:
            raise ValueError("Simpson spatial quadrature requires an odd grid_size >= 3.")
        self.spacing = max_distance / (grid_size - 1)
        self.max_distance = float(max_distance)
        grid = torch.arange(grid_size, dtype=torch.float64) * self.spacing
        spatial_weights = torch.full_like(grid, 2.0)
        spatial_weights[1:-1:2] = 4.0
        spatial_weights[[0, -1]] = 1.0
        self.register_buffer("spatial_weights", spatial_weights * self.spacing / 3.0)
        points, weights = np.polynomial.legendre.leggauss(quadrature_order)
        self.register_buffer("grid", grid)
        self.register_buffer("times", torch.tensor((points + 1.0) / 2.0, dtype=torch.float64))
        self.register_buffer("weights", torch.tensor(weights / 2.0, dtype=torch.float64))
        self.register_buffer("difference", grid[None, :] - grid[:, None])
        self.register_buffer("bridge", -torch.expm1(-2.0 * grid[:, None] * grid[None, :]))
        # Derived from the grid, so old checkpoints need no additional entries.
        kernel = (-0.5 * self.difference.square()).exp() * self.bridge
        kernel = kernel * self.spatial_weights / math.sqrt(2.0 * math.pi)
        self.register_buffer("zero_drift_kernel", kernel, persistent=False)

    @staticmethod
    def survival(distance, drift, time):
        """Exact one-bound survival for constant drift and unit diffusion."""
        root = time.sqrt()
        first = torch.special.ndtr((distance - drift * time) / root)
        log_image = 2.0 * drift * distance + torch.special.log_ndtr(-(distance + drift * time) / root)
        return (first - log_image.exp()).clamp_min(1e-300)

    def stop_logits(self, mass, drift, distance):
        """Log continue/STOP probabilities from analytical end survival."""
        end_survival = (mass * self.survival(distance, drift[..., None], drift.new_tensor(1.0))).sum(-1)
        log_continue = end_survival.clamp_min(1e-300).log().sum(-1)
        log_stop = (-torch.expm1(log_continue)).clamp_min(1e-300).log()
        return torch.stack((log_continue, log_stop), -1)

    def choice_logits(self, mass, drift, distance):
        """Conditional winner probabilities, needed only at the observed endpoint."""
        time = self.times[:, None]
        a = distance.unsqueeze(-2)
        v = drift[..., None, None]
        survival = (mass.unsqueeze(-2) * self.survival(a, v, time)).sum(-1)
        density = a / (math.sqrt(2.0 * math.pi) * time.pow(1.5))
        density = density * (-0.5 * (a - v * time).square() / time).exp()
        density = (mass.unsqueeze(-2) * density).sum(-1)
        log_survival = survival.clamp_min(1e-300).log()
        log_integrand = density.clamp_min(1e-300).log() + log_survival.sum(-2, keepdim=True) - log_survival
        log_winner = torch.logsumexp(log_integrand + self.weights.log(), dim=-1)
        # The exact total exit probability is known; normalize the quadrature's
        # allocation across winners so continue + eight choices sums to one.
        return log_winner.log_softmax(-1)

    def interval(self, mass, drift, distance):
        """Log survival of the race and log winner probabilities given a hit."""
        return self.stop_logits(mass, drift, distance), self.choice_logits(mass, drift, distance)

    def transition(self, drift, distance=None):
        """Killed transition probability to spatial grid cells over one interval."""
        if distance is None:
            displacement = self.difference + drift[..., None, None]
            bridge = self.bridge
        else:
            displacement = self.grid - distance[..., None] + drift[..., None]
            bridge = -torch.expm1(-2.0 * distance[..., None] * self.grid)
        return (
            (-0.5 * displacement.square()).exp()
            * bridge
            * (self.spatial_weights / math.sqrt(2.0 * math.pi))
        )

    def start(self, drift, boundary):
        distance = boundary.expand_as(drift)[..., None]
        mass = torch.ones_like(distance)
        stop, choice = self.interval(mass, drift, distance)
        updated = self.transition(drift, boundary.expand_as(drift))
        updated = updated / updated.sum(-1, keepdim=True).clamp_min(1e-300)
        return updated, stop, choice

    def propagate(self, mass, drift):
        """Conditional end density for trials surviving one more interval."""
        # Exponential tilting needs intermediate values within float64 range.
        # Extreme drifts use the same Gaussian kernel without factorization.
        if float(drift.detach().abs().max()) * self.max_distance > 600.0:
            kernel = self.transition(drift)
            survival = self.survival(self.grid, drift[..., None], drift.new_tensor(1.0))
            kernel = kernel * (survival / kernel.sum(-1).clamp_min(1e-300))[..., None]
            updated = torch.matmul(mass.unsqueeze(-2), kernel).squeeze(-2)
            return updated / updated.sum(-1, keepdim=True).clamp_min(1e-300)
        # K_v(a,b) = K_0(a,b) exp(v*a - v*b - v**2/2).
        # The source-only factor cancels in the analytical row correction.
        # Two shared matrix products replace B*8 separate G*G kernels.
        tilt = (-drift[..., None] * (self.grid - self.max_distance / 2.0)).exp()
        row_sum = tilt @ self.zero_drift_kernel.T
        survival = self.survival(self.grid, drift[..., None], drift.new_tensor(1.0))
        source = mass * survival / row_sum.clamp_min(1e-300)
        updated = (source @ self.zero_drift_kernel) * tilt
        return updated / updated.sum(-1, keepdim=True).clamp_min(1e-300)

    def step(self, mass, drift):
        stop, choice = self.interval(mass, drift, self.grid)
        return self.propagate(mass, drift), stop, choice

    def tail_mass(self, mass, drift):
        """Omitted end-point mass beyond max_distance, conditional on survival."""
        a = self.grid
        v = drift[..., None]
        first = torch.special.ndtr(a - v - self.max_distance)
        image = (2.0 * v * a + torch.special.log_ndtr(-self.max_distance - a - v)).exp()
        omitted = (mass * (first - image).clamp_min(0.0)).sum(-1)
        survival = (mass * self.survival(a, v, v.new_tensor(1.0))).sum(-1)
        return omitted / survival.clamp_min(1e-300)
