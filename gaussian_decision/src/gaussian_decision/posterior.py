"""Differentiable Genz integration of correlated Gaussian winner probabilities.

Fixed Sobol points integrate truncated conditional normals, not hard argmax samples.
Probability normalization is accompanied by an unnormalized mass diagnostic.
"""

import math
import torch
from torch import nn


def inverse_log_cdf(logp):
    """Stable normal inverse CDF including very small lower-tail probabilities."""
    ordinary = torch.special.ndtri(logp.clamp(min=-700., max=-1e-15).exp())
    if not torch.any(logp < -700.):
        return ordinary
    tail_logp = logp.clamp(max=-32.)
    z = -torch.sqrt(-2.*tail_logp)
    for _ in range(5):
        logcdf = torch.special.log_ndtr(z)
        slope = (-.5*z.square()-.5*math.log(2.*math.pi)-logcdf).exp()
        z = z-(logcdf-tail_logp)/slope
    return torch.where(logp < -700., z, ordinary)


class WinnerProbability(nn.Module):
    def __init__(self, points=256, chunk_size=256):
        super().__init__()
        if points < 8 or points & (points-1):
            raise ValueError('Integration points must be a power of two, at least 8.')
        # Independent numerical RNG: identical across model initializations.
        sobol = torch.quasirandom.SobolEngine(6, scramble=True, seed=1729)
        self.register_buffer('points', sobol.draw(points, dtype=torch.float64).clamp(1e-12, 1.-1e-12))
        differences = torch.zeros((8, 7, 8), dtype=torch.float64)
        for p in range(8):
            others = [q for q in range(8) if q != p]
            differences[p, :, p] = 1.
            differences[p, torch.arange(7), others] = -1.
        self.register_buffer('differences', differences)
        self.chunk_size = chunk_size

    def _integrate(self, mean, covariance):
        delta = torch.einsum('pij,bj->bpi', self.differences, mean)
        cov = torch.einsum('pij,bjk,plk->bpil', self.differences, covariance, self.differences)
        # Hardest marginal constraints first: reduces rare-event integration error.
        order = (delta/cov.diagonal(dim1=-2, dim2=-1).sqrt()).argsort(dim=-1, stable=True)
        delta = delta.gather(-1, order)
        cov = cov.gather(-2, order[..., :, None].expand_as(cov))
        cov = cov.gather(-1, order[..., None, :].expand_as(cov))
        # Positive node variances imply positive definite path difference covariance.
        chol = torch.linalg.cholesky(cov)
        shape = (*delta.shape[:2], self.points.shape[0])
        log_weight = delta.new_zeros(shape)
        zs = []
        for i in range(7):
            contribution = 0. if i == 0 else (chol[:, :, i, :i, None]*torch.stack(zs, -2)).sum(-2)
            upper = (delta[:, :, i, None]-contribution)/chol[:, :, i, i, None]
            log_e = torch.special.log_ndtr(upper)
            log_weight = log_weight+log_e
            if i < 6:
                zs.append(inverse_log_cdf(log_e+self.points[:, i].log()))
        return torch.logsumexp(log_weight, -1)-math.log(self.points.shape[0])

    def forward(self, mean, covariance):
        original = mean.shape[:-1]
        mean, covariance = mean.reshape(-1, 8), covariance.reshape(-1, 8, 8)
        pieces = [self._integrate(mean[i:i+self.chunk_size], covariance[i:i+self.chunk_size])
                  for i in range(0, len(mean), self.chunk_size)]
        raw_logq = torch.cat(pieces).reshape(*original, 8)
        log_mass = torch.logsumexp(raw_logq, -1)
        return raw_logq-log_mass[..., None], log_mass
