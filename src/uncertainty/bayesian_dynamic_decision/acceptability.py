"""Exact path reward probabilities from factorized node beliefs."""

import torch
from torch import nn
from torch.nn import functional as F


class PathAcceptability(nn.Module):
    def __init__(self, paths, value_levels, threshold: int, *, trainable: bool = False,
                 temperature: float = 1.):
        super().__init__()
        self.threshold = int(threshold)
        self.trainable = trainable
        self.temperature = temperature
        self.register_buffer("paths", torch.as_tensor(paths.copy(), dtype=torch.long) - 1)
        levels = torch.as_tensor(value_levels, dtype=torch.long)
        totals = levels[:, None, None] + levels[None, :, None] + levels[None, None, :]
        if trainable:
            position = (float(threshold) - 4.) / 14.
            self.raw_threshold = nn.Parameter(torch.logit(torch.tensor(position, dtype=torch.float64)))
            self.register_buffer("rewards", torch.arange(3., 19., dtype=torch.float64))
        else:
            self.register_buffer("accepted", (totals >= threshold).to(torch.float64))
        self.register_buffer("reward_masks", F.one_hot(totals - 3, num_classes=16).to(torch.float64))

    @property
    def threshold_value(self):
        if self.trainable:
            return 4. + 14. * torch.sigmoid(self.raw_threshold)
        return self.threshold

    def _nodes(self, beliefs):
        selected = beliefs[..., self.paths, :]
        return selected[..., 0, :], selected[..., 1, :], selected[..., 2, :]

    def distribution(self, beliefs):
        """Return path reward distributions over totals 3..18."""
        first, second, third = self._nodes(beliefs)
        return torch.einsum("...pa,...pb,...pc,abcr->...pr",
                            first, second, third, self.reward_masks)

    def forward(self, beliefs):
        if self.trainable:
            acceptance = torch.sigmoid((self.rewards - self.threshold_value) / self.temperature)
            return 2. * (self.distribution(beliefs) * acceptance).sum(-1) - 1.
        first, second, third = self._nodes(beliefs)
        accepted = torch.einsum("...pa,...pb,...pc,abc->...p",
                                first, second, third, self.accepted)
        return 2. * accepted - 1.
