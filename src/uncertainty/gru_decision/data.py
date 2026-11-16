"""Tensor conversion and causal input encoding for the GRU agent."""

from dataclasses import dataclass, fields

import torch
from torch.nn import functional as F


@dataclass
class TrialTensors:
    value_indices: torch.Tensor  # (B, 14), reward categories 0..5
    fixations: torch.Tensor      # (B, T), node IDs 1..14, padding -1
    lengths: torch.Tensor       # (B,), used only for masking and terminal targets
    choices: torch.Tensor       # (B,), path IDs 0..7
    conditions: torch.Tensor    # (B,), reference and four contrasts

    @classmethod
    def from_trials(cls, trials, geometry, condition):
        values = torch.tensor(trials.node_values, dtype=torch.float64)
        levels = torch.arange(1, 7, dtype=values.dtype)
        matches = values[..., None] == levels
        if not torch.all(matches.sum(-1) == 1):
            raise ValueError("Node rewards must be one of 1, 2, 3, 4, 5, 6.")
        paths = torch.tensor(geometry.paths, dtype=torch.long)
        chosen = torch.tensor(trials.chosen_paths, dtype=torch.long)
        choices = (chosen[:, None] == paths).all(-1).long().argmax(-1)
        return cls(matches.long().argmax(-1),
                   torch.tensor(trials.fixations, dtype=torch.long),
                   torch.tensor(trials.lengths, dtype=torch.long), choices,
                   torch.full((trials.trial_count,), condition, dtype=torch.long))

    def to(self, device):
        return TrialTensors(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def select(self, index):
        return TrialTensors(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @classmethod
    def concatenate(cls, batches):
        width = max(batch.fixations.shape[1] for batch in batches)
        fixations = torch.cat([
            F.pad(batch.fixations, (0, width - batch.fixations.shape[1]), value=-1)
            for batch in batches
        ])
        return cls(torch.cat([b.value_indices for b in batches]), fixations,
                   torch.cat([b.lengths for b in batches]),
                   torch.cat([b.choices for b in batches]),
                   torch.cat([b.conditions for b in batches]))


def encode_inputs(value_indices, previous, conditions, condition_count):
    """Actual reward categories + current position + condition; no outcome inputs."""
    rewards = F.one_hot(value_indices, 6).flatten(1)
    context = F.one_hot(conditions, condition_count)
    steps = previous.shape[1]
    return torch.cat((rewards[:, None].expand(-1, steps, -1),
                      F.one_hot(previous, 15),
                      context[:, None].expand(-1, steps, -1)), dim=-1)
