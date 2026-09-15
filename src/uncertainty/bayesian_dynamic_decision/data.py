"""One-time tensor conversion of validated task trials."""

from dataclasses import dataclass, fields

import torch

from uncertainty.task import TaskGeometry, TrialBatch


@dataclass
class TrialTensors:
    value_indices: torch.Tensor  # (B,14), categories 0..5
    fixations: torch.Tensor      # (B,T), nodes 1..14, padding -1
    lengths: torch.Tensor        # (B,)
    choices: torch.Tensor        # (B,), path indices 0..7

    @classmethod
    def from_trials(cls, trials: TrialBatch, geometry: TaskGeometry, value_levels):
        """Encode an already validated TrialBatch; preserve geometry path order."""
        values = torch.tensor(trials.node_values, dtype=torch.float64)
        levels = torch.as_tensor(value_levels, dtype=torch.float64)
        matches = values[..., None] == levels
        if not torch.all(matches.sum(-1) == 1):
            raise ValueError("Each node value must match one value level.")
        paths = torch.tensor(geometry.paths, dtype=torch.int64)
        chosen = torch.tensor(trials.chosen_paths, dtype=torch.int64)
        # Legal paths have already been checked by the task layer.
        matches_path = (chosen[:, None] == paths).all(-1)
        return cls(matches.to(torch.int64).argmax(-1),
                   torch.tensor(trials.fixations, dtype=torch.int64),
                   torch.tensor(trials.lengths, dtype=torch.int64),
                   matches_path.to(torch.int64).argmax(-1))

    def to(self, device):
        return TrialTensors(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def select(self, index):
        return TrialTensors(**{f.name: getattr(self, f.name)[index] for f in fields(self)})
