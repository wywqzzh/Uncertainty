"""One causal GRU and three readouts for fixation, stopping, and path choice."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import encode_inputs


class GRUDecisionModel(nn.Module):
    def __init__(self, *, condition_count=5, hidden_size=256, num_layers=2,
                 head_size=128, dropout=.1):
        super().__init__()
        self.condition_count = condition_count
        self.gru = nn.GRU(84 + 15 + condition_count, hidden_size,
                          num_layers=num_layers, dropout=dropout if num_layers > 1 else 0.,
                          batch_first=True)
        self.fixation_head = self._head(hidden_size, head_size, 14)
        self.stop_head = self._head(hidden_size, head_size, 2)
        self.choice_head = self._head(hidden_size, head_size, 8)

    @staticmethod
    def _head(hidden_size, head_size, outputs):
        return nn.Sequential(nn.Linear(hidden_size, head_size), nn.GELU(),
                             nn.Linear(head_size, outputs))

    def _inputs(self, value_indices, previous, conditions):
        inputs = encode_inputs(value_indices, previous, conditions, self.condition_count)
        return inputs.to(self.gru.weight_ih_l0.dtype)

    def forward(self, value_indices, fixations, lengths, conditions):
        """State t sees f_1..f_t and predicts f_(t+1); initial position is center."""
        count, steps = fixations.shape
        active = torch.arange(steps + 1, device=fixations.device)[None] <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((count, 1)), fixations), dim=1)
        previous = previous.masked_fill(~active, 0)
        hidden, _ = self.gru(self._inputs(value_indices, previous, conditions))
        fixation = self.fixation_head(hidden[:, :-1])
        stop = self.stop_head(hidden)
        terminal = hidden[torch.arange(count, device=lengths.device), lengths]
        choice = self.choice_head(terminal)
        fixation_active = torch.arange(steps, device=lengths.device)[None] < lengths[:, None]
        return (fixation.masked_fill(~fixation_active[..., None], 0.),
                stop.masked_fill(~active[..., None], 0.), choice)

    def step(self, value_indices, previous, conditions, hidden=None):
        """One closed-loop decision. Carry hidden only within the same trial."""
        output, hidden = self.gru(self._inputs(value_indices, previous[:, None], conditions), hidden)
        state = output[:, 0]
        return self.fixation_head(state), self.stop_head(state), self.choice_head(state), hidden

    def loss_parts(self, logits, batch, train_mean_lengths):
        """Equal condition weights; full stopping-time likelihood, no class weighting."""
        fixation, stop, choice = logits
        states = torch.arange(stop.shape[1], device=stop.device)[None]
        continuing = states < batch.lengths[:, None]
        terminal = states == batch.lengths[:, None]
        active_fixation = continuing[:, :-1]
        targets = batch.fixations.masked_fill(~active_fixation, 1) - 1
        fixation_nll = -fixation.log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
        fixation_nll = (fixation_nll * active_fixation).sum(-1)
        log_stop = stop.log_softmax(-1)
        stop_nll = -(log_stop[..., 0] * continuing + log_stop[..., 1] * terminal).sum(-1)
        choice_nll = F.cross_entropy(choice, batch.choices, reduction="none")
        means = torch.as_tensor(train_mean_lengths, device=stop.device, dtype=stop.dtype)
        condition_losses = []
        for condition in batch.conditions.unique():
            selected = batch.conditions == condition
            # A condition containing no fixations has an exactly zero fixation loss.
            condition_losses.append(torch.stack((
                fixation_nll[selected].mean() / means[condition].clamp_min(1e-12),
                stop_nll[selected].mean(), choice_nll[selected].mean())))
        parts = torch.stack(condition_losses).mean(0)
        return dict(zip(("fixation", "stop", "choice"), parts))

    def loss(self, logits, batch, train_mean_lengths):
        return sum(self.loss_parts(logits, batch, train_mean_lengths).values())
