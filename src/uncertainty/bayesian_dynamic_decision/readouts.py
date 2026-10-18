"""Decision readouts of node belief statistics and previous fixation position."""

import torch
from torch import nn


class DecisionReadout(nn.Module):
    """Produce logits from 28 node statistics, optionally followed by 15 positions."""

    def __init__(self, input_size, output_size, kind="linear", hidden_size=16,
                 activation="tanh", bias=True, rank=4):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.kind = kind
        activations = {"tanh": nn.Tanh, "silu": nn.SiLU}
        if activation not in activations:
            raise ValueError("activation must be 'tanh' or 'silu'.")

        if kind == "linear":
            self.output = nn.Linear(input_size, output_size, bias=bias, dtype=torch.float64)
        elif kind in ("mlp", "residual"):
            self.hidden = nn.Linear(input_size, hidden_size, dtype=torch.float64)
            self.activation = activations[activation]()
            self.output = nn.Linear(hidden_size, output_size, bias=bias if kind == "mlp" else False,
                                    dtype=torch.float64)
            if kind == "residual":
                self.linear = nn.Linear(input_size, output_size, bias=bias, dtype=torch.float64)
                nn.init.zeros_(self.output.weight)
        elif kind == "separate_position":
            if input_size != 43:
                raise ValueError("separate_position requires 43 input features.")
            self.hidden = nn.Linear(28, hidden_size, dtype=torch.float64)
            self.activation = activations[activation]()
            self.output = nn.Linear(hidden_size, output_size, bias=bias, dtype=torch.float64)
            self.position = nn.Linear(15, output_size, bias=False, dtype=torch.float64)
        elif kind == "position_interaction":
            if input_size != 43:
                raise ValueError("position_interaction requires 43 input features.")
            self.linear = nn.Linear(43, output_size, bias=bias, dtype=torch.float64)
            self.belief_factor = nn.Linear(28, rank, bias=False, dtype=torch.float64)
            self.position_factor = nn.Linear(15, rank, bias=False, dtype=torch.float64)
            self.output = nn.Linear(rank, output_size, bias=False, dtype=torch.float64)
            nn.init.zeros_(self.output.weight)
        elif kind == "quadratic":
            if input_size not in (28, 43):
                raise ValueError("quadratic requires 28 or 43 input features.")
            self.output = nn.Linear(70 + input_size - 28, output_size, bias=bias, dtype=torch.float64)
        elif kind in ("separate_value_uncertainty", "uncertainty_gate"):
            if input_size != 28:
                raise ValueError(f"{kind} requires 28 input features.")
            if kind == "separate_value_uncertainty" and hidden_size % 2:
                raise ValueError("separate_value_uncertainty requires an even hidden_size.")
            branch_size = hidden_size // 2 if kind == "separate_value_uncertainty" else hidden_size
            self.value = nn.Linear(14, branch_size, dtype=torch.float64)
            self.uncertainty = nn.Linear(14, branch_size, dtype=torch.float64)
            self.activation = nn.Tanh()
            self.output = nn.Linear(hidden_size, output_size, bias=bias, dtype=torch.float64)
        else:
            raise ValueError(f"Unknown decision readout kind: {kind}")

        if output_size == 8:
            for name in ("output", "linear", "position"):
                layer = getattr(self, name, None)
                if layer is not None:
                    nn.init.zeros_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(self, features):
        if self.kind == "linear":
            return self.output(features)
        if self.kind in ("mlp", "residual"):
            logits = self.output(self.activation(self.hidden(features)))
            return logits + self.linear(features) if self.kind == "residual" else logits
        if self.kind == "separate_position":
            return (self.output(self.activation(self.hidden(features[..., :28])))
                    + self.position(features[..., 28:]))
        if self.kind == "position_interaction":
            interaction = self.belief_factor(features[..., :28]) * self.position_factor(features[..., 28:])
            return self.linear(features) + self.output(interaction)
        if self.kind == "quadratic":
            means, entropy = features[..., :14], features[..., 14:28]
            scaled_means = means / 6.
            basis = torch.stack((means, entropy, scaled_means.square(), entropy.square(),
                                 scaled_means * entropy), dim=-1).flatten(-2)
            return self.output(torch.cat((basis, features[..., 28:]), dim=-1))
        values = self.activation(self.value(features[..., :14]))
        uncertainty = self.uncertainty(features[..., 14:28])
        if self.kind == "separate_value_uncertainty":
            hidden = torch.cat((values, self.activation(uncertainty)), dim=-1)
        else:
            hidden = values * uncertainty.sigmoid()
        return self.output(hidden)
