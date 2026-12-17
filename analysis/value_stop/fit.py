"""Full expected-update depth model with a condition-specific best-value STOP term."""

import argparse
from pathlib import Path

import torch
from torch import nn

from uncertainty.belief.statistics import path_value
from uncertainty.data.datasets import prepare_conditions
from uncertainty.experiments.artifacts import state_copy
from uncertainty.experiments.paired import initialize
from uncertainty.experiments.registry import GROUPS, MONKEYS, SEED
from uncertainty.models.bayesian import PairedUpdateModel
from uncertainty.task import make_geometry
from uncertainty.training.paired import fit_dataset

ROOT = Path(__file__).resolve().parents[2] / "exploration" / "value_stop"
SCHEMA = "best-expected-value-stop-v1"


class ValueStop(PairedUpdateModel):
    def __init__(self, config):
        super().__init__(config, make_geometry(**config["task"]))
        self.value_weight = nn.Parameter(torch.zeros_like(self.stop_bias))

    def best_value(self, b):
        means = (b * self.belief.value_levels).sum(-1)
        return path_value((means @ self.membership.T).amax(-1))

    def readout(self, b, previous, t, condition, last=None):
        fix, stop, choice = super().readout(b, previous, t, condition, last)
        extra = self.value_weight[condition] * self.best_value(b)
        stop = torch.stack((stop[..., 0], stop[..., 1] + extra), -1).log_softmax(-1)
        return fix, stop, choice

    @torch.no_grad()
    def project(self):
        super().project()
        self.value_weight.clamp_(min=0)

    @torch.no_grad()
    def settings(self):
        return dict(super().settings(), value_weight=self.value_weight.tolist())


def initialize_value(*args, **kwargs):
    base, rec = initialize(*args, **kwargs)
    rec["config"]["model"]["stop_value"] = "max_expected_path_normalized_nonnegative"
    model = ValueStop(rec["config"])
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    if missing != ["value_weight"] or unexpected:
        raise ValueError((missing, unexpected))
    rec.update(
        schema_version=SCHEMA,
        initial=model.settings(),
        initial_state_dict=state_copy(model),
        parameter_count=sum(p.numel() for p in model.parameters()),
    )
    return model, rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("monkey", choices=MONKEYS)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.set_defaults(
        method="expected",
        seed=SEED,
        choice="depth",
        unit_weights=True,
        device="cuda",
        eager=False,
        reference_kernels=False,
        epochs=1000,
    )
    args = parser.parse_args()
    fit_dataset(
        args,
        ROOT / "fits" / f"{args.monkey}_{args.group}",
        prepare_conditions,
        initializer=initialize_value,
    )
