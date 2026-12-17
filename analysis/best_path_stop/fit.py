"""Train the best-path value and entropy STOP variant on TRAIN and VALIDATION."""

import argparse
from pathlib import Path

import torch
from torch import nn

from uncertainty.belief.statistics import entropy, node_value, path_value
from uncertainty.data.datasets import prepare_conditions
from uncertainty.experiments.artifacts import state_copy
from uncertainty.experiments.paired import initialize
from uncertainty.experiments.registry import GROUPS, MONKEYS, SEED
from uncertainty.models.bayesian import PairedUpdateModel
from uncertainty.task import make_geometry
from uncertainty.training.paired import fit_dataset

ROOT = Path(__file__).resolve().parents[2] / "exploration" / "best_path_stop"
SCHEMA = "best-path-entropy-value-stop-v1"


def best_signals(means, hp):
    """Use the entropy of the reward distribution of the highest-mean path."""
    best = means.amax(-1, keepdim=True)
    tied = (means - best).abs() <= 1e-10
    best_h = (hp * tied).sum(-1) / tied.sum(-1)
    return path_value(best.squeeze(-1)), best_h


class BestPathStop(PairedUpdateModel):
    def __init__(self, config):
        # Keep identical random draws for the two initial entropy coefficients.
        cfg = config["model"]
        initial = dict(cfg["initial"])
        initial["policy_confirmation_weight"] = initial.pop("best_path_entropy_weight")
        super().__init__(
            {**config, "model": dict(cfg, initial=initial)}, make_geometry(**config["task"])
        )
        self.value_weight = nn.Parameter(torch.zeros_like(self.stop_bias))

    def stop_log_probs(self, means, hp, t, condition):
        value, best_h = best_signals(means, hp)
        best_weight, path_weight = self.log_certainty[condition].exp().unbind()
        score = (
            self.stop_bias[condition]
            + self.count_weight[condition] * t[:, None]
            + path_weight * (0.5 - hp.amin(-1))
            + best_weight * (0.5 - best_h)
            + self.value_weight[condition] * value
        )
        return torch.stack((torch.zeros_like(score), score), -1).log_softmax(-1)

    def readout(self, b, previous, t, condition, last=None):
        mu, h = self.belief.statistics(b)
        x = torch.cat((node_value(mu), h), -1)
        fix = self.fixation_log_probs(x, previous, last, t)
        if self.fast_cuda:
            from uncertainty.kernels.path import PathPMF

            pmf = PathPMF.apply(b, self.path.path_nodes)
        else:
            pmf = self.path.reward_distributions(b)
        hp = entropy(pmf)
        stop = self.stop_log_probs(mu @ self.membership.T, hp, t, condition)
        return fix, stop, self.choice_log_probs(x, h, pmf, hp)

    @torch.no_grad()
    def project(self):
        super().project()
        self.value_weight.clamp_(min=0)

    @torch.no_grad()
    def settings(self):
        settings = super().settings()
        settings["best_path_entropy_weight"] = settings.pop("policy_confirmation_weight")
        settings["value_weight"] = self.value_weight.tolist()
        return settings


def initialize_best_path(*args, **kwargs):
    base, rec = initialize(*args, **kwargs)
    cfg = rec["config"]["model"]
    cfg["stop"] = "best_path_value_entropy_and_max_path_certainty"
    init = cfg["initial"]
    init["best_path_entropy_weight"] = init.pop("policy_confirmation_weight")
    model = BestPathStop(rec["config"])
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
        initializer=initialize_best_path,
    )
