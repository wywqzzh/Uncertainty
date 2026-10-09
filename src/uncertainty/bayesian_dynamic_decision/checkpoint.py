"""Load fitted Bayesian dynamic decision checkpoints."""

from __future__ import annotations

from pathlib import Path

import joblib
import torch

from uncertainty.task import make_geometry

from .belief import BeliefFilter
from .history import HistoryCommitmentModel
from .memory import PosteriorCommitmentModel, RecurrentCommitmentModel
from .model import CategoricalModel, JointCommitmentModel
from .path_information import PathInformation
from .planning import ObservationValueModel
from .utility import PathUtilityModel


def build_model_from_config(config: dict, geometry):
    training = config["training"]
    model_config = config["model"]
    belief = BeliefFilter(distances=geometry.distances, **model_config["belief"])
    if model_config.get("kind") == "posterior_commitment":
        return PosteriorCommitmentModel(belief, geometry.paths, gamma_lambda=training["gamma_lambda"])
    if model_config.get("kind") == "recurrent_commitment":
        return RecurrentCommitmentModel(belief, geometry.paths,
                                       plan_attention=model_config.get("plan_attention", False),
                                       residual=model_config.get("residual", False),
                                       independent_stop=model_config.get("independent_stop", False),
                                       gamma_lambda=training["gamma_lambda"])
    if model_config.get("kind") == "path_utility":
        return PathUtilityModel(belief, geometry, attention=model_config.get("attention", False),
                                gamma_lambda=training["gamma_lambda"])
    if model_config.get("kind") == "observation_value":
        return ObservationValueModel(belief, geometry, horizon=model_config["horizon"],
                                     fixation_mlp=model_config["fixation_mlp"],
                                     gamma_lambda=training["gamma_lambda"])
    if model_config.get("kind") == "history_commitment":
        return HistoryCommitmentModel(
            belief, geometry.paths, leaky=model_config["leaky"],
            adaptive=model_config.get("adaptive", False),
            exclude_repeats=model_config.get("exclude_repeats", False),
            hidden_size=model_config.get("hidden_size", 16),
            gamma_lambda=training["gamma_lambda"],
        )
    if model_config.get("kind") == "joint_commitment":
        return JointCommitmentModel(
            belief, geometry.paths, model_config["threshold"], model_config["mode"],
            hidden_size=model_config.get("hidden_size", 16),
            gamma_lambda=training["gamma_lambda"],
            trainable_threshold=model_config.get("trainable_threshold", False),
            include_acceptability=model_config.get("include_acceptability", True),
            acceptance_temperature=model_config.get("acceptance_temperature", 1.),
        )
    path_information = None
    if "path_information" in model_config:
        path_information = PathInformation(geometry.paths, model_config["belief"]["value_levels"],
                                           **model_config["path_information"])
    return CategoricalModel(
        belief,
        model_config["readout"],
        hidden_size=model_config.get("hidden_size", 16),
        geometry=geometry,
        path_information=path_information,
        choice_lambda=training["choice_lambda"],
        stop_lambda=training["stop_lambda"],
        terminal_lambda=training.get("terminal_lambda", 0.0),
        accuracy_lambda=training["accuracy_lambda"],
        accuracy_tau=training["accuracy_tau"],
        gamma_lambda=training["gamma_lambda"],
    )


def load_fitted_model(path: str | Path, device: str | torch.device = "cpu"):
    """Return model, geometry and saved result from one joblib fit artifact."""
    result = joblib.load(Path(path))
    geometry = make_geometry(**result["config"]["task"])
    model = build_model_from_config(result["config"], geometry)
    model.load_state_dict({name: torch.from_numpy(value) for name, value in result["state_dict"].items()})
    model = model.to(device)
    model.eval()
    return model, geometry, result
