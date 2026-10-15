"""Load fitted Bayesian dynamic decision checkpoints."""

from __future__ import annotations

from pathlib import Path

import joblib
import torch

from uncertainty.task import make_geometry

from .belief import BeliefFilter
from .model import CategoricalModel
from .path_information import PathInformation


def build_model_from_config(config: dict, geometry):
    training = config["training"]
    model_config = config["model"]
    belief = BeliefFilter(distances=geometry.distances, **model_config["belief"])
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
        stop_input=model_config.get("stop_input", "state"),
        path_features=model_config.get("path_features", False),
        stop_mode=model_config.get("stop_mode", "independent"),
        stop_baseline=model_config.get("stop_baseline"),
        stop_smoothness=training.get("stop_smoothness", .01),
        choice_lambda=training["choice_lambda"],
        stop_lambda=training["stop_lambda"],
        stop_continue_weight=training.get("stop_continue_weight", 0.5),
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
