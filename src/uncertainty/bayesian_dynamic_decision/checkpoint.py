"""Load fitted Bayesian dynamic decision checkpoints."""

from __future__ import annotations

from pathlib import Path

import joblib
import torch

from uncertainty.task import make_geometry

from .belief import BeliefFilter
from .model import CategoricalModel

SCHEMA = "bayesian-dynamic-decision-time-belief-v1"


def build_model_from_config(config: dict, geometry):
    training = config["training"]
    model_config = config["model"]
    belief = BeliefFilter(distances=geometry.distances, **model_config["belief"])
    return CategoricalModel(
        belief,
        model_config["readout"],
        hidden_size=model_config.get("hidden_size", 16),
        geometry=geometry,
        stop_baseline=model_config["stop_baseline"],
        stop_smoothness=training["stop_smoothness"],
        gamma_lambda=training["gamma_lambda"],
        choice_readout=model_config.get("choice_readout", "shared"),
        decision_readouts=model_config.get("decision_readouts"),
    )


def load_fitted_model(path: str | Path, device: str | torch.device = "cpu"):
    """Return model, geometry and saved result from one joblib fit artifact."""
    result = joblib.load(Path(path))
    if result["schema_version"] != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}: {path}")
    geometry = make_geometry(**result["config"]["task"])
    model = build_model_from_config(result["config"], geometry)
    model.load_state_dict({name: torch.from_numpy(value) for name, value in result["state_dict"].items()})
    model = model.to(device)
    model.eval()
    return model, geometry, result
