"""Load fitted Bayesian dynamic decision checkpoints."""

from __future__ import annotations

from pathlib import Path

import joblib
import torch

from uncertainty.task import make_geometry

from .belief import BeliefFilter
from .model import CategoricalModel

SCHEMA = "bayesian-dynamic-decision-node-choice-mlp-stop-v1"
PATH_CONFIDENCE_SCHEMA = "bayesian-dynamic-decision-path-confidence-v1"


def build_model_from_config(config: dict, geometry):
    if config["model"].get("kind") == "path_confidence":
        return build_path_confidence_model(config, geometry)
    belief = BeliefFilter(distances=geometry.distances, **config["model"]["belief"])
    return CategoricalModel(belief, gamma_lambda=config["training"]["gamma_lambda"])


def build_path_confidence_model(config: dict, geometry):
    from .adaptive_race import BoundedProbability
    from .belief import ForgettingBeliefFilter
    from .joint_race import ContrastBeliefFilter
    from .path_confidence import PathConfidenceModel

    options = config["model"]["belief"]
    joint = config["model"].get("joint_contrast")
    if joint is not None:
        belief = ContrastBeliefFilter(conditions=len(joint["datasets"]), distances=geometry.distances, **options)
    else:
        belief_type = ForgettingBeliefFilter if "memory_retention" in options else BeliefFilter
        belief = belief_type(distances=geometry.distances, **options)
    torch.nn.utils.parametrize.register_parametrization(
        belief, "q_near", BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1]))
    return PathConfidenceModel(belief, geometry.paths, **config["model"]["path_confidence"],
                               gamma_lambda=config["training"]["gamma_lambda"])


def load_fitted_model(path: str | Path, device: str | torch.device = "cpu"):
    """Return model, geometry and saved result from one joblib fit artifact."""
    result = joblib.load(Path(path))
    expected = (PATH_CONFIDENCE_SCHEMA if result["config"]["model"].get("kind") == "path_confidence" else SCHEMA)
    if result["schema_version"] != expected:
        raise ValueError(f"Expected {expected}: {path}")
    geometry = make_geometry(**result["config"]["task"])
    model = build_model_from_config(result["config"], geometry)
    model.load_state_dict({name: torch.from_numpy(value) for name, value in result["state_dict"].items()})
    model = model.to(device)
    model.eval()
    return model, geometry, result
