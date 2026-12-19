"""Construct models and validate checkpoint schemas, without reading weights."""

from __future__ import annotations

from uncertainty.belief.observation import BeliefFilter
from uncertainty.models.baseline import CategoricalModel

SCHEMA = "bayesian-dynamic-decision-node-choice-mlp-stop-v1"


def build_model_from_config(config: dict, geometry):
    if config["model"].get("kind") not in (None, 'categorical'):
        raise ValueError(f"Unsupported model kind: {config['model']['kind']}")
    belief = BeliefFilter(distances=geometry.distances, **config["model"]["belief"])
    return CategoricalModel(belief, gamma_lambda=config["training"]["gamma_lambda"])
