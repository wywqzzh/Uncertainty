"""Load fitted Bayesian dynamic decision checkpoints."""

from __future__ import annotations

from pathlib import Path

import joblib
import torch

from uncertainty.task import make_geometry

from .belief import BeliefFilter
from .model import CategoricalModel

SCHEMA = "bayesian-dynamic-decision-node-choice-mlp-stop-v1"
# Keep the selected checkpoint schema and state keys unchanged.
UNIFIED_MEAN_ENTROPY_SCHEMA = "bayesian-dynamic-decision-mean-entropy-confirmation-v1"
UNIFIED_REVEALED_SCHEMA = "bayesian-dynamic-decision-revealed-confirmation-v1"
POSTERIOR_CONFIRMATION_SCHEMA = "bayesian-dynamic-decision-posterior-confirmation-v1"


def path_confidence_schema(config):
    mechanism = config['model']['path_confidence']['mechanism']
    if mechanism != 'posterior_confirmation':
        raise ValueError(f'Unsupported posterior mechanism: {mechanism}')
    return POSTERIOR_CONFIRMATION_SCHEMA


def unified_schema(config):
    if config['model']['unified_path'].get('use_acceptance', True):
        raise ValueError('Only mean-entropy choice without acceptance is retained.')
    return UNIFIED_REVEALED_SCHEMA if 'revealed_observation' in config['model'] else UNIFIED_MEAN_ENTROPY_SCHEMA


def build_model_from_config(config: dict, geometry):
    if config["model"].get("kind") == "path_confidence":
        return build_path_confidence(config, geometry)
    if config["model"].get("kind") == "unified_path":
        return build_unified_path(config, geometry)
    if config["model"].get("kind") not in (None, 'categorical'):
        raise ValueError(f"Unsupported model kind: {config['model']['kind']}")
    belief = BeliefFilter(distances=geometry.distances, **config["model"]["belief"])
    return CategoricalModel(belief, gamma_lambda=config["training"]["gamma_lambda"])


def build_unified_path(config: dict, geometry):
    from .adaptive_race import BoundedProbability
    from .belief import ForgettingBeliefFilter
    from .joint_race import ContrastBeliefFilter, RevealedBeliefFilter
    from .unified_path import UnifiedPathModel

    options = config['model']['belief']
    joint = config['model'].get('joint_contrast')
    revealed = config['model'].get('revealed_observation')
    if revealed is not None:
        belief = RevealedBeliefFilter(conditions=None if joint is None else len(joint['datasets']),
                                     distances=geometry.distances, **revealed, **options)
        torch.nn.utils.parametrize.register_parametrization(
            belief, 'peripheral_strength', BoundedProbability(
                belief.log_gamma.detach().new_tensor(0.), belief.log_gamma.detach().new_tensor(1.)))
    elif joint is not None:
        belief = ContrastBeliefFilter(conditions=len(joint['datasets']), distances=geometry.distances, **options)
    else:
        belief = ForgettingBeliefFilter(distances=geometry.distances, **options)
    torch.nn.utils.parametrize.register_parametrization(
        belief, 'q_near', BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1]))
    decision = dict(config['model']['unified_path'])
    unified_schema(config)
    decision.pop('use_acceptance')
    return UnifiedPathModel(belief, geometry.paths, **decision,
                            gamma_lambda=config['training']['gamma_lambda'])


def load_fitted_model(path: str | Path, device: str | torch.device = "cpu"):
    """Return model, geometry and saved result from one joblib fit artifact."""
    result = joblib.load(Path(path))
    expected = SCHEMA
    if result["config"]["model"].get("kind") == "path_confidence":
        expected = path_confidence_schema(result['config'])
    if result['config']['model'].get('kind') == 'unified_path':
        expected = unified_schema(result['config'])
    if result["schema_version"] != expected:
        raise ValueError(f"Expected {expected}: {path}")
    geometry = make_geometry(**result["config"]["task"])
    model = build_model_from_config(result["config"], geometry)
    model.load_state_dict({name: torch.from_numpy(value) for name, value in result["state_dict"].items()})
    model = model.to(device)
    model.eval()
    return model, geometry, result


def build_path_confidence(config, geometry):
    from .adaptive_race import BoundedProbability
    from .belief import ForgettingBeliefFilter
    from .joint_race import ContrastBeliefFilter
    from .path_confidence import PosteriorConfirmationModel

    options = config["model"]["belief"]
    joint = config["model"].get("joint_contrast")
    if joint is None:
        belief = ForgettingBeliefFilter(distances=geometry.distances, **options)
    else:
        belief = ContrastBeliefFilter(
            conditions=len(joint["datasets"]), distances=geometry.distances, **options
        )
    torch.nn.utils.parametrize.register_parametrization(
        belief, "q_near", BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1])
    )
    decision = dict(config["model"]["path_confidence"])
    mechanism = decision.pop("mechanism")
    if mechanism != "posterior_confirmation":
        raise ValueError(f"Unsupported posterior mechanism: {mechanism}")
    return PosteriorConfirmationModel(
        belief, geometry.paths, **decision,
        gamma_lambda=config["training"]["gamma_lambda"],
    )
