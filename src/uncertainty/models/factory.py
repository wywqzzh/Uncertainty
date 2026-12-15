"""Construct models and validate checkpoint schemas, without reading weights."""

from __future__ import annotations

import torch

from uncertainty.belief.observation import BeliefFilter
from uncertainty.models.baseline import CategoricalModel

SCHEMA = "bayesian-dynamic-decision-node-choice-mlp-stop-v1"
# Keep the selected checkpoint schema and state keys unchanged.
POSTERIOR_TWO_CONFIRMATION_SCHEMA = "bayesian-dynamic-decision-posterior-two-confirmation-stop-v1"
STANDARD_CHOICE_CONFIRMATION_SCHEMA = (
    "bayesian-dynamic-decision-normalized-standard-choice-confirmation-stop-v1"
)


def choice_observation_schema(config):
    kind = config['model']['kind']
    options = config['model'][kind]
    if options.get('normalize_values') is not True or options.get('stop_confirmation') is None:
        raise ValueError('Only normalized choice with confirmation STOP is retained.')
    if config['model'].get('observation_mode') != 'standard':
        raise ValueError('Only the standard observation kernel is retained for normalized choice.')
    if config['model']['joint_contrast'].get('condition_observation', False):
        raise ValueError('Condition-specific q_near/a_far fits have been removed.')
    if len(config['model']['joint_contrast']['datasets']) > 4:
        raise ValueError('Choice confirmation supports mask or No mask fits, not five-condition fits.')
    return STANDARD_CHOICE_CONFIRMATION_SCHEMA


def node_choice_schema(config):
    options = config['model']['node_path_choice']
    if options.get('weight_scope', 'depth') not in ('depth', 'node'):
        raise ValueError('Unsupported node choice readout configuration.')
    return choice_observation_schema(config)


def path_confidence_schema(config):
    mechanism = config['model']['path_confidence']['mechanism']
    if mechanism != 'posterior_confirmation':
        raise ValueError(f'Unsupported posterior mechanism: {mechanism}')
    if config['model']['path_confidence'].get('include_confidence') is not False:
        raise ValueError('Only posterior choice with two-certainty STOP is retained.')
    joint = config['model'].get('joint_contrast')
    if joint and len(joint['datasets']) > 4:
        raise ValueError('Posterior supports mask or No mask fits, not five-condition fits.')
    return POSTERIOR_TWO_CONFIRMATION_SCHEMA


def build_model_from_config(config: dict, geometry):
    if config["model"].get("kind") in ("node_path_choice", "path_entropy_choice"):
        return build_choice_confirmation(config, geometry)
    if config["model"].get("kind") == "path_confidence":
        return build_path_confidence(config, geometry)
    if config["model"].get("kind") not in (None, 'categorical'):
        raise ValueError(f"Unsupported model kind: {config['model']['kind']}")
    belief = BeliefFilter(distances=geometry.distances, **config["model"]["belief"])
    return CategoricalModel(belief, gamma_lambda=config["training"]["gamma_lambda"])


def build_choice_confirmation(config, geometry):
    from uncertainty.belief.observation import BoundedProbability, ContrastBeliefFilter
    from uncertainty.models.node_choice import NodePathChoiceModel
    from uncertainty.models.path_choice import PathEntropyChoiceModel

    if config['training']['gamma_lambda'] != 0.0:
        raise ValueError('The choice observation experiment has no gamma regularization.')
    conditions = len(config['model']['joint_contrast']['datasets'])
    belief = ContrastBeliefFilter(
        conditions=conditions, distances=geometry.distances, **config['model']['belief']
    )
    torch.nn.utils.parametrize.register_parametrization(
        belief, 'q_near', BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1])
    )
    kind = config['model']['kind']
    choice_observation_schema(config)
    model_class = NodePathChoiceModel if kind == 'node_path_choice' else PathEntropyChoiceModel
    options = dict(config['model'][kind])
    options.pop('normalize_values')  # Saved scale marker; no alternate readout is retained.
    return model_class(belief, geometry.paths, **options)


def build_path_confidence(config, geometry):
    from uncertainty.belief.observation import (
        BoundedProbability,
        ContrastBeliefFilter,
        ForgettingBeliefFilter,
    )
    from uncertainty.models.posterior import PosteriorConfirmationModel

    path_confidence_schema(config)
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
    decision.pop("include_confidence")  # Retained checkpoint marker; no alternate STOP branch.
    mechanism = decision.pop("mechanism")
    if mechanism != "posterior_confirmation":
        raise ValueError(f"Unsupported posterior mechanism: {mechanism}")
    return PosteriorConfirmationModel(
        belief,
        geometry.paths,
        **decision,
        gamma_lambda=config["training"]["gamma_lambda"],
    )
