"""Condition views and parameter snapshots for the joint F8-8 model."""

import torch
from uncertainty.bayesian_dynamic_decision.belief import BeliefFilter, ForgettingBeliefFilter
from uncertainty.bayesian_dynamic_decision.adaptive_race import AdaptiveBoundaryRace, BoundedProbability

def build_model(config, geometry):
    variant = config['model']['race_variant']
    if variant not in ('F8-8', 'F8-8-forgetting'):
        raise ValueError('Only the retained F8-8 and its belief-forgetting experiment are supported.')
    settings = config['model']['adaptive_race']
    belief_class = ForgettingBeliefFilter if variant == 'F8-8-forgetting' else BeliefFilter
    belief = belief_class(distances=geometry.distances, **config['model']['belief'])
    torch.nn.utils.parametrize.register_parametrization(belief, 'q_near',
        BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1]))
    return AdaptiveBoundaryRace(belief, geometry.paths, grid_size=settings['grid_size'],
        max_distance=settings['max_distance'], quadrature_order=settings['quadrature_order'],
        gamma_lambda=config['training']['gamma_lambda'])



def state_copy(model):
    return {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}



def restore_best(model, source):
    """Load fitted parameters while retaining the requested numerical solver."""
    state = model.state_dict()
    device = next(model.parameters()).device
    state.update({key: torch.from_numpy(value).to(device)
                  for key, value in source['state_dict'].items() if not key.startswith('race.')})
    model.load_state_dict(state)

