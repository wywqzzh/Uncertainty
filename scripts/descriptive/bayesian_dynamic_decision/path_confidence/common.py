"""Frozen splits and inference views for the original-belief posterior model."""

from copy import deepcopy
import numpy as np
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import (
    build_model_from_config,
    load_fitted_model,
)
from scripts.descriptive.bayesian_dynamic_decision.common import evaluate_model
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import (
    METRICS,
    prepare_conditions,
)






def condition_snapshot(model, config, geometry, condition):
    single = deepcopy(config)
    single["model"].pop("joint_contrast")
    with torch.random.fork_rng(devices=[]):
        view = build_model_from_config(single, geometry).to(next(model.parameters()).device)
    state = dict(model.state_dict())
    state["belief.log_gamma"] = state["belief.log_gamma"][condition]
    view.load_state_dict(state)
    return view.eval()


def evaluate_conditions(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        view = condition_snapshot(model, config, data["geometry"], condition)
        metrics[dataset] = evaluate_model(
            view,
            tensors[dataset][subset],
            data["subsets"][subset],
            data["geometry"],
            config["training"]["batch_size"],
        )
    return dict(
        mean={key: float(np.mean([m[key] for m in metrics.values()])) for key in METRICS},
        conditions=metrics,
    )
