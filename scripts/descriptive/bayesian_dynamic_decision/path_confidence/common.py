"""Frozen splits and inference views for the original-belief posterior model."""

from copy import deepcopy
import numpy as np
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import (
    path_confidence_schema,
    build_model_from_config,
    load_fitted_model,
)
from scripts.descriptive.bayesian_dynamic_decision.common import ROOT, evaluate_model
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import (
    GROUPS,
    METRICS,
    checkpoint_path,
    prepare_conditions,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import (
    initial_record as retained_record,
)

OUTPUT = ROOT / "exploration/bayesian_dynamic_decision_posterior_confirmation"


def initial_record(group, forgetting=True, *, contrasts=None):
    record = retained_record(
        group,
        forgetting,
        reference_train_size=2088 if group == "yaya_mvb" else None,
    )
    config = record["config"]
    config["model"].pop("unified_path")
    config["model"].update(kind="path_confidence", path_confidence=dict(mechanism="posterior_confirmation"))
    label = "Original-belief posterior choice with policy-node and maximum-path confirmation STOP"
    record.update(schema_version=path_confidence_schema(config), variant="posterior_confirmation",
                  experiment_label=label)
    record.pop("stop_terms", None)
    if contrasts is not None:
        joint = config["model"]["joint_contrast"]
        selected = [(dataset, contrast) for dataset, contrast in
                    zip(joint["datasets"], joint["contrasts"]) if contrast in contrasts]
        if set(contrasts) != {contrast for _, contrast in selected}:
            raise ValueError(f"Unknown contrast selection: {contrasts}")
        joint["datasets"] = [dataset for dataset, _ in selected]
        joint["contrasts"] = [contrast for _, contrast in selected]
        record["split"] = {dataset: record["split"][dataset] for dataset, _ in selected}
        subsample = record.get("training_subsample")
        if subsample is not None and subsample["dataset"] not in record["split"]:
            record.pop("training_subsample")
    return record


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
