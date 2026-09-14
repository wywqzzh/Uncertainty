"""Data, metrics and checkpoint I/O for the independent differentiable model."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch

from uncertainty.differentiable import BeliefFilter, CategoricalModel
from uncertainty.task import make_geometry, prepare_trials
from scripts.descriptive.sequence.evaluation import metrics, select_main


ROOT = Path(__file__).resolve().parents[3]
SCHEMA = "differentiable-categorical-v2"


def load_subset(config, subset, trial_limit=None):
    split = config["split"]
    groups = [split[f"{name}_sessions"] for name in ("train", "validation", "test")]
    sessions = []
    for group in groups:
        sessions.extend(group)
    if any(not group for group in groups) or len(sessions) != len(set(sessions)):
        raise ValueError("Session splits must be nonempty and disjoint.")
    path = ROOT / split["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != split["sha256"]:
        raise ValueError("Dataset SHA-256 mismatch.")
    frame = joblib.load(path)
    frame = frame.loc[frame.choice_valid]
    if frame.trial_uid.isna().any() or frame.trial_uid.duplicated().any():
        raise ValueError("Trial IDs must be present and unique.")
    if set(frame.session_id.astype(str)) != set(sessions):
        raise ValueError("Session splits must cover the choice-valid dataset.")
    frame = frame.loc[frame.session_id.astype(str).isin(split[f"{subset}_sessions"])]
    if trial_limit is not None:
        frame = frame.iloc[:trial_limit]
    geometry = make_geometry(config["task"]["scale"])
    trials = prepare_trials([
        dict(trial_id=int(row.trial_uid), node_values=row.node_values, fixation_seq=row.fixation_seq,
             chosen_path=row.chosen_path, optimal_path=row.optimal_path)
        for row in frame.itertuples(index=False)
    ], geometry)
    if not trials.lengths.sum():
        raise ValueError("Each evaluated subset must contain trials and at least one fixation.")
    return dict(trials=trials, geometry=geometry, sessions=frame.session_id.astype(str).to_numpy())


def build_model(config, geometry):
    settings = config["model"]
    belief = BeliefFilter(distances=geometry.distances, **settings["belief"])
    training = config["training"]
    information = None
    if settings.get("path_information") is not None:
        from uncertainty.differentiable.path_information import PathInformation
        information = PathInformation(geometry.paths, settings["belief"]["value_levels"],
                                      **settings["path_information"])
    return CategoricalModel(
        belief, settings["readout"], geometry=geometry, path_information=information,
        choice_lambda=training["choice_lambda"],
        accuracy_lambda=training["accuracy_lambda"],
        accuracy_tau=training["accuracy_tau"],
        gamma_lambda=training["gamma_lambda"],
    )


def observation_parameters(model):
    return {name: float(getattr(model.belief, name).detach().cpu())
            for name in ("q_near", "a_far", "gamma")}


@torch.no_grad()
def evaluate(model, values, prepared, train_mean_length, batch_size):
    """Batch inference; aggregate the objective by trials, eye NLL by fixations."""
    model.eval()
    n, steps = values.fixations.shape
    log_eye = np.empty((n, steps, 14), dtype=np.float64)
    log_choice = np.empty((n, 8), dtype=np.float64)
    objective = 0.
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        batch = values.select(slice(start, stop))
        eyes, choices, _ = model(batch.value_indices, batch.fixations, batch.lengths)
        objective += (stop-start) * float(model.loss(
            eyes, choices, batch.fixations, batch.lengths, batch.choices, train_mean_length))
        log_eye[start:stop] = eyes.log_softmax(-1).cpu().numpy()
        log_choice[start:stop] = choices.log_softmax(-1).cpu().numpy()
    trials = prepared["trials"]
    active = np.arange(steps)[None, :] < trials.lengths[:, None]
    target = np.maximum(trials.fixations - 1, 0)
    losses = -np.take_along_axis(log_eye, target[..., None], axis=2)[..., 0]
    losses[~active] = 0.
    run = SimpleNamespace(fixation_probabilities=np.exp(log_eye), fixation_losses=losses,
                          choice_probabilities=np.exp(log_choice), choice_log_probabilities=log_choice,
                          score=SimpleNamespace(exploration_nll=float(losses.sum())))
    result = metrics(run, trials, prepared["geometry"], prepared["sessions"])
    # metrics() leaves unsupported step slots unspecified; explicitly mark them missing.
    for key in ("step_top1", "step_top2"):
        result[key][result["step_count"] == 0] = np.nan
    result["objective"] = objective / n
    return result


def save_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        joblib.dump(result, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_result(path):
    result = joblib.load(path)
    if result["schema_version"] != SCHEMA:
        raise ValueError("Expected an independent differentiable checkpoint.")
    return result


def restore_model(result, device="cpu"):
    model = build_model(result["config"], make_geometry(result["config"]["task"]["scale"]))
    model.load_state_dict({key: torch.from_numpy(value) for key, value in result["state_dict"].items()})
    return model.to(device)
