"""Shared data, model, metrics and checkpoint helpers for Bayesian dynamic decision fits."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch

from uncertainty.bayesian_dynamic_decision import BeliefFilter, CategoricalModel, TrialTensors
from uncertainty.task import make_geometry, prepare_trials


ROOT = Path(__file__).resolve().parents[3]
SCHEMA = "bayesian-dynamic-decision-v1"
LEGACY_SCHEMAS = {"differentiable-eye-readout-v1", "differentiable-mlp-eye-v1"}

DATASETS = (
    "Xixi_mask_bhv-c0.0625_dedup",
    "Xixi_mask_bhv-c0.125_dedup",
    "Xixi_mask_bhv-c0.25_dedup",
    "Xixi_mask_bhv-c1_dedup",
    "Yaya_mask_bhv-c0.0625_dedup",
    "Yaya_mask_bhv-c0.125_dedup",
    "Yaya_mask_bhv-c0.25_dedup",
    "Yaya_mask_bhv-c1_dedup",
    "Xixi15_dedup",
    "Yaya20_dedup",
)

MASK_DATASET_PATHS = {
    name: ROOT / "data" / "processed_eye" / name.split("-", 1)[0] / f"{name}.joblib"
    for name in DATASETS
    if "_mask_bhv-" in name
}
DATASET_PATHS = {
    **MASK_DATASET_PATHS,
    "Xixi15_dedup": ROOT / "data" / "processed_eye" / "Xixi15_dedup.joblib",
    "Yaya20_dedup": ROOT / "data" / "processed_eye" / "Yaya20_dedup.joblib",
}

BELIEF = {
    "value_levels": [1, 2, 3, 4, 5, 6],
    "prior": [1 / 6] * 6,
    "confusion": [
        [0, 0.22682601202176159, 0.1635629451541902, 0.2484986672844099, 0.1995213754835381, 0.1754911541618729],
        [0.19000126765023076, 0, 0.16133636362098852, 0.16654991635969196, 0.1539269725633066, 0.14549911474278],
        [0.16487811295595414, 0.19415416395626295, 0, 0.1813308812305581, 0.19529887929557718, 0.26981010202394956],
        [0.23479392777732122, 0.18786400418691387, 0.16996381979982833, 0, 0.19466696113411047, 0.15391955627043685],
        [0.21778859935198663, 0.20058423580950757, 0.211479062542745, 0.22489259926341465, 0, 0.25528007280096066],
        [0.19253809226450733, 0.19057158402555402, 0.293657808882248, 0.17872793586192534, 0.2565858115234676, 0],
    ],
    "initial": {"q_near": 0.894173534389064, "a_far": 0.0, "gamma": 5.323548782078812},
    "bounds": {"q_near": [0.2269980568787163, 1.0], "a_far": [0.0, 1.0], "gamma": [0.05, 100.0]},
}


def default_config(readout: str = "mlp") -> dict:
    return {
        "task": {"scale": 1.0},
        "model": {"readout": readout, "belief": deepcopy(BELIEF)},
        "training": {
            "learning_rate": 0.001,
            "batch_size": 128,
            "max_epochs": 1500,
            "patience": 100,
            "relative_improvement": 1e-6,
            "gradient_clip": 5.0,
            "choice_lambda": 0.3,
            "accuracy_lambda": 2.0,
            "accuracy_tau": 0.02,
            "gamma_lambda": 0.01,
        },
        "seed": 1234,
    }


def session_split(frame) -> dict[str, list[str]]:
    sessions = sorted(frame.loc[frame.choice_valid, "session_id"].astype(str).unique())
    train_end = int(np.floor(len(sessions) * 0.70))
    validation_end = int(np.floor(len(sessions) * 0.85))
    return {
        "train": sessions[:train_end],
        "validation": sessions[train_end:validation_end],
        "test": sessions[validation_end:],
    }


def load_dataset(dataset: str, config: dict, trial_limit: int | None = None) -> dict:
    path = DATASET_PATHS[dataset]
    frame = joblib.load(path)
    frame = frame.loc[frame.choice_valid].copy()
    split = session_split(frame)
    geometry = make_geometry(config["task"]["scale"])
    subsets = {}
    for subset, sessions in split.items():
        rows = frame.loc[frame.session_id.astype(str).isin(sessions)]
        if trial_limit is not None:
            rows = rows.iloc[:trial_limit]
        trials = prepare_trials([
            {
                "trial_id": int(row.trial_uid),
                "node_values": row.node_values,
                "fixation_seq": row.fixation_seq,
                "chosen_path": row.chosen_path,
                "optimal_path": row.optimal_path,
            }
            for row in rows.itertuples(index=False)
        ], geometry)
        subsets[subset] = {"trials": trials, "sessions": rows.session_id.astype(str).to_numpy()}
    return {"dataset": dataset, "path": path, "geometry": geometry, "split": split, "subsets": subsets}


def build_model(config: dict, geometry):
    training = config["training"]
    belief = BeliefFilter(distances=geometry.distances, **config["model"]["belief"])
    return CategoricalModel(
        belief,
        config["model"]["readout"],
        geometry=geometry,
        choice_lambda=training["choice_lambda"],
        accuracy_lambda=training["accuracy_lambda"],
        accuracy_tau=training["accuracy_tau"],
        gamma_lambda=training["gamma_lambda"],
    )


def make_tensors(dataset: dict, config: dict, device: str) -> dict[str, TrialTensors]:
    levels = config["model"]["belief"]["value_levels"]
    return {
        subset: TrialTensors.from_trials(part["trials"], dataset["geometry"], levels).to(device)
        for subset, part in dataset["subsets"].items()
    }


def path_targets(trials, geometry) -> np.ndarray:
    return np.array([
        np.flatnonzero(np.all(geometry.paths == path, axis=1))[0]
        for path in trials.chosen_paths
    ])


@torch.no_grad()
def predict(model, tensors: TrialTensors, batch_size: int):
    model.eval()
    n, steps = tensors.fixations.shape
    log_eye = np.empty((n, steps, 14), dtype=np.float64)
    log_choice = np.empty((n, 8), dtype=np.float64)
    beliefs = np.empty((n, steps + 1, 14, 6), dtype=np.float64)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        batch = tensors.select(slice(start, stop))
        eyes, choices, belief = model(batch.value_indices, batch.fixations, batch.lengths)
        log_eye[start:stop] = eyes.log_softmax(-1).cpu().numpy()
        log_choice[start:stop] = choices.log_softmax(-1).cpu().numpy()
        beliefs[start:stop] = belief.cpu().numpy()
    return SimpleNamespace(
        fixation_probabilities=np.exp(log_eye),
        choice_probabilities=np.exp(log_choice),
        choice_log_probabilities=log_choice,
        beliefs=beliefs,
    )


def evaluate_prediction(prediction, trials, geometry, sessions) -> dict:
    active = np.arange(trials.max_fixations)[None, :] < trials.lengths[:, None]
    target = np.maximum(trials.fixations - 1, 0)
    eye_probability = prediction.fixation_probabilities
    eye_order = np.argsort(-eye_probability, axis=2, kind="stable")
    hit1 = (eye_order[:, :, 0] == target) & active
    hit2 = np.any(eye_order[:, :, :2] == target[:, :, None], axis=2) & active
    eye_loss = -np.log(np.maximum(np.take_along_axis(eye_probability, target[..., None], axis=2)[..., 0], 1e-300))
    eye_loss[~active] = 0.0

    choice_target = path_targets(trials, geometry)
    choice_order = np.argsort(-prediction.choice_probabilities, axis=1, kind="stable")
    choice_hit1 = choice_order[:, 0] == choice_target
    choice_hit2 = np.any(choice_order[:, :2] == choice_target[:, None], axis=1)
    choice_loss = -prediction.choice_log_probabilities[np.arange(trials.trial_count), choice_target]

    step_count = active.sum(axis=0)
    count = int(trials.lengths.sum())
    confusion = np.zeros((14, 14), dtype=np.int64)
    np.add.at(confusion, (target[active], eye_order[:, :, 0][active]), 1)
    choice_confusion = np.zeros((8, 8), dtype=np.int64)
    np.add.at(choice_confusion, (choice_target, choice_order[:, 0]), 1)
    return {
        "prediction_count": count,
        "trial_count": trials.trial_count,
        "eye_nll": float(eye_loss.sum()),
        "choice_nll": float(choice_loss.sum()),
        "eye_nll_mean": float(eye_loss.sum() / count),
        "choice_nll_mean": float(choice_loss.mean()),
        "selection_score": float(eye_loss.sum() / count + choice_loss.mean()),
        "eye_top1": float(hit1.sum() / count),
        "eye_top2": float(hit2.sum() / count),
        "choice_top1": float(choice_hit1.mean()),
        "choice_top2": float(choice_hit2.mean()),
        "step_top1": np.divide(hit1.sum(axis=0), step_count, out=np.full_like(step_count, np.nan, dtype=float), where=step_count > 0),
        "step_top2": np.divide(hit2.sum(axis=0), step_count, out=np.full_like(step_count, np.nan, dtype=float), where=step_count > 0),
        "step_count": step_count,
        "confusion": confusion,
        "choice_confusion": choice_confusion,
        "trial_ids": trials.trial_ids,
        "sessions": np.asarray(sessions),
        "trial_eye_nll": eye_loss.sum(axis=1),
        "trial_choice_nll": choice_loss,
        "trial_prediction_count": trials.lengths,
        "trial_eye_hits1": hit1.sum(axis=1),
        "trial_eye_hits2": hit2.sum(axis=1),
        "trial_choice_hits1": choice_hit1,
        "trial_choice_hits2": choice_hit2,
    }


def evaluate_model(model, tensors: TrialTensors, part: dict, geometry, batch_size: int) -> dict:
    prediction = predict(model, tensors, batch_size)
    return evaluate_prediction(prediction, part["trials"], geometry, part["sessions"])


def restore_model(result: dict, device: str = "cpu"):
    model = build_model(result["config"], make_geometry(result["config"]["task"]["scale"]))
    model.load_state_dict({name: torch.from_numpy(value) for name, value in result["state_dict"].items()})
    return model.to(device)


def save_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        joblib.dump(result, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_result(path: Path) -> dict:
    result = joblib.load(path)
    if result["schema_version"] not in {SCHEMA, *LEGACY_SCHEMAS}:
        raise ValueError(f"Expected {SCHEMA}: {path}")
    return result
