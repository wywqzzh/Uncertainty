#!/usr/bin/env python
"""Canonical predict-single result names and paths."""

from __future__ import annotations

import re
from pathlib import Path

from scripts.descriptive.core import fit_multiseed as multiseed
from uncertainty.outputs import dataset_token
from uncertainty.paths import EXPLORATION_DIR


EXPERIMENT_ROOT = EXPLORATION_DIR
MODELS_ROOT = EXPERIMENT_ROOT / "models"
COMPARISON_FIGS_DIR = EXPERIMENT_ROOT / "figs" / "comparison"

BIAS_NAME_TO_TOKEN = {
    "distance": "d",
    "side": "sd",
    "switch": "sw",
    "class": "cl",
    "tree": "tr",
}
BIAS_TOKEN_TO_NAME = {value: key for key, value in BIAS_NAME_TO_TOKEN.items()}
BIAS_ORDER = ("distance", "side", "switch", "class", "tree")
SEED_RE = re.compile(r"(?:^|_)fit-seed-(\d+)\.joblib$|(?:^|_)seed-(\d+)\.joblib$")


def bias_token(enabled_biases: tuple[str, ...]) -> str:
    """Return the short positive bias token for an enabled-bias tuple."""
    enabled = tuple(str(item) for item in enabled_biases)
    unknown = [item for item in enabled if item not in BIAS_NAME_TO_TOKEN]
    if unknown:
        raise ValueError(f"Unknown predict-single biases: {unknown}.")
    ordered = tuple(item for item in BIAS_ORDER if item in enabled)
    if len(ordered) != len(set(enabled)):
        raise ValueError(f"Repeated predict-single biases: {enabled}.")
    return "none" if not ordered else "-".join(BIAS_NAME_TO_TOKEN[item] for item in ordered)


def model_name(
    *,
    policy: str,
    forgetting: bool,
    u_mode: str,
    enabled_biases: tuple[str, ...],
) -> str:
    """Return the canonical model folder name."""
    policy_token = str(policy)
    if policy_token not in {"dir", "lav", "lac"}:
        raise ValueError(f"Invalid policy token: {policy!r}.")
    u_token = str(u_mode)
    if u_token not in {"free-u", "fixed-u", "no-u"}:
        raise ValueError(f"Invalid u mode token: {u_mode!r}.")
    name = "_".join(
        (
            policy_token,
            "forget" if bool(forgetting) else "no-forget",
            u_token,
            bias_token(enabled_biases),
        )
    )
    if "__" in name:
        raise RuntimeError(f"Invalid model name contains repeated underscores: {name}")
    return name


def result_filename(dataset: str, fit_seed: int) -> str:
    """Return the short fit-result filename."""
    dataset_name = str(dataset).strip()
    if not dataset_name:
        raise ValueError("dataset must be non-empty.")
    filename = f"{dataset_name}_seed-{int(fit_seed)}.joblib"
    if "__" in filename:
        raise RuntimeError(f"Invalid result filename: {filename}")
    return filename


def extract_fit_seed(path: str | Path) -> int:
    """Extract a fit seed from an old or new result filename."""
    match = SEED_RE.search(Path(path).name)
    if match is None:
        raise ValueError(f"Could not parse fit seed from {path}.")
    seed_text = match.group(1) or match.group(2)
    return int(seed_text)


def model_data_dir(name: str, root: str | Path | None = None) -> Path:
    return Path(EXPERIMENT_ROOT if root is None else root) / "models" / str(name) / "data"


def model_figs_dir(name: str, root: str | Path | None = None) -> Path:
    return Path(EXPERIMENT_ROOT if root is None else root) / "models" / str(name) / "figs"


def build_short_tasks(
    *,
    datasets: tuple[str, ...],
    data_dir: str | Path,
    model_data_root: str | Path,
    fit_seeds: tuple[int, ...],
    model_spec: dict,
    bound_preset: str,
    optimizer: str = "de_lbfgsb",
) -> list[multiseed.FitTask]:
    """Build predict-single FitTasks using the canonical short result filename."""
    tasks: list[multiseed.FitTask] = []
    for dataset in datasets:
        joblib_path = multiseed.resolve_joblib_path(dataset, data_dir)
        canonical_dataset = dataset_token(joblib_path)
        dataset_dir = Path(model_data_root) / canonical_dataset
        for fit_seed in fit_seeds:
            tasks.append(
                multiseed.FitTask(
                    dataset=canonical_dataset,
                    joblib_path=joblib_path,
                    fit_seed=int(fit_seed),
                    result_path=dataset_dir / result_filename(canonical_dataset, fit_seed),
                    model_spec=model_spec,
                    bound_preset=str(bound_preset),
                    optimizer=str(optimizer),
                )
            )
    paths = [task.result_path.resolve() for task in tasks]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Predict-single task registry produced duplicate result paths.")
    return tasks
