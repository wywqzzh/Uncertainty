"""Artifact paths, atomic writes and provenance for retained checkpoints."""

from __future__ import annotations

from pathlib import Path

import joblib
import torch

from uncertainty.experiments.registry import EXPERIMENTS
from uncertainty.models.factory import SCHEMA
from uncertainty.models.factory import build_model_from_config as build_model
from uncertainty.paths import ROOT
from uncertainty.task import make_geometry

DATA_DIR = EXPERIMENTS[1].root
FIGURE_DIR = ROOT / "figures" / "bayesian_dynamic_decision"


def fit_path(data_dir: Path, dataset: str, seed: int = 1234) -> Path:
    return data_dir / dataset / f"{dataset}_seed-{seed}.joblib"


def simulation_path(
    data_dir: Path, dataset: str, policy: str = "stochastic", max_fixations: int = 30, seed: int = 1234
) -> Path:
    return data_dir / dataset / "simulation" / f"{policy}_maxfix-{max_fixations}_seed-{seed}.joblib"


def fitted_datasets(data_dir: Path, seed: int = 1234) -> list[str]:
    return sorted(path.parent.name for path in data_dir.glob(f"*/*_seed-{seed}.joblib"))


def restore_model(result: dict, device: str = "cpu"):
    model = build_model(result["config"], make_geometry(**result["config"]["task"]))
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
    if result["schema_version"] != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}: {path}")
    return result


def state_copy(model):
    return {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}


def source_hashes():
    """Track actual implementation files rather than old forwarding imports."""
    import hashlib

    paths = [*(ROOT / "src/uncertainty").rglob("*.py"), *(ROOT / "configs").rglob("*.yaml")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
