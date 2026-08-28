"""Output filename conventions and consolidated descriptive-fit payloads."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib

from uncertainty.model.descriptive.params import model_spec_suffix, normalize_model_spec


DESCRIPTIVE_FIT_SCHEMA_VERSION = 1


def _single_underscores(value: str) -> str:
    """Collapse repeated underscores in generated filename tokens."""
    return re.sub(r"_+", "_", str(value)).strip("_")


def spec_token(model_spec: dict) -> str:
    """Return the compact model-spec token used in flat filenames."""

    return model_spec_suffix(normalize_model_spec(model_spec))


def dataset_token(path_or_name: str | Path) -> str:
    """Return the canonical dataset token used in output filenames."""

    path = Path(path_or_name)
    stem = path.stem
    parent = path.parent.name
    if stem.endswith("__sim_clean"):
        dataset = stem[: -len("__sim_clean")]
        if "__sim-" in dataset:
            return dataset
        if "__" in dataset:
            prefix, suffix = dataset.split("__", 1)
            return f"{prefix}__sim-{suffix}"
        return f"{dataset}__sim"
    if stem.endswith("_sim_clean"):
        dataset = stem[: -len("_sim_clean")]
        if "__sim-" in dataset:
            return dataset
        if "__" in dataset:
            prefix, suffix = dataset.split("__", 1)
            return f"{prefix}__sim-{suffix}"
        if parent and parent != ".":
            return f"{dataset}__sim-{parent}"
        return f"{dataset}__sim"
    for suffix in ("_clean", "_merged"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def fit_result_stem(
    path_or_name: str | Path,
    optimizer: str,
    model_spec: dict,
    fit_seed: int,
) -> str:
    """Return the single-underscore filename stem for fit outputs."""

    data_token = dataset_token(path_or_name)
    fit_spec_token = spec_token(model_spec)
    opt_token = str(optimizer).lower()
    seed_token = f"fit-seed-{int(fit_seed)}"
    if "__sim-" in data_token:
        stem = f"{data_token}_fit-{fit_spec_token}_{opt_token}_{seed_token}"
    else:
        stem = f"{data_token}_{opt_token}_{fit_spec_token}_{seed_token}"
    return _single_underscores(stem)


def fit_result_path(
    output_dir: str | Path,
    path_or_name: str | Path,
    optimizer: str,
    model_spec: dict,
    fit_seed: int,
) -> Path:
    """Return the one consolidated output path for a descriptive fit task."""

    stem = fit_result_stem(path_or_name, optimizer, model_spec, fit_seed)
    return Path(output_dir) / f"{stem}.joblib"


def validate_fit_result(payload: object, *, require_complete: bool = False) -> dict[str, Any]:
    """Validate and return a consolidated descriptive-fit payload."""
    if not isinstance(payload, dict):
        raise TypeError("Descriptive fit result must contain a dict payload.")
    if int(payload.get("schema_version", -1)) != DESCRIPTIVE_FIT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported descriptive fit schema_version: "
            f"{payload.get('schema_version')!r}."
        )
    status = str(payload.get("status", ""))
    if status not in {"exploration_complete", "complete"}:
        raise ValueError(f"Invalid descriptive fit status {status!r}.")
    if require_complete and status != "complete":
        raise ValueError(f"Descriptive fit is not complete: status={status!r}.")
    for key in ("dataset", "run", "exploration"):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f"Descriptive fit result is missing dict field {key!r}.")
    if status == "complete" and not isinstance(payload.get("choice"), dict):
        raise ValueError("Complete descriptive fit result is missing choice data.")
    return payload


def load_fit_result(path: str | Path, *, require_complete: bool = True) -> dict[str, Any]:
    """Load one consolidated descriptive-fit result."""
    result_path = Path(path)
    if not result_path.exists():
        raise FileNotFoundError(f"Could not find descriptive fit result: {result_path}")
    return validate_fit_result(joblib.load(result_path), require_complete=require_complete)


def atomic_dump_fit_result(payload: dict[str, Any], path: str | Path) -> Path:
    """Atomically replace one consolidated descriptive-fit result file."""
    validated = validate_fit_result(payload)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        joblib.dump(validated, temporary, compress=3)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def fit_result_is_complete(path: str | Path) -> bool:
    """Return whether a result exists and contains a complete fit."""
    try:
        load_fit_result(path, require_complete=True)
    except (FileNotFoundError, TypeError, ValueError, OSError):
        return False
    return True


def result_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    """Build the metadata view consumed by existing plotting calculations."""
    result = validate_fit_result(payload)
    dataset = dict(result["dataset"])
    run = dict(result["run"])
    return {
        **dataset,
        "seed": int(run["seed"]),
        "n_restarts": int(run["n_restarts"]),
        "l": float(run["l"]),
        "model_spec": normalize_model_spec(run["model_spec"]),
        "backend": str(run["backend"]),
        "parallel_mode": str(run.get("parallel_mode", "outer_seed_trial_local")),
        "optimizer": str(run["optimizer"]),
        "n_global_restarts": int(run["n_global_restarts"]),
        "global_restart_workers": int(run["global_restart_workers"]),
    }


def exploration_params_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a non-persistent exploration parameter view."""
    result = validate_fit_result(payload)
    stage = result["exploration"]
    return {
        "stage": "exploration",
        "params": stage["params"],
        "ll": stage["ll"],
        "elapsed_seconds": stage["elapsed_seconds"],
        "metadata": result_metadata(result),
        "optimizer_runs": stage["optimizer_runs"],
        "optimizer_param_keys": stage["optimizer_param_keys"],
    }


def exploration_belief_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a non-persistent exploration belief view."""
    result = validate_fit_result(payload)
    belief = result["exploration"]["belief"]
    return {**belief, "metadata": result_metadata(result)}


def stage_params_payload(payload: dict[str, Any], stage_name: str) -> dict[str, Any]:
    """Return a non-persistent stopping or choice parameter view."""
    result = validate_fit_result(payload, require_complete=True)
    if stage_name not in {"stopping", "choice"}:
        raise ValueError(f"stage_name must be 'stopping' or 'choice', got {stage_name!r}.")
    stage = result.get(stage_name)
    if not isinstance(stage, dict):
        raise ValueError(f"Fit result does not contain {stage_name} data.")
    return {
        "stage": stage_name,
        "params": stage["params"],
        "ll": stage["ll"],
        "elapsed_seconds": stage["elapsed_seconds"],
        "metadata": result_metadata(result),
        "optimizer_runs": stage["optimizer_runs"],
        "optimizer_param_keys": stage["optimizer_param_keys"],
    }


def simulation_result_stem(path_or_name: str | Path, model_spec: dict) -> str:
    """Return the flat filename stem for simulated datasets."""

    return f"{dataset_token(path_or_name)}__sim-{spec_token(model_spec)}"


def simulation_data_path(output_dir: str | Path, path_or_name: str | Path, model_spec: dict) -> Path:
    """Return the simulated clean-data path."""

    return Path(output_dir) / f"{simulation_result_stem(path_or_name, model_spec)}__sim_clean.joblib"


def simulation_metadata_path(output_dir: str | Path, path_or_name: str | Path, model_spec: dict) -> Path:
    """Return the simulated metadata path."""

    return Path(output_dir) / f"{simulation_result_stem(path_or_name, model_spec)}__sim_metadata.joblib"


__all__ = [
    "dataset_token",
    "DESCRIPTIVE_FIT_SCHEMA_VERSION",
    "atomic_dump_fit_result",
    "exploration_belief_payload",
    "exploration_params_payload",
    "fit_result_path",
    "fit_result_is_complete",
    "fit_result_stem",
    "load_fit_result",
    "result_metadata",
    "simulation_data_path",
    "simulation_metadata_path",
    "simulation_result_stem",
    "spec_token",
    "stage_params_payload",
    "validate_fit_result",
]
