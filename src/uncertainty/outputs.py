"""Output filename conventions for flat result directories."""

from __future__ import annotations

from pathlib import Path

from uncertainty.model.descriptive.params import model_spec_suffix, normalize_model_spec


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


def fit_result_stem(path_or_name: str | Path, optimizer: str, model_spec: dict) -> str:
    """Return the flat filename stem for descriptive fit outputs."""

    data_token = dataset_token(path_or_name)
    fit_spec_token = spec_token(model_spec)
    opt_token = str(optimizer).lower()
    if "__sim-" in data_token:
        return f"{data_token}__fit-{fit_spec_token}__{opt_token}"
    return f"{data_token}__{opt_token}__{fit_spec_token}"


def fit_result_path(
    output_dir: str | Path,
    path_or_name: str | Path,
    optimizer: str,
    model_spec: dict,
    stage: str,
) -> Path:
    """Return a flat descriptive fit output path for one stage token."""

    return Path(output_dir) / f"{fit_result_stem(path_or_name, optimizer, model_spec)}__{stage}.joblib"


def summary_path(output_dir: str | Path, name: str) -> Path:
    """Return a summary CSV path directly under the output root."""

    return Path(output_dir) / name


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
    "fit_result_path",
    "fit_result_stem",
    "simulation_data_path",
    "simulation_metadata_path",
    "simulation_result_stem",
    "spec_token",
    "summary_path",
]
