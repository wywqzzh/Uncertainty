from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.utils import DEFAULT_MODEL_SPEC, model_spec_suffix, normalize_model_spec

FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
SUBJECT_FIT_DIR = PROJECT_ROOT / "outputs" / "subject_fit"
_NODE_COUNT = 14


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _parse_biases_text(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    return tuple(dict.fromkeys(token.strip() for token in text.split(",") if token.strip()))


def _result_dir(output_dir: str | Path, update_mode: str, normalization: str, biases: str) -> Path:
    model_spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": _parse_biases_text(biases),
        }
    )
    return Path(output_dir) / model_spec_suffix(model_spec)


def _data_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    candidate = PROJECT_ROOT / "data" / f"{normalized_prefix}_clean.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find clean data file for prefix {file_prefix!r}.")


def _belief_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    candidate = _result_dir(output_dir, update_mode, normalization, biases) / (
        f"{normalized_prefix}_{str(optimizer).lower()}_exploration_belief.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration belief file: {candidate}")


def _infer_prefix_from_belief_path(belief_path: str | Path) -> str:
    stem = Path(belief_path).stem
    suffix = "_exploration_belief"
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def load_belief_payload(belief_path: str | Path) -> dict[str, Any]:
    path = Path(belief_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration belief file: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(f"Exploration belief file must contain a dict, got {type(payload).__name__}.")
    missing = {"belief_trajs", "trial_ids"}.difference(payload.keys())
    if missing:
        raise ValueError(f"Exploration belief file is missing keys: {sorted(missing)}")
    return payload


def load_trial_dataframe(data_path: str | Path) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find clean dataset file: {path}")
    df = joblib.load(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Clean dataset file must contain a DataFrame, got {type(df).__name__}.")
    if "node_rewards" not in df.columns:
        raise ValueError("Clean dataset DataFrame must contain 'node_rewards'.")
    return df


def _filter_dataframe(df: pd.DataFrame, trial_filter: str) -> pd.DataFrame:
    if trial_filter == "all":
        return df.copy().reset_index(drop=True)
    if trial_filter == "correct_only":
        return df.loc[df["trial_error"] == 0].copy().reset_index(drop=True)
    raise ValueError(f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}.")


def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    if "trial_uid" in df.columns:
        if df["trial_uid"].isna().any():
            raise ValueError("Column 'trial_uid' contains missing values.")
        if df["trial_uid"].duplicated().any():
            raise ValueError("Column 'trial_uid' must be unique.")
        return df.copy()
    out = df.copy().reset_index(drop=True)
    out.insert(0, "trial_uid", np.arange(1, len(out) + 1, dtype=np.int64))
    return out


def _sem_by_node(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != _NODE_COUNT:
        raise ValueError(f"values must have shape (n_trials, 14), got {values.shape}.")
    if values.shape[0] <= 1:
        return np.zeros(_NODE_COUNT, dtype=np.float64)
    return values.std(axis=0, ddof=1) / np.sqrt(float(values.shape[0]))


def _nan_node_stats(values: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, float, int]:
    if values is None:
        nan_row = np.full(_NODE_COUNT, np.nan, dtype=np.float64)
        return nan_row, nan_row.copy(), float("nan"), 0
    mean = values.mean(axis=0)
    return mean, _sem_by_node(values), float(mean.mean()), int(values.shape[0])


def compute_t0_belief_quality(belief_payload: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    belief_trajs = belief_payload["belief_trajs"]
    trial_ids = belief_payload["trial_ids"]
    if len(belief_trajs) != len(trial_ids):
        raise ValueError("belief_trajs and trial_ids must have the same length.")

    metadata = belief_payload.get("metadata", {})
    filtered_df = _filter_dataframe(
        _ensure_trial_uid_column(df),
        str(metadata.get("trial_filter", "all")),
    )
    if len(filtered_df) != len(belief_trajs):
        raise ValueError(
            "Filtered clean dataset length does not match belief trajectory count: "
            f"{len(filtered_df)} vs {len(belief_trajs)}."
        )

    if str(metadata.get("trial_id_column", "")) == "trial_uid":
        trial_lookup = filtered_df.set_index("trial_uid", drop=False)
        rows = []
        for trial_id in trial_ids:
            trial_uid = int(trial_id)
            if trial_uid not in trial_lookup.index:
                raise KeyError(f"Trial uid {trial_uid} was not found in the filtered clean dataset.")
            rows.append(trial_lookup.loc[trial_uid])
    else:
        rows = [row for _, row in filtered_df.iterrows()]

    mu_t0_rows: list[np.ndarray] = []
    sigma_t0_rows: list[np.ndarray] = []
    sigma_t1_rows: list[np.ndarray] = []
    sigma_t2_rows: list[np.ndarray] = []
    sigma_final_rows: list[np.ndarray] = []
    sigma_final_t1_rows: list[np.ndarray] = []
    reward_rows: list[np.ndarray] = []

    for row, traj in zip(rows, belief_trajs, strict=True):
        mu_traj = np.asarray(traj["mu_traj"], dtype=np.float64)
        sigma_traj = np.asarray(traj["sigma_traj"], dtype=np.float64)
        if mu_traj.ndim != 2 or mu_traj.shape[1] != _NODE_COUNT:
            raise ValueError(f"mu_traj must have shape (T, 14), got {mu_traj.shape}.")
        if sigma_traj.shape != mu_traj.shape:
            raise ValueError(f"sigma_traj must match mu_traj shape, got {sigma_traj.shape} vs {mu_traj.shape}.")
        rewards = np.asarray(row["node_rewards"], dtype=np.float64)
        if rewards.shape != (_NODE_COUNT,):
            raise ValueError(f"node_rewards must have shape (14,), got {rewards.shape}.")
        mu_t0_rows.append(mu_traj[0])
        sigma_t0_rows.append(sigma_traj[0])
        sigma_final_rows.append(sigma_traj[-1])
        reward_rows.append(rewards)
        if sigma_traj.shape[0] >= 2:
            sigma_t1_rows.append(sigma_traj[1])
            sigma_final_t1_rows.append(sigma_traj[-1])
        if sigma_traj.shape[0] >= 3:
            sigma_t2_rows.append(sigma_traj[2])

    mu_t0 = np.vstack(mu_t0_rows)
    sigma_t0 = np.vstack(sigma_t0_rows)
    sigma_final = np.vstack(sigma_final_rows)
    rewards = np.vstack(reward_rows)
    sigma_t1 = np.vstack(sigma_t1_rows) if sigma_t1_rows else None
    sigma_t2 = np.vstack(sigma_t2_rows) if sigma_t2_rows else None
    sigma_final_t1 = np.vstack(sigma_final_t1_rows) if sigma_final_t1_rows else None

    abs_error = np.abs(mu_t0 - rewards)
    sigma_delta = sigma_t0 - sigma_final
    sigma_t1_delta = None if sigma_t1 is None or sigma_final_t1 is None else sigma_t1 - sigma_final_t1
    mean_sigma_t1, sem_sigma_t1, overall_sigma_t1, n_sigma_t1 = _nan_node_stats(sigma_t1)
    mean_sigma_t2, sem_sigma_t2, overall_sigma_t2, n_sigma_t2 = _nan_node_stats(sigma_t2)
    mean_sigma_t1_delta, sem_sigma_t1_delta, overall_sigma_t1_delta, n_t1 = _nan_node_stats(sigma_t1_delta)

    mean_abs_error = abs_error.mean(axis=0)
    mean_sigma = sigma_t0.mean(axis=0)
    mean_sigma_delta = sigma_delta.mean(axis=0)
    return {
        "node_index": np.arange(1, _NODE_COUNT + 1, dtype=np.int64),
        "mean_abs_error_by_node": mean_abs_error,
        "sem_abs_error_by_node": _sem_by_node(abs_error),
        "mean_sigma_by_node": mean_sigma,
        "sem_sigma_by_node": _sem_by_node(sigma_t0),
        "mean_sigma_t1_by_node": mean_sigma_t1,
        "sem_sigma_t1_by_node": sem_sigma_t1,
        "mean_sigma_t2_by_node": mean_sigma_t2,
        "sem_sigma_t2_by_node": sem_sigma_t2,
        "mean_sigma_delta_by_node": mean_sigma_delta,
        "sem_sigma_delta_by_node": _sem_by_node(sigma_delta),
        "mean_sigma_t1_delta_by_node": mean_sigma_t1_delta,
        "sem_sigma_t1_delta_by_node": sem_sigma_t1_delta,
        "overall_mean_abs_error": float(mean_abs_error.mean()),
        "overall_mean_sigma": float(mean_sigma.mean()),
        "overall_mean_sigma_t1": overall_sigma_t1,
        "overall_mean_sigma_t2": overall_sigma_t2,
        "overall_mean_sigma_delta": float(mean_sigma_delta.mean()),
        "overall_mean_sigma_t1_delta": overall_sigma_t1_delta,
        "n_trials": int(mu_t0.shape[0]),
        "n_trials_sigma_t1": n_sigma_t1,
        "n_trials_sigma_t2": n_sigma_t2,
        "n_trials_t1": n_t1,
    }


def plot_t0_belief_quality(metrics: dict[str, Any], output_path: str | Path, title: str) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    node_index = np.asarray(metrics["node_index"], dtype=np.int64)
    panels = [
        ("mean_abs_error_by_node", "sem_abs_error_by_node", "Mean |mu - reward| at t=0", "#1f77b4"),
        ("mean_sigma_by_node", "sem_sigma_by_node", "Mean sigma at t=0", "#ff7f0e"),
        ("mean_sigma_t1_by_node", "sem_sigma_t1_by_node", "Mean sigma at t=1", "#bcbd22"),
        ("mean_sigma_t2_by_node", "sem_sigma_t2_by_node", "Mean sigma at t=2", "#17becf"),
        ("mean_sigma_delta_by_node", "sem_sigma_delta_by_node", r"Mean $\sigma_{t=0} - \sigma_{final}$", "#2ca02c"),
        ("mean_sigma_t1_delta_by_node", "sem_sigma_t1_delta_by_node", r"Mean $\sigma_{t=1} - \sigma_{final}$", "#9467bd"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9.2, 17.2), sharex=True)
    fig.suptitle(f"{title} (Trials used = {metrics['n_trials']})", y=0.995)
    for ax, (mean_key, sem_key, ylabel, color) in zip(axes, panels, strict=True):
        ax.bar(
            node_index,
            np.asarray(metrics[mean_key], dtype=np.float64),
            yerr=np.asarray(metrics[sem_key], dtype=np.float64),
            color=color,
            width=0.72,
            error_kw={"elinewidth": 1.2, "ecolor": "#4b5563", "capsize": 3},
        )
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.3)
    axes[-1].set_xlabel("Node position")
    axes[-1].set_xticks(node_index)
    plt.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze t=0 belief quality.")
    parser.add_argument("--file-prefix", type=str, default="Xixi")
    parser.add_argument("--belief-path", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--optimizer", type=str, default="de_lbfgsb")
    parser.add_argument("--output-dir", type=Path, default=SUBJECT_FIT_DIR)
    parser.add_argument("--update-mode", choices=("single", "init_sigma", "separate"), default=DEFAULT_MODEL_SPEC["update_mode"])
    parser.add_argument("--normalization", choices=("raw", "global_scaling", "stepwise_zscore"), default=DEFAULT_MODEL_SPEC["normalization"])
    parser.add_argument("--biases", type=str, default="side,switch,class")
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--title", type=str, default="t=0 Belief Quality After One Observation Update")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.belief_path is not None:
        belief_path = args.belief_path
        file_prefix = _infer_prefix_from_belief_path(belief_path)
    else:
        file_prefix = _normalize_pipeline_prefix(args.file_prefix)
        belief_path = _belief_path_from_prefix(
            file_prefix,
            args.optimizer,
            args.output_dir,
            args.update_mode,
            args.normalization,
            args.biases,
        )
    data_path = args.data_path if args.data_path is not None else _data_path_from_prefix(file_prefix)
    metrics = compute_t0_belief_quality(load_belief_payload(belief_path), load_trial_dataframe(data_path))
    output_path = args.output_path or FIGS_DIR / f"{file_prefix}_t0_belief_quality.png"
    saved_path = plot_t0_belief_quality(metrics, output_path, args.title)
    print(f"Belief file: {belief_path}")
    print(f"Data file: {data_path}")
    print(f"Trials used: {metrics['n_trials']}")
    print(f"Saved figure: {saved_path}")


if __name__ == "__main__":
    main()
