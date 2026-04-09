from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
SUBJECT_FIT_DIR = PROJECT_ROOT / "outputs" / "subject_fit"
_NODE_COUNT = 14


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _data_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    candidate = PROJECT_ROOT / "data" / f"{normalized_prefix}_clean.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find clean data file for prefix {file_prefix!r}.")


def _belief_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    candidate = SUBJECT_FIT_DIR / f"{normalized_prefix}_exploration_belief.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration belief file: {candidate}")


def _infer_prefix_from_belief_path(belief_path: str | Path) -> str:
    stem = Path(belief_path).stem
    suffix = "_exploration_belief"
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def load_belief_payload(belief_path: str | Path) -> dict[str, Any]:
    path = Path(belief_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration belief file: {path}")

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration belief file must contain a dict, got {type(payload).__name__}."
        )

    required_keys = {"belief_trajs", "trial_ids"}
    missing = required_keys.difference(payload.keys())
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
        filtered = df.copy()
    elif trial_filter == "correct_only":
        filtered = df.loc[df["trial_error"] == 0].copy()
    else:
        raise ValueError(
            f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}."
        )
    return filtered.reset_index(drop=True)


def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    if "trial_uid" in df.columns:
        if df["trial_uid"].isna().any():
            raise ValueError("Column 'trial_uid' contains missing values.")
        if df["trial_uid"].duplicated().any():
            raise ValueError("Column 'trial_uid' must be unique.")
        return df.copy()

    df_with_uid = df.copy().reset_index(drop=True)
    df_with_uid.insert(0, "trial_uid", np.arange(1, len(df_with_uid) + 1, dtype=np.int64))
    return df_with_uid


def _sem_by_node(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != _NODE_COUNT:
        raise ValueError(f"values must have shape (n_trials, 14), got {values.shape}.")
    n_trials = values.shape[0]
    if n_trials <= 1:
        return np.zeros(_NODE_COUNT, dtype=np.float64)
    return values.std(axis=0, ddof=1) / np.sqrt(float(n_trials))


def compute_t0_belief_quality(
    belief_payload: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, Any]:
    belief_trajs = belief_payload["belief_trajs"]
    trial_ids = belief_payload["trial_ids"]
    if len(belief_trajs) != len(trial_ids):
        raise ValueError("belief_trajs and trial_ids must have the same length.")

    metadata = belief_payload.get("metadata", {})
    trial_filter = str(metadata.get("trial_filter", "all"))
    trial_id_column = str(metadata.get("trial_id_column", ""))

    filtered_df = _filter_dataframe(_ensure_trial_uid_column(df), trial_filter)
    if len(filtered_df) != len(belief_trajs):
        raise ValueError(
            "Filtered clean dataset length does not match belief trajectory count: "
            f"{len(filtered_df)} vs {len(belief_trajs)}."
        )

    if trial_id_column == "trial_uid":
        trial_lookup = filtered_df.set_index("trial_uid", drop=False)
        row_iter: list[pd.Series] = []
        for trial_id in trial_ids:
            trial_uid = int(trial_id)
            if trial_uid not in trial_lookup.index:
                raise KeyError(f"Trial uid {trial_uid} was not found in the filtered clean dataset.")
            row_iter.append(trial_lookup.loc[trial_uid])
    else:
        row_iter = [row for _, row in filtered_df.iterrows()]

    mu_t0_list: list[np.ndarray] = []
    sigma_t0_list: list[np.ndarray] = []
    sigma_t1_list: list[np.ndarray] = []
    sigma_t2_list: list[np.ndarray] = []
    sigma_final_list: list[np.ndarray] = []
    sigma_final_t1_list: list[np.ndarray] = []
    reward_list: list[np.ndarray] = []

    for row, belief_traj in zip(row_iter, belief_trajs, strict=True):
        mu_traj = np.asarray(belief_traj["mu_traj"], dtype=np.float64)
        sigma_traj = np.asarray(belief_traj["sigma_traj"], dtype=np.float64)
        if mu_traj.ndim != 2 or mu_traj.shape[1] != _NODE_COUNT:
            raise ValueError(f"mu_traj must have shape (T, 14), got {mu_traj.shape}.")
        if sigma_traj.shape != mu_traj.shape:
            raise ValueError(
                f"sigma_traj must match mu_traj shape, got {sigma_traj.shape} vs {mu_traj.shape}."
            )
        if mu_traj.shape[0] < 1:
            raise ValueError("mu_traj must contain at least the t=0 initialization state.")

        rewards = np.asarray(row["node_rewards"], dtype=np.float64)
        if rewards.shape != (_NODE_COUNT,):
            raise ValueError(f"node_rewards must have shape (14,), got {rewards.shape}.")

        mu_t0_list.append(mu_traj[0])
        sigma_t0_list.append(sigma_traj[0])
        if sigma_traj.shape[0] >= 2:
            sigma_t1_list.append(sigma_traj[1])
            sigma_final_t1_list.append(sigma_traj[-1])
        if sigma_traj.shape[0] >= 3:
            sigma_t2_list.append(sigma_traj[2])
        sigma_final_list.append(sigma_traj[-1])
        reward_list.append(rewards)

    mu_t0 = np.vstack(mu_t0_list)
    sigma_t0 = np.vstack(sigma_t0_list)
    sigma_final = np.vstack(sigma_final_list)
    rewards = np.vstack(reward_list)
    sigma_t1 = np.vstack(sigma_t1_list) if sigma_t1_list else None
    sigma_t2 = np.vstack(sigma_t2_list) if sigma_t2_list else None
    sigma_final_t1 = np.vstack(sigma_final_t1_list) if sigma_final_t1_list else None

    abs_error = np.abs(mu_t0 - rewards)
    sigma_delta = sigma_t0 - sigma_final
    sigma_t1_delta = None if sigma_t1 is None or sigma_final_t1 is None else sigma_t1 - sigma_final_t1

    mean_abs_error_by_node = abs_error.mean(axis=0)
    sem_abs_error_by_node = _sem_by_node(abs_error)
    mean_sigma_by_node = sigma_t0.mean(axis=0)
    sem_sigma_by_node = _sem_by_node(sigma_t0)
    if sigma_t1 is None:
        mean_sigma_t1_by_node = np.full(_NODE_COUNT, np.nan, dtype=np.float64)
        sem_sigma_t1_by_node = np.full(_NODE_COUNT, np.nan, dtype=np.float64)
        overall_mean_sigma_t1 = float("nan")
        n_trials_sigma_t1 = 0
    else:
        mean_sigma_t1_by_node = sigma_t1.mean(axis=0)
        sem_sigma_t1_by_node = _sem_by_node(sigma_t1)
        overall_mean_sigma_t1 = float(mean_sigma_t1_by_node.mean())
        n_trials_sigma_t1 = int(sigma_t1.shape[0])
    if sigma_t2 is None:
        mean_sigma_t2_by_node = np.full(_NODE_COUNT, np.nan, dtype=np.float64)
        sem_sigma_t2_by_node = np.full(_NODE_COUNT, np.nan, dtype=np.float64)
        overall_mean_sigma_t2 = float("nan")
        n_trials_sigma_t2 = 0
    else:
        mean_sigma_t2_by_node = sigma_t2.mean(axis=0)
        sem_sigma_t2_by_node = _sem_by_node(sigma_t2)
        overall_mean_sigma_t2 = float(mean_sigma_t2_by_node.mean())
        n_trials_sigma_t2 = int(sigma_t2.shape[0])
    mean_sigma_delta_by_node = sigma_delta.mean(axis=0)
    sem_sigma_delta_by_node = _sem_by_node(sigma_delta)
    if sigma_t1_delta is None:
        mean_sigma_t1_delta_by_node = np.full(_NODE_COUNT, np.nan, dtype=np.float64)
        sem_sigma_t1_delta_by_node = np.full(_NODE_COUNT, np.nan, dtype=np.float64)
        overall_mean_sigma_t1_delta = float("nan")
        n_trials_t1 = 0
    else:
        mean_sigma_t1_delta_by_node = sigma_t1_delta.mean(axis=0)
        sem_sigma_t1_delta_by_node = _sem_by_node(sigma_t1_delta)
        overall_mean_sigma_t1_delta = float(mean_sigma_t1_delta_by_node.mean())
        n_trials_t1 = int(sigma_t1_delta.shape[0])

    return {
        "node_index": np.arange(1, _NODE_COUNT + 1, dtype=np.int64),
        "mean_abs_error_by_node": mean_abs_error_by_node,
        "sem_abs_error_by_node": sem_abs_error_by_node,
        "mean_sigma_by_node": mean_sigma_by_node,
        "sem_sigma_by_node": sem_sigma_by_node,
        "mean_sigma_t1_by_node": mean_sigma_t1_by_node,
        "sem_sigma_t1_by_node": sem_sigma_t1_by_node,
        "mean_sigma_t2_by_node": mean_sigma_t2_by_node,
        "sem_sigma_t2_by_node": sem_sigma_t2_by_node,
        "mean_sigma_delta_by_node": mean_sigma_delta_by_node,
        "sem_sigma_delta_by_node": sem_sigma_delta_by_node,
        "mean_sigma_t1_delta_by_node": mean_sigma_t1_delta_by_node,
        "sem_sigma_t1_delta_by_node": sem_sigma_t1_delta_by_node,
        "overall_mean_abs_error": float(mean_abs_error_by_node.mean()),
        "overall_mean_sigma": float(mean_sigma_by_node.mean()),
        "overall_mean_sigma_t1": overall_mean_sigma_t1,
        "overall_mean_sigma_t2": overall_mean_sigma_t2,
        "overall_mean_sigma_delta": float(mean_sigma_delta_by_node.mean()),
        "overall_mean_sigma_t1_delta": overall_mean_sigma_t1_delta,
        "n_trials": int(mu_t0.shape[0]),
        "n_trials_sigma_t1": n_trials_sigma_t1,
        "n_trials_sigma_t2": n_trials_sigma_t2,
        "n_trials_t1": n_trials_t1,
    }


def plot_t0_belief_quality(
    metrics: dict[str, Any],
    output_path: str | Path,
    title: str,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    node_index = np.asarray(metrics["node_index"], dtype=np.int64)
    mean_abs_error_by_node = np.asarray(metrics["mean_abs_error_by_node"], dtype=np.float64)
    sem_abs_error_by_node = np.asarray(metrics["sem_abs_error_by_node"], dtype=np.float64)
    mean_sigma_by_node = np.asarray(metrics["mean_sigma_by_node"], dtype=np.float64)
    sem_sigma_by_node = np.asarray(metrics["sem_sigma_by_node"], dtype=np.float64)
    mean_sigma_t1_by_node = np.asarray(metrics["mean_sigma_t1_by_node"], dtype=np.float64)
    sem_sigma_t1_by_node = np.asarray(metrics["sem_sigma_t1_by_node"], dtype=np.float64)
    mean_sigma_t2_by_node = np.asarray(metrics["mean_sigma_t2_by_node"], dtype=np.float64)
    sem_sigma_t2_by_node = np.asarray(metrics["sem_sigma_t2_by_node"], dtype=np.float64)
    mean_sigma_delta_by_node = np.asarray(metrics["mean_sigma_delta_by_node"], dtype=np.float64)
    sem_sigma_delta_by_node = np.asarray(metrics["sem_sigma_delta_by_node"], dtype=np.float64)
    mean_sigma_t1_delta_by_node = np.asarray(metrics["mean_sigma_t1_delta_by_node"], dtype=np.float64)
    sem_sigma_t1_delta_by_node = np.asarray(metrics["sem_sigma_t1_delta_by_node"], dtype=np.float64)

    fig, (ax_err, ax_sigma, ax_sigma_t1, ax_sigma_t2, ax_delta, ax_delta_t1) = plt.subplots(
        6,
        1,
        figsize=(9.2, 17.2),
        sharex=True,
    )

    err_kw = {"elinewidth": 1.2, "ecolor": "#4b5563", "capsize": 3}

    ax_err.bar(
        node_index,
        mean_abs_error_by_node,
        yerr=sem_abs_error_by_node,
        color="#1f77b4",
        width=0.72,
        error_kw=err_kw,
    )
    ax_err.set_ylabel("Mean |mu - reward| at t=0")
    ax_err.set_title(f"{title} (Trials used = {metrics['n_trials']})")
    ax_err.spines["top"].set_visible(False)
    ax_err.spines["right"].set_visible(False)
    ax_err.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_err.text(
        0.98,
        0.95,
        f"Overall mean abs error = {metrics['overall_mean_abs_error']:.3f}",
        transform=ax_err.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    ax_sigma.bar(
        node_index,
        mean_sigma_by_node,
        yerr=sem_sigma_by_node,
        color="#ff7f0e",
        width=0.72,
        error_kw=err_kw,
    )
    ax_sigma.set_ylabel("Mean sigma at t=0")
    ax_sigma.spines["top"].set_visible(False)
    ax_sigma.spines["right"].set_visible(False)
    ax_sigma.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_sigma.text(
        0.98,
        0.95,
        f"Overall mean sigma = {metrics['overall_mean_sigma']:.3f}",
        transform=ax_sigma.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    ax_sigma_t1.bar(
        node_index,
        mean_sigma_t1_by_node,
        yerr=sem_sigma_t1_by_node,
        color="#bcbd22",
        width=0.72,
        error_kw=err_kw,
    )
    ax_sigma_t1.set_ylabel("Mean sigma at t=1")
    ax_sigma_t1.spines["top"].set_visible(False)
    ax_sigma_t1.spines["right"].set_visible(False)
    ax_sigma_t1.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_sigma_t1.text(
        0.98,
        0.95,
        f"Overall mean sigma = {metrics['overall_mean_sigma_t1']:.3f}",
        transform=ax_sigma_t1.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    if int(metrics["n_trials_sigma_t1"]) != int(metrics["n_trials"]):
        ax_sigma_t1.text(
            0.02,
            0.95,
            f"Trials used here = {metrics['n_trials_sigma_t1']}",
            transform=ax_sigma_t1.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )

    ax_sigma_t2.bar(
        node_index,
        mean_sigma_t2_by_node,
        yerr=sem_sigma_t2_by_node,
        color="#17becf",
        width=0.72,
        error_kw=err_kw,
    )
    ax_sigma_t2.set_ylabel("Mean sigma at t=2")
    ax_sigma_t2.spines["top"].set_visible(False)
    ax_sigma_t2.spines["right"].set_visible(False)
    ax_sigma_t2.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_sigma_t2.text(
        0.98,
        0.95,
        f"Overall mean sigma = {metrics['overall_mean_sigma_t2']:.3f}",
        transform=ax_sigma_t2.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    if int(metrics["n_trials_sigma_t2"]) != int(metrics["n_trials"]):
        ax_sigma_t2.text(
            0.02,
            0.95,
            f"Trials used here = {metrics['n_trials_sigma_t2']}",
            transform=ax_sigma_t2.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )

    ax_delta.bar(
        node_index,
        mean_sigma_delta_by_node,
        yerr=sem_sigma_delta_by_node,
        color="#2ca02c",
        width=0.72,
        error_kw=err_kw,
    )
    ax_delta.set_ylabel(r"Mean $\sigma_{t=0} - \sigma_{final}$")
    ax_delta.spines["top"].set_visible(False)
    ax_delta.spines["right"].set_visible(False)
    ax_delta.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_delta.text(
        0.98,
        0.95,
        f"Overall mean sigma diff = {metrics['overall_mean_sigma_delta']:.3f}",
        transform=ax_delta.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    ax_delta_t1.bar(
        node_index,
        mean_sigma_t1_delta_by_node,
        yerr=sem_sigma_t1_delta_by_node,
        color="#9467bd",
        width=0.72,
        error_kw=err_kw,
    )
    ax_delta_t1.set_xlabel("Node position")
    ax_delta_t1.set_ylabel(r"Mean $\sigma_{t=1} - \sigma_{final}$")
    ax_delta_t1.spines["top"].set_visible(False)
    ax_delta_t1.spines["right"].set_visible(False)
    ax_delta_t1.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_delta_t1.text(
        0.98,
        0.95,
        f"Overall mean sigma diff = {metrics['overall_mean_sigma_t1_delta']:.3f}",
        transform=ax_delta_t1.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    if int(metrics["n_trials_t1"]) != int(metrics["n_trials"]):
        ax_delta_t1.text(
            0.02,
            0.95,
            f"Trials used here = {metrics['n_trials_t1']}",
            transform=ax_delta_t1.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )

    ax_delta_t1.set_xticks(node_index)
    plt.tight_layout()
    fig.subplots_adjust(top=0.97, bottom=0.06, hspace=0.34)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze whether t=0 belief already matches true rewards and has small sigma."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="Xixi",
        help="Original file prefix, e.g. eyeMovement_Yaya_20sessions or explorationEyeTrackDemo_yy250402 or eyeMovement_Xixi_5sessions",
    )
    parser.add_argument(
        "--belief-path",
        type=Path,
        default=None,
        help="Path to *_exploration_belief.joblib. If omitted, the script resolves it from --file-prefix.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to *_clean.joblib. If omitted, the script resolves it from --file-prefix.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_t0_belief_quality.png.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="t=0 Belief Quality After One Observation Update",
        help="Figure title.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.belief_path is not None:
        belief_path = args.belief_path
        file_prefix = _infer_prefix_from_belief_path(belief_path)
    else:
        file_prefix = _normalize_pipeline_prefix(args.file_prefix)
        belief_path = _belief_path_from_prefix(file_prefix)

    data_path = args.data_path if args.data_path is not None else _data_path_from_prefix(file_prefix)

    belief_payload = load_belief_payload(belief_path)
    df = load_trial_dataframe(data_path)
    metrics = compute_t0_belief_quality(belief_payload, df)

    if args.output_path is None:
        output_path = FIGS_DIR / f"{file_prefix}_t0_belief_quality.png"
    else:
        output_path = args.output_path

    saved_path = plot_t0_belief_quality(metrics, output_path, args.title)
    print(f"Belief file: {belief_path}")
    print(f"Data file: {data_path}")
    print(f"Trials used: {metrics['n_trials']}")
    print(f"Overall mean |mu-reward| at t=0: {metrics['overall_mean_abs_error']:.6f}")
    print(f"Overall mean sigma at t=0: {metrics['overall_mean_sigma']:.6f}")
    print(f"Overall mean sigma at t=1: {metrics['overall_mean_sigma_t1']:.6f}")
    print(f"Overall mean sigma at t=2: {metrics['overall_mean_sigma_t2']:.6f}")
    print(f"Overall mean sigma_t0 - sigma_final: {metrics['overall_mean_sigma_delta']:.6f}")
    print(f"Overall mean sigma_t1 - sigma_final: {metrics['overall_mean_sigma_t1_delta']:.6f}")
    print(f"Saved figure: {saved_path}")


if __name__ == "__main__":
    main()
