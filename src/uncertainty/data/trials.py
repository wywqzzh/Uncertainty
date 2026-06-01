"""Trial-level data loading helpers shared by fitting and optimal-agent scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def counts_to_dict(series: pd.Series) -> dict[int, int]:
    """Convert value counts to a JSON/joblib-friendly plain ``dict``."""
    return {int(key): int(value) for key, value in series.value_counts().sort_index().items()}


def filter_dataframe(df: pd.DataFrame, trial_filter: str) -> pd.DataFrame:
    """Filter trials using the project-wide ``all`` / ``correct_only`` convention."""
    if trial_filter == "all":
        filtered = df.copy()
    elif trial_filter == "correct_only":
        filtered = df.loc[df["trial_error"] == 0].copy()
    else:
        raise ValueError(
            f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}."
        )

    if filtered.empty:
        raise ValueError(f"trial_filter={trial_filter!r} produced an empty trial set.")
    return filtered.reset_index(drop=True)


def ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a unique ``trial_uid`` column."""
    if "trial_uid" in df.columns:
        if df["trial_uid"].isna().any():
            raise ValueError("Column 'trial_uid' contains missing values.")
        if df["trial_uid"].duplicated().any():
            raise ValueError("Column 'trial_uid' must be unique.")
        return df.copy()

    df_with_uid = df.copy().reset_index(drop=True)
    df_with_uid.insert(0, "trial_uid", np.arange(1, len(df_with_uid) + 1, dtype=np.int64))
    return df_with_uid


def load_subject_trials(
    joblib_path: str | Path,
    trial_filter: str = "all",
) -> tuple[list[dict], dict[str, Any]]:
    """Load one subject joblib DataFrame and convert it to model trial dicts."""
    path = Path(joblib_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件: {path}")

    df = joblib.load(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"joblib 文件必须包含 DataFrame，当前得到 {type(df).__name__}")
    df = ensure_trial_uid_column(df)

    filtered = filter_dataframe(df, trial_filter)
    trials: list[dict] = []
    for row in filtered.itertuples(index=False):
        node_rewards = np.asarray(row.node_rewards, dtype=np.float64)
        fixation_seq = [int(node) for node in row.fixation_seq]
        chosen_path = tuple(int(node) for node in row.chosen_path)
        trials.append(
            {
                "trial_id": int(row.trial_uid),
                "node_rewards": node_rewards,
                "fixation_seq": fixation_seq,
                "chosen_path": chosen_path,
            }
        )

    metadata = {
        "source_path": str(path.resolve()),
        "n_trials": int(len(filtered)),
        "trial_filter": trial_filter,
        "trial_id_column": "trial_uid",
        "trial_error_counts": counts_to_dict(filtered["trial_error"]),
        "condition_counts": counts_to_dict(filtered["condition"]),
    }
    return trials, metadata
