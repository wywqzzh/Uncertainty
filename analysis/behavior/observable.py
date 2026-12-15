#!/usr/bin/env python
"""Compare observable behavior on paired real and simulated task trials.

Only task rewards, tree topology, fixation sequences and final choices are used.
All paired legal trials are used; no fitted checkpoint or model is reconstructed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from uncertainty.data.datasets import DATASET_PATHS
from uncertainty.data.splits import select_trials
from uncertainty.experiments.artifacts import DATA_DIR, simulation_path
from uncertainty.task import make_geometry

VALUE_BINS = ("low1-2", "mid3-4", "high5-6")
REWARD_BINS = ("low3-7", "mid8-10", "high11-18")
GAP_BINS = ("0 (tie)", "1", "2", "3+")
ATTENTION_BINS = ("right", "balanced", "left")
FULL_ATTENTION_BINS = tuple(range(-8, 9))
FULL_ATTENTION_MIN_COUNT = 20
SOURCES = ("real", "model")
CURVE_COLUMNS = [
    "analysis",
    "metric",
    "source",
    "x",
    "series",
    "mean",
    "lower",
    "upper",
    "n",
    "n_sessions",
    "raw_n",
    "bootstrap_valid",
    "strata",
]


def event_tables(
    frame: pd.DataFrame, source: str, max_fixations: int = 30
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one row per actual state and one row per completed legal trial."""
    geometry = make_geometry(1.0)
    depths = np.array([0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3])
    left = set(geometry.paths[:4].ravel())
    state_rows, trial_rows = [], []
    for row in frame.itertuples(index=False):
        values = np.asarray(row.node_values)
        sequence = tuple(int(node) for node in row.fixation_seq)
        rewards = values[geometry.paths - 1].sum(axis=1)
        chosen_reward = float(values[np.asarray(row.chosen_path) - 1].sum())
        gap = float(np.sort(rewards)[-1] - np.sort(rewards)[-2])
        total_attention = sum(1 if node in left else -1 for node in sequence)
        early_attention = (
            sum(1 if node in left else -1 for node in sequence[:2]) if len(sequence) >= 2 else np.nan
        )
        trial_rows.append(
            {
                "source": source,
                "trial_uid": row.trial_uid,
                "session_id": str(row.session_id),
                "length": len(sequence),
                "optimal": int(chosen_reward == rewards.max()),
                "regret": float(rewards.max() - chosen_reward),
                "gap": gap,
                "gap_bin": GAP_BINS[min(int(gap), 3)],
                "choose_left": int(int(row.chosen_path[0]) == 1),
                "attention_imbalance": total_attention,
                "early_attention_imbalance": early_attention,
                "side_reward_difference": float(rewards[:4].max() - rewards[4:].max()),
                "max_reward": float(rewards.max()),
                "chosen_reward": chosen_reward,
                "at_simulation_cap": source == "model" and len(sequence) >= max_fixations,
            }
        )
        visited = set()
        for step in range(len(sequence) + 1):
            node = sequence[step - 1] if step else 0
            last_new = int(node not in visited) if step else 0
            if step:
                visited.add(node)
            complete = np.array([set(path).issubset(visited) for path in geometry.paths])
            best_reward = float(rewards[complete].max()) if complete.any() else np.nan
            value = float(values[node - 1]) if step else 0.0
            continuing = step < len(sequence)
            following = sequence[step] if continuing else 0
            state_rows.append(
                {
                    "source": source,
                    "trial_uid": row.trial_uid,
                    "session_id": str(row.session_id),
                    "step": step,
                    "length": len(sequence),
                    "stop": int(not continuing),
                    "last_node": node,
                    "depth": int(depths[node]),
                    "last_value": value,
                    "last_new": last_new,
                    "unique_nodes": len(visited),
                    "complete_paths": int(complete.sum()),
                    "best_complete_reward": best_reward,
                    "value_bin": VALUE_BINS[min((int(value) - 1) // 2, 2)] if step else "center",
                    "complete_reward_bin": (
                        (
                            REWARD_BINS[0]
                            if best_reward <= 7
                            else REWARD_BINS[1] if best_reward <= 10 else REWARD_BINS[2]
                        )
                        if complete.any()
                        else "none"
                    ),
                    "continue": int(continuing),
                    "descend": (
                        int(geometry.descendants[node, following]) if continuing and step else np.nan
                    ),
                    "switch_side": (
                        int(geometry.side[node] != geometry.side[following])
                        if continuing and step
                        else np.nan
                    ),
                    "next_new": int(following not in visited) if continuing and step else np.nan,
                }
            )
    return pd.DataFrame(state_rows), pd.DataFrame(trial_rows)


def bootstrap_weights(sessions: list[str], samples: int, seed: int) -> np.ndarray:
    """Shared session resamples preserve paired task sessions across sources."""
    return (
        np.random.default_rng(seed)
        .multinomial(len(sessions), np.full(len(sessions), 1 / len(sessions)), size=samples)
        .astype(float)
    )


def interval(values: np.ndarray) -> tuple[float, float, int]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return np.nan, np.nan, 0
    lower, upper = np.quantile(finite, [0.025, 0.975])
    return float(lower), float(upper), len(finite)


def standardized_means(sums: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Common-support mean for arrays (..., strata, source/group cells).

    Every estimate, including each bootstrap replicate, recomputes its shared
    strata and their pooled weights. All cells use the same weights.
    """
    common = (counts > 0).all(axis=-1)
    pooled = counts.sum(axis=-1) * common
    total = pooled.sum(axis=-1, keepdims=True)
    weights = np.divide(pooled, total, out=np.zeros_like(pooled, dtype=float), where=total > 0)
    means = np.divide(sums, counts, out=np.zeros_like(sums, dtype=float), where=counts > 0)
    estimates = (means * weights[..., None]).sum(axis=-2)
    estimates = np.where(total > 0, estimates, np.nan)
    return estimates, weights


def raw_curve(
    rows: pd.DataFrame,
    analysis: str,
    metric: str,
    x_column: str,
    positions,
    sessions: list[str],
    weights: np.ndarray,
    series: str = "all",
) -> list[dict]:
    """Trial/event weighted mean and paired cluster-bootstrap interval."""
    result = []
    for source in SOURCES:
        part = rows.loc[rows.source == source]
        for position in positions:
            selected = part.loc[part[x_column] == position, ["session_id", metric]].dropna()
            grouped = (
                selected.groupby("session_id")[metric].agg(["sum", "count"]).reindex(sessions, fill_value=0)
            )
            sums, counts = grouped["sum"].to_numpy(), grouped["count"].to_numpy()
            boot_n = weights @ counts
            boot_mean = np.divide(
                weights @ sums, boot_n, out=np.full(len(weights), np.nan), where=boot_n > 0
            )
            lower, upper, valid = interval(boot_mean)
            n = len(selected)
            result.append(
                dict(
                    analysis=analysis,
                    metric=metric,
                    source=source,
                    x=position,
                    series=series,
                    mean=float(selected[metric].mean()) if n else np.nan,
                    lower=lower,
                    upper=upper,
                    n=n,
                    n_sessions=int((counts > 0).sum()),
                    raw_n=n,
                    bootstrap_valid=valid,
                    strata=0,
                )
            )
    return result


def fixation_count_curve(trials: pd.DataFrame, sessions: list[str], weights: np.ndarray) -> list[dict]:
    """Discrete length probabilities; every bin uses all trials as denominator."""
    rows = trials.copy()
    result = []
    for length in range(int(trials.length.max()) + 1):
        rows["probability"] = (rows.length == length).astype(float)
        rows["fixation_count"] = length
        result.extend(
            raw_curve(rows, "fixation_count", "probability", "fixation_count", [length], sessions, weights)
        )
    return result


def matched_curve(
    rows: pd.DataFrame,
    analysis: str,
    metric: str,
    group: str,
    groups,
    strata: list[str],
    sessions: list[str],
    bootstrap: np.ndarray,
    series: str = "all",
) -> tuple[list[dict], list[dict]]:
    """Standardize groups/sources to exactly the same pooled common-support mix.

    A stratum is kept only if both sources contain all requested groups. Its
    weight is its pooled row frequency across those cells. Each bootstrap
    replicate recomputes its common support and pooled stratum weights.
    """
    rows = rows.loc[rows[group].isin(groups)].dropna(subset=[metric]).copy()
    cell_columns = ["source", group]
    cells = pd.MultiIndex.from_product([SOURCES, groups], names=cell_columns)
    if len(rows):
        counts = (
            rows.groupby(strata + cell_columns)
            .size()
            .unstack(cell_columns, fill_value=0)
            .reindex(columns=cells, fill_value=0)
        )
        common = counts.loc[(counts > 0).all(axis=1)]
    else:
        common = pd.DataFrame(columns=cells)
    if not len(common):
        output = []
        for source in SOURCES:
            for position in groups:
                raw_n = int(((rows.source == source) & (rows[group] == position)).sum())
                output.append(
                    dict(
                        analysis=analysis,
                        metric=metric,
                        source=source,
                        x=position,
                        series=series,
                        mean=np.nan,
                        lower=np.nan,
                        upper=np.nan,
                        n=0,
                        n_sessions=0,
                        raw_n=raw_n,
                        bootstrap_valid=0,
                        strata=0,
                    )
                )
        return output, []
    stratum_weights = common.sum(axis=1).to_numpy(float)
    stratum_weights /= stratum_weights.sum()
    common_keys = list(common.index)
    key_to_index = {
        key if isinstance(key, tuple) else (key,): index for index, key in enumerate(common_keys)
    }
    row_keys = list(rows[strata].itertuples(index=False, name=None))
    rows["stratum_index"] = [key_to_index.get(key, -1) for key in row_keys]
    supported = rows.loc[rows.stratum_index >= 0]
    full_index = pd.MultiIndex.from_product(
        [sessions, range(len(common))], names=["session_id", "stratum_index"]
    )
    result, support = [], []
    cell_data = []
    for source in SOURCES:
        for position in groups:
            selected = supported.loc[(supported.source == source) & (supported[group] == position)]
            grouped = (
                selected.groupby(["session_id", "stratum_index"])[metric]
                .agg(["sum", "count"])
                .reindex(full_index, fill_value=0)
            )
            sums = grouped["sum"].to_numpy(float).reshape(len(sessions), len(common))
            counts = grouped["count"].to_numpy(float).reshape(len(sessions), len(common))
            cell_data.append((source, position, selected, sums, counts))
    sums = np.stack([cell[3] for cell in cell_data], axis=-1)
    counts = np.stack([cell[4] for cell in cell_data], axis=-1)
    means, _ = standardized_means(sums.sum(0), counts.sum(0))
    boot_sums = np.einsum("bs,skc->bkc", bootstrap, sums)
    boot_counts = np.einsum("bs,skc->bkc", bootstrap, counts)
    boot_means, _ = standardized_means(boot_sums, boot_counts)
    for cell_index, (source, position, selected, sums, counts) in enumerate(cell_data):
        lower, upper, valid = interval(boot_means[:, cell_index])
        raw_n = int(((rows.source == source) & (rows[group] == position)).sum())
        result.append(
            dict(
                analysis=analysis,
                metric=metric,
                source=source,
                x=position,
                series=series,
                mean=float(means[cell_index]),
                lower=lower,
                upper=upper,
                n=len(selected),
                n_sessions=int(np.any(counts > 0, axis=1).sum()),
                raw_n=raw_n,
                bootstrap_valid=valid,
                strata=len(common),
            )
        )
        for index, key in enumerate(common_keys):
            support.append(
                dict(
                    analysis=analysis,
                    metric=metric,
                    series=series,
                    source=source,
                    x=position,
                    stratum=repr(key),
                    stratum_columns=",".join(strata),
                    weight=float(stratum_weights[index]),
                    n=int(counts[:, index].sum()),
                )
            )
    return result, support


def aggregate_curves(
    states: pd.DataFrame,
    trials: pd.DataFrame,
    bootstrap_samples: int = 1000,
    seed: int = 1234,
    max_fixations: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute observable descriptive and common-support standardized curves."""
    sessions = sorted(trials.session_id.unique())
    weights = bootstrap_weights(sessions, bootstrap_samples, seed)
    curves, support = [], []
    curves.extend(fixation_count_curve(trials, sessions, weights))
    steps = sorted(states.step.unique())
    risk_states = states.loc[states.step < max_fixations]
    curves.extend(
        raw_curve(
            risk_states, "hazard", "stop", "step", sorted(risk_states.step.unique()), sessions, weights
        )
    )
    for metric in ("unique_nodes", "complete_paths"):
        curves.extend(raw_curve(states, "coverage", metric, "step", steps, sessions, weights))
    for depth in (1, 2, 3):
        part = risk_states.loc[risk_states.depth == depth]
        for metric in ("stop", "descend", "switch_side", "next_new"):
            selected = part if metric == "stop" else part.loc[part["continue"] == 1]
            values, cells = matched_curve(
                selected,
                "reward_search",
                metric,
                "value_bin",
                VALUE_BINS,
                ["step", "last_node", "last_new"],
                sessions,
                weights,
                f"depth{depth}",
            )
            curves.extend(values)
            support.extend(cells)
    values, cells = matched_curve(
        risk_states.loc[risk_states.complete_paths > 0],
        "complete_hazard",
        "stop",
        "complete_reward_bin",
        REWARD_BINS,
        ["step", "complete_paths", "last_node"],
        sessions,
        weights,
    )
    curves.extend(values)
    support.extend(cells)
    complete = risk_states.copy()
    complete["complete_count_bin"] = complete.complete_paths.map(lambda n: str(n) if n < 3 else "3+")
    # This secondary curve is deliberately raw: completion is structurally
    # impossible at early steps, making exact four-way matching inappropriate.
    curves.extend(
        raw_curve(
            complete,
            "complete_status",
            "stop",
            "complete_count_bin",
            ("0", "1", "2", "3+"),
            sessions,
            weights,
        )
    )
    for metric in ("optimal", "regret", "length"):
        curves.extend(raw_curve(trials, "difficulty", metric, "gap_bin", GAP_BINS, sessions, weights))
    cdf = trials.copy()
    for regret in range(16):
        cdf["cdf"] = (cdf.regret <= regret).astype(float)
        cdf["regret_threshold"] = regret
        curves.extend(raw_curve(cdf, "regret_cdf", "cdf", "regret_threshold", [regret], sessions, weights))
    for series, column in (("full", "attention_imbalance"), ("early2", "early_attention_imbalance")):
        attention = trials.loc[trials[column].notna()].copy()
        if series == "full":
            attention["attention_bin"] = (
                attention[column].clip(FULL_ATTENTION_BINS[0], FULL_ATTENTION_BINS[-1]).astype(int)
            )
            frequency = (
                attention.groupby(["attention_bin", "source"]).size().unstack("source", fill_value=0)
            )
            frequency = frequency.reindex(index=FULL_ATTENTION_BINS, columns=SOURCES, fill_value=0)
            groups = frequency.index[frequency.min(axis=1) >= FULL_ATTENTION_MIN_COUNT].tolist()
        else:
            attention["attention_bin"] = attention[column].map(
                lambda n: "left" if n > 0 else "right" if n < 0 else "balanced"
            )
            groups = ATTENTION_BINS
        values, cells = matched_curve(
            attention,
            "gaze_choice",
            "choose_left",
            "attention_bin",
            groups,
            ["side_reward_difference"],
            sessions,
            weights,
            series,
        )
        if series == "full":
            # Sparse tails must not remove the shared support of estimable bins.
            for source in SOURCES:
                for group in FULL_ATTENTION_BINS:
                    if group not in groups:
                        values.append(
                            dict(
                                analysis="gaze_choice",
                                metric="choose_left",
                                source=source,
                                x=group,
                                series=series,
                                mean=np.nan,
                                lower=np.nan,
                                upper=np.nan,
                                n=0,
                                n_sessions=0,
                                raw_n=int(frequency.loc[group, source]),
                                bootstrap_valid=0,
                                strata=0,
                            )
                        )
            values.sort(key=lambda row: (SOURCES.index(row["source"]), row["x"]))
        curves.extend(values)
        support.extend(cells)
    return pd.DataFrame(curves, columns=CURVE_COLUMNS), pd.DataFrame(support)


def paired_frames(
    dataset: str,
    simulation_dir: Path,
    *,
    policy: str = "stochastic",
    max_fixations: int = 30,
    seed: int = 1234,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select legal real tasks and the exact same simulated task identifiers."""
    model = joblib.load(simulation_path(simulation_dir, dataset, policy, max_fixations, seed))
    real = select_trials(
        joblib.load(DATASET_PATHS[dataset]), dataset, model.attrs.get("reveal_radius_filter")
    )
    model = model.set_index("trial_uid").loc[real.trial_uid].reset_index()
    if not np.array_equal(real.trial_uid.to_numpy(), model.trial_uid.to_numpy()):
        raise ValueError("Real and simulated task identifiers differ.")
    if not model.choice_valid.all():
        raise ValueError("Simulation contains an invalid final path.")
    if any(tuple(a) != tuple(b) for a, b in zip(real.node_values, model.node_values)):
        raise ValueError("Real and simulated task rewards differ.")
    return real, model


def compute_dataset(
    dataset: str,
    simulation_dir: Path,
    output_dir: Path,
    seed: int,
    bootstrap_samples: int,
    max_fixations: int = 30,
    policy: str = "stochastic",
    simulation_seed: int = 1234,
) -> Path:
    real, model = paired_frames(
        dataset, simulation_dir, policy=policy, max_fixations=max_fixations, seed=simulation_seed
    )
    real_states, real_trials = event_tables(real, "real", max_fixations)
    model_states, model_trials = event_tables(model, "model", max_fixations)
    states = pd.concat([real_states, model_states], ignore_index=True)
    trials = pd.concat([real_trials, model_trials], ignore_index=True)
    curves, support = aggregate_curves(states, trials, bootstrap_samples, seed, max_fixations)
    metadata = pd.DataFrame(
        [
            dict(
                dataset=dataset,
                split="all",
                seed=seed,
                bootstrap_samples=bootstrap_samples,
                bootstrap_unit="session",
                matching_weights="pooled common-support weights recomputed per replicate",
                bootstrap_missing_strata="recompute common support; exclude replicate only if no shared stratum",
                real_trials=len(real),
                model_trials=len(model),
                sessions=real.session_id.nunique(),
                reward_search_strata="step,last_node,last_new",
                complete_hazard_strata="step,complete_paths,last_node",
                gaze_choice_strata="side_reward_difference",
                complete_status="raw unstandardized secondary summary",
                full_attention_bins=str(FULL_ATTENTION_BINS),
                full_attention_min_raw_count=FULL_ATTENTION_MIN_COUNT,
                max_fixations=max_fixations,
                model_at_cap=int(model_trials.at_simulation_cap.sum()),
                real_at_or_above_cap=int((real_trials.length >= max_fixations).sum()),
                stop_endpoint="STOP and reward_search use step < max_fixations for both sources; cap endpoint is censored",
                simulation_dir=str(simulation_dir),
                model_parameters_used=False,
            )
        ]
    )
    tables = dict(states=states, trials=trials, curves=curves, support=support, metadata=metadata)
    destination = output_dir / dataset / "observable"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    path = destination / "observable_metrics.joblib"
    joblib.dump(tables, path, compress=3)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_PATHS), choices=list(DATASET_PATHS))
    parser.add_argument("--result-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--simulation-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--policy", choices=("deterministic", "stochastic"), default="stochastic")
    parser.add_argument("--simulation-seed", type=int, default=1234)
    args = parser.parse_args()
    simulation_dir = args.simulation_dir or args.result_dir
    output_dir = args.output_dir or args.result_dir
    for dataset in args.datasets:
        path = compute_dataset(
            dataset,
            simulation_dir,
            output_dir,
            args.seed,
            args.bootstrap_samples,
            args.max_fixations,
            args.policy,
            args.simulation_seed,
        )
        print(path, flush=True)


if __name__ == "__main__":
    main()
