#!/usr/bin/env python
"""Replay paired histories and summarize model-based belief/decision dynamics."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from analysis.behavior.observable import paired_frames
from uncertainty.experiments.artifacts import DATA_DIR, fit_path, fitted_datasets, save_result
from uncertainty.training.checkpoint import load_fitted_model


def path_index(path, geometry) -> int | None:
    if len(path) != 3:
        return None
    target = np.asarray(path, dtype=np.int64)
    matches = np.flatnonzero(np.all(geometry.paths == target, axis=1))
    return int(matches[0]) if len(matches) else None


def padded_fixations(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    sequences = [tuple(int(node) for node in seq) for seq in frame.fixation_seq]
    lengths = np.asarray([len(seq) for seq in sequences], dtype=np.int64)
    max_length = int(lengths.max(initial=0))
    fixations = np.zeros((len(frame), max_length), dtype=np.int64)
    for row, seq in enumerate(sequences):
        if seq:
            fixations[row, : len(seq)] = seq
    return fixations, lengths


def value_indices(frame: pd.DataFrame, levels: np.ndarray) -> np.ndarray:
    values = np.asarray([tuple(row) for row in frame.node_values], dtype=np.float64)
    matches = values[..., None] == levels[None, None, :]
    if values.shape[1] != 14 or not np.all(matches.sum(axis=-1) == 1):
        raise ValueError("node_values must be 14 values from the model value levels.")
    return matches.argmax(axis=-1).astype(np.int64)


def replay(frame: pd.DataFrame, model, geometry, device: str, batch_size: int) -> SimpleNamespace:
    fixations, lengths = padded_fixations(frame)
    values = value_indices(frame, model.belief.value_levels.detach().cpu().numpy())
    max_length = fixations.shape[1]
    n = len(frame)
    beliefs = np.empty((n, max_length + 1, 14, 6), dtype=np.float64)
    choice_probabilities = np.empty((n, 8), dtype=np.float64)
    stop_log_odds = np.empty((n, max_length + 1), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            batch_values = torch.as_tensor(values[start:stop], dtype=torch.long, device=device)
            batch_fixations = torch.as_tensor(fixations[start:stop], dtype=torch.long, device=device)
            batch_lengths = torch.as_tensor(lengths[start:stop], dtype=torch.long, device=device)
            _, stop_logits, choice_logits, batch_beliefs = model(
                batch_values, batch_fixations, batch_lengths
            )
            beliefs[start:stop] = batch_beliefs.cpu().numpy()
            choice_probabilities[start:stop] = choice_logits.softmax(-1).cpu().numpy()
            stop_log_odds[start:stop] = (stop_logits[..., 1] - stop_logits[..., 0]).cpu().numpy()
    return SimpleNamespace(
        fixations=fixations,
        lengths=lengths,
        beliefs=beliefs,
        choice_probabilities=choice_probabilities,
        stop_log_odds=stop_log_odds,
    )


def belief_stats(beliefs: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.sum(beliefs * levels[None, None, None, :], axis=-1)
    safe = np.clip(beliefs, 1e-300, 1.0)
    entropy = -np.sum(np.where(beliefs > 0, beliefs * np.log(safe), 0.0), axis=-1)
    return means, entropy


def path_values_from_means(means: np.ndarray, geometry) -> np.ndarray:
    return means[..., geometry.paths - 1].sum(axis=-1)


def choice_rows(frame: pd.DataFrame, geometry) -> tuple[np.ndarray, np.ndarray]:
    targets = []
    valid = []
    for path in frame.chosen_path:
        index = path_index(path, geometry)
        valid.append(index is not None)
        targets.append(-1 if index is None else index)
    return np.asarray(targets, dtype=np.int64), np.asarray(valid, dtype=bool)


def trajectory_rows(
    source: str, frame: pd.DataFrame, replayed: SimpleNamespace, model, geometry
) -> pd.DataFrame:
    """One row per observed state, including center and terminal, never padding."""
    levels = model.belief.value_levels.detach().cpu().numpy()
    means, entropy = belief_stats(replayed.beliefs, levels)
    path_values = path_values_from_means(means, geometry)
    best = path_values.max(axis=-1, keepdims=True)
    runner_up = np.partition(path_values, -2, axis=-1)[..., -2, None]
    competitors = np.where(path_values == best, runner_up, best)
    evidence = path_values - competitors
    total_entropy = entropy.sum(axis=-1)
    information = (total_entropy[:, :1] - total_entropy) / (14 * np.log(6.0))
    increment = np.full_like(information, np.nan)
    increment[:, 1:] = np.diff(information, axis=1)
    active = np.arange(means.shape[1])[None, :] <= replayed.lengths[:, None]
    trial, step = np.nonzero(active)
    choices, _ = choice_rows(frame, geometry)
    odds = replayed.stop_log_odds[trial, step]
    stop_increment = np.full_like(replayed.stop_log_odds, np.nan)
    stop_increment[:, 1:] = np.diff(replayed.stop_log_odds, axis=1)
    rows = pd.DataFrame(
        {
            "source": source,
            "trial_uid": frame.trial_uid.to_numpy()[trial],
            "session_id": frame.session_id.astype(str).to_numpy()[trial],
            "length": replayed.lengths[trial],
            "step": step,
            "relative_step": step - replayed.lengths[trial],
            "chosen_path": choices[trial] + 1,
            "chosen_evidence": evidence[trial, step, choices[trial]],
            "information": information[trial, step],
            "information_increment": increment[trial, step],
            "stop_increment": stop_increment[trial, step],
            "stop_log_odds": odds,
            "stop_probability": np.exp(-np.logaddexp(0.0, -odds)),
        }
    )
    for path in range(8):
        rows[f"path_evidence_{path + 1}"] = evidence[trial, step, path]
    return rows


def summarize_trajectories(
    rows: pd.DataFrame, bootstrap_samples: int = 1000, seed: int = 1234
) -> pd.DataFrame:
    """Trial-weighted means with pointwise session-bootstrap 95% intervals.

    Reuse session draws across sources and alignments to preserve paired tasks.
    Each position includes only trials that actually reached that state.
    """
    metrics = ["chosen_evidence", "information", "information_increment", "stop_increment", "stop_log_odds"]
    sessions = sorted(rows.session_id.unique())
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(sessions), np.full(len(sessions), 1 / len(sessions)), size=bootstrap_samples
    )
    records = []
    for alignment in ("step", "relative_step"):
        for source, part in rows.groupby("source", sort=False):
            positions = np.sort(part[alignment].unique())
            index = pd.MultiIndex.from_product([sessions, positions], names=["session_id", alignment])
            grouped = part.groupby(["session_id", alignment])[metrics]
            sums = grouped.sum().reindex(index, fill_value=0).to_numpy()
            counts = grouped.count().reindex(index, fill_value=0).to_numpy()
            sums = sums.reshape(len(sessions), -1)
            counts = counts.reshape(len(sessions), -1)
            totals = counts.sum(axis=0)
            means = np.divide(
                sums.sum(axis=0), totals, out=np.full_like(totals, np.nan, dtype=float), where=totals > 0
            )
            boot_counts = weights @ counts
            boot_sums = weights @ sums
            boot_means = np.divide(
                boot_sums, boot_counts, out=np.full_like(boot_sums, np.nan), where=boot_counts > 0
            )
            for column in np.flatnonzero(totals > 0):
                position, metric = divmod(column, len(metrics))
                lower, upper = np.nanquantile(boot_means[:, column], [0.025, 0.975])
                records.append(
                    {
                        "source": source,
                        "alignment": alignment,
                        "position": int(positions[position]),
                        "metric": metrics[metric],
                        "mean": float(means[column]),
                        "lower": float(lower),
                        "upper": float(upper),
                        "n_trials": int(totals[column]),
                        "n_sessions": int(np.count_nonzero(counts[:, column])),
                    }
                )
    return pd.DataFrame(records)


def _stop_auc_pairs(
    scores: np.ndarray, stopped: np.ndarray, session: np.ndarray, n_sessions: int
) -> np.ndarray:
    """Count ordered stop/continue pairs by session, crediting ties by one half."""
    pairs = np.zeros((n_sessions, n_sessions), dtype=np.float64)
    stop_scores, stop_sessions = scores[stopped], session[stopped]
    continue_scores, continue_sessions = scores[~stopped], session[~stopped]
    order = np.lexsort((continue_scores, continue_sessions))
    continue_scores, continue_sessions = continue_scores[order], continue_sessions[order]
    starts = np.r_[0, np.flatnonzero(np.diff(continue_sessions)) + 1]
    for start, end in zip(starts, np.r_[starts[1:], len(order)]):
        values = continue_scores[start:end]
        lower = np.searchsorted(values, stop_scores, side="left")
        upper = np.searchsorted(values, stop_scores, side="right")
        pairs[:, continue_sessions[start]] = np.bincount(
            stop_sessions, weights=(lower + upper) / 2, minlength=n_sessions
        )
    return pairs


def summarize_stop_diagnostics(
    rows: pd.DataFrame, max_fixations: int, bootstrap_samples: int = 1000, seed: int = 1234
) -> pd.DataFrame:
    """Compare STOP log-odds for stop/continue trials at the same step.

    Both sources exclude every state at or beyond the simulation cap. Means and
    AUC give each trial equal weight; paired session resampling supplies 95%
    percentile intervals. Replicates missing a required class are omitted.
    """
    columns = [
        "source",
        "step",
        "n_stop",
        "n_continue",
        "n_stop_sessions",
        "n_continue_sessions",
        "stop_mean",
        "stop_lower",
        "stop_upper",
        "continue_mean",
        "continue_lower",
        "continue_upper",
        "difference_mean",
        "difference_lower",
        "difference_upper",
        "auc",
        "auc_lower",
        "auc_upper",
    ]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    sessions = sorted(rows.session_id.unique())
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(sessions), np.full(len(sessions), 1 / len(sessions)), size=bootstrap_samples
    )
    session_index = pd.Index(sessions)

    def interval(values: np.ndarray, eligible: bool) -> tuple[float, float]:
        values = values[np.isfinite(values)]
        return tuple(np.quantile(values, [0.025, 0.975])) if eligible and len(values) else (np.nan, np.nan)

    records = []
    selected = rows.loc[(rows.step < max_fixations) & (rows.step <= rows.length)]
    for (source, step), part in selected.groupby(["source", "step"], sort=False):
        stopped = part.step.to_numpy() == part.length.to_numpy()
        scores = part.stop_log_odds.to_numpy(dtype=np.float64)
        session = session_index.get_indexer(part.session_id)
        counts = np.column_stack(
            [np.bincount(session[mask], minlength=len(sessions)) for mask in (stopped, ~stopped)]
        )
        sums = np.column_stack(
            [
                np.bincount(session[mask], weights=scores[mask], minlength=len(sessions))
                for mask in (stopped, ~stopped)
            ]
        )
        totals = counts.sum(axis=0)
        n_sessions = np.count_nonzero(counts, axis=0)
        means = np.divide(sums.sum(axis=0), totals, out=np.full(2, np.nan), where=totals > 0)
        boot_counts, boot_sums = weights @ counts, weights @ sums
        boot_means = np.divide(
            boot_sums, boot_counts, out=np.full_like(boot_sums, np.nan), where=boot_counts > 0
        )
        stop_lower, stop_upper = interval(boot_means[:, 0], n_sessions[0] >= 2)
        continue_lower, continue_upper = interval(boot_means[:, 1], n_sessions[1] >= 2)
        joint_interval = np.count_nonzero(counts.sum(axis=1)) >= 2
        difference_lower, difference_upper = interval(boot_means[:, 0] - boot_means[:, 1], joint_interval)
        auc, auc_lower, auc_upper = np.nan, np.nan, np.nan
        if np.all(totals > 0):
            pairs = _stop_auc_pairs(scores, stopped, session, len(sessions))
            auc = pairs.sum() / np.prod(totals)
            boot_denominator = boot_counts[:, 0] * boot_counts[:, 1]
            boot_auc = np.divide(
                ((weights @ pairs) * weights).sum(axis=1),
                boot_denominator,
                out=np.full(bootstrap_samples, np.nan),
                where=boot_denominator > 0,
            )
            auc_lower, auc_upper = interval(boot_auc, joint_interval)
        records.append(
            dict(
                source=source,
                step=int(step),
                n_stop=int(totals[0]),
                n_continue=int(totals[1]),
                n_stop_sessions=int(n_sessions[0]),
                n_continue_sessions=int(n_sessions[1]),
                stop_mean=means[0],
                stop_lower=stop_lower,
                stop_upper=stop_upper,
                continue_mean=means[1],
                continue_lower=continue_lower,
                continue_upper=continue_upper,
                difference_mean=means[0] - means[1],
                difference_lower=difference_lower,
                difference_upper=difference_upper,
                auc=auc,
                auc_lower=auc_lower,
                auc_upper=auc_upper,
            )
        )
    return pd.DataFrame(records, columns=columns)


def trajectory_metrics(
    rows: pd.DataFrame, dataset: str, max_fixations: int, bootstrap_samples: int = 1000, seed: int = 1234
) -> dict:
    """Keep only the state table, selected summaries and their interpretation metadata."""
    trials = rows.drop_duplicates(["source", "trial_uid"])
    real = trials.loc[trials.source == "real"]
    simulated = trials.loc[trials.source == "model"]
    metadata = pd.DataFrame(
        [
            dict(
                dataset=dataset,
                split="all",
                real_trials=len(real),
                model_trials=len(simulated),
                sessions=real.session_id.nunique(),
                seed=seed,
                bootstrap_samples=bootstrap_samples,
                max_fixations=max_fixations,
                model_at_cap=int((simulated.length >= max_fixations).sum()),
                bootstrap_unit="session",
                model_parameters_used=True,
                path_value="posterior mean reward relative to best alternative; not decision logits or a DDM accumulator",
                information="entropy reduction from the post-center state, divided by 14 log(6)",
                chosen_path="retrospective alignment only; never used to update belief",
                stop_evidence="log_odds comes only from the node-belief network; increments are consecutive differences",
            )
        ]
    )
    return dict(
        trajectories=rows,
        trajectory_summary=summarize_trajectories(rows, bootstrap_samples, seed),
        stop_diagnostics=summarize_stop_diagnostics(rows, max_fixations, bootstrap_samples, seed),
        metadata=metadata,
    )


def compute_dataset(
    dataset: str,
    fit_dir: Path,
    simulation_dir: Path,
    device: str,
    batch_size: int,
    fit_seed: int = 1234,
    bootstrap_samples: int = 1000,
    seed: int = 1234,
    max_fixations: int = 30,
    policy: str = "stochastic",
    simulation_seed: int = 1234,
) -> dict:
    real, simulated = paired_frames(
        dataset, simulation_dir, policy=policy, max_fixations=max_fixations, seed=simulation_seed
    )
    model, geometry, _ = load_fitted_model(fit_path(fit_dir, dataset, fit_seed), device=device)
    parts = []
    for source, frame in (("real", real), ("model", simulated)):
        replayed = replay(frame, model, geometry, device, batch_size)
        parts.append(trajectory_rows(source, frame, replayed, model, geometry))
    rows = pd.concat(parts, ignore_index=True)
    metrics = trajectory_metrics(rows, dataset, max_fixations, bootstrap_samples, seed)
    return metrics


def write_dataset(dataset: str, metrics: dict, output_dir: Path) -> None:
    dataset_dir = output_dir / dataset / "model_based"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    save_result(dataset_dir / "mechanism_metrics.joblib", metrics)
    for name, frame in metrics.items():
        frame.to_csv(dataset_dir / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--fit-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--simulation-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--policy", choices=("deterministic", "stochastic"), default="stochastic")
    parser.add_argument("--simulation-seed", type=int, default=1234)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--fit-seed", type=int, default=1234)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234, help="Session-bootstrap seed.")
    args = parser.parse_args(argv)
    args.simulation_dir = args.simulation_dir or args.fit_dir
    args.output_dir = args.output_dir or args.fit_dir
    torch.set_num_threads(1)
    if args.datasets is None:
        args.datasets = fitted_datasets(args.fit_dir, args.fit_seed)

    for dataset in dict.fromkeys(args.datasets):
        print(f"compute {dataset}", flush=True)
        metrics = compute_dataset(
            dataset,
            args.fit_dir,
            args.simulation_dir,
            args.device,
            args.batch_size,
            args.fit_seed,
            args.bootstrap_samples,
            args.seed,
            args.max_fixations,
            args.policy,
            args.simulation_seed,
        )
        write_dataset(dataset, metrics, args.output_dir)
    print(args.output_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
