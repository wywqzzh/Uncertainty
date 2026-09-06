#!/usr/bin/env python
"""Plot only selected high-quality categorical fits, with teacher-forced diagnostics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

# Set single-thread execution before importing numerical libraries.
from scripts.descriptive.categorical.fit_multiseed import load_data

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from uncertainty.categorical import CategoricalParams, observation_matrix, parse_model_config, run_model
from uncertainty.task import make_geometry

DEFAULT_RESULTS = PROJECT_ROOT / "exploration" / "categorical_uniform_gamma100_reg001" / "data"
DEFAULT_FIGURES = PROJECT_ROOT / "exploration" / "categorical_uniform_gamma100_reg001" / "figs"


def _nll(payload: dict) -> float:
    return float(payload["fit_result"]["score"]["exploration_nll"])


def _objective(payload: dict) -> float:
    return _nll(payload) + float(payload["fit_result"].get("regularization_penalty", 0.0))


def _load_results(directory: Path) -> list[dict]:
    results = []
    for path in sorted(directory.glob("*.joblib")):
        payload = joblib.load(path)
        if payload.get("schema_version") != "categorical-exploration-v3-uniform":
            raise ValueError(f"Result model version mismatch: {path}. "
                             "Old observation-model parameters cannot be replayed with the uniform-mixture model.")
        if np.isfinite(_objective(payload)):
            results.append(payload)
    if not results:
        raise ValueError(f"No finite categorical results in {directory}")
    return sorted(results, key=lambda item: (_objective(item), item["fit_seed"]))


def _select_first_basin(results: list[dict]) -> list[dict]:
    """Keep fits before the FIRST gap exceeding the established threshold."""
    ordered = sorted((r for r in results if np.isfinite(_objective(r))), key=_objective)
    if len(ordered) < 2:
        return ordered
    gaps = np.diff([_objective(r) for r in ordered])
    median = float(np.median(gaps))
    threshold = max(2.0, median + 10.0 * 1.4826 * np.median(np.abs(gaps - median)))
    jumps = np.flatnonzero(gaps > threshold)
    return ordered[: int(jumps[0]) + 1] if jumps.size else ordered


def _params(payload: dict) -> CategoricalParams:
    values = dict(payload["fit_result"]["params"])
    if values.get("beta_class") is not None:
        values["beta_class"] = tuple(values["beta_class"])
    return CategoricalParams(**values)


def _flat_params(payload: dict) -> dict[str, float]:
    values = {}
    for name, value in payload["fit_result"]["params"].items():
        if name == "beta_class" and value is not None:
            values.update({f"beta_class{i}": float(v) for i, v in enumerate(value, 1)})
        elif value is not None:
            values[name] = float(value)
    return values


def replay_metrics(selected: list[dict], data, geometry, model) -> dict:
    """Aggregate trials within each seed, then retain only small seed-level summaries."""
    step_count = np.array([(data.lengths > step).sum() for step in range(data.max_fixations)])
    state_count = np.r_[data.trial_count, data.trial_count, step_count]
    metrics = {name: [] for name in (
        "accuracy", "step_nll", "overall_accuracy", "node_value", "node_uncertainty",
        "confusion", "terminal_belief", "replay_nll",
    )}
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    targets = data.fixations[active] - 1
    rows = np.flatnonzero(data.lengths > 0)

    for payload in selected:
        expected_config = {**selected[0]["config"],
                           "fit": {**selected[0]["config"]["fit"], "seed": payload["fit_seed"]}}
        if payload["config"] != expected_config or not np.array_equal(payload["trial_ids"], data.trial_ids):
            raise ValueError("Selected fits must use the same model configuration and trial IDs.")
        run = run_model(data, geometry, model, _params(payload))
        if payload.get("schema_version") != "categorical-exploration-v3-uniform":
            raise ValueError("Replay model version does not match the requested evaluation.")
        if (abs(run.score.exploration_nll - _nll(payload)) >= 1e-8
                or run.score.prediction_count != int(step_count.sum())):
            raise ValueError(f"Replay score differs from saved fit: seed={payload['fit_seed']}")

        predictions = np.argmax(run.fixation_probabilities[active], axis=1)
        metrics["overall_accuracy"].append(float(np.mean(predictions == targets)))
        metrics["replay_nll"].append(run.score.exploration_nll)
        accuracy, losses = [], []
        node_value, node_uncertainty = [], []
        for step in range(data.max_fixations):
            present = data.lengths > step
            probabilities = run.fixation_probabilities[present, step]
            target = data.fixations[present, step] - 1
            accuracy.append(np.mean(np.argmax(probabilities, axis=1) == target))
            losses.append(np.mean(-np.log(np.maximum(
                probabilities[np.arange(len(target)), target], 1e-300))))
        for state in range(data.max_fixations + 2):
            present = np.ones(data.trial_count, dtype=bool) if state < 2 else data.lengths >= state - 1
            node_value.append(run.value_trajectory[present, state].mean(axis=0))
            node_uncertainty.append(run.uncertainty_trajectory[present, state].mean(axis=0))

        confusion = np.zeros((14, 14))
        np.add.at(confusion, (targets, predictions), 1)
        denominator = confusion.sum(axis=1, keepdims=True)
        confusion = np.divide(confusion, denominator, out=np.full_like(confusion, np.nan),
                              where=denominator > 0)
        terminal = run.belief_trajectory[rows, data.lengths[rows] + 1]
        truth = data.value_indices[rows]
        terminal_by_value = np.full((6, 6), np.nan)
        for value in range(6):
            if np.any(truth == value):
                terminal_by_value[value] = terminal[truth == value].mean(axis=0)

        for name, value in (("accuracy", accuracy), ("step_nll", losses),
                            ("node_value", node_value), ("node_uncertainty", node_uncertainty),
                            ("confusion", confusion), ("terminal_belief", terminal_by_value)):
            metrics[name].append(value)
        del run

    result = {name: np.asarray(value) for name, value in metrics.items()}
    result.update(step_count=step_count, state_count=state_count)
    return result


def _load_trial_paths(path: Path, trial_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return chosen and optimal paths in the same order as the replay data."""
    frame = joblib.load(path)
    frame = frame.loc[frame["choice_valid"]].set_index("trial_uid", drop=False)
    ordered = frame.loc[trial_ids]
    if not np.array_equal(ordered["trial_uid"].to_numpy(dtype=np.int64), trial_ids):
        raise ValueError("Processed trial IDs do not match categorical replay data.")
    chosen = np.asarray(ordered["chosen_path"].tolist(), dtype=np.int64)
    optimal = np.asarray(ordered["optimal_path"].tolist(), dtype=np.int64)
    if chosen.shape != (len(trial_ids), 3) or optimal.shape != (len(trial_ids), 3):
        raise ValueError("Chosen and optimal paths must have shape (N, 3).")
    return chosen, optimal


def _bootstrap_summary(values: np.ndarray, rng: np.random.Generator,
                       draws: int = 2000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and trial-bootstrap 95% interval for an (N, C) array."""
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, None]
    mean = samples.mean(axis=0)
    bootstrap = np.empty((draws, samples.shape[1]), dtype=np.float64)
    for start in range(0, draws, 200):
        stop = min(start + 200, draws)
        indices = rng.integers(0, len(samples), size=(stop - start, len(samples)))
        bootstrap[start:stop] = samples[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap, (0.025, 0.975), axis=0)
    return mean, lower, upper


def belief_metrics(payload: dict, data, geometry, model,
                   chosen_paths: np.ndarray, optimal_paths: np.ndarray) -> dict:
    """Replay the best fit and summarize belief dynamics across trials."""
    run = run_model(data, geometry, model, _params(payload))
    if abs(run.score.exploration_nll - _nll(payload)) >= 1e-8:
        raise ValueError(f"Best-fit replay score differs from saved fit: seed={payload['fit_seed']}")

    rng = np.random.default_rng(20260906)
    states = data.max_fixations + 2
    overall_mean, overall_low, overall_high = [], [], []
    chosen_mean, chosen_low, chosen_high = [], [], []
    optimal_mean, optimal_low, optimal_high = [], [], []
    node_mean, state_count = [], []
    for state in range(states):
        present = np.ones(data.trial_count, dtype=bool) if state < 2 else data.lengths >= state - 1
        entropy = run.uncertainty_trajectory[present, state]
        state_count.append(int(present.sum()))
        node_mean.append(entropy.mean(axis=0))

        summary = _bootstrap_summary(entropy.mean(axis=1), rng)
        overall_mean.append(summary[0][0])
        overall_low.append(summary[1][0])
        overall_high.append(summary[2][0])

        rows = np.arange(len(entropy))[:, None]
        for paths, means, lows, highs in (
            (chosen_paths[present], chosen_mean, chosen_low, chosen_high),
            (optimal_paths[present], optimal_mean, optimal_low, optimal_high),
        ):
            summary = _bootstrap_summary(entropy[rows, paths - 1], rng)
            means.append(summary[0])
            lows.append(summary[1])
            highs.append(summary[2])

    rows = np.flatnonzero(data.lengths > 0)
    terminal = run.belief_trajectory[rows, data.lengths[rows] + 1]
    truth = data.value_indices[rows]
    terminal_mean = np.full((6, 6), np.nan)
    terminal_std = np.full((6, 6), np.nan)
    for value in range(6):
        values = terminal[truth == value]
        if len(values):
            terminal_mean[value] = values.mean(axis=0)
            terminal_std[value] = values.std(axis=0)

    return {
        "overall_mean": np.asarray(overall_mean),
        "overall_low": np.asarray(overall_low),
        "overall_high": np.asarray(overall_high),
        "chosen_mean": np.asarray(chosen_mean),
        "chosen_low": np.asarray(chosen_low),
        "chosen_high": np.asarray(chosen_high),
        "optimal_mean": np.asarray(optimal_mean),
        "optimal_low": np.asarray(optimal_low),
        "optimal_high": np.asarray(optimal_high),
        "node_mean": np.asarray(node_mean),
        "terminal_mean": terminal_mean,
        "terminal_std": terminal_std,
        "state_count": np.asarray(state_count),
    }


def _figure(title: str, context: str):
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    figure.suptitle(f"{title}\n{context}", fontsize=13)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    return figure, axes.flat


def _save(figure, path: Path, note: str) -> None:
    figure.supxlabel(note, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)
    print(f"saved {path}", flush=True)


def _seed_line(axis, x, values, title: str) -> None:
    axis.plot(x, np.mean(values, axis=0), color="#315b8a",
              marker="o" if len(x) <= 30 else None, markersize=3)
    if len(values) > 1:
        mean, std = values.mean(axis=0), values.std(axis=0)
        axis.fill_between(x, mean - std, mean + std, color="#315b8a", alpha=.18)
    axis.set_title(title)
    axis.grid(axis="y", alpha=.2)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))


def _matrix(axis, values, title: str, xlabel: str, ylabel: str, labels=None):
    artist = axis.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_xticks(np.arange(values.shape[1]), labels if labels is not None else np.arange(1, values.shape[1] + 1))
    axis.set_yticks(np.arange(values.shape[0]), labels if labels is not None else np.arange(1, values.shape[0] + 1))
    axis.figure.colorbar(artist, ax=axis, label="Probability", shrink=.8)
    if values.size <= 36:
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            axis.text(column, row, f"{value:.2f}" if np.isfinite(value) else "NA",
                      ha="center", va="center", color="white" if value > .55 else "#252525", fontsize=9)


def plot_parameters(selected: list[dict], output: Path, context: str, note: str) -> None:
    figure, axes = _figure("Selected-fit parameters", context)
    rank_axis, noise_axis, beta_axis, boundary_axis = axes
    losses = np.array([_objective(r) for r in selected])
    regularized = selected[0]["config"]["fit"].get("regularization", {}).get("gamma_lambda", 0.) > 0
    loss_label = "NLL + gamma penalty" if regularized else "NLL"
    rank_axis.plot(np.arange(1, len(selected) + 1), losses - losses.min(), "o-", color="#315b8a", markersize=4)
    rank_axis.set(title=f"Saved fit {loss_label}; best = {losses.min():,.3f}",
                  xlabel="Rank within selected fits", ylabel=f"{loss_label} - best")
    rank_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    rank_axis.set_ylim(bottom=0, top=max(1., (losses.max() - losses.min()) * 1.1))
    if len(selected) == 1:
        rank_axis.clear()
        rank_axis.axis("off")
        rank_axis.set_title("Selected fit")
        result = selected[0]["fit_result"]
        count = result["score"]["prediction_count"]
        rows = [["Fit seed", str(selected[0]["fit_seed"])],
                ["Saved fit NLL", f"{losses[0]:,.3f}"],
                ["Saved NLL / prediction", f"{losses[0] / count:.4f}"],
                ["Free parameters", str(len(result["free_parameter_names"]))],
                ["Cross-seed variability", "Not estimable (one fit)"]]
        table = rank_axis.table(cellText=rows, cellLoc="left", bbox=[.02, .18, .96, .67],
                                colWidths=[.52, .48])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for cell in table.get_celld().values():
            cell.set_edgecolor("#dddddd")
            cell.set_linewidth(.6)
    flat = [_flat_params(r) for r in selected]
    names = list(flat[0])
    matrix = np.array([[r[name] for name in names] for r in flat])
    for axis, family, title in ((noise_axis, [n for n in names if not n.startswith("beta")], "Observation parameters"),
                                (beta_axis, [n for n in names if n.startswith("beta")], "Policy coefficients")):
        indices = [names.index(n) for n in family]
        values = matrix[:, indices]
        labels = [f"{name}  ({values[:, i].mean():.4g})" for i, name in enumerate(family)]
        axis.barh(np.arange(len(family)), values.mean(axis=0),
                  xerr=values.std(axis=0) if len(selected) > 1 else None,
                  color="#315b8a", capsize=3)
        axis.set_yticks(np.arange(len(family)), labels)
        axis.invert_yaxis()
        axis.axvline(0, color="#555555", linewidth=.8)
        axis.set(title=title, xlabel="Parameter value")
        axis.grid(axis="x", alpha=.2)
    rules = selected[0]["config"]["fit"]["parameters"]
    free_names = list(selected[0]["fit_result"]["free_parameter_names"])
    hits = []
    for name in free_names:
        low, high = rules[name]["bounds"]
        values = matrix[:, names.index(name)]
        tolerance = (high - low) * .01
        hits.append(((values <= low + tolerance).mean(), (values >= high - tolerance).mean()))
    hits = np.asarray(hits).reshape(-1, 2)
    positions = np.arange(len(free_names))
    boundary_axis.barh(positions - .18, hits[:, 0], height=.36, color="#315b8a", label="Lower bound")
    boundary_axis.barh(positions + .18, hits[:, 1], height=.36, facecolor="white",
                       edgecolor="#b77722", hatch="//", label="Upper bound")
    boundary_axis.set_yticks(positions, free_names)
    boundary_axis.invert_yaxis()
    boundary_axis.set(title="Boundary hits (within 1% of allowed range)", xlabel="Fraction of selected fits", xlim=(0, 1.12))
    boundary_axis.xaxis.set_major_formatter(PercentFormatter(1))
    boundary_axis.legend(loc="lower right", fontsize=8)
    _save(figure, output / "parameter_diagnostics.png", note)


def plot_predictions(metrics: dict, output: Path, context: str, note: str) -> None:
    figure, axes = _figure("Exploration prediction", context + " | in-sample teacher forcing")
    accuracy_axis, loss_axis, count_axis, confusion_axis = axes
    steps = np.arange(1, len(metrics["step_count"]) + 1)
    overall = metrics["overall_accuracy"]
    spread = f" +/- {overall.std():.2%}" if len(overall) > 1 else ""
    _seed_line(accuracy_axis, steps, metrics["accuracy"],
               f"Top-1 accuracy; overall = {overall.mean():.2%}{spread}")
    accuracy_axis.axhline(1 / 14, color="#777777", linestyle=":", label="Uniform chance: 1/14")
    accuracy_axis.set(xlabel="Actual fixation number", ylabel="Accuracy", ylim=(0, 1))
    accuracy_axis.yaxis.set_major_formatter(PercentFormatter(1))
    accuracy_axis.legend(fontsize=8)
    _seed_line(loss_axis, steps, metrics["step_nll"], "Mean NLL per prediction")
    loss_axis.set(xlabel="Actual fixation number", ylabel="NLL (nats)")
    loss_axis.axhline(np.log(14), color="#777777", linestyle=":", label="Uniform prediction")
    loss_axis.legend(fontsize=8)
    count_axis.bar(steps, metrics["step_count"], color="#315b8a")
    count_axis.set(title="Prediction support", xlabel="Actual fixation number", ylabel="Number of trials")
    count_axis.set_xticks(steps)
    for step, count in zip(steps, metrics["step_count"]):
        count_axis.text(step, count, str(count), ha="center", va="bottom", fontsize=8)
    count_axis.set_ylim(0, metrics["step_count"].max() * 1.15)
    _matrix(confusion_axis, metrics["confusion"].mean(axis=0),
            "Top-1 predictions by observed node", "Predicted node", "Observed node")
    _save(figure, output / "prediction_diagnostics.png", note)


def _trajectory(axis, states: np.ndarray, mean: np.ndarray, lower: np.ndarray,
                upper: np.ndarray, title: str, labels: list[str]) -> None:
    colors = ("#315b8a", "#b54a3a", "#42855b")
    series = mean[:, None] if mean.ndim == 1 else mean
    low = lower[:, None] if lower.ndim == 1 else lower
    high = upper[:, None] if upper.ndim == 1 else upper
    names = ("Path position 1", "Path position 2", "Path position 3")
    for index in range(series.shape[1]):
        label = None if series.shape[1] == 1 else names[index]
        axis.plot(states, series[:, index], color=colors[index], marker="o", markersize=3,
                  label=label)
        axis.fill_between(states, low[:, index], high[:, index], color=colors[index], alpha=.16)
    axis.set(title=title, xlabel="Belief after each observation",
             ylabel="Entropy / log(6)", ylim=(0, 1.02))
    axis.set_xticks(states, labels, rotation=45)
    axis.grid(axis="y", alpha=.2)
    if series.shape[1] > 1:
        axis.legend(fontsize=8)


def _terminal_belief_matrix(axis, mean: np.ndarray, std: np.ndarray,
                            labels: np.ndarray) -> None:
    artist = axis.imshow(mean, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axis.set(title="Belief after each trial's last fixation",
             xlabel="Belief value category", ylabel="True value")
    axis.set_xticks(np.arange(6), labels)
    axis.set_yticks(np.arange(6), labels)
    axis.figure.colorbar(artist, ax=axis, label="Mean probability", shrink=.8)
    for row, column in np.ndindex(mean.shape):
        axis.text(column, row, f"{mean[row, column]:.2f}\n+/-{std[row, column]:.2f}",
                  ha="center", va="center", fontsize=7,
                  color="white" if mean[row, column] > .55 else "#252525")


def plot_beliefs(metrics: dict, model, output: Path, context: str, note: str) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(17, 10), layout="constrained")
    figure.suptitle(f"Categorical belief dynamics\n{context}", fontsize=13)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    states = np.arange(len(metrics["overall_mean"]))
    labels = ["Prior", "Center"] + [f"F{i}" for i in range(1, len(states) - 1)]

    _trajectory(axes[0, 0], states, metrics["overall_mean"], metrics["overall_low"],
                metrics["overall_high"], "Mean entropy across all 14 nodes", labels)
    artist = axes[0, 1].imshow(metrics["node_mean"].T, cmap="Blues", aspect="auto",
                              vmin=0, vmax=1)
    axes[0, 1].set(title="Mean entropy at each node", ylabel="Node ID", xlabel="Belief state")
    axes[0, 1].set_yticks(np.arange(14), np.arange(1, 15))
    axes[0, 1].set_xticks(states, labels, rotation=45)
    figure.colorbar(artist, ax=axes[0, 1], label="Entropy / log(6)", shrink=.8)
    _trajectory(axes[0, 2], states, metrics["chosen_mean"], metrics["chosen_low"],
                metrics["chosen_high"], "Entropy along each trial's chosen path", labels)
    _trajectory(axes[1, 0], states, metrics["optimal_mean"], metrics["optimal_low"],
                metrics["optimal_high"], "Entropy along each trial's optimal path", labels)
    _terminal_belief_matrix(axes[1, 1], metrics["terminal_mean"], metrics["terminal_std"],
                            model.value_levels)
    axes[1, 2].bar(states, metrics["state_count"], color="#315b8a")
    axes[1, 2].set(title="Trial support at each belief state", xlabel="Belief state",
                   ylabel="Number of trials")
    axes[1, 2].set_xticks(states, labels, rotation=45)
    axes[1, 2].grid(axis="y", alpha=.2)
    _save(figure, output / "belief_diagnostics.png", note)


def plot_observation(selected: list[dict], geometry, model, output: Path, context: str, note: str) -> None:
    figure, axes = _figure("Categorical observation model", context)
    axes = list(axes)
    maximum = float(geometry.distances.max())
    distances = np.linspace(0, maximum, 201)
    params = [_params(r) for r in selected]
    curves = np.asarray([1 / 6 + (p.q_near - 1 / 6) *
                         (p.a_far + (1 - p.a_far) * (1 - distances / maximum) ** p.gamma)
                         for p in params])
    _seed_line(axes[0], distances, curves, "Probability of perceiving the correct value")
    axes[0].set(xlabel="Task distance", ylabel="q(d)", ylim=(0, 1))
    axes[0].axhline(1 / 6, color="#777777", linestyle=":", label="Uniform guessing: 1/6")
    axes[0].legend(fontsize=8)
    for axis, distance, label in zip(axes[1:], (0, maximum / 2, maximum), ("At fixation", "Half maximum distance", "Maximum distance")):
        matrices = np.array([observation_matrix(distance, maximum, model.confusion, p.q_near, p.a_far, p.gamma) for p in params])
        _matrix(axis, matrices.mean(axis=0), f"{label}: d={distance:.3f}",
                "True value (columns sum to 1)", "Perceived value", labels=model.value_levels)
    _save(figure, output / "observation_diagnostics.png", note)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--top-count", type=int,
                        help="Explicit top-N override; default uses the first significant optimization-loss jump.")
    args = parser.parse_args(argv)
    if args.top_count is not None and args.top_count < 1:
        parser.error("--top-count must be positive")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    for dataset in dict.fromkeys(args.datasets):
        results = _load_results(args.results_dir / dataset)
        if args.top_count is not None and args.top_count > len(results):
            parser.error(f"--top-count exceeds available fits for {dataset}")
        selected = results[:args.top_count] if args.top_count is not None else _select_first_basin(results)
        rule = f"explicit top {args.top_count}" if args.top_count is not None else "first significant optimization-loss jump"
        configuration = selected[0]["config"]
        geometry = make_geometry(float(configuration["task"]["scale"]))
        model = parse_model_config(configuration["model"])
        data_path = args.data_dir / f"{dataset}.joblib"
        data = load_data(data_path, geometry, model)
        if any(r["dataset"] != dataset for r in selected):
            raise ValueError("Result dataset does not match the requested dataset.")
        metrics = replay_metrics(selected, data, geometry, model)
        chosen_paths, optimal_paths = _load_trial_paths(data_path, data.trial_ids)
        beliefs = belief_metrics(selected[0], data, geometry, model, chosen_paths, optimal_paths)
        context = f"{dataset} | {len(selected)}/{len(results)} fits | {data.trial_count:,} trials | {int(data.lengths.sum()):,} predictions"
        gamma_lambda = configuration["fit"].get("regularization", {}).get("gamma_lambda", 0.)
        note = f"Selection: {rule}; gamma lambda={gamma_lambda:g}. "
        note += ("Intervals: +/- 1 population SD across selected seeds (not SEM or confidence intervals)."
                 if len(selected) > 1 else "One selected seed: cross-seed variability cannot be estimated; no error bars.")
        print(f"{dataset}: selected seeds = {[r['fit_seed'] for r in selected]}", flush=True)
        overall = metrics["overall_accuracy"]
        print(f"Saved fit NLL range={min(map(_nll, selected)):.6f}..{max(map(_nll, selected)):.6f}; "
              f"entropy replay NLL range={metrics['replay_nll'].min():.6f}..{metrics['replay_nll'].max():.6f}; "
              f"accuracy mean={overall.mean():.6f}; "
              f"accuracy SD={overall.std() if len(selected) > 1 else 'not estimable'}", flush=True)
        output = args.output_dir / dataset
        plot_parameters(selected, output, context, note)
        plot_predictions(metrics, output, context, note)
        belief_context = f"{dataset} | best fit seed={selected[0]['fit_seed']} | {data.trial_count:,} trials"
        belief_note = "Single best fit. Shading is a 95% trial-bootstrap interval; terminal cells show mean +/- trial-node SD."
        plot_beliefs(beliefs, model, output, belief_context, belief_note)
        plot_observation(selected, geometry, model, output, context, note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
