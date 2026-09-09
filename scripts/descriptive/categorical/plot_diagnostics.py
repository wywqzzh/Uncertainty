#!/usr/bin/env python
"""Plot only selected high-quality categorical fits, with teacher-forced diagnostics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from dataclasses import replace

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

# Set single-thread execution before importing numerical libraries.
from scripts.descriptive.categorical.fit_multiseed import (
    load_data, result_objective as _objective, select_first_basin as _select_first_basin,
)

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from uncertainty.categorical import (
    CategoricalParams, observation_accuracy, observation_matrix, parse_fit_config, parse_model_config, run_model,
)
from uncertainty.task import make_geometry

DEFAULT_RESULTS = PROJECT_ROOT / "exploration" / "categorical_entropy" / "data"
DEFAULT_FIGURES = PROJECT_ROOT / "exploration" / "categorical_entropy" / "figs"


def _nll(payload: dict) -> float:
    return float(payload["fit_result"]["score"]["exploration_nll"])


def _load_results(directory: Path) -> list[dict]:
    results = []
    for path in sorted(directory.glob("*.joblib")):
        payload = joblib.load(path)
        if payload.get("schema_version") != "categorical-exploration-v4-accuracy":
            raise ValueError(f"Result model version mismatch: {path}. "
                             "Rank-loss results cannot be mixed with the current accuracy-loss model.")
        if np.isfinite(_objective(payload)):
            results.append(payload)
    if not results:
        raise ValueError(f"No finite categorical results in {directory}")
    if len({r["config"]["model"].get("separate_first_biases", False) for r in results}) > 1:
        raise ValueError(f"Mixed separate_first_biases settings in {directory}")
    class_specs = {(r["config"]["model"].get("class_mode", "fixed"),
                    tuple(tuple(row) for row in (r["config"]["model"].get("class_probabilities") or [])))
                   for r in results}
    if len(class_specs) > 1:
        raise ValueError(f"Mixed class modes or probability tables in {directory}")
    if len({r["config"]["model"].get("normalize_features", False) for r in results}) > 1:
        raise ValueError(f"Mixed normalize_features settings in {directory}")
    if len({r["config"]["model"].get("forgetting", False) for r in results}) > 1:
        raise ValueError(f"Mixed forgetting settings in {directory}")
    switch_specs = set()
    for result in results:
        model = result["config"]["model"]
        mode = model.get("switch_mode", "static")
        switch_specs.add((mode, model.get("switch_center"), model.get("switch_tau"))
                         if mode == "exponential" else (mode, None, None))
    if len(switch_specs) > 1:
        raise ValueError(f"Mixed switch settings in {directory}")
    return sorted(results, key=lambda item: (_objective(item), item["fit_seed"]))


def _params(payload: dict) -> CategoricalParams:
    values = dict(payload["fit_result"]["params"])
    for name in ("beta_class", "beta_first_class"):
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return CategoricalParams(**values)


def _flat_params(payload: dict) -> dict[str, float]:
    values = {}
    for name, value in payload["fit_result"]["params"].items():
        if name in ("beta_class", "beta_first_class") and value is not None:
            values.update({f"{name}{i}": float(v) for i, v in enumerate(value, 1)})
        elif value is not None:
            values[name] = float(value)
    return values


def replay_metrics(selected: list[dict], data, geometry, model,
                   paths: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Aggregate trials within each seed, then retain only small seed-level summaries."""
    step_count = np.array([(data.lengths > step).sum() for step in range(data.max_fixations)])
    state_count = np.r_[data.trial_count, data.trial_count, step_count]
    metrics = {name: [] for name in (
        "accuracy", "step_nll", "overall_accuracy", "confusion", "replay_nll",
        "top2_accuracy", "overall_top2", "set_accuracy", "overall_set", "mean_entropy",
    )}
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    targets = data.fixations[active] - 1
    beliefs = None
    reference_config = selected[0]["config"]
    reference_fit = parse_fit_config(reference_config["fit"], model)

    for index, payload in enumerate(selected):
        configuration = payload["config"]
        if (configuration["task"] != reference_config["task"]
                or {"path_information": False, "normalize_features": False,
                    "separate_first_biases": False, "class_mode": "fixed", **configuration["model"]}
                != {"path_information": False, "normalize_features": False,
                    "separate_first_biases": False, "class_mode": "fixed", **reference_config["model"]}
                or parse_fit_config(configuration["fit"], model) != replace(reference_fit, seed=payload["fit_seed"])
                or not np.array_equal(payload["trial_ids"], data.trial_ids)):
            raise ValueError("Selected fits must use the same model configuration and trial IDs.")
        run = run_model(data, geometry, model, _params(payload))
        if payload.get("schema_version") != "categorical-exploration-v4-accuracy":
            raise ValueError("Replay model version does not match the requested evaluation.")
        if (abs(run.score.exploration_nll - _nll(payload)) >= 1e-8
                or run.score.prediction_count != int(step_count.sum())):
            raise ValueError(f"Replay score differs from saved fit: seed={payload['fit_seed']}")

        predictions = np.argmax(run.fixation_probabilities[active], axis=1)
        metrics["overall_accuracy"].append(float(np.mean(predictions == targets)))
        top2 = np.argsort(-run.fixation_probabilities[active], axis=1, kind="stable")[:, :2]
        metrics["overall_top2"].append(float(np.any(top2 == targets[:, None], axis=1).mean()))
        probabilities = run.fixation_probabilities[active]
        set_hits = probabilities.max(axis=1) - probabilities[np.arange(len(targets)), targets] <= 0.05
        metrics["overall_set"].append(float(set_hits.mean()))
        metrics["replay_nll"].append(run.score.exploration_nll)
        accuracy, accuracy2, set_accuracy, losses = [], [], [], []
        entropy = [run.uncertainty_trajectory[:, t].mean(axis=0).mean() for t in (0, 1)]
        for step in range(data.max_fixations):
            present = data.lengths > step
            probabilities = run.fixation_probabilities[present, step]
            target = data.fixations[present, step] - 1
            accuracy.append(np.mean(np.argmax(probabilities, axis=1) == target))
            top2 = np.argsort(-probabilities, axis=1, kind="stable")[:, :2]
            accuracy2.append(np.any(top2 == target[:, None], axis=1).mean())
            set_accuracy.append(np.mean(
                probabilities.max(axis=1) - probabilities[np.arange(len(target)), target] <= 0.05))
            entropy.append(run.uncertainty_trajectory[present, step + 2].mean(axis=0).mean())
            losses.append(np.mean(-np.log(np.maximum(
                probabilities[np.arange(len(target)), target], 1e-300))))
        confusion = np.zeros((14, 14))
        np.add.at(confusion, (targets, predictions), 1)
        denominator = confusion.sum(axis=1, keepdims=True)
        confusion = np.divide(confusion, denominator, out=np.full_like(confusion, np.nan),
                              where=denominator > 0)
        for name, value in (("accuracy", accuracy), ("step_nll", losses),
                            ("confusion", confusion), ("top2_accuracy", accuracy2),
                            ("set_accuracy", set_accuracy), ("mean_entropy", entropy)):
            metrics[name].append(value)
        if index == 0 and paths is not None:
            beliefs = belief_metrics(run, data, *paths)
        del run

    result = {name: np.asarray(value) for name, value in metrics.items()}
    result.update(step_count=step_count, state_count=state_count,
                  node_counts=np.bincount(targets, minlength=14))
    if beliefs is not None:
        result["beliefs"] = beliefs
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


def belief_metrics(run, data,
                   chosen_paths: np.ndarray, optimal_paths: np.ndarray) -> dict:
    """Summarize the best fit's existing replay across trials."""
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


def _seed_line(axis, x, values, title: str, *, color: str = "#315b8a", label: str | None = None) -> None:
    axis.plot(x, np.mean(values, axis=0), color=color, label=label,
              marker="o" if len(x) <= 30 else None, markersize=3)
    if len(values) > 1:
        mean, std = values.mean(axis=0), values.std(axis=0)
        axis.fill_between(x, mean - std, mean + std, color=color, alpha=.18)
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
    separate = selected[0]["config"]["model"].get("separate_first_biases", False)
    rank_axis, noise_axis, beta_axis, boundary_axis = axes
    losses = np.array([_objective(r) for r in selected])
    regularization = selected[0]["config"]["fit"].get("regularization", {})
    loss_label = "NLL"
    if regularization.get("gamma_lambda", 0.) > 0:
        loss_label += " + gamma penalty"
    if regularization.get("accuracy_lambda", 0.) > 0:
        loss_label = "Total objective"
    rank_axis.plot(np.arange(1, len(selected) + 1), losses - losses.min(), "o-", color="#315b8a", markersize=4)
    rank_axis.set(title=f"Saved fit {loss_label}; best = {losses.min():,.3f}",
                  xlabel="Rank within selected fits", ylabel=f"{loss_label} - best")
    rank_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    rank_axis.set_ylim(bottom=0, top=max(1e-6, (losses.max() - losses.min()) * 1.1))
    if len(selected) == 1:
        rank_axis.clear()
        rank_axis.axis("off")
        rank_axis.set_title("Selected fit")
        result = selected[0]["fit_result"]
        count = result["score"]["prediction_count"]
        rows = [["Fit seed", str(selected[0]["fit_seed"])],
                ["Saved objective", f"{losses[0]:,.3f}"],
                ["Raw NLL / prediction", f"{_nll(selected[0]) / count:.4f}"],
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
    if separate:
        figure.set_size_inches(17, max(12, .6 * sum(n.startswith("beta") for n in names)))
    state_title = "Observation and memory parameters" if "retention" in names else "Observation parameters"
    for axis, family, title in ((noise_axis, [n for n in names if not n.startswith("beta")], state_title),
                                (beta_axis, [n for n in names if n.startswith("beta")], "Policy coefficients")):
        indices = [names.index(n) for n in family]
        values = matrix[:, indices]
        labels = [f"{name}  ({values[:, i].mean():.4g})" for i, name in enumerate(family)]
        if separate and axis is beta_axis:
            shared = {"beta_value", "beta_uncertainty", "beta_path_information"}
            labels = [f"{'First' if n.startswith('beta_first_') else 'Shared' if n in shared else 'Later'}: {label}"
                      for n, label in zip(family, labels)]
            colors = ["#b77722" if n.startswith("beta_first_") else "#315b8a" for n in family]
        else:
            colors = "#315b8a"
        axis.barh(np.arange(len(family)), values.mean(axis=0),
                  xerr=values.std(axis=0) if len(selected) > 1 else None,
                  color=colors, capsize=3)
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
    for step_key, overall_key, name, color in (
        ("accuracy", "overall_accuracy", "Top-1", "#315b8a"),
        ("top2_accuracy", "overall_top2", "Top-2", "#b54a3a"),
        ("set_accuracy", "overall_set", "Set (gap <= 0.05)", "#42855b"),
    ):
        overall = metrics[overall_key]
        spread = f" +/- {overall.std():.2%}" if len(overall) > 1 else ""
        _seed_line(accuracy_axis, steps, metrics[step_key], "Prediction accuracy",
                   color=color, label=f"{name}: {overall.mean():.2%}{spread}")
    accuracy_axis.axhline(1 / 14, color="#777777", linestyle=":", label="Top-1 chance: 1/14")
    accuracy_axis.set(xlabel="Actual fixation number", ylabel="Accuracy", ylim=(0, 1))
    accuracy_axis.yaxis.set_major_formatter(PercentFormatter(1))
    accuracy_axis.legend(fontsize=8)
    _seed_line(loss_axis, steps, metrics["step_nll"], "Mean NLL per prediction")
    loss_axis.set(xlabel="Actual fixation number", ylabel="NLL (nats)")
    loss_axis.axhline(np.log(14), color="#777777", linestyle=":", label="Uniform prediction")
    loss_axis.legend(fontsize=8)
    nodes = np.arange(1, 15)
    counts = metrics["node_counts"]
    proportions = counts / counts.sum()
    bars = count_axis.bar(nodes, proportions, color="#315b8a")
    count_axis.set(title="Observed fixations by node", xlabel="Node", ylabel="Share of all fixations")
    count_axis.set_xticks(nodes)
    count_axis.yaxis.set_major_formatter(PercentFormatter(1))
    count_axis.bar_label(bars, labels=[f"{share:.1%}\n({count:,})" for share, count in zip(proportions, counts)],
                         padding=3, fontsize=8)
    count_axis.set_ylim(0, proportions.max() * 1.25)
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
    curves = np.asarray([observation_accuracy(distances, maximum, p.q_near, p.a_far, p.gamma)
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


def switch_run_metrics(data, run, side) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate observed and predicted switch rates by preceding same-side run length."""
    runs, observed, predicted = [], [], []
    for trial in range(data.trial_count):
        length = int(data.lengths[trial])
        if length < 2:
            continue
        current = int(data.fixations[trial, 0])
        same_side_run = 1
        for step in range(1, length):
            target = int(data.fixations[trial, step])
            opposite = side[1:] != side[current]
            runs.append(same_side_run)
            observed.append(side[target] != side[current])
            predicted.append(float(run.fixation_probabilities[trial, step, opposite].sum()))
            if side[target] == side[current]:
                same_side_run += 1
            else:
                same_side_run = 1
            current = target

    runs = np.asarray(runs, dtype=np.int64)
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    positions = np.arange(1, runs.max() + 1)
    counts = np.bincount(runs, minlength=len(positions) + 1)[1:]
    observed_rate = np.array([observed[runs == run].mean() for run in positions])
    predicted_rate = np.array([predicted[runs == run].mean() for run in positions])
    return observed_rate, predicted_rate, counts


def plot_dynamic_switch(data, run, model, params, geometry, output: Path,
                        context: str, note: str) -> None:
    """Compare empirical switching with the fitted exponential switch contribution."""
    observed, predicted, counts = switch_run_metrics(data, run, geometry.side)
    positions = np.arange(1, len(counts) + 1)
    switch_feature = np.expm1((positions - model.switch_center) / model.switch_tau)
    relative_logit = 2.0 * params.beta_switch * switch_feature

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    axes[0].bar(positions, observed, width=0.72, color="#3687a5", alpha=0.75,
                label="Observed switch rate")
    axes[0].plot(positions, predicted, "o-", color="#ba4050", linewidth=2,
                 label="Best-fit predicted switch probability")
    for run_length, rate, count in zip(positions, observed, counts):
        axes[0].text(run_length, rate + 0.025, f"n={count:,}", ha="center", fontsize=8)
    axes[0].set(
        xlabel="Consecutive same-side fixations before decision (r)",
        ylabel="Switch probability", xticks=positions, ylim=(0, 1.08),
        title="Observed behavior vs model prediction",
    )
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False)

    axes[1].plot(positions, relative_logit, "o-", color="#7a5195", linewidth=2.2)
    axes[1].axhline(0, color="#555555", linewidth=1)
    axes[1].axvline(model.switch_center, color="#999999", linestyle="--", linewidth=1)
    axes[1].set(
        xlabel="Consecutive same-side fixations before decision (r)",
        ylabel="Opposite-side minus same-side switch logit", xticks=positions,
        title=(f"Fitted dynamic switch contribution\n"
               rf"$\beta_{{switch}}={params.beta_switch:.4f}$, "
               rf"center={model.switch_center:.2f}, $\tau={model.switch_tau:.3f}$"),
    )
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Dynamic switch diagnostics\n" + context, fontsize=14)
    _save(figure, output / "dynamic_switch_diagnostics.png", note)


def plot_class_time_table(model, counts, output: Path, context: str) -> None:
    """Show the saved empirical features, not inferred bias-free choice probabilities."""
    table = model.class_probabilities
    totals = np.asarray(counts).sum(axis=1)
    steps = np.arange(1, len(table) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True, layout="constrained")
    for layer, (ax, color) in enumerate(zip(axes, ("#315b8a", "#b54a3a", "#42855b"))):
        ax.plot(steps, table[:, layer], marker="o", color=color)
        ax.set(title=f"Layer {layer+1}", xlabel="Fixation number (trial count)", ylim=(0, 1.05))
        ax.set_xticks(steps, [f"{t}\n({n:,})" for t, n in zip(steps, totals)], fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Empirical layer probability / lookup feature")
    fig.suptitle(context, fontsize=10)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "class_time_table.png", dpi=180)
    plt.close(fig)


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
        chosen_paths, optimal_paths = _load_trial_paths(data_path, data.trial_ids)
        best = selected[0]
        metrics = replay_metrics([best], data, geometry, model, (chosen_paths, optimal_paths))
        context = f"{dataset} | {len(selected)}/{len(results)} fits | {data.trial_count:,} trials | {int(data.lengths.sum()):,} predictions"
        best_context = (f"{dataset} | best fit seed={best['fit_seed']} | "
                        f"{data.trial_count:,} trials | {int(data.lengths.sum()):,} predictions")
        gamma_lambda = configuration["fit"].get("regularization", {}).get("gamma_lambda", 0.)
        accuracy = configuration["fit"].get("regularization", {})
        accuracy_lambda = accuracy.get("accuracy_lambda", 0.)
        accuracy_tau = accuracy.get("accuracy_tau", 0.02)
        note = (f"Selection: {rule}; gamma lambda={gamma_lambda:g}; "
                f"accuracy lambda={accuracy_lambda:g}; tau={accuracy_tau:g}. ")
        note += ("Intervals: +/- 1 population SD across selected seeds (not SEM or confidence intervals)."
                 if len(selected) > 1 else "One selected seed: cross-seed variability cannot be estimated; no error bars.")
        print(f"{dataset}: selected seeds = {[r['fit_seed'] for r in selected]}", flush=True)
        overall = metrics["overall_accuracy"]
        print(f"Saved fit NLL range={min(map(_nll, selected)):.6f}..{max(map(_nll, selected)):.6f}; "
              f"best-fit replay NLL={metrics['replay_nll'][0]:.6f}; "
              f"best-fit accuracy={overall[0]:.6f}", flush=True)
        output = args.output_dir / dataset
        plot_parameters(selected, output, context, note)
        best_note = "Single best fit; no cross-seed averaging."
        plot_predictions(metrics, output, best_context, best_note)
        belief_note = "Single best fit. Shading is a 95% trial-bootstrap interval; terminal cells show mean +/- trial-node SD."
        plot_beliefs(metrics["beliefs"], model, output, best_context, belief_note)
        plot_observation([best], geometry, model, output, best_context, best_note)
        if model.class_mode == "time_table" and "class" in model.enabled_biases:
            plot_class_time_table(model, best["class_time_counts"], output, best_context)
        if "switch" in model.enabled_biases and model.switch_mode == "exponential":
            best_run = run_model(data, geometry, model, _params(best))
            plot_dynamic_switch(
                data, best_run, model, _params(best), geometry, output, best_context, best_note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
