#!/usr/bin/env python
"""Selected-seed parameter diagnostics and best-fit hierarchical exploration plots."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for directory in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

# The fitting entrypoint sets single-thread execution before importing NumPy.
from scripts.descriptive.categorical_hierarchical.fit_multiseed import (
    DEFAULT_OUTPUT as DEFAULT_RESULTS, SCHEMA_VERSION, load_data, validate_result,
    result_objective, select_first_basin,
)

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from uncertainty.task import make_geometry
from uncertainty.categorical_hierarchical import (
    HierarchicalParams, observation_matrix, parameter_names, parse_model_config, run_model,
)

DEFAULT_FIGURES = PROJECT_ROOT / "exploration/categorical_hierarchical/figs"


def load_results(directory: Path) -> list[dict]:
    results = []
    for path in sorted(directory.glob("*.joblib")):
        payload = joblib.load(path)
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Not a hierarchical fit: {path}")
        if np.isfinite(result_objective(payload)):
            results.append(payload)
    if not results:
        raise ValueError(f"No finite hierarchical fits in {directory}")
    if len({r["fit_seed"] for r in results}) != len(results):
        raise ValueError(f"Duplicate fit seeds in {directory}")
    return sorted(results, key=lambda r: (result_objective(r), r["fit_seed"]))


def params_from_result(payload: dict) -> HierarchicalParams:
    values = dict(payload["fit_result"]["params"])
    if values.get("beta_node_class") is not None:
        values["beta_node_class"] = tuple(values["beta_node_class"])
    return HierarchicalParams(**values)


def _flat_params(payload: dict) -> dict[str, float]:
    values = {name: value for name, value in payload["fit_result"]["params"].items() if value is not None}
    classes = values.pop("beta_node_class", None)
    if classes is not None:
        values.update((f"beta_node_class{k}", value) for k, value in enumerate(classes, 1))
    return values


def _bootstrap_summary(values: np.ndarray, rng, draws: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample trials as units; never treat the 14 nodes as independent trials."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    mean = values.mean(axis=0)
    bootstrap = np.empty((draws, values.shape[1]))
    for start in range(0, draws, 100):
        stop = min(start + 100, draws)
        rows = rng.integers(len(values), size=(stop - start, len(values)))
        bootstrap[start:stop] = values[rows].mean(axis=1)
    lower, upper = np.quantile(bootstrap, [.025, .975], axis=0)
    return mean, lower, upper


def path_prediction_metrics(path_probabilities: np.ndarray, fixations: np.ndarray,
                            lengths: np.ndarray, paths: np.ndarray, chosen_paths: np.ndarray,
                            bootstrap_draws: int) -> dict:
    """Score pre-fixation path probabilities without inventing latent path labels."""
    active = np.arange(fixations.shape[1])[None, :] < lengths[:, None]
    path_order = np.argsort(-path_probabilities[active], axis=1, kind="stable")
    targets = fixations[active]
    membership = np.any(paths[None, :, :] == targets[:, None, None], axis=2)
    compatible = membership[np.arange(len(targets)), path_order[:, 0]]
    # Only leaf fixations identify a unique path through the tree.
    leaf = np.isin(targets, paths[:, -1])
    leaf_correct = np.column_stack([np.take_along_axis(membership, path_order[:, :k], axis=1).any(axis=1)
                                    for k in (1, 2, 3)])
    chosen_ids = np.all(chosen_paths[:, None, :] == paths[None, :, :], axis=2).argmax(axis=1)
    chosen_target = np.repeat(chosen_ids, lengths)
    chosen_correct = np.column_stack([(path_order[:, :k] == chosen_target[:, None]).any(axis=1)
                                      for k in (1, 2, 3)])
    steps = np.nonzero(active)[1]
    rng = np.random.default_rng(20260908)
    compatibility, leaf_accuracy, chosen_agreement, chance, counts = [], [], [], [], []
    for step in range(fixations.shape[1]):
        present = steps == step
        unique = present & leaf
        compatibility.append(np.asarray(_bootstrap_summary(compatible[present], rng, bootstrap_draws))[:, 0])
        leaf_accuracy.append(np.asarray(_bootstrap_summary(leaf_correct[unique], rng, bootstrap_draws))
                             if unique.any() else np.full((3, 3), np.nan))
        chosen_agreement.append(_bootstrap_summary(chosen_correct[present], rng, bootstrap_draws))
        chance.append(membership[present].mean())
        counts.append([present.sum(), unique.sum()])
    return {
        "compatibility": np.asarray(compatibility), "leaf_accuracy": np.asarray(leaf_accuracy),
        "chosen_agreement": np.asarray(chosen_agreement), "chance": np.asarray(chance),
        "counts": np.asarray(counts), "overall_compatibility": compatible.mean(),
        "overall_leaf_accuracy": leaf_correct[leaf].mean(axis=0) if leaf.any() else np.full(3, np.nan),
        "overall_chosen_agreement": chosen_correct.mean(axis=0),
    }


def replay_metrics(payload: dict, data, geometry, model, chosen_paths: np.ndarray,
                   optimal_paths: np.ndarray, bootstrap_draws: int = 2000) -> dict:
    """Replay the single best seed once; summarize only available trials at each time."""
    run = run_model(data, geometry, model, params_from_result(payload))
    saved_nll = payload["fit_result"]["score"]["exploration_nll"]
    if abs(run.score.exploration_nll - saved_nll) >= 1e-8:
        raise ValueError(f"Saved NLL does not match replay: seed={payload['fit_seed']}")
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    probabilities = run.fixation_probabilities[active]
    targets = data.fixations[active] - 1
    order = np.argsort(-probabilities, axis=1, kind="stable")
    with np.errstate(divide="ignore"):
        losses = -np.log(probabilities[np.arange(len(targets)), targets])
    if (not np.all(np.isfinite(losses)) or np.any(probabilities[np.arange(len(targets)), order[:, 2]] == 0)
            or abs(losses.sum() - run.score.exploration_nll) >= 1e-8):
        raise ValueError("Probability underflow prevents exact prediction diagnostics; losses are not clipped.")
    correct = np.column_stack([np.any(order[:, :k] == targets[:, None], axis=1) for k in (1, 2, 3)])
    confusion = np.zeros((14, 14))
    np.add.at(confusion, (targets, order[:, 0]), 1)
    denominator = confusion.sum(axis=1, keepdims=True)
    confusion = np.divide(confusion, denominator, out=np.full_like(confusion, np.nan), where=denominator > 0)
    count = np.array([(data.lengths > step).sum() for step in range(data.max_fixations)])
    step_accuracy, step_nll, path_mean, path_entropy = [], [], [], []
    rng = np.random.default_rng(20260906)
    for step in range(data.max_fixations):
        present = data.lengths > step
        local = run.fixation_probabilities[present, step]
        local_order = np.argsort(-local, axis=1, kind="stable")
        target = data.fixations[present, step] - 1
        step_accuracy.append([np.any(local_order[:, :k] == target[:, None], axis=1).mean() for k in (1, 2, 3)])
        step_nll.append(-np.log(local[np.arange(len(target)), target]).mean())
        path = run.path_probabilities[present, step]
        path_mean.append(path.mean(axis=0))
        logs = np.zeros_like(path)
        np.log(path, out=logs, where=path > 0)
        path_entropy.append(_bootstrap_summary(-(path * logs).sum(axis=1) / np.log(8), rng, bootstrap_draws))
    node_means, summaries, state_count = [], [], []
    for state in range(data.max_fixations + 2):
        present = np.ones(data.trial_count, dtype=bool) if state < 2 else data.lengths >= state - 1
        entropy = run.uncertainty_trajectory[present, state]
        rows = np.arange(len(entropy))[:, None]
        combined = np.column_stack((entropy.mean(axis=1), entropy[rows, chosen_paths[present] - 1],
                                    entropy[rows, optimal_paths[present] - 1]))
        summaries.append(_bootstrap_summary(combined, rng, bootstrap_draws))
        node_means.append(entropy.mean(axis=0))
        state_count.append(len(entropy))
    rows = np.flatnonzero(data.lengths > 0)
    terminal = run.belief_trajectory[rows, data.lengths[rows] + 1]
    truth = data.value_indices[rows]
    terminal_mean, terminal_std = np.full((6, 6), np.nan), np.full((6, 6), np.nan)
    for category in range(6):
        entries = terminal[truth == category]
        if len(entries):
            terminal_mean[category], terminal_std[category] = entries.mean(axis=0), entries.std(axis=0)
    depth_observed, depth_predicted = [], []
    for depth in range(3):
        nodes = np.unique(geometry.paths[:, depth]) - 1
        depth_observed.append(np.isin(targets, nodes).mean())
        depth_predicted.append(probabilities[:, nodes].sum(axis=1).mean())
    return {
        "nll": run.score.exploration_nll, "overall_accuracy": correct.mean(axis=0),
        "accuracy": np.asarray(step_accuracy), "step_nll": np.asarray(step_nll),
        "step_count": count, "confusion": confusion,
        "belief_summary": np.asarray(summaries), "node_mean": np.asarray(node_means),
        "state_count": np.asarray(state_count), "terminal_mean": terminal_mean, "terminal_std": terminal_std,
        "path_mean": np.asarray(path_mean), "path_entropy_summary": np.asarray(path_entropy)[:, :, 0],
        "conditional_mean": run.conditional_probabilities[active].mean(axis=0),
        "depth_observed": np.asarray(depth_observed), "depth_predicted": np.asarray(depth_predicted),
        "path_prediction": path_prediction_metrics(run.path_probabilities, data.fixations, data.lengths,
                                                   geometry.paths, chosen_paths, bootstrap_draws),
    }


def _figure(title: str, context: str, columns: int = 2):
    figure, axes = plt.subplots(2, columns, figsize=(17, 11) if columns == 3 else (13, 9), layout="constrained")
    figure.suptitle(f"{title}\n{context}", fontsize=13)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    return figure, list(axes.flat)


def _save(figure, output: Path, name: str, note: str) -> None:
    figure.supxlabel(note, fontsize=8)
    output.mkdir(parents=True, exist_ok=True)
    path = output / name
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)
    print(f"saved {path}", flush=True)


def _ticks(axis, labels):
    indices = np.unique(np.linspace(0, len(labels) - 1, min(12, len(labels)), dtype=int))
    axis.set_xticks(indices, [labels[i] for i in indices], rotation=45)


def _matrix(axis, values, title, xlabel, ylabel, xlabels, ylabels, *, annotate=False):
    artist = axis.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    _ticks(axis, xlabels)
    axis.set_yticks(np.arange(len(ylabels)), ylabels)
    axis.figure.colorbar(artist, ax=axis, shrink=.8)
    if annotate:
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            axis.text(column, row, f"{value:.2f}" if np.isfinite(value) else "NA", ha="center", va="center",
                      fontsize=8, color="white" if value > .55 else "#252525")


def plot_parameters(selected: list[dict], model, output: Path, context: str) -> None:
    figure, axes = _figure("Selected-fit parameters", context, columns=3)
    objectives = np.array([result_objective(r) for r in selected])
    axes[0].plot(np.arange(1, len(selected) + 1), objectives - objectives.min(), "o-", color="#315b8a", markersize=3)
    axes[0].set(title=f"Total objective; best = {objectives.min():,.3f}", xlabel="Rank within selected fits", ylabel="Objective - best")
    axes[0].set_ylim(0, max(1e-6, np.ptp(objectives) * 1.1))
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    names = parameter_names(model)
    values = np.array([[_flat_params(r)[name] for name in names] for r in selected])
    rules = selected[0]["config"]["fit"]["parameters"]
    for axis, group, title in ((axes[1], names[:3], "Observation parameters"),
                               (axes[2], [n for n in names if n.startswith("beta_path")], "Path-level coefficients"),
                               (axes[3], [n for n in names if n.startswith("beta_node")], "Node-level coefficients")):
        columns = [names.index(n) for n in group]
        matrix = values[:, columns]
        axis.barh(np.arange(len(group)), matrix.mean(axis=0), color="#315b8a",
                  xerr=matrix.std(axis=0) if len(selected) > 1 else None, capsize=3)
        labels = [n.replace("beta_path_", "").replace("beta_node_", "")
                  + (" [fixed]" if "fixed" in rules[n] else "") for n in group]
        axis.set_yticks(np.arange(len(group)), labels)
        axis.invert_yaxis()
        axis.set(title=title, xlabel="Parameter value")
        axis.axvline(0, color="#555555", linewidth=.8)
    free = selected[0]["fit_result"]["free_parameter_names"]
    hits = []
    for name in free:
        lower, upper = rules[name]["bounds"]
        column = values[:, names.index(name)]
        hits.append([np.isclose(column, lower, rtol=0, atol=1e-8).mean(),
                     np.isclose(column, upper, rtol=0, atol=1e-8).mean()])
    if free:
        hits = np.asarray(hits)
        positions = np.arange(len(free))
        axes[4].barh(positions - .18, hits[:, 0], height=.36, label="Lower", color="#315b8a")
        axes[4].barh(positions + .18, hits[:, 1], height=.36, label="Upper", facecolor="white", edgecolor="#b77722", hatch="//")
        labels = [name.replace("beta_path_", "P: ").replace("beta_node_", "N: ") for name in free]
        axes[4].set_yticks(positions, labels, fontsize=8)
        axes[4].invert_yaxis()
        axes[4].legend(fontsize=8)
    else:
        axes[4].text(.5, .5, "All parameters fixed", transform=axes[4].transAxes, ha="center")
    axes[4].set(title="Boundary hits (absolute tolerance 1e-8)", xlabel="Fraction of selected fits", xlim=(0, 1.12))
    axes[4].xaxis.set_major_formatter(PercentFormatter(1))
    result = selected[0]["fit_result"]
    components = [result["score"]["exploration_nll"], result["ranking_penalty"], result["regularization_penalty"]]
    axes[5].barh([0, 1, 2], components, color="#315b8a")
    axes[5].set_yticks([0, 1, 2], ["Raw NLL", "Rank penalty", "Gamma penalty"])
    axes[5].invert_yaxis()
    axes[5].set(title=f"Best fit loss; {len(free)} free parameters", xlabel="Loss contribution")
    spread = "Error bars: population SD across selected seeds." if len(selected) > 1 else "One selected seed: cross-seed variability is not estimable."
    converged = sum(bool(r["fit_result"]["success"]) for r in selected)
    _save(figure, output, "parameter_diagnostics.png",
          f"First significant total-objective jump. {spread} Selected-stage convergence: {converged}/{len(selected)}; finite does not imply converged.")


def plot_initializations(results: list[dict], selected: list[dict], output: Path, context: str) -> None:
    """Compare all paired LHS starts, including fits outside the selected basin."""
    ordered = sorted(results, key=lambda r: (result_objective(r), r["fit_seed"]))
    losses = np.array([result_objective(r) for r in ordered])
    delta = losses - losses.min()
    kinds = np.array([r["initialization"]["kind"] for r in ordered])
    seconds = np.array([r["fit_seconds"] for r in ordered])
    converged = np.array([bool(r["fit_result"]["success"]) for r in ordered])
    chosen = {r["fit_seed"] for r in selected}
    in_basin = np.array([r["fit_seed"] in chosen for r in ordered])
    figure, axes = _figure("Paired LHS initialization", context)
    axes[0].plot(np.arange(1, len(ordered) + 1), delta, color="#999999", linewidth=.8)
    for index, (kind, color, marker) in enumerate((("small", "#315b8a", "o"), ("full", "#b77722", "^"))):
        mask = kinds == kind
        axes[0].scatter(np.flatnonzero(mask) + 1, delta[mask], s=18, color=color, marker=marker,
                        label=f"{kind}: {mask.sum()} starts")
        axes[1].scatter(seconds[mask] / 60, delta[mask], s=18, color=color, marker=marker, label=kind)
        if mask.any():
            rates = [in_basin[mask].mean(), converged[mask].mean()]
            bars = axes[2].bar(np.arange(2) + (index - .5) * .35, rates, width=.35,
                               color=color, label=kind)
            axes[2].bar_label(bars, labels=[f"{value:.1%}" for value in rates], padding=3, fontsize=9)
    axes[0].axvline(len(selected) + .5, color="#333333", linestyle="--",
                    label=f"First basin: {len(selected)}/{len(ordered)}")
    axes[0].set(title="All starts ranked by total objective", xlabel="Fit rank", ylabel="Objective - best")
    axes[0].legend(fontsize=8)
    axes[1].set(title="Fit duration and final objective", xlabel="Fit duration (minutes)", ylabel="Objective - best")
    for axis in axes[:2]:
        axis.set_yscale("symlog", linthresh=2)
        axis.set_ylim(0, max(2.0, delta.max() * 1.15))
    axes[2].set(title="Selection and convergence (all starts)", xticks=[0, 1],
                xticklabels=["First basin", "Converged"], ylabel="Fraction within start type", ylim=(0, 1.16))
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].legend(fontsize=8)
    pairs = {}
    for result in ordered:
        info = result["initialization"]
        pairs.setdefault(info["start_id"] // 2, {})[info["kind"]] = result_objective(result)
    paired = [(index, pair["full"] - pair["small"]) for index, pair in sorted(pairs.items())
              if "small" in pair and "full" in pair]
    if paired:
        ids, differences = np.asarray(paired).T
        axes[3].scatter(ids + 1, differences, color="#315b8a", s=18)
    axes[3].axhline(0, color="#555555", linewidth=.8)
    axes[3].set(title="Matched observation starts", xlabel="Pair number",
                ylabel="Full-start objective - small-start objective", yscale="symlog")
    _save(figure, output, "initialization_diagnostics.png",
          "Loss = NLL + rank penalty + gamma penalty. Positive paired difference favors small starts. "
          "Symlog loss axes; convergence uses optimizer status, not objective finiteness.")


def plot_predictions(metrics: dict, output: Path, context: str) -> None:
    figure, axes = _figure("Exploration prediction (in-sample)", context)
    steps = np.arange(1, len(metrics["step_count"]) + 1)
    for k, (color, style) in enumerate((("#315b8a", "-"), ("#b77722", "--"), ("#42855b", ":"))):
        axes[0].plot(steps, metrics["accuracy"][:, k], color=color, linestyle=style,
                     label=f"Top-{k + 1}: overall {metrics['overall_accuracy'][k]:.2%}")
    axes[0].set(title="Accuracy by actual fixation", xlabel="Actual fixation number", ylabel="Accuracy", ylim=(0, 1))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(fontsize=9)
    axes[1].plot(steps, metrics["step_nll"], color="#315b8a")
    axes[1].set(title=f"Raw NLL per prediction; total = {metrics['nll']:,.3f}", xlabel="Actual fixation number", ylabel="NLL (nats)")
    axes[2].bar(steps, metrics["step_count"], color="#315b8a")
    axes[2].set(title="Prediction support", xlabel="Actual fixation number", ylabel="Number of trials")
    for axis in axes[:3]:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    _matrix(axes[3], metrics["confusion"], "Top-1 predictions by observed node", "Predicted node", "Observed node",
            list(range(1, 15)), list(range(1, 15)))
    axes[3].set_xticks(np.arange(14), np.arange(1, 15))
    _save(figure, output, "prediction_diagnostics.png", "Best fit only; actual F1 is predicted. Confusion rows sum to one; unobserved rows are NA. No train/test split.")


def _entropy_lines(axis, summary, labels, title):
    if summary.ndim == 2:
        summary = summary[:, :, None]
    for k in range(summary.shape[2]):
        color = ("#315b8a", "#b77722", "#42855b")[k]
        mean, low, high = summary[:, 0, k], summary[:, 1, k], summary[:, 2, k]
        axis.plot(np.arange(len(mean)), mean, color=color, linestyle=("-", "--", ":")[k],
                  label=f"Path position {k + 1}" if summary.shape[2] > 1 else None)
        axis.fill_between(np.arange(len(mean)), low, high, color=color, alpha=.14)
    axis.set(title=title, xlabel="Belief state", ylabel="Entropy / log(6)", ylim=(0, 1.02))
    _ticks(axis, labels)
    if summary.shape[2] > 1:
        axis.legend(fontsize=8)


def plot_beliefs(metrics: dict, output: Path, context: str) -> None:
    figure, axes = _figure("Categorical belief dynamics", context, columns=3)
    states = len(metrics["state_count"])
    labels = ["Prior", "Center"] + [f"F{k}" for k in range(1, states - 1)]
    summary = metrics["belief_summary"]
    _entropy_lines(axes[0], summary[:, :, 0], labels, "Mean entropy across 14 nodes")
    _matrix(axes[1], metrics["node_mean"].T, "Mean node entropy / log(6)", "Belief state", "Node ID",
            labels, list(range(1, 15)))
    _entropy_lines(axes[2], summary[:, :, 1:4], labels, "Entropy along trial's chosen path")
    _entropy_lines(axes[3], summary[:, :, 4:7], labels, "Entropy along trial's optimal path")
    mean, std = metrics["terminal_mean"], metrics["terminal_std"]
    _matrix(axes[4], mean, "Belief after trial's last fixation", "Belief value category", "True value",
            list(range(1, 7)), list(range(1, 7)))
    for row, column in np.ndindex(mean.shape):
        label = f"{mean[row, column]:.2f}\n+/-{std[row, column]:.2f}" if np.isfinite(mean[row, column]) else "NA"
        axes[4].text(column, row, label, ha="center", va="center", fontsize=7,
                     color="white" if mean[row, column] > .55 else "#252525")
    axes[5].bar(np.arange(states), metrics["state_count"], color="#315b8a")
    axes[5].set(title="Trial support at each state", xlabel="Belief state", ylabel="Number of trials")
    _ticks(axes[5], labels)
    _save(figure, output, "belief_diagnostics.png",
          "Best fit only. Shading: 95% trial-bootstrap CI. Terminal cells: mean +/- trial-node SD. Chosen/optimal paths are post-hoc groups, never model inputs.")


def plot_observation(payload: dict, geometry, model, output: Path, context: str) -> None:
    figure, axes = _figure("Categorical observation model", context)
    params = params_from_result(payload)
    maximum = geometry.distances.max()
    distances = np.linspace(0, maximum, 201)
    matrices = np.array([observation_matrix(d, maximum, model.confusion, params.q_near, params.a_far, params.gamma)
                         for d in distances])
    accuracy = np.trace(matrices, axis1=1, axis2=2) / 6
    axes[0].plot(distances, accuracy, color="#315b8a")
    axes[0].axhline(1 / 6, color="#666666", linestyle=":", label="Uniform perception: 1/6")
    axes[0].set(title="Probability of correct perception", xlabel="Task distance", ylabel="q(d)", ylim=(0, 1))
    axes[0].legend(fontsize=8)
    for axis, index in zip(axes[1:], (0, 100, 200)):
        _matrix(axis, matrices[index], f"Observation kernel at d={distances[index]:.3f}", "True value", "Perceived value",
                list(range(1, 7)), list(range(1, 7)), annotate=True)
    _save(figure, output, "observation_diagnostics.png", "Best fit only. K rows are observations, columns are true categories; each column sums to one.")


def plot_hierarchy(metrics: dict, geometry, output: Path, context: str) -> None:
    figure, axes = _figure("Path-then-node decisions", context)
    paths = ["-".join(map(str, path)) for path in geometry.paths]
    labels = [f"F{k}" for k in range(1, len(metrics["step_count"]) + 1)]
    _matrix(axes[0], metrics["path_mean"].T, "Mean exploration-path probability", "Actual fixation", "Path (node IDs)", labels, paths)
    _matrix(axes[1], metrics["conditional_mean"], "Mean within-path node probability", "Position on path", "Path (node IDs)",
            [1, 2, 3], paths, annotate=True)
    positions = np.arange(3)
    axes[2].bar(positions - .18, metrics["depth_observed"], width=.36, label="Observed fixation", color="#315b8a")
    axes[2].bar(positions + .18, metrics["depth_predicted"], width=.36, label="Model probability mass",
                facecolor="white", edgecolor="#b77722", hatch="//")
    axes[2].set_xticks(positions, ["Depth 1", "Depth 2", "Depth 3"])
    axes[2].set(title="Node depth: observations vs model", ylabel="Fraction of all predictions", ylim=(0, 1))
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].legend(fontsize=8)
    _entropy_lines(axes[3], metrics["path_entropy_summary"], labels, "Entropy of exploration-path choice")
    axes[3].set(xlabel="Actual fixation", ylabel="Entropy of path probabilities / log(8)")
    _save(figure, output, "hierarchical_diagnostics.png",
          "Best fit only. Paths are latent, not observed labels. Conditional rows average all decisions. Shading: 95% trial-bootstrap CI; not path-value entropy.")


def plot_path_predictions(metrics: dict, output: Path, context: str) -> None:
    figure, axes = _figure("Path prediction (in-sample)", context)
    stats = metrics["path_prediction"]
    steps = np.arange(1, len(stats["counts"]) + 1)
    mean, lower, upper = stats["compatibility"].T
    axes[0].plot(steps, mean, color="#315b8a", label=f"Top-1 path: overall {stats['overall_compatibility']:.2%}")
    axes[0].fill_between(steps, lower, upper, color="#315b8a", alpha=.12)
    axes[0].plot(steps, stats["chance"], color="#666666", linestyle="--", label="Uniform-path reference")
    axes[0].set(title="Predicted path contains actual next fixation", ylabel="Compatibility rate")
    for axis, key, overall, title in ((axes[1], "leaf_accuracy", "overall_leaf_accuracy", "Path hit rate: leaf fixations only"),
                                      (axes[2], "chosen_agreement", "overall_chosen_agreement", "Agreement with final chosen path (post hoc)")):
        for index, (color, style) in enumerate((("#315b8a", "-"), ("#b77722", "--"), ("#42855b", ":"))):
            mean, lower, upper = stats[key][:, :, index].T
            value = stats[overall][index]
            label = f"Top-{index + 1}: overall {value:.2%}" if np.isfinite(value) else f"Top-{index + 1}: no leaf data"
            axis.plot(steps, mean, color=color, linestyle=style, label=label)
            axis.fill_between(steps, lower, upper, color=color, alpha=.1)
        axis.set(title=title, ylabel="Hit / agreement rate")
    for axis in axes[:3]:
        axis.set(xlabel="Actual fixation number", ylim=(0, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(fontsize=8)
    axes[3].bar(steps - .18, stats["counts"][:, 0], width=.36, color="#315b8a", label="All decisions (panels 1, 3)")
    axes[3].bar(steps + .18, stats["counts"][:, 1], width=.36, facecolor="white", edgecolor="#b77722",
                hatch="//", label="Leaf decisions (panel 2)")
    axes[3].set(title="Prediction support", xlabel="Actual fixation number", ylabel="Number of trials")
    axes[3].legend(fontsize=8)
    for axis in axes:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    _save(figure, output, "path_prediction_diagnostics.png",
          "Best fit; before each actual fixation. Shared nodes do not identify one path. "
          "Final chosen path is a post-hoc reference, not a model input.\n"
          "Shading: 95% trial-bootstrap CI; overall rates pool decisions. "
          "Uniform-path compatibility depends on node depth (1/2, 1/4, 1/8).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.bootstrap_draws < 2:
        parser.error("--bootstrap-draws must be at least 2")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    for dataset in dict.fromkeys(args.datasets):
        results = load_results(args.results_dir / dataset)
        selected = select_first_basin(results)
        best = selected[0]
        configuration = best["config"]
        geometry = make_geometry(float(configuration["task"]["scale"]))
        model = parse_model_config(configuration["model"])
        data_path = args.data_dir / f"{dataset}.joblib"
        data = load_data(data_path, geometry, model)
        for payload in results:
            validate_result(payload, dataset, configuration, data, payload["fit_seed"])
        frame = joblib.load(data_path).set_index("trial_uid")
        ordered = frame.loc[data.trial_ids]
        chosen, optimal = (np.asarray(ordered[column].tolist(), dtype=np.int64)
                           for column in ("chosen_path", "optimal_path"))
        metrics = replay_metrics(best, data, geometry, model, chosen, optimal, args.bootstrap_draws)
        context = f"{dataset} | {data.trial_count:,} trials | {data.lengths.sum():,} predictions"
        output = args.output_dir / dataset
        print(f"{dataset}: selected {len(selected)}/{len(results)} seeds = {[r['fit_seed'] for r in selected]}")
        print(f"best seed={best['fit_seed']} objective={result_objective(best):.6f} raw NLL={metrics['nll']:.6f} "
              f"top1/top2/top3={metrics['overall_accuracy']}", flush=True)
        plot_parameters(selected, model, output, f"{context} | {len(selected)}/{len(results)} selected seeds")
        if all(r.get("initialization", {}).get("method") == "paired_lhs_v1" for r in results):
            plot_initializations(results, selected, output, context)
        best_context = f"{context} | best objective seed={best['fit_seed']}"
        plot_predictions(metrics, output, best_context)
        plot_beliefs(metrics, output, best_context)
        plot_observation(best, geometry, model, output, best_context)
        plot_hierarchy(metrics, geometry, output, best_context)
        plot_path_predictions(metrics, output, best_context)
        path = metrics["path_prediction"]
        print(f"path compatibility={path['overall_compatibility']:.6f}; "
              f"leaf top1/top2/top3={path['overall_leaf_accuracy']}; "
              f"final-choice agreement={path['overall_chosen_agreement']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
