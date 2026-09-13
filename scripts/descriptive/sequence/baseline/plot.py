#!/usr/bin/env python
"""Plot saved sequence fits, selecting on validation without accessing test data."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from textwrap import fill

ROOT = Path(__file__).resolve().parents[4]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from uncertainty.categorical import CategoricalParams, observation_accuracy, run_model
from scripts.descriptive.categorical.plot_diagnostics import belief_metrics, plot_beliefs
from scripts.descriptive.sequence.common import load_subset, saved_parameters
from scripts.descriptive.sequence.evaluation import select_main, training_basin


SUBSETS = ("train", "validation")
COLORS = ("#326b9b", "#c05b40", "#37836c", "#ad8430", "#a65384")
METRICS = tuple(f"{domain}_{metric}" for domain in ("eye", "choice")
                for metric in ("top1", "top2", "nll_mean"))
CRITERION = "Selected by validation score = eye NLL/fixation + choice NLL/trial"
SAME_PARAMS = "Same selected parameters on TRAIN and VALIDATION; no refitting"


def flat_params(payload):
    values = {}
    for name, value in payload["evaluation_params"].items():
        if value is None:
            continue
        if name == "beta_class":
            values.update({f"beta_class{i}": float(v) for i, v in enumerate(value, 1)})
        else:
            values[name] = float(value)
    return values


def finite_result(payload):
    values = [payload["fit_result"]["objective_value"], *flat_params(payload).values()]
    for subset in SUBSETS:
        values.extend(payload[subset][key] for key in (*METRICS, "selection_score"))
    return bool(np.isfinite(values).all())


def discover_results(result_dir, settings=None):
    """Discover only atomic result files, grouped by setting and dataset."""
    groups = {}
    paths = sorted(result_dir.glob("*/data/*/*.joblib"))
    paths += sorted(result_dir.glob("data/*/*.joblib"))
    for path in paths:
        setting = path.parents[2].name
        if settings is not None and setting not in settings:
            continue
        payload = joblib.load(path)
        if payload["schema_version"] != "categorical-sequence-v1":
            raise ValueError(f"Unsupported result schema: {path}")
        if payload["dataset"] != path.parent.name:
            raise ValueError(f"Dataset directory disagrees with payload: {path}")
        groups.setdefault((setting, payload["dataset"]), []).append(payload)
    if settings:
        missing = set(settings) - {key[0] for key in groups}
        if missing:
            raise ValueError(f"No atomic results for settings: {sorted(missing)}")
    if not groups:
        raise ValueError(f"No atomic joblibs under {result_dir}")
    return groups


def context(setting, payload, subset):
    return (f"{fill(setting + ' | ' + payload['dataset'], 100)} | {subset.upper()}\n"
            f"seed={payload['fit_seed']}; validation score={payload['validation']['selection_score']:.6g}\n"
            f"{CRITERION}\n{SAME_PARAMS}")


def save_figure(figure, path, note=""):
    if note:
        figure.supxlabel(note, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    print(f"saved {path}", flush=True)


def report(setting, results, main, basin):
    finite = [r for r in results if finite_result(r)]
    def converged(r):
        fit = r["fit_result"]
        value = fit.get("converged")
        return bool(fit["success"] if value is None else value)
    print(f"\n{setting} | {main['dataset']} | selected seed={main['fit_seed']}\n"
          f"seeds: total={len(results)} finite={len(finite)} basin={len(basin)} "
          f"converged={sum(map(converged, finite))}/{len(finite)} "
          f"basin_converged={sum(map(converged, basin))}/{len(basin)}\n"
          f"TRAIN objective={main['fit_result']['objective_value']:.8g} "
          "(saved exploration objective, including accuracy and gamma penalties)\n"
          f"{CRITERION}; {SAME_PARAMS}")
    columns = (*METRICS, "selection_score")
    print(f"{'subset':<12}" + " ".join(f"{name:>17}" for name in columns)
          + "  trials fixations")
    for subset in SUBSETS:
        values = main[subset]
        print(f"{subset.upper():<12}" + " ".join(f"{values[name]:17.6f}" for name in columns)
              + f"  {values['trial_count']:6d} {values['prediction_count']:9d}")


def plot_tradeoff(selected, output, dataset):
    names = list(selected)
    figure, axes = plt.subplots(2, 3, figsize=(16, max(8, 3 + .55 * len(names))),
                                layout="constrained")
    figure.suptitle(f"{fill(dataset, 100)} | TRAIN and VALIDATION\n{CRITERION}\n{SAME_PARAMS}", fontsize=13)
    y = np.arange(len(names))
    for axis, key in zip(axes.flat, METRICS):
        for index, subset in enumerate(SUBSETS):
            axis.barh(y + (index - .5) * .36,
                      [selected[name][subset][key] for name in names], height=.34,
                      color=COLORS[index], label=subset.upper(), hatch="" if index == 0 else "//")
        axis.set_yticks(y, [fill(name, 25) for name in names])
        axis.invert_yaxis()
        axis.set_title(key.replace("_", " "))
        axis.set_xlabel("Nats / fixation" if key == "eye_nll_mean" else
                        "Nats / trial" if key == "choice_nll_mean" else "Accuracy")
        if "top" in key:
            axis.set_xlim(0, 1)
            axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="x", alpha=.2)
    axes[0, 0].legend()
    save_figure(figure, output / "prediction_tradeoff.png",
                "Each configuration has its own validation-selected seed; objective values are not cross-config selection scores.")


def plot_parameters(results, basin, main, setting, output):
    title = context(setting, main, "train")
    ordered = sorted(results, key=lambda r: (r["fit_result"]["objective_value"], r["fit_seed"]))
    seeds = {r["fit_seed"] for r in basin}
    figure, axis = plt.subplots(figsize=(11, 5), layout="constrained")
    figure.suptitle("Training objectives across starts\n" + title, fontsize=12)
    for index, result in enumerate(ordered):
        inside = result["fit_seed"] in seeds
        axis.scatter(index + 1, result["fit_result"]["objective_value"],
                     color=COLORS[0] if inside else COLORS[1], marker="o" if inside else "x")
        if result is main:
            axis.scatter(index + 1, result["fit_result"]["objective_value"],
                         color=COLORS[3], marker="*", s=180, label="Validation-selected main", zorder=4)
    axis.set(xlabel="Start rank by actual TRAIN objective", ylabel="Saved full TRAIN objective")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend()
    save_figure(figure, output / "training_objective.png",
                "Blue circles: training basin; red crosses: outside. Includes accuracy and gamma penalties; choice readout is fitted separately.")

    params = [flat_params(r) for r in basin]
    main_params = flat_params(main)
    names = list(main_params)
    specifications = main["config"]["fit"]["parameters"]
    for start in range(0, len(names), 9):
        page = names[start:start + 9]
        figure, axes = plt.subplots((len(page) + 2) // 3, 3,
                                    figsize=(16, 3.6 * ((len(page) + 2) // 3) + 2),
                                    squeeze=False, layout="constrained")
        figure.suptitle("Parameter stability | TRAIN basin\n" + title, fontsize=12)
        for axis, name in zip(axes.flat, page):
            x = [r["fit_result"]["objective_value"] for r in basin]
            axis.scatter(x, [p[name] for p in params], color=COLORS[0], alpha=.7,
                         label=f"Training basin (n={len(basin)})")
            axis.scatter(main["fit_result"]["objective_value"], main_params[name],
                         marker="*", s=120, color=COLORS[3], zorder=4, label="Selected main")
            spec = specifications.get(name, {})
            bounds = spec.get("bounds")
            if bounds is not None:
                low, high = bounds
                for bound in bounds:
                    axis.axhline(bound, color=COLORS[1], linestyle="--", linewidth=1)
                pad = max((high - low) * .06, .01)
                axis.set_ylim(low - pad, high + pad)
                suffix = f"bounds [{low:.6g}, {high:.6g}]"
            elif "fixed" in spec:
                axis.axhline(spec["fixed"], color=COLORS[2], linestyle=":")
                suffix = f"fixed = {spec['fixed']:.6g}"
            else:
                suffix = "readout / parameter; no saved bounds"
            axis.set(title=f"{name}\n{suffix}", xlabel="Full TRAIN objective", ylabel="Parameter value")
            axis.grid(alpha=.2)
            axis.ticklabel_format(useOffset=False, style="plain")
        for axis in list(axes.flat)[len(page):]:
            axis.set_visible(False)
        axes.flat[0].legend(fontsize=9)
        save_figure(figure, output / f"parameter_stability_{start // 9 + 1:02d}.png",
                    "Basin points describe training stability, not confidence intervals; main star may lie outside the basin.")


def row_normalize(counts):
    counts = np.asarray(counts, dtype=np.float64)
    support = counts.sum(axis=1)
    return np.divide(counts, support[:, None], out=np.full_like(counts, np.nan),
                     where=support[:, None] > 0), support


def confusion_plot(axis, counts, labels, title):
    normalized, support = row_normalize(counts)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#eeeeee")
    artist = axis.imshow(normalized, vmin=0, vmax=1, cmap=cmap, aspect="equal")
    axis.set(title=title, xlabel="Predicted class", ylabel="Observed class (row support)")
    axis.set_xticks(np.arange(len(labels)), labels, rotation=45 if len(labels) == 8 else 0)
    axis.set_yticks(np.arange(len(labels)), [f"{label} (n={n:.0f})" for label, n in zip(labels, support)])
    for row, column in np.ndindex(normalized.shape):
        value = normalized[row, column]
        if np.isfinite(value) and value > 0:
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if value > .55 else "#222222")
    axis.figure.colorbar(artist, ax=axis, shrink=.8, label="P(predicted | observed)")


def plot_prediction_diagnostics(values, paths, title, output):
    figure, axes = plt.subplots(2, 2, figsize=(17, 13), layout="constrained")
    figure.suptitle("Teacher-forced prediction diagnostics\n" + title, fontsize=12)
    counts = np.asarray(values["step_count"])
    steps = np.arange(1, len(counts) + 1)
    for index, key in enumerate(("step_top1", "step_top2")):
        axes[0, 0].plot(steps, np.where(counts > 0, values[key], np.nan),
                        color=COLORS[index], marker="o" if index == 0 else "s", label=key)
    axes[0, 0].set(title="Eye accuracy by fixation step", xlabel="Fixation step", ylabel="Accuracy", ylim=(0, 1))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend()
    axes[0, 1].bar(steps, counts, color=COLORS[2])
    axes[0, 1].set(title="Eye support by step", xlabel="Fixation step", ylabel="Number of fixations")
    for axis in axes[0]:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", alpha=.2)
    confusion_plot(axes[1, 0], values["confusion"], list(range(1, 15)), "Eye confusion | row-normalized")
    labels = ["-".join(map(str, path)) for path in paths]
    confusion_plot(axes[1, 1], values["choice_confusion"], labels, "Choice confusion | row-normalized")
    save_figure(figure, output / "prediction_diagnostics.png",
                f"Trials={values['trial_count']}; fixations={values['prediction_count']}. Gray rows: no observed support.")


def plot_choice_diagnostics(run, data, geometry, title, output):
    probabilities = run.choice_probabilities
    targets = np.array([np.flatnonzero(np.all(geometry.paths == path, axis=1))[0]
                        for path in data.chosen_paths])
    predicted = np.argmax(probabilities, axis=1)
    support = np.bincount(targets, minlength=8)
    x = np.arange(8)
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    figure.suptitle("Terminal choice diagnostics\n" + title, fontsize=12)
    for index, (values, label) in enumerate(((support / data.trial_count, "Observed"),
                                             (probabilities.mean(axis=0), "Mean predicted probability"))):
        axes[0, 0].bar(x + (index - .5) * .38, values, width=.36, color=COLORS[index], label=label)
    axes[0, 0].set(title="Path choice distribution", ylabel="Trial share", ylim=(0, 1))
    axes[0, 0].legend()
    axes[0, 1].bar(x, support, color=COLORS[2])
    axes[0, 1].set(title="Observed path support", ylabel="Number of trials")
    for axis in axes[0]:
        axis.set_xticks(x, ["-".join(map(str, path)) for path in geometry.paths], rotation=45)
        axis.set_xlabel("Path in task order")
    axes[1, 0].hist(probabilities[np.arange(data.trial_count), targets], bins=np.linspace(0, 1, 11),
                    color=COLORS[0], edgecolor="white")
    axes[1, 0].set(title="Probability assigned to observed choice", xlabel="Observed-choice probability", ylabel="Trials")
    confidence = probabilities.max(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    for index in np.unique(bins):
        present = bins == index
        mean = confidence[present].mean()
        accuracy = (predicted[present] == targets[present]).mean()
        axes[1, 1].scatter(mean, accuracy, color=COLORS[1], s=45)
        axes[1, 1].annotate(f"n={present.sum()}", (mean, accuracy), xytext=(3, 5), textcoords="offset points")
    axes[1, 1].plot([0, 1], [0, 1], "--", color="#777777")
    axes[1, 1].set(title="Top-choice calibration | 0.1-wide bins", xlabel="Mean top-choice probability",
                   ylabel="Top-1 accuracy", xlim=(-.03, 1.08), ylim=(-.03, 1.08))
    save_figure(figure, output / "choice_diagnostics.png", f"Terminal readout; n={data.trial_count} trials, including empty fixation sequences.")


def plot_observation(params, geometry, title, output):
    maximum = float(geometry.distances.max())
    distances = np.linspace(0, maximum, 201)
    figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
    figure.suptitle("Observation accuracy q(d)\n" + title, fontsize=12)
    axis.plot(distances, observation_accuracy(distances, maximum, params.q_near, params.a_far, params.gamma),
              color=COLORS[0], label="Selected model")
    axis.axhline(1 / 6, color=COLORS[1], linestyle="--", label="Uniform guessing: 1/6")
    axis.set(xlabel="Task distance", ylabel="Correct-value probability q(d)", ylim=(0, 1.02))
    axis.legend()
    axis.grid(alpha=.2)
    save_figure(figure, output / "observation_diagnostics.png",
                f"q_near={params.q_near:.6g}; a_far={params.a_far:.6g}; gamma={params.gamma:.6g}")


def replay_selected(main, setting, output, subsets=SUBSETS):
    if any(subset not in SUBSETS for subset in subsets):
        raise ValueError("Only train and validation diagnostics are allowed")
    params = saved_parameters(main["evaluation_params"])
    for index, subset in enumerate(subsets):
        data, geometry, model, frame = load_subset(main["evaluation_config"], main["split"], subset)
        run = run_model(data, geometry, model, params)
        title = context(setting, main, subset)
        destination = output / subset
        plot_prediction_diagnostics(main[subset], geometry.paths, title, destination)
        plot_choice_diagnostics(run, data, geometry, title, destination)
        beliefs = belief_metrics(run, data, data.chosen_paths, np.stack(frame.optimal_path.to_numpy()))
        plot_beliefs(beliefs, model, destination, title,
                     "Selected model only; shaded bands: trial-bootstrap 95% intervals. No seed replay ensemble.")
        if index == 0:
            plot_observation(params, geometry, context(setting, main, "train and validation"), output)
        del run


def plot_step_comparison(selected, dataset, output):
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    figure.suptitle(f"Eye accuracy across models | {fill(dataset, 80)} | TRAIN and VALIDATION\n"
                    f"{CRITERION}\n{SAME_PARAMS}", fontsize=12)
    for row, subset in enumerate(SUBSETS):
        for column, metric in enumerate(("step_top1", "step_top2")):
            axis = axes[row, column]
            for index, (name, main) in enumerate(selected.items()):
                values = main[subset]
                counts = np.asarray(values["step_count"])
                axis.plot(np.arange(1, len(counts) + 1), np.where(counts > 0, values[metric], np.nan),
                          color=COLORS[index % len(COLORS)], marker=("o", "s", "^", "D", "v")[index % 5],
                          linestyle="-" if index < 5 else "--", label=fill(name, 32))
            axis.set(title=f"{subset.upper()} | {metric}", xlabel="Fixation step", ylabel="Accuracy", ylim=(0, 1))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(alpha=.2)
    axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=10)
    save_figure(figure, output / "step_comparison.png", "Unsupported steps omitted; step and class supports are shown in each model's prediction diagnostics.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=ROOT / "exploration/categorical_sequence/01_joint")
    parser.add_argument("--settings", nargs="+", help="Optional configuration directory names; default: discover all")
    parser.add_argument("--subset", choices=SUBSETS, help="Detailed diagnostics subset; default: both. Comparisons always show train/validation.")
    args = parser.parse_args(argv)
    groups = discover_results(args.result_dir, args.settings)
    selected = {}
    splits = {}
    prepared = []
    for (setting, dataset), results in sorted(groups.items()):
        finite = [result for result in results if finite_result(result)]
        if not finite:
            raise ValueError(f"No finite train/validation results: {setting}/{dataset}")
        main_fit = select_main(finite)
        basin = training_basin(finite)
        if any(result["split"] != main_fit["split"] for result in finite):
            raise ValueError(f"Mixed splits within {setting}/{dataset}")
        if dataset in splits and splits[dataset] != main_fit["split"]:
            raise ValueError(f"Cannot compare different splits for {dataset}")
        splits[dataset] = main_fit["split"]
        selected.setdefault(dataset, {})[setting] = main_fit
        prepared.append((setting, dataset, results, finite, main_fit, basin))
    for setting, dataset, results, finite, main_fit, basin in prepared:
        output = args.result_dir / setting / "figs" / dataset
        report(setting, results, main_fit, basin)
        plot_parameters(finite, basin, main_fit, setting, output)
        replay_selected(main_fit, setting, output, (args.subset,) if args.subset else SUBSETS)
    for dataset, models in selected.items():
        output = args.result_dir / "figs" / "comparison"
        if len(selected) > 1:
            output = output / dataset
        plot_tradeoff(models, output, dataset)
        plot_step_comparison(models, dataset, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
