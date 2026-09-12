#!/usr/bin/env python
"""Stage 2 attention sidecar: saved train/validation fits only (plan section 5).

Replay API: evaluation_config.model.path_attention=True and
CategoricalParams(**payload['evaluation_params']). run_model(...,
include_attention=True) must expose
attention_prior and attention_posterior, each (trials, max_fixations, 8),
aligned to fixation predictions, not the center/terminal belief trajectory.
Inactive steps may be NaN; state estimation belongs exclusively to the core.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

from scripts.descriptive.sequence.joint import plot as joint
from scripts.descriptive.sequence.common import load_subset
from scripts.descriptive.sequence.evaluation import select_main, training_basin
from uncertainty.categorical import CategoricalParams, run_model

plt = joint.plt
SETTINGS = ("attention", "attention-iid")
ANCHOR = "joint-c03"
PARAMETERS = ("attention_retention", "attention_bias", "choice_attention_bias")
TRIAL_SEED = 20260912
TRIAL_COUNT = 5


def fixed_trials(data):
    """Fixed random validation IDs, independent of labels, seed fit and row order."""
    ordered = np.argsort(data.trial_ids, kind="stable")
    rng = np.random.default_rng(TRIAL_SEED)
    return ordered[rng.choice(len(ordered), min(TRIAL_COUNT, len(ordered)), replace=False)]


def attention_states(run, data):
    """Validate only active state rows; never infer states from choice labels."""
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    states = []
    for name in ("attention_prior", "attention_posterior"):
        value = getattr(run, name, None)
        if value is None:
            raise ValueError(f"Core replay must expose {name} for path_attention=True")
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (data.trial_count, data.max_fixations, 8):
            raise ValueError(f"{name} must have shape (trials, max_fixations, 8)")
        rows = value[active]
        if (not np.isfinite(rows).all() or np.any(rows < 0) or np.any(rows > 1)
                or not np.allclose(rows.sum(axis=-1), 1., rtol=0., atol=1e-10)):
            raise ValueError(f"{name} active rows must be finite probability distributions")
        states.append(np.where(active[:, :, None], value, np.nan))
    return tuple(states)


def normalized_entropy(probabilities):
    """H(state)/log(8); zero mass contributes zero, padded rows remain missing."""
    logs = np.zeros_like(probabilities, dtype=np.float64)
    np.log(probabilities, out=logs, where=probabilities > 0)
    return -np.sum(probabilities * logs, axis=-1) / np.log(8.)


def plot_attention_parameters(basin, main, setting, output):
    values = np.array([[r["evaluation_params"][name] for name in PARAMETERS] for r in basin])
    figure, axes = plt.subplots(2, 3, figsize=(15, 10), layout="constrained")
    figure.suptitle("Attention parameters | TRAIN basin only\n" + joint.context(setting, main, "train"), fontsize=12)
    specifications = main["config"]["fit"]["parameters"]
    for index, (axis, name) in enumerate(zip(axes[0], PARAMETERS)):
        spec = specifications[name]
        limits = spec.get("bounds")
        axis.hist(values[:, index], bins=15 if limits is not None else 1, range=limits,
                  color=joint.COLORS[index], edgecolor="white")
        if limits is not None:
            axis.set_xlim(*limits)
            suffix = f"bounds [{limits[0]:g}, {limits[1]:g}]"
        else:
            axis.axvline(spec["fixed"], linestyle=":", color="#444444")
            suffix = f"fixed = {spec['fixed']:g}"
        axis.set(title=f"{name}\n{suffix}", xlabel="Parameter value", ylabel="Training-basin starts")
        axis.yaxis.set_major_locator(joint.MaxNLocator(integer=True))
    for axis, (left, right) in zip(axes[1], ((0, 1), (0, 2), (1, 2))):
        axis.scatter(values[:, left], values[:, right], color=joint.COLORS[2], alpha=.65)
        varying = len(basin) > 1 and np.ptp(values[:, left]) > 0 and np.ptp(values[:, right]) > 0
        label = f"Pearson r={np.corrcoef(values[:, left], values[:, right])[0, 1]:.3f}" if varying else "Correlation undefined (constant / single start)"
        axis.set(xlabel=PARAMETERS[left], ylabel=PARAMETERS[right], title=label)
        axis.grid(alpha=.2)
    joint.save_figure(figure, output / "attention_parameters.png",
                      f"n={len(basin)} training-basin starts; optimization stability, not confidence intervals. "
                      "Validation-selected fit is not added to these distributions.")


def plot_attention_trajectories(states, data, geometry, title, output):
    indices = fixed_trials(data)
    if not len(indices):
        raise ValueError("No validation trials for attention trajectories")
    figure, axes = plt.subplots(len(indices), 3, figsize=(20, 3.7 * len(indices) + 2),
                                squeeze=False, layout="constrained")
    figure.suptitle("Causal attention | fixed random VALIDATION trials\n" + title, fontsize=12)
    path_labels = ["-".join(map(str, path)) for path in geometry.paths]
    for row, trial in enumerate(indices):
        length = int(data.lengths[trial])
        steps = np.arange(1, length + 1)
        uid = data.trial_ids[trial]
        if not length:
            for axis in axes[row]:
                axis.text(.5, .5, f"Trial {uid}: no observed fixations", ha="center", transform=axis.transAxes)
                axis.set_axis_off()
            continue
        for column, (state, timing) in enumerate(zip(states, ("Prior BEFORE fixation", "Posterior AFTER fixation"))):
            axis = axes[row, column]
            artist = axis.imshow(state[trial, :length].T, vmin=0, vmax=1, cmap="viridis",
                                 aspect="auto", interpolation="nearest", extent=(.5, length + .5, 7.5, -.5))
            axis.set_yticks(np.arange(8), path_labels)
            axis.set(title=f"Trial {uid} | {timing}", ylabel="Path in task order",
                     xlabel="Actual fixation step / observed node")
            axis.set_xticks(steps, [f"{step}\nn{node}" for step, node in zip(steps, data.fixations[trial, :length])],
                            fontsize=7, rotation=90 if length > 20 else 0)
            figure.colorbar(artist, ax=axis, shrink=.8, label="State probability")
        axis = axes[row, 2]
        for index, (state, timing) in enumerate(zip(states, ("Prior BEFORE fixation", "Posterior AFTER fixation"))):
            axis.plot(steps, normalized_entropy(state[trial, :length]), marker=("o", "s")[index],
                      color=joint.COLORS[index], label=timing)
        axis.set(title=f"Trial {uid} | normalized state entropy", xlabel="Actual fixation step",
                 ylabel="H(state) / log(8)", ylim=(-.02, 1.02), xlim=(.5, length + .5))
        axis.xaxis.set_major_locator(joint.MaxNLocator(integer=True))
        axis.grid(alpha=.2)
        axis.legend(fontsize=9)
    joint.save_figure(figure, output / "attention_trajectories.png",
                      f"Uniform random validation trial sample without replacement; seed={TRIAL_SEED}. "
                      "Filtering only: no future fixations, smoothing or final-choice labels in state estimation.")


def plot_attention_entropy(states, data, title, output):
    counts = (np.arange(data.max_fixations)[None, :] < data.lengths[:, None]).sum(axis=0)
    steps = np.arange(1, data.max_fixations + 1)
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained",
                                gridspec_kw={"height_ratios": [3, 1]})
    figure.suptitle("Normalized attention entropy | all VALIDATION trials\n" + title, fontsize=12)
    for index, (state, timing) in enumerate(zip(states, ("Prior BEFORE fixation", "Posterior AFTER fixation"))):
        mean = np.divide(np.nansum(normalized_entropy(state), axis=0), counts,
                         out=np.full(len(counts), np.nan), where=counts > 0)
        axes[0].plot(steps, mean, marker=("o", "s")[index], color=joint.COLORS[index], label=timing)
    axes[0].set(ylabel="Mean H(state) / log(8)", ylim=(-.02, 1.02))
    axes[0].legend()
    axes[1].bar(steps, counts, color=joint.COLORS[2])
    axes[1].set(xlabel="Actual fixation step", ylabel="Trial support")
    axes[1].xaxis.set_major_locator(joint.MaxNLocator(integer=True))
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    joint.save_figure(figure, output / "attention_entropy.png",
                      "Each step averages only trials observed at that step; composition changes with sequence length.")


def plot_attention_error_types(selected, dataset, output, *, title="Attention error types", filename="attention_error_types.png"):
    """Compare saved second-fixation accuracy and all-step conditional errors."""
    pairs = ((3, 4), (5, 6), (10, 9))
    titles = ("Second fixation | Top-1", "Second fixation | Top-2",
              *(f"Observed {observed} -> predicted {predicted}\nAll fixation steps"
                for observed, predicted in pairs))
    figure, axes = plt.subplots(2, 5, figsize=(23, 9), layout="constrained")
    figure.suptitle(f"{title} | {dataset}\n{joint.CRITERION}\n{joint.SAME_PARAMS}", fontsize=12)
    labels = [f"{name}\nseed={main['fit_seed']}" for name, main in selected.items()]
    for row, subset in enumerate(joint.SUBSETS):
        for index, main in enumerate(selected.values()):
            values = main[subset]
            counts = values["step_count"]
            second_n = int(counts[1]) if len(counts) > 1 else 0
            rates = [values[key][1] if second_n else np.nan for key in ("step_top1", "step_top2")]
            normalized, support = joint.row_normalize(values["confusion"])
            rates.extend(normalized[observed - 1, predicted - 1] for observed, predicted in pairs)
            denominators = [second_n, second_n, *(int(support[observed - 1]) for observed, _ in pairs)]
            for axis, rate, n in zip(axes[row], rates, denominators):
                axis.bar(index, rate, width=.65, color=joint.COLORS[index % len(joint.COLORS)])
                label = f"{rate:.1%}\nn={n}" if n else "N/A\nn=0"
                axis.text(index, (rate if n else 0.) + .025, label, ha="center", va="bottom", fontsize=9)
        for column, axis in enumerate(axes[row]):
            axis.set(title=f"{subset.upper()}\n{titles[column]}", ylim=(0, 1.17))
            axis.set_xticks(np.arange(len(labels)), labels, fontsize=9)
            axis.set_yticks(np.linspace(0, 1, 5))
            axis.yaxis.set_major_formatter(joint.PercentFormatter(1))
            axis.set_ylabel("Accuracy" if column < 2 else "Conditional error rate")
            axis.grid(axis="y", alpha=.2)
    joint.save_figure(figure, output / filename,
                      "n: trials with a second fixation for Top-1/Top-2; all occurrences of the observed node for errors.\n"
                      "Error rate = specified confusion cell / full observed-node row sum, not a share of errors. "
                      "N/A: no support. Saved train/validation summaries only; no replay.")


def replay_attention(main, setting, output, subset="validation"):
    if subset != "validation":
        raise ValueError("Attention state diagnostics allow only validation; test is inaccessible")
    if not main["evaluation_config"]["model"].get("path_attention", False):
        raise ValueError("Attention replay requires path_attention=True")
    params = CategoricalParams(**main["evaluation_params"])
    data, geometry, model, _ = load_subset(main["evaluation_config"], main["split"], subset)
    if not np.array_equal(data.trial_ids, main[subset]["trial_ids"]):
        raise ValueError("Replay trial IDs differ from saved validation results")
    run = run_model(data, geometry, model, params, include_attention=True)
    states = attention_states(run, data)
    title = joint.context(setting, main, subset)
    plot_attention_trajectories(states, data, geometry, title, output / subset)
    plot_attention_entropy(states, data, title, output / subset)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--result-dir", type=Path, default=ROOT / "exploration/categorical_sequence/02_attention",
                        help="Stage root containing attention and attention-iid atomic joblibs; figures stay here")
    parser.add_argument("--anchor-dir", type=Path, default=ROOT / "exploration/categorical_sequence/01_joint/joint-c03",
                        help="Current-split joint-c03 anchor directory, read only")
    args = parser.parse_args(argv)
    groups = joint.discover_results(args.result_dir, SETTINGS)
    groups.update(joint.discover_results(args.anchor_dir, [ANCHOR]))
    selected, prepared = {}, []
    for (setting, dataset), results in sorted(groups.items()):
        finite = [result for result in results if joint.finite_result(result)]
        if not finite:
            raise ValueError(f"No finite train/validation results: {setting}/{dataset}")
        main_fit = select_main(finite)
        if any(result["split"] != main_fit["split"] for result in finite):
            raise ValueError(f"Mixed splits within {setting}/{dataset}")
        if setting in SETTINGS and not main_fit["evaluation_config"]["model"].get("path_attention", False):
            raise ValueError(f"{setting} requires path_attention=True")
        selected.setdefault(dataset, {})[setting] = main_fit
        prepared.append((setting, dataset, results, finite, main_fit, training_basin(finite)))
    # Validate all comparisons before creating figures or replaying any subset.
    for dataset, models in selected.items():
        if set(models) != {*SETTINGS, ANCHOR}:
            raise ValueError(f"Need attention, attention-iid and joint-c03 for {dataset}")
        reference = models[ANCHOR]
        for candidate in models.values():
            if candidate["split"] != reference["split"]:
                raise ValueError(f"Cannot compare different splits for {dataset}")
            for subset in joint.SUBSETS:
                for key in ("trial_ids", "sessions", "trial_prediction_count"):
                    if not np.array_equal(candidate[subset][key], reference[subset][key]):
                        raise ValueError(f"Cannot compare different {subset} {key} for {dataset}")
    for setting, dataset, results, finite, main_fit, basin in prepared:
        joint.report(setting, results, main_fit, basin)
        if setting == ANCHOR:
            continue
        output = args.result_dir / setting / "figs" / dataset
        joint.plot_parameters(finite, basin, main_fit, setting, output)
        plot_attention_parameters(basin, main_fit, setting, output)
        joint.replay_selected(main_fit, setting, output)
        replay_attention(main_fit, setting, output)
    for dataset, models in selected.items():
        output = args.result_dir / "figs/comparison"
        if len(selected) > 1:
            output /= dataset
        ordered = {name: models[name] for name in (ANCHOR, "attention-iid", "attention")}
        joint.plot_tradeoff(ordered, output, dataset)
        (output / "joint_tradeoff.png").replace(output / "attention_comparison.png")
        joint.plot_step_comparison(ordered, dataset, output)
        plot_attention_error_types(ordered, dataset, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
