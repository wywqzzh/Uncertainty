#!/usr/bin/env python
"""Compare actual and shuffled durations on TRAIN/VALIDATION, never TEST."""

import argparse
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root), str(root / "src")]

import numpy as np

from scripts.descriptive.sequence.joint import plot as joint
from scripts.descriptive.sequence.common import load_subset
from scripts.descriptive.sequence.evaluation import select_main, training_basin
from uncertainty.categorical import CategoricalParams, observation_matrix


def plot_durations(data, main, basin, output, *, title):
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    durations = data.fixation_duration_ms[active]
    params = CategoricalParams(**main["evaluation_params"])
    _, geometry, model, _ = load_subset(main["evaluation_config"], main["split"], "train", trial_limit=1)
    figure, axes = joint.plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    figure.suptitle(title, fontsize=11)
    axes[0].hist(durations, bins=50, color=joint.COLORS[0])
    axes[0].set(xlabel="Effective fixation duration (ms)", ylabel="TRAIN fixations",
                title=f"All effective durations; n={durations.size}")
    for node in range(1, 15):
        values = data.fixation_duration_ms[active & (data.fixations == node)]
        if values.size:
            low, median, high = np.percentile(values, [25, 50, 75])
            axes[1].errorbar(node, median, yerr=[[median-low], [high-median]],
                             fmt="o", color=joint.COLORS[0])
    axes[1].set(xlabel="Actual fixation node", ylabel="Duration median and IQR (ms)", xticks=range(1, 15))
    joint.save_figure(figure, output / "duration_distribution.png", "TRAIN durations only; IQR is not a confidence interval.")

    grid = np.r_[0., np.geomspace(1., float(durations.max()), 300)]
    weight = -np.expm1(-grid / params.observation_tau_ms)
    figure, axes = joint.plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    figure.suptitle(title, fontsize=11)
    for result in basin:
        tau = result["evaluation_params"]["observation_tau_ms"]
        axes[0].plot(grid, -np.expm1(-grid/tau), color=joint.COLORS[0], alpha=.12)
    axes[0].plot(grid, weight, color=joint.COLORS[1], label="Validation-selected fit")
    axes[0].set(xlabel="Completed fixation duration (ms)", ylabel="w(D)", ylim=(0, 1.02))
    axes[0].legend()
    for distance in (0., geometry.distances.max()/2., geometry.distances.max()):
        kernel = observation_matrix(distance, geometry.distances.max(), model.confusion,
                                    params.q_near, params.a_far, params.gamma)
        correct = np.diag(kernel).mean()
        axes[1].plot(grid, weight*correct+(1-weight)/6., label=f"d={distance:.2f}")
    axes[1].set(xlabel="Completed fixation duration (ms)", ylabel="Mean correct observation probability", ylim=(0, 1.02))
    axes[1].legend()
    for axis in axes:
        axis.set_xscale("symlog", linthresh=10.)
    joint.save_figure(figure, output / "duration_observation.png",
                      "Curves span actual TRAIN durations; faint curves are training-basin parameter variation, not confidence intervals.")

    figure, axes = joint.plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    figure.suptitle(title, fontsize=11)
    tau = [result["evaluation_params"]["observation_tau_ms"] for result in basin]
    for axis, name in zip(axes, ("q_near", "a_far", "gamma")):
        axis.scatter(tau, [result["evaluation_params"][name] for result in basin], alpha=.7)
        axis.set(xlabel="observation_tau_ms", ylabel=name, xscale="log")
    joint.save_figure(figure, output / "duration_parameter_tradeoff.png", "Training-objective basin only; independent optimization starts are not statistical replicates.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=root / "exploration/categorical_sequence/03_duration")
    parser.add_argument("--anchor-dir", type=Path, default=root / "exploration/categorical_sequence/01_joint/joint-c03")
    args = parser.parse_args(argv)
    groups = joint.discover_results(args.result_dir, ("joint-time", "joint-time-shuffled"))
    groups.update(joint.discover_results(args.anchor_dir, ("joint-c03",)))
    selected = {}
    for (setting, dataset), results in sorted(groups.items()):
        finite = [result for result in results if joint.finite_result(result)]
        best = select_main(finite)
        basin = training_basin(finite)
        selected[setting] = best
        joint.report(setting, results, best, basin)
        if setting == "joint-c03":
            continue
        output = args.result_dir / setting / "figs" / dataset
        joint.plot_parameters(finite, basin, best, setting, output)
        joint.replay_selected(best, setting, output)
        data, _, _, _ = load_subset(best["evaluation_config"], best["split"], "train")
        plot_durations(data, best, basin, output, title=joint.context(setting, best, "train"))
    if set(selected) != {"joint-c03", "joint-time", "joint-time-shuffled"}:
        raise ValueError("Need the anchor and both duration conditions.")
    anchor = selected["joint-c03"]
    for candidate in selected.values():
        if candidate["split"] != anchor["split"]:
            raise ValueError("Session split differs from the anchor.")
        for subset in joint.SUBSETS:
            np.testing.assert_array_equal(candidate[subset]["trial_ids"], anchor[subset]["trial_ids"])
    ordered = {name: selected[name] for name in ("joint-c03", "joint-time", "joint-time-shuffled")}
    output = args.result_dir / "figs/comparison"
    joint.plot_tradeoff(ordered, output, anchor["dataset"])
    (output / "joint_tradeoff.png").replace(output / "duration_comparison.png")
    joint.plot_step_comparison(ordered, anchor["dataset"], output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
