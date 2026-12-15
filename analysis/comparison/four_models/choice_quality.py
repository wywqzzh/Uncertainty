"""Objective Top1/Top2 choice rates in paired real and closed-loop simulated trials."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from analysis.comparison.four_models.accuracy import CONDITIONS, MODELS, plt, save
from uncertainty.data.datasets import load_dataset
from uncertainty.paths import ROOT


def quality(values, chosen, paths):
    assert (chosen[:, None, :] == paths[None]).all(-1).any(-1).all()
    rewards = np.sort(values[:, paths - 1].sum(-1), axis=1)
    received = np.take_along_axis(values, chosen - 1, axis=1).sum(1)
    hits = np.column_stack((received == rewards[:, -1], received >= rewards[:, -2]))
    assert (hits[:, 0] <= hits[:, 1]).all()
    return hits


def collect():
    rows, paired, sources = [], {}, []
    for monkey in ("xixi", "yaya"):
        for model, _, _, _ in MODELS:
            for partition in ("no_mask", "mask"):
                if model == "posterior":
                    folder = (
                        ROOT
                        / "exploration/bayesian_dynamic_decision_posterior_two_confirmation"
                        / monkey
                        / partition
                    )
                    simulation = folder / "validation/simulation"
                else:
                    folder = (
                        ROOT
                        / "exploration/bayesian_dynamic_decision_choice_confirmation_standard"
                        / monkey
                        / partition
                        / model
                    )
                    simulation = folder / "simulation"
                record = joblib.load(folder / "fit.joblib")
                for dataset in record["config"]["model"]["joint_contrast"]["datasets"]:
                    data = load_dataset(
                        dataset,
                        record["config"],
                        split={"validation": record["split"][dataset]["validation"]},
                    )
                    trials = data["subsets"]["validation"]["trials"]
                    contrast = dataset.split("-c")[1].split("_")[0] if "-c" in dataset else "No mask"
                    meta = dict(monkey=monkey, contrast=contrast, dataset=dataset)
                    real = quality(trials.node_values, trials.chosen_paths, data["geometry"].paths)
                    key = (monkey, dataset)
                    if key not in paired:
                        paired[key] = (trials.trial_ids, trials.node_values, real)
                        for k, metric in enumerate(("Top1", "Top2")):
                            rows.append(
                                dict(
                                    **meta,
                                    model="monkey",
                                    seed=-1,
                                    metric=metric,
                                    n_trials=len(real),
                                    n_success=int(real[:, k].sum()),
                                    proportion=real[:, k].mean(),
                                )
                            )
                    else:
                        for a, b in zip((trials.trial_ids, trials.node_values, real), paired[key]):
                            np.testing.assert_array_equal(a, b)
                    for seed in (1234, 1235, 1236):
                        path = simulation / dataset / f"stochastic_seed-{seed}.joblib"
                        generated = joblib.load(path)
                        np.testing.assert_array_equal(generated.trial_uid, trials.trial_ids)
                        np.testing.assert_array_equal(np.stack(generated.node_values), trials.node_values)
                        hits = quality(
                            trials.node_values, np.stack(generated.chosen_path), data["geometry"].paths
                        )
                        for k, metric in enumerate(("Top1", "Top2")):
                            rows.append(
                                dict(
                                    **meta,
                                    model=model,
                                    seed=seed,
                                    metric=metric,
                                    n_trials=len(hits),
                                    n_success=int(hits[:, k].sum()),
                                    proportion=hits[:, k].mean(),
                                )
                            )
                        sources.append(dict(**meta, model=model, seed=seed, source=str(path)))
    return pd.DataFrame(rows), sources


def plot(table, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 5, figsize=(16, 7.5), sharey=True, layout="constrained")
    for row, monkey in enumerate(("xixi", "yaya")):
        for col, contrast in enumerate(CONDITIONS):
            ax = axes[row, col]
            part = table[(table.monkey == monkey) & (table.contrast == contrast)]
            for model, label, color, marker in (("monkey", "Monkey", "black", "o"), *MODELS):
                points = part[part.model == model].set_index("metric").reindex(("Top1", "Top2"))
                ax.plot(
                    [0, 1],
                    points.proportion,
                    color=color,
                    marker=marker,
                    lw=2.3 if model == "monkey" else 1.6,
                    ms=6 if model == "monkey" else 5,
                    zorder=5 if model == "monkey" else 2,
                    label=label,
                )
            ax.set(xlim=(-0.25, 1.25), ylim=(0, 1.04), xticks=[0, 1], xticklabels=["Top1", "Top2"])
            if row == 0:
                ax.set_title("No mask" if contrast == "No mask" else f"Contrast {contrast}")
            if col == 0:
                ax.set_ylabel(f"{monkey.capitalize()}\nChoice proportion")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", color=".91", lw=0.7)
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=9)
    save(fig, output, "6_objective_choice")
    for name in ("6.1_xixi_objective_choice", "6.2_yaya_objective_choice"):
        for suffix in ("png", "pdf"):
            (output / f"{name}.{suffix}").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "exploration/bayesian_dynamic_decision_four_model_comparison"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table, sources = collect()
    table.to_csv(args.output / "objective_choice_by_seed.csv", index=False)
    summary = table.groupby(["monkey", "contrast", "dataset", "model", "metric"], as_index=False).agg(
        proportion=("proportion", "mean"),
        seed_min=("proportion", "min"),
        seed_max=("proportion", "max"),
        trials_per_seed=("n_trials", "first"),
    )
    summary.to_csv(args.output / "objective_choice_summary.csv", index=False)
    (args.output / "objective_choice_sources.json").write_text(
        json.dumps(
            dict(
                subset="validation",
                paired_trials_checked=True,
                sources=sources,
                top1="Chosen true reward equals maximum among eight paths, including ties.",
                top2="Chosen true reward >= second largest among eight paths, including Top1 and ties at cutoff (not second distinct reward).",
                simulation="Mean of three equally sized paired stochastic closed-loop runs. Not history-conditioned prediction accuracy. No refit or TEST evaluation.",
            ),
            indent=2,
        )
        + "\n"
    )
    plot(summary, args.output)
    print(f"Verified {len(sources)} simulation datasets, 10 paired validation task sets.")
    print(args.output)


if __name__ == "__main__":
    main()
