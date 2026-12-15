"""Reward-conditioned root-to-descendant transitions in paired validation behavior."""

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


def transition_counts(sequences, values, descendants):
    """Return trial x reward counts; terminal states are never opportunities."""
    total = np.zeros((len(sequences), 6), dtype=int)
    success = np.zeros_like(total)
    for i, sequence in enumerate(sequences):
        sequence = np.asarray(sequence, dtype=int)
        for current, following in zip(sequence[:-1], sequence[1:]):
            if current not in (1, 2):
                continue
            reward = int(values[i, current - 1]) - 1
            total[i, reward] += 1
            success[i, reward] += int(descendants[current, following])
    assert (success <= total).all()
    return success, total


def summarize(success, total, n_bootstrap, seed):
    # Resample original tasks, retaining all visits and simulation seeds together.
    n = len(total)
    denominator = total.sum(0)
    proportion = np.divide(success.sum(0), denominator, out=np.full(6, np.nan), where=denominator > 0)
    rng = np.random.default_rng(seed)
    boot = []
    for start in range(0, n_bootstrap, 100):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(100, n_bootstrap - start))
        numerator, denom = weights @ success, weights @ total
        boot.append(np.divide(numerator, denom, out=np.full(numerator.shape, np.nan), where=denom > 0))
    boot = np.concatenate(boot)
    intervals = np.full((2, 6), np.nan)
    for reward in range(6):
        if denominator[reward]:
            intervals[:, reward] = np.nanpercentile(boot[:, reward], [2.5, 97.5])
    return proportion, intervals


def collect(n_bootstrap, seed, min_trials):
    rows, sources, paired = [], [], {}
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
                    descendants = data["geometry"].descendants
                    contrast = dataset.split("-c")[1].split("_")[0] if "-c" in dataset else "No mask"
                    key = (monkey, dataset)
                    series = []
                    if key not in paired:
                        paired[key] = (
                            trials.trial_ids,
                            trials.node_values,
                            trials.fixations,
                            trials.lengths,
                        )
                        sequences = [seq[:length] for seq, length in zip(trials.fixations, trials.lengths)]
                        series.append(
                            ("monkey", *transition_counts(sequences, trials.node_values, descendants))
                        )
                    else:
                        for a, b in zip(
                            (trials.trial_ids, trials.node_values, trials.fixations, trials.lengths),
                            paired[key],
                        ):
                            np.testing.assert_array_equal(a, b)
                    successful = np.zeros((len(trials.lengths), 6), dtype=int)
                    opportunities = np.zeros_like(successful)
                    for simulation_seed in (1234, 1235, 1236):
                        path = simulation / dataset / f"stochastic_seed-{simulation_seed}.joblib"
                        frame = joblib.load(path)
                        np.testing.assert_array_equal(frame.trial_uid, trials.trial_ids)
                        np.testing.assert_array_equal(np.stack(frame.node_values), trials.node_values)
                        a, b = transition_counts(
                            frame.fixation_seq.tolist(), trials.node_values, descendants
                        )
                        successful += a
                        opportunities += b
                        sources.append(
                            dict(
                                monkey=monkey,
                                model=model,
                                dataset=dataset,
                                seed=simulation_seed,
                                source=str(path),
                            )
                        )
                    series.append((model, successful, opportunities))
                    for kind, success, total in series:
                        probability, ci = summarize(success, total, n_bootstrap, seed)
                        for r in range(6):
                            support = int((total[:, r] > 0).sum())
                            rows.append(
                                dict(
                                    monkey=monkey,
                                    contrast=contrast,
                                    dataset=dataset,
                                    model=kind,
                                    reward=r + 1,
                                    probability=probability[r],
                                    ci_low=ci[0, r],
                                    ci_high=ci[1, r],
                                    successes=int(success[:, r].sum()),
                                    opportunities=int(total[:, r].sum()),
                                    supporting_trials=support,
                                    displayed=support >= min_trials,
                                    validation_trials=len(total),
                                    simulation_seeds=0 if kind == "monkey" else 3,
                                )
                            )
    return pd.DataFrame(rows), sources


def plot(table, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.7), sharey=True, layout="constrained")
    for row, monkey in enumerate(("xixi", "yaya")):
        for col, contrast in enumerate(CONDITIONS):
            ax = axes[row, col]
            panel = table[(table.monkey == monkey) & (table.contrast == contrast)]
            for model, label, color, marker in (("monkey", "Monkey", "black", "o"), *MODELS):
                points = panel[panel.model == model].sort_values("reward")
                y = points.probability.where(points.displayed).to_numpy()
                low, high = points.ci_low.where(points.displayed), points.ci_high.where(points.displayed)
                ax.fill_between(points.reward, low, high, color=color, alpha=0.08, linewidth=0)
                ax.plot(
                    points.reward,
                    y,
                    color=color,
                    marker=marker,
                    ms=4,
                    lw=2 if model == "monkey" else 1.5,
                    zorder=5 if model == "monkey" else 2,
                    label=label,
                )
            ax.set(xlim=(0.8, 6.2), ylim=(0, 1.04), xticks=np.arange(1, 7))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", color=".91", lw=0.7)
            if row == 0:
                ax.set_title("No mask" if contrast == "No mask" else f"Contrast {contrast}")
            if row == 1:
                ax.set_xlabel("Current root reward")
            if col == 0:
                ax.set_ylabel(f"{monkey.capitalize()}\nP(next fixation in same-tree descendants)")
    axes[0, 0].legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none", fontsize=8)
    save(fig, output, "7_reward_guided_exploration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "exploration/bayesian_dynamic_decision_four_model_comparison"
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--min-trials", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table, sources = collect(args.bootstrap, args.seed, args.min_trials)
    table.to_csv(args.output / "reward_guided_exploration.csv", index=False)
    (args.output / "reward_guided_exploration_sources.json").write_text(
        json.dumps(
            dict(
                subset="validation",
                sources=sources,
                paired_trials_checked=True,
                definition="Among root fixations (node 1 or 2) with a next fixation, fraction whose immediate next node is any strict descendant of that root. Condition on actual root reward 1..6. Terminal root visits excluded; repeated visits retained.",
                simulation="Pool transition counts across 3 closed-loop seeds, summing within each task before bootstrap. Not teacher-forced predictions.",
                uncertainty=f"{args.bootstrap} paired trial-cluster bootstrap replicates, percentile 95% CI, seed {args.seed}. Resample tasks with all visits/seeds together. Monte Carlo seed variability and parameter uncertainty not separately estimated.",
                min_supporting_trials=args.min_trials,
            ),
            indent=2,
        )
        + "\n"
    )
    plot(table, args.output)
    print(
        f"Verified {len(sources)} simulations. Minimum supporting tasks: {table.supporting_trials.min()}; omitted {int((~table.displayed).sum())} / {len(table)} points."
    )
    print(args.output / "7_reward_guided_exploration.png")


if __name__ == "__main__":
    main()
