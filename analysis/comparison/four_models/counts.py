"""Plot paired validation fixation-count distributions for the four retained readouts."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from analysis.comparison.four_models.accuracy import CONDITIONS, MODELS, plt, save
from uncertainty.data.datasets import load_dataset
from uncertainty.paths import ROOT


def collect():
    rows, audit, paired = [], [], {}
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
                    trials = load_dataset(
                        dataset,
                        record["config"],
                        split={"validation": record["split"][dataset]["validation"]},
                    )["subsets"]["validation"]["trials"]
                    key = (monkey, dataset)
                    if key in paired:
                        np.testing.assert_array_equal(trials.trial_ids, paired[key][0])
                        np.testing.assert_array_equal(trials.lengths, paired[key][1])
                    else:
                        paired[key] = (trials.trial_ids, trials.lengths)
                    samples, truncations = [], []
                    for seed in (1234, 1235, 1236):
                        generated = joblib.load(simulation / dataset / f"stochastic_seed-{seed}.joblib")
                        saved = joblib.load(simulation / dataset / f"state_seed-{seed}.joblib")
                        assert saved["subset"] == "validation"
                        np.testing.assert_array_equal(generated.trial_uid, trials.trial_ids)
                        lengths = generated.fixation_seq.map(len).to_numpy()
                        np.testing.assert_array_equal(lengths, saved["state"].lengths)
                        samples.append(lengths)
                        truncations.append(int(np.sum(saved["state"].truncated)))
                    size = 1 + max(int(trials.lengths.max()), *(int(x.max()) for x in samples))
                    real = np.bincount(trials.lengths, minlength=size) / len(trials.lengths)
                    probabilities = np.stack([np.bincount(x, minlength=size) / len(x) for x in samples])
                    np.testing.assert_allclose(real.sum(), 1.0, atol=1e-14)
                    np.testing.assert_allclose(probabilities.sum(1), 1.0, atol=1e-14)
                    cached = pd.read_csv(
                        folder / "validation" / dataset / "fixation_count_distribution.csv"
                    )
                    np.testing.assert_allclose(cached.real, real, atol=1e-14)
                    np.testing.assert_allclose(cached.simulation, probabilities.mean(0), atol=1e-14)
                    contrast = dataset.split("-c")[1].split("_")[0] if "-c" in dataset else "No mask"
                    for count in range(size):
                        rows.append(
                            dict(
                                monkey=monkey,
                                contrast=contrast,
                                dataset=dataset,
                                model=model,
                                fixations=count,
                                real=real[count],
                                simulation=probabilities[:, count].mean(),
                                seed_min=probabilities[:, count].min(),
                                seed_max=probabilities[:, count].max(),
                                trials_per_seed=len(trials.lengths),
                            )
                        )
                    audit.append(
                        dict(
                            monkey=monkey,
                            model=model,
                            dataset=dataset,
                            checkpoint=str(folder / "fit.joblib"),
                            best_epoch=record["best_epoch"],
                            trials=len(trials.lengths),
                            seeds=[1234, 1235, 1236],
                            truncated=truncations,
                            real_mean=float(trials.lengths.mean()),
                            simulation_mean=float(np.mean(samples)),
                        )
                    )
    return pd.DataFrame(rows), audit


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
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.5), layout="constrained")
    for row, monkey in enumerate(("xixi", "yaya")):
        for col, condition in enumerate(CONDITIONS):
            ax = axes[row, col]
            panel = table[(table.monkey == monkey) & (table.contrast == condition)]
            xmax = int(panel.fixations.max())
            x = np.arange(xmax + 1)
            real = panel[panel.model == "posterior"].set_index("fixations").real.reindex(x, fill_value=0)
            ax.plot(x, real, color="black", marker="o", ms=3.2, lw=2.2, label="Monkey", zorder=5)
            for model, label, color, marker in MODELS:
                points = panel[panel.model == model].set_index("fixations").reindex(x, fill_value=0)
                ax.plot(
                    x, points.simulation, color=color, marker=marker, ms=2.8, lw=1.5, label=label, alpha=0.9
                )
            ax.set_xlim(-0.3, xmax + 0.3)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.grid(axis="y", color=".91", lw=0.7)
            if row == 0:
                ax.set_title("No mask" if condition == "No mask" else f"Contrast {condition}")
            if col == 0:
                ax.set_ylabel(f"{monkey.capitalize()}\nProbability")
            if row == 1:
                ax.set_xlabel("Fixation count")
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8, handlelength=1.6)
    save(fig, output, "4_fixation_count_distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "exploration/bayesian_dynamic_decision_four_model_comparison"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table, audit = collect()
    table.to_csv(args.output / "fixation_count_distribution.csv", index=False)
    (args.output / "fixation_count_sources.json").write_text(
        json.dumps(
            dict(
                subset="validation",
                paired_trials_checked=True,
                cached_distributions_verified=True,
                definition="P(N=k)=count(N=k)/trial_count. Model curves average three equally sized paired stochastic simulations. No smoothing; max_fixations=30 for simulation.",
                sources=audit,
            ),
            indent=2,
        )
        + "\n"
    )
    plot(table, args.output)
    print(
        f"Verified {len(audit)} model/condition sets; {sum(sum(x['truncated']) for x in audit)} truncated simulations."
    )
    print(args.output / "4_fixation_count_distribution.png")


if __name__ == "__main__":
    main()
