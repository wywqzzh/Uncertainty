"""Read frozen checkpoints and plot their observation kernels; no behavioral evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from analysis.comparison.four_models.accuracy import MODELS, plt, save
from analysis.parameters.standard import observation_accuracy
from analysis.visualization.conditions import COLORS
from uncertainty.paths import ROOT
from uncertainty.training.checkpoint import load_fitted_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "exploration/bayesian_dynamic_decision_four_model_comparison"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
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
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), sharey=True, layout="constrained")
    curves, parameters, sources = [], [], []
    styles = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)))
    contrasts = ("reference", "1", "0.25", "0.125", "0.0625")
    for row, monkey in enumerate(("xixi", "yaya")):
        for col, (kind, label, _, _) in enumerate(MODELS):
            ax = axes[row, col]
            maxima = []
            for partition in ("no_mask", "mask"):
                if kind == "posterior":
                    folder = (
                        ROOT
                        / "exploration/bayesian_dynamic_decision_posterior_two_confirmation"
                        / monkey
                        / partition
                    )
                else:
                    folder = (
                        ROOT
                        / "exploration/bayesian_dynamic_decision_choice_confirmation_standard"
                        / monkey
                        / partition
                        / kind
                    )
                path = folder / "fit.joblib"
                model, geometry, record = load_fitted_model(path)
                if kind == "posterior":
                    assert record["config"]["model"]["path_confidence"]["include_confidence"] is False
                p = model.parameters_summary()
                maximum = float(geometry.distances.max())
                maxima.append(maximum)
                distance = np.linspace(0, maximum, 501)
                for c, contrast in enumerate(record["config"]["model"]["joint_contrast"]["contrasts"]):
                    # Verify plotted probabilities against the actual categorical kernel.
                    kernel = model.belief.observation_kernels(c).detach().cpu().numpy()
                    expected = observation_accuracy(geometry.distances[:, 1:], maximum, p, c)
                    error = float(
                        np.abs(np.diagonal(kernel, axis1=-2, axis2=-1) - expected[..., None]).max()
                    )
                    assert error < 2e-14
                    np.testing.assert_allclose(kernel.sum(-2), 1, rtol=0, atol=2e-14)
                    values = observation_accuracy(distance, maximum, p, c)
                    color = COLORS["reference" if contrast == "reference" else "c" + contrast]
                    name = "No mask" if contrast == "reference" else "c=" + contrast
                    ax.plot(
                        distance,
                        values,
                        color=color,
                        lw=1.9,
                        ls=styles[contrasts.index(contrast)],
                        label=name,
                    )
                    meta = dict(monkey=monkey, model=kind, partition=partition, contrast=contrast)
                    parameters.append(
                        dict(
                            **meta,
                            q_near=p["q_near"],
                            a_far=p["a_far"],
                            gamma=p["gamma"][c],
                            maximum_distance=maximum,
                            best_epoch=record["best_epoch"],
                            kernel_error=error,
                        )
                    )
                    curves.extend(
                        dict(**meta, distance=float(d), probability=float(v))
                        for d, v in zip(distance, values)
                    )
                sources.append(
                    dict(
                        monkey=monkey,
                        model=kind,
                        partition=partition,
                        checkpoint=str(path),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        best_epoch=record["best_epoch"],
                    )
                )
            ax.axhline(1 / 6, ls=":", color=".7", lw=0.8, zorder=0)
            ax.set(xlim=(0, max(maxima)), ylim=(0, 1.04))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", color=".92", lw=0.7)
            ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none", fontsize=8)
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(f"{monkey.capitalize()}\nCorrect observation probability")
            if row == 1:
                ax.set_xlabel("Distance (task units)")
    save(fig, args.output, "5_observation_functions")
    pd.DataFrame(parameters).to_csv(args.output / "observation_parameters.csv", index=False)
    pd.DataFrame(curves).to_csv(args.output / "observation_curves.csv", index=False)
    (args.output / "observation_sources.json").write_text(
        json.dumps(
            dict(
                formula="Q_c(d)=1/6+(q_near-1/6)*(a_far+(1-a_far)*(1-d/D)^gamma_c)",
                definition="Probability of observing the correct reward category; not decay weight g(d) or behavioral prediction accuracy.",
                selection="Frozen validation-selected checkpoints, No mask separate from mask; no refit or TEST evaluation.",
                sources=sources,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        f"Verified {len(parameters)} condition kernels; max error {max(p['kernel_error'] for p in parameters):.3g}"
    )
    print(args.output / "5_observation_functions.png")


if __name__ == "__main__":
    main()
