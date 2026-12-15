"""Plot actual STOP coefficients from the four models' selected checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.comparison.four_models.accuracy import MODELS, plt, save
from uncertainty.paths import ROOT
from uncertainty.training.checkpoint import load_fitted_model

PARAMETERS = ("stop_bias", "policy_confirmation_weight", "path_confirmation_weight")
LABELS = (r"Bias $b$", r"Node $\eta_N$", r"Path $\eta_P$")


def collect():
    rows, sources = [], []
    for monkey in ("xixi", "yaya"):
        for kind, _, _, _ in MODELS:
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
                model, _, record = load_fitted_model(path)
                p = model.parameters_summary()
                if kind == "posterior":
                    assert record["config"]["model"]["path_confidence"]["include_confidence"] is False
                    assert 'raw_confidence_weight' not in model.state_dict()
                    coefficients = (
                        model.stop_bias,
                        model.policy_confirmation_weight,
                        model.path_confirmation_weight,
                    )
                else:
                    stop = model.stop_confirmation
                    coefficients = (
                        stop.stop_bias,
                        stop.log_policy_confirmation_weight.exp(),
                        stop.log_path_confirmation_weight.exp(),
                    )
                actual = np.array([float(x.detach()) for x in coefficients])
                np.testing.assert_array_equal(actual, [p[k] for k in PARAMETERS])
                assert np.isfinite(actual).all() and (actual[1:] > 0).all()
                for parameter, value in zip(PARAMETERS, actual):
                    rows.append(
                        dict(
                            monkey=monkey,
                            model=kind,
                            partition=partition,
                            parameter=parameter,
                            value=value,
                            best_epoch=record["best_epoch"],
                        )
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
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.3), sharey=True, layout="constrained")
    low, high = min(0.0, table.value.min()), max(0.0, table.value.max())
    margin = 0.15 * (high - low)
    for row, monkey in enumerate(("xixi", "yaya")):
        for col, (kind, label, _, _) in enumerate(MODELS):
            ax = axes[row, col]
            for partition, name, color, offset in (
                ("no_mask", "No mask", "#888888", -0.19),
                ("mask", "Mask", "#0072B2", 0.19),
            ):
                points = (
                    table[(table.monkey == monkey) & (table.model == kind) & (table.partition == partition)]
                    .set_index("parameter")
                    .reindex(PARAMETERS)
                )
                bars = ax.bar(
                    np.arange(3) + offset, points.value, width=0.35, color=color, label=name, zorder=3
                )
                ax.bar_label(bars, labels=[f"{v:.2f}" for v in points.value], padding=3, fontsize=8)
            ax.axhline(0, color=".35", lw=0.8)
            ax.set(xticks=range(3), xticklabels=LABELS, ylim=(low - margin, high + margin))
            ax.grid(axis="y", color=".91", lw=0.7, zorder=0)
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(f"{monkey.capitalize()}\nSTOP coefficient")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, output, "8_stop_parameters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "exploration/bayesian_dynamic_decision_four_model_comparison"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table, sources = collect()
    table.to_csv(args.output / "stop_parameters.csv", index=False)
    (args.output / "stop_parameter_sources.json").write_text(
        json.dumps(
            dict(
                formula="z=b+eta_N*(C_N-0.5)+eta_P*(C_P-0.5)",
                selection="Validation-selected frozen checkpoints. No mask independent; four mask conditions share STOP coefficients.",
                coefficients="Plot transformed effective coefficients, not raw log/softplus parameters; bias retains its sign. No error bars: one fitted checkpoint per setting. Coefficient size is not empirical feature contribution.",
                sources=sources,
            ),
            indent=2,
        )
        + "\n"
    )
    plot(table, args.output)
    print(
        table.pivot(index=["monkey", "model", "partition"], columns="parameter", values="value")
        .round(4)
        .to_string()
    )
    print(args.output / "8_stop_parameters.png")


if __name__ == "__main__":
    main()
