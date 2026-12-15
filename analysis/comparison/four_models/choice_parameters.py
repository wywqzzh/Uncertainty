"""Signed choice coefficients of the retained normalized choice models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.comparison.four_models.accuracy import MODELS, plt, save
from uncertainty.paths import ROOT
from uncertainty.training.checkpoint import load_fitted_model

SOURCE = ROOT / "exploration/bayesian_dynamic_decision_choice_confirmation_standard"
COLORS = ("#0072B2", "#D55E00")


def collect():
    rows, sources = [], []
    generator = torch.Generator().manual_seed(1234)
    beliefs = torch.rand((7, 14, 6), generator=generator, dtype=torch.float64)
    beliefs = beliefs / beliefs.sum(-1, keepdim=True)
    for kind, _, _, _ in MODELS[1:]:
        for monkey in ("xixi", "yaya"):
            for partition in ("no_mask", "mask"):
                path = SOURCE / monkey / partition / kind / "fit.joblib"
                model, geometry, record = load_fitted_model(path)
                p = model.parameters_summary()
                assert model.normalize_values
                if kind == "path_entropy":
                    alpha = np.array([1 / p["choice_temperature"]])
                    negative_entropy = np.array([-p["entropy_weight"] / p["choice_temperature"]])
                    with torch.no_grad():
                        pmf = model.path_rewards.reward_distributions(beliefs)
                        mean = (pmf @ model.reward_levels - 10.5) / 7.5
                        entropy = -(pmf * pmf.log()).sum(-1) / np.log(16)
                        expected = alpha[0] * mean + negative_entropy[0] * entropy
                        actual = model.choice_logits(beliefs)
                else:
                    alpha = np.asarray(p["value_weights"])
                    negative_entropy = -np.asarray(p["entropy_weights"])
                    with torch.no_grad():
                        features = model.state_features(beliefs, np.zeros(len(beliefs), dtype=int))
                        nodes = geometry.paths - 1
                        a = alpha if kind == "depth_weights" else alpha[nodes]
                        e = negative_entropy if kind == "depth_weights" else negative_entropy[nodes]
                        expected = (
                            features[:, :14][:, nodes] * torch.tensor(a)
                            + features[:, 14:28][:, nodes] * torch.tensor(e)
                        ).sum(-1)
                        actual = model.choice_logits(features)
                np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-13, atol=1e-13)
                assert (alpha > 0).all() and (negative_entropy < 0).all()
                for term, weights in (("value", alpha), ("entropy", negative_entropy)):
                    for index, value in enumerate(weights, 1):
                        rows.append(
                            dict(
                                monkey=monkey,
                                model=kind,
                                partition=partition,
                                term=term,
                                position=index,
                                coefficient=float(value),
                                best_epoch=record["best_epoch"],
                            )
                        )
                sources.append(
                    dict(
                        monkey=monkey,
                        model=kind,
                        partition=partition,
                        source=str(path),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        best_epoch=record["best_epoch"],
                        entropy_weight=p.get("entropy_weight"),
                        choice_temperature=p.get("choice_temperature"),
                        max_logit_error=float((actual - expected).abs().max()),
                    )
                )
    return pd.DataFrame(rows), sources


def plot(table, output, kind, title, index):
    table = table[table.model == kind]
    low, high = table.coefficient.min(), table.coefficient.max()
    padding = 0.18 * (high - low)
    fig, axes = plt.subplots(
        2, 2, figsize=(12 if kind == "node_weights" else 10, 7.3), sharey=True, layout="constrained"
    )
    for row, monkey in enumerate(("xixi", "yaya")):
        for col, partition in enumerate(("no_mask", "mask")):
            ax = axes[row, col]
            part = table[(table.monkey == monkey) & (table.partition == partition)]
            for i, (term, label) in enumerate((("value", "Value"), ("entropy", "Entropy penalty"))):
                values = part[part.term == term].sort_values("position")
                if kind == "path_entropy":
                    x, width = np.array([i]), 0.55
                else:
                    x, width = values.position.to_numpy() + (-0.19 if i == 0 else 0.19), 0.36
                bars = ax.bar(x, values.coefficient, width=width, color=COLORS[i], label=label, zorder=3)
                if kind != "node_weights":
                    ax.bar_label(
                        bars, labels=[f"{v:.2f}" for v in values.coefficient], padding=3, fontsize=9
                    )
            if kind == "path_entropy":
                ax.set(
                    xticks=[0, 1],
                    xticklabels=[r"Value $1/\tau$", r"Entropy $-\lambda_H/\tau$"],
                    xlim=(-0.65, 1.65),
                )
            else:
                count = 3 if kind == "depth_weights" else 14
                ax.set(xticks=np.arange(1, count + 1), xlim=(0.35, count + 0.65))
                if row == 1:
                    ax.set_xlabel("Depth" if kind == "depth_weights" else "Node")
            ax.set_ylim(low - padding, high + padding)
            ax.axhline(0, color=".35", lw=0.8)
            ax.grid(axis="y", color=".91", lw=0.7, zorder=0)
            if row == 0:
                ax.set_title("No mask" if partition == "no_mask" else "Mask")
            if col == 0:
                ax.set_ylabel(f"{monkey.capitalize()}\nChoice coefficient")
    if kind != "path_entropy":
        axes[0, 0].legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=14)
    save(fig, output, f"9.{index}_choice_parameters_{kind}")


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
    table, sources = collect()
    table.to_csv(args.output / "choice_parameters.csv", index=False)
    (args.output / "choice_parameter_sources.json").write_text(
        json.dumps(
            dict(
                sources=sources,
                selection="Frozen validation-selected No mask / mask separate fits; no refit or TEST evaluation.",
                formulas={
                    "path_entropy": "S=(1/tau)*normalized_path_mean+(-lambda_H/tau)*path_entropy",
                    "depth_weights": "S=sum_depth(alpha_d*normalized_node_mean-lambda_d*node_entropy)",
                    "node_weights": "S=sum_nodes_in_path(alpha_j*normalized_node_mean-lambda_j*node_entropy)",
                },
                interpretation="Signed effective logit coefficients, not empirical trial contributions. Path vs node entropy and feature aggregation differ; cross-model coefficient magnitudes are not directly comparable. One checkpoint per setting, no parameter error bars.",
                posterior="pi=q has no learned choice coefficients; omitted from parameter plots.",
            ),
            indent=2,
        )
        + "\n"
    )
    for index, (kind, label, _, _) in enumerate(MODELS[1:], 1):
        plot(table, args.output, kind, label, index)
    print(
        f"Verified all 12 checkpoint choice formulas; maximum logit error: {max(s['max_logit_error'] for s in sources):.3g}"
    )
    print(args.output)


if __name__ == "__main__":
    main()
