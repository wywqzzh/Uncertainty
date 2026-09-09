"""Compare quadratic and cubic layer logits, without belief or other bias terms."""

from pathlib import Path
import argparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def polynomial_loss(parameters, features, counts):
    coefficients = parameters.reshape(2, features.shape[1])
    logits = np.zeros_like(counts, dtype=float)
    logits[:, :2] = features @ coefficients.T
    logits += np.log([2, 4, 8])
    log_probabilities = logits - logsumexp(logits, axis=1, keepdims=True)
    total = counts.sum()
    residual = np.exp(log_probabilities) * counts.sum(axis=1, keepdims=True) - counts
    return (-np.sum(counts * log_probabilities) / total,
            (residual[:, :2].T @ features).ravel() / total)


def predict_layers(times, coefficients, scale):
    x = (np.asarray(times) - 1) / scale
    design = np.vander(x, N=coefficients.shape[1], increasing=True)
    logits = np.zeros((len(x), 3))
    logits[:, :2] = design @ coefficients.T
    return softmax(logits + np.log([2, 4, 8]), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-step", type=int, help="Last fixation included in both fitting and plotting.")
    args = parser.parse_args()
    if args.max_step is not None and args.max_step < 1:
        parser.error("--max-step must be positive")
    frame = joblib.load(args.data_dir / f"{args.dataset}.joblib")
    sequences = frame.loc[frame.choice_valid, "fixation_seq"]
    max_length = max(map(len, sequences))
    counts = np.zeros((max_length, 3), dtype=int)
    for sequence in sequences:
        nodes = np.asarray(sequence)
        layers = np.where(nodes <= 2, 0, np.where(nodes <= 6, 1, 2))
        np.add.at(counts, (np.arange(len(nodes)), layers), 1)
    if args.max_step is not None:
        counts = counts[:args.max_step]
        max_length = len(counts)
    totals = counts.sum(axis=1)
    print("Fitted prediction count:", totals.sum(), "steps:", max_length)
    steps = np.arange(1, max_length + 1)
    scale = max(max_length - 1, 1)
    r = (steps - 1) / scale
    fits = {}
    losses = []
    fine_steps = np.linspace(1, max_length, 400)
    for degree, label in ((2, "Quadratic"), (3, "Cubic")):
        features = np.vander(r, N=degree + 1, increasing=True)
        # The cubic model starts at the quadratic solution with zero cubic terms.
        initial = (np.zeros((2, 3)) if degree == 2
                   else np.column_stack((coefficients, np.zeros(2))))
        result = minimize(polynomial_loss, initial.ravel(), args=(features, counts), jac=True,
                          method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
        loss, gradient = polynomial_loss(result.x, features, counts)
        if not result.success and np.max(np.abs(gradient)) > 1e-7:
            raise RuntimeError(result.message)
        coefficients = result.x.reshape(2, degree + 1)
        probabilities = predict_layers(steps, coefficients, scale)
        fits[label] = predict_layers(fine_steps, coefficients, scale)
        losses.append(loss * counts.sum())
        print(label, "fit:", result.message, "NLL:", losses[-1])
        print("Raw r=t-1 polynomial coefficients; layer 3 reference=0:")
        print(coefficients / scale ** np.arange(degree + 1))
        observed = counts / totals[:, None]
        for limit in sorted({min(8, max_length), max_length}):
            error = np.average(np.abs(probabilities[:limit] - observed[:limit]).mean(axis=1),
                               weights=totals[:limit])
            print(f"Steps 1-{limit} weighted mean absolute probability error: {100 * error:.4f} pp")
        print("step n observed_L1_L2_L3 fitted_L1_L2_L3")
        for step, n, actual, fitted in zip(steps, totals, observed, probabilities):
            print(step, n, np.round(actual * 100, 2), np.round(fitted * 100, 2))
    assert losses[1] <= losses[0] + 1e-7

    args.output_dir.mkdir(parents=True, exist_ok=True)
    node_labels = ("1, 2", "3-6", "7-14")
    for layer in range(3):
        fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
        ax.plot(fine_steps, fits["Quadratic"][:, layer], color="#315b8a", lw=2,
                linestyle="--", label="Quadratic-bias softmax fit")
        ax.plot(fine_steps, fits["Cubic"][:, layer], color="#b54a3a", lw=2,
                label="Cubic-bias softmax fit")
        ax.scatter(steps, counts[:, layer] / totals, color="#222222", edgecolor="white",
                   linewidth=0.8, s=52, zorder=3, label="Observed selection proportion")
        ax.set(title=f"Layer {layer + 1} | nodes {node_labels[layer]}",
               xlabel="Actual fixation number (available trials)",
               ylabel="Layer selection probability", ylim=(-0.02, 1.04),
               xlim=(0.7, max_length + 0.3))
        ax.set_xticks(steps, [f"{t}\n(n={n:,})" for t, n in zip(steps, totals)], fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=9, loc="upper right" if layer == 0 else "upper left")
        fig.suptitle(args.dataset, fontsize=11)
        suffix = "" if args.max_step is None else f"_steps-1-{max_length}"
        output = args.output_dir / f"class_time_quadratic_cubic_layer_{layer + 1}{suffix}.png"
        fig.savefig(output, dpi=180)
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    main()
