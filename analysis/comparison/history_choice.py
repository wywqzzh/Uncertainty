"""Validation-only comparison with the frozen full model. No model is trained here."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from uncertainty.data.datasets import (
    CONTRASTS,
    SUBJECTS,
    group_datasets,
    validation_inputs,
)
from uncertainty.evaluation.metrics import score_choice as metrics
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FIGURES, FITS, group_dir, validation_path
from uncertainty.training.history import CHOICE_ROOT as ROOT
from uncertainty.training.history import batch


def compare():
    rows = []
    for job in jobs(15):
        path = job.path(FITS)
        main = joblib.load(path)
        history = joblib.load(group_dir(ROOT, job.monkey, job.group) / "fit.joblib")
        for key in ("split", "input_sha256", "monkey", "group"):
            if main[key] != history[key]:
                raise ValueError(f"{path}: unmatched {key}")
        data, _ = validation_inputs(main, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in data.items():
            saved = joblib.load(validation_path(path.parent, name))
            pred = history["predictions"][name]
            for key in ("trial_ids", "choice"):
                np.testing.assert_array_equal(pred[key], saved[key])
            labels = pred["choice"]
            model, target = batch(part, "validation")
            np.testing.assert_array_equal(target, labels)
            state = history["state_dict"]
            lp = model.log_probabilities(**state)
            np.testing.assert_allclose(lp, pred["choice_log_probabilities"], atol=1e-12, rtol=0)
            # Evaluate the exact count limit for coefficients at the numerical upper bound.
            decay = state["retention"].copy()
            decay[decay == history["retention_bounds"][1]] = 1.
            limit = metrics(model.log_probabilities(decay, state["weights"]), labels)
            full = metrics(saved["choice_log_probabilities"], labels)
            for k in ("top1", "top2", "nll"):
                np.testing.assert_allclose(full[k], main["final_by_condition"][name]["choice_" + k])
            rows.append(dict(
                monkey=job.monkey, condition=("No mask", *CONTRASTS)[names.index(name)],
                dataset=name, trials=len(labels),
                **{"history_" + k: v for k, v in metrics(lp, labels).items()},
                **{"full_" + k: v for k, v in full.items()},
                limit_random_tie_top1=limit["random_tie_top1"], limit_nll=limit["nll"],
            ))
    return pd.DataFrame(rows)


def plot(table):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True, layout="constrained")
    for i, (monkey, part) in enumerate(table.groupby("monkey")):
        part = part.set_index("condition").loc[["No mask", *CONTRASTS]]
        for j, (key, title, chance) in enumerate([
            ("top1", "Top 1", 1/8), ("top2", "Top 2", 2/8), ("nll", "Choice NLL", np.log(8)),
        ]):
            ax = axes[i, j]
            for prefix, name, color, marker in [
                ("full", "Belief-guided (full)", "#007A76", "o"),
                ("history", "History choice", "#536576", "s"),
            ]:
                ax.plot(part.index, part[f"{prefix}_{key}"], color=color, marker=marker,
                        label=name, lw=1.6, ms=4)
            ax.axhline(chance, ls="--", lw=1, color="#888888", label="Chance")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e2e8eb", lw=.6)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if j < 2:
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            else:
                ax.set_ylim(0, 2.2)
            if not i:
                ax.set_title(title, weight="bold", fontsize=11)
            else:
                ax.set_xlabel("Contrast", fontsize=9)
            if not j:
                ax.set_ylabel(monkey.capitalize() + "   Accuracy", fontsize=10)
    axes[0, 1].legend(loc="lower left", ncol=2, fontsize=7.5, frameon=False)
    folder = FIGURES / "history_choice"
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"validation.{ext}", dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    results = compare()
    results.to_csv(ROOT / "comparison.csv", index=False)
    plot(results)
