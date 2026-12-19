"""Compare frozen stopping hazards at matching validation prefixes, without fitting."""

from argparse import ArgumentParser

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
from uncertainty.evaluation.metrics import score_stop as metrics
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FIGURES, FITS, validation_path
from uncertainty.training.history import STOP_ROOT as ROOT
from uncertainty.training.history import load_condition


def trial_losses(logp, lengths):
    cont = np.arange(logp.shape[1]) < lengths[:, None]
    return -(logp[..., 0] * cont).sum(1) - logp[np.arange(len(lengths)), lengths, 1]


def paired_interval(delta, sessions, seed=1234):
    """Bootstrap paired trial NLL differences, retaining all trials in each sampled session."""
    labels, ids = np.unique(sessions, return_inverse=True)
    unit = "session"
    if len(labels) == 1:
        ids = np.arange(len(delta))
        unit = "trial"
    sums, sizes = np.bincount(ids, weights=delta), np.bincount(ids)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(40):
        sample = rng.integers(len(sums), size=(250, len(sums)))
        means.extend(sums[sample].sum(1) / sizes[sample].sum(1))
    return unit, *np.quantile(means, [.025, .975])


def compare():
    rows = []
    for job in jobs(15):
        path = job.path(FITS)
        main = joblib.load(path)
        prepared, _ = validation_inputs(main, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in prepared.items():
            caches = [("full", joblib.load(validation_path(path.parent, name)),
                       main["final_by_condition"][name])]
            history = load_condition(name)
            for field in ("split", "input_sha256"):
                if main[field][name] != history[field]:
                    raise ValueError(f"Unmatched {field} for {name}")
            caches.append(("history", history["predictions"], history["validation"]))
            val = part["subsets"]["validation"]
            trials = val["trials"]
            lengths = trials.lengths
            row = dict(monkey=job.monkey, condition=("No mask", *CONTRASTS)[names.index(name)],
                       dataset=name, trials=len(lengths), decisions=int(sum(lengths + 1)))
            losses = {}
            for key, cache, ref in caches:
                np.testing.assert_array_equal(trials.trial_ids, cache["trial_ids"])
                np.testing.assert_array_equal(lengths, cache["lengths"])
                lp = cache["stop_log_probabilities"]
                scores = metrics(lp, lengths)
                for k, value in scores.items():
                    if k in ref:
                        np.testing.assert_allclose(value, ref[k], rtol=0, atol=1e-10)
                    row[f"{key}_{k}"] = value
                losses[key] = trial_losses(lp, lengths)
                np.testing.assert_allclose(losses[key].mean(), scores["stopping_time_nll"])
            delta = losses["history"] - losses["full"]
            unit, lo, hi = paired_interval(delta, val["sessions"])
            rows.append(dict(**row, nll_difference=delta.mean(), lower=lo, upper=hi, unit=unit))
    return pd.DataFrame(rows)


def plot(table):
    columns = [
        ("stopping_time_nll", "Stop-time NLL", (1, 2.5)),
        ("terminal_stop_top1", "Terminal STOP", (0, 1)),
        ("continue_top1", "Continue", (.85, 1)),
        ("stop_top1", "Overall", (.8, 1)),
        ("auc", "ROC-AUC", (.5, 1)),
        ("same_step_auc", "I/D AUC", (.5, 1)),
    ]
    fig, axes = plt.subplots(2, len(columns), figsize=(14.4, 5.3), sharex=True, layout="constrained")
    for i, (monkey, rows) in enumerate(table.groupby("monkey")):
        data = rows.set_index("condition").loc[["No mask", *CONTRASTS]]
        for j, (key, title, ylim) in enumerate(columns):
            ax = axes[i, j]
            for model, name, color, marker in [
                ("full", "Belief-guided (full)", "#007A76", "o"),
                ("history", "History STOP", "#536576", "s"),
            ]:
                ax.plot(data.index, data[f"{model}_{key}"], color=color, marker=marker,
                        label=name, lw=1.6, ms=4)
            if j in (1, 2, 3):
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if key == "stop_top1":
                ax.set_yticks(np.linspace(.8, 1., 6))
            ax.set_ylim(*ylim)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e2e8eb", lw=.6)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=7.5)
            if not i:
                ax.set_title(title, fontsize=10, weight="bold")
            else:
                ax.set_xlabel("Contrast", fontsize=9)
            if not j:
                ax.set_ylabel(monkey.capitalize(), fontsize=10, weight="bold")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8)
    folder = FIGURES / "history_stop"
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"validation.{ext}", dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    table = compare()
    table.to_csv(ROOT / "comparison.csv", index=False)
    plot(table)
