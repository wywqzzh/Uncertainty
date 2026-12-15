"""Compare held-out scores after epoch 1,000 to the best score available by that point."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import GROUPS, MONKEYS
from uncertainty.paths import FIGURES, FITS

START = 1000
TITLES = {"no_mask": "No mask", "c1": "Contrast 1", "low": "Low contrasts"}


def summarize(record):
    history = pd.DataFrame(record["history"]).set_index("epoch")
    scores = history.score.dropna()
    end = record["epochs"]
    if scores.idxmin() != record["best_epoch"] or scores.index[-1] != end or end < START + 200:
        raise ValueError("Missing or inconsistent validation history")
    base = scores.loc[:START].min()
    best = scores.min()
    prev = scores.loc[end - 199 : end - 100]
    last = scores.loc[end - 99 :]
    row = dict(
        monkey=record["monkey"],
        group=record["group"],
        epochs=end,
        previous_epoch=scores.loc[:START].idxmin(),
        previous_best=base,
        best_epoch=scores.idxmin(),
        best=best,
        improvement=base - best,
        last_200_best_gain=scores.loc[: end - 200].min() - best,
        previous_100_mean=prev.mean(),
        final_100_mean=last.mean(),
        final_100_sd=last.std(),
        final_score=scores.loc[end],
    )
    return scores.loc[START:], row


def main():
    output = FIGURES / "model_validation"
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.2), sharex=True)
    fig.subplots_adjust(left=0.096, right=0.975, bottom=0.14, top=0.82, wspace=0.36, hspace=0.27)
    for job in jobs(17):
        scores, row = summarize(joblib.load(job.path()))
        rows.append(row)
        i, j = MONKEYS.index(job.monkey), GROUPS.index(job.group)
        ax = axes[i, j]
        ax.axhline(row["previous_best"], color="#566575", ls="--", lw=1)
        ax.plot(scores, lw=0.75, color="#88AFC1", zorder=2)
        ax.plot(scores.cummin().clip(upper=row["previous_best"]), lw=1.6, color="#007871")
        if row["best_epoch"] > START:
            ax.scatter(row["best_epoch"], row["best"], color="#B34538", s=20, zorder=4)
        if not i:
            ax.set_title(TITLES[job.group], fontsize=10, weight="bold", pad=7)
        if not j:
            ax.set_ylabel(job.monkey.capitalize(), fontsize=10, weight="bold", labelpad=8)
        ax.set_xticks(np.arange(START, row["epochs"] + 1, 250))
        ax.tick_params(labelsize=8, length=3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E6ECEF", lw=0.6)
        ax.set_axisbelow(True)
    fig.supylabel("Validation NLL", x=0.008, fontsize=10)
    fig.supxlabel("Epoch", y=0.036, fontsize=10)
    fig.legend(
        handles=[
            Line2D([], [], color="#88AFC1", label="Validation"),
            Line2D([], [], color="#566575", lw=1, ls="--", label="Best through epoch 1,000"),
            Line2D([], [], color="#007871", label="Best so far"),
            Line2D([], [], color="#B34538", marker="o", ls="none", ms=5, label="Selected epoch"),
        ],
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    for ext in ("png", "pdf"):
        fig.savefig(output / f"hybrid_convergence.{ext}", dpi=300)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(FITS / "hybrid" / "convergence.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
