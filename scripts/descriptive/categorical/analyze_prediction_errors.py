"""Inspect true-node ranks and probability gaps without refitting."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.descriptive.categorical.fit_multiseed import load_data, select_first_basin
from scripts.descriptive.categorical.plot_diagnostics import _load_results, _params
from uncertainty.categorical import parse_model_config, run_model
from uncertainty.task import make_geometry
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for directory in args.results:
        best = select_first_basin(_load_results(directory / args.dataset))[0]
        config = best["config"]
        geometry = make_geometry(config["task"]["scale"])
        model = parse_model_config(config["model"])
        data = load_data(ROOT / "data/processed" / f"{args.dataset}.joblib", geometry, model)
        run = run_model(data, geometry, model, _params(best))
        assert abs(run.score.exploration_nll - best["fit_result"]["score"]["exploration_nll"]) < 1e-8
        active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
        probabilities = run.fixation_probabilities[active]
        target = data.fixations[active] - 1
        order = np.argsort(-probabilities, axis=1, kind="stable")
        rank = np.argmax(order == target[:, None], axis=1) + 1
        truth = probabilities[np.arange(target.size), target]
        maximum = probabilities.max(axis=1)
        gap = maximum - truth
        ratio = truth / maximum
        wrong = rank > 1
        switch_mode = config["model"].get("switch_mode", "static")
        rank_lambda = config["fit"].get("regularization", {}).get("rank_lambda", 0)
        label = f"{switch_mode} switch (rank lambda={rank_lambda:g})"
        print(label, "seed", best["fit_seed"], "predictions", len(target), "errors", wrong.sum())
        print("top1/2/3/4", [float(np.mean(rank <= k)) for k in (1, 2, 3, 4)])
        print("error ranks 2 / 3-4 / 5-14", [float(np.mean(x[wrong])) for x in (rank == 2, (rank >= 3) & (rank <= 4), rank >= 5)])
        print("error gap quantiles 10/25/50/75/90", np.quantile(gap[wrong], [.1, .25, .5, .75, .9]))
        print("errors with gap <= .01/.02/.05/.10", [float(np.mean(gap[wrong] <= x)) for x in (.01, .02, .05, .1)])
        print("errors with true/top >= .8/.5", [float(np.mean(ratio[wrong] >= x)) for x in (.8, .5)])
        print("rank2 and ratio>=.8 fraction of errors", float(np.mean(((rank == 2) & (ratio >= .8))[wrong])))
        print("near-exact probability ties", int(np.sum(wrong & (gap < 1e-12))))
        axes[0, 0].plot(range(1, 15), [np.mean(rank <= k) for k in range(1, 15)], 'o-', label=label)
        for axis, values in ((axes[0, 1], gap[wrong]), (axes[1, 0], ratio[wrong])):
            ordered = np.sort(values)
            axis.plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered), label=label)
        axes[1, 1].plot(range(2, 15), [np.mean(rank[wrong] == k) for k in range(2, 15)], 'o-', label=label)
        records.append((rank, gap, ratio))
    if len(records) == 2:
        old, new = records
        fixed = (old[0] > 1) & (new[0] == 1)
        broken = (old[0] == 1) & (new[0] > 1)
        print("paired fixed/broken/net", fixed.sum(), broken.sum(), fixed.sum() - broken.sum())
        print("fixed: previous rank2 fraction / median gap / median ratio", np.mean(old[0][fixed] == 2), np.median(old[1][fixed]), np.median(old[2][fixed]))
    titles = ["True-node cumulative rank (all decisions)", "Probability gap CDF (errors only)", "True / top probability CDF (errors only)", "True-node rank distribution (errors only)"]
    xlabels = ["Rank k (top-k accuracy)", "P(top) - P(true)", "P(true) / P(top)", "True-node rank"]
    for axis, title, xlabel in zip(axes.flat, titles, xlabels):
        axis.set(title=title, xlabel=xlabel, ylabel="Fraction", ylim=(0, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=.2)
        axis.legend(fontsize=9)
    figure.suptitle(args.dataset + "\nBest objective fit per model; in-sample teacher forcing; stable-index tie breaking")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)
    print("saved", args.output)


if __name__ == "__main__":
    main()
