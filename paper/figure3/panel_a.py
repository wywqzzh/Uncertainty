"""Figure 3a. Run with PYTHONPATH=src:. python -m paper.figure3.panel_a."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.measurements import CONDITIONS, intervals
from paper.figure2.panels import PLOT_STYLE, Panel
from paper.figure3.significance import COLORS, add_rows, paired_results
from uncertainty.data.datasets import SUBJECTS, group_datasets, path_targets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import group_dir, validation_path
from uncertainty.paths import FIGURES, FITS, ROOT
from uncertainty.training.history_choice import ROOT as HISTORY

OUTPUT = FIGURES / "paper/figure3"
TABLES = ROOT / "data/paper/figure3"
NAME = "a_choice_accuracy"
MODELS = (("full", "Belief-guided", "-", "o"), ("history", "History choice", "--", "s"))


def collect():
    """Match the two frozen predictions by trial and bootstrap all four rates together."""
    rows = []
    for job in jobs(15):
        path = job.path(FITS)
        main = joblib.load(path)
        history = joblib.load(group_dir(HISTORY, job.monkey, job.group) / "fit.joblib")
        for field in ("split", "input_sha256", "monkey", "group"):
            if main[field] != history[field]:
                raise ValueError(f"Unmatched {field} for {job.monkey}/{job.group}")
        data, _ = validation_inputs(main, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in data.items():
            val = part["subsets"]["validation"]
            trials = val["trials"]
            labels = path_targets(trials, part["geometry"])
            predictions = {
                "full": joblib.load(validation_path(path.parent, name)),
                "history": history["predictions"][name],
            }
            hits = {}
            for model, cache in predictions.items():
                np.testing.assert_array_equal(cache["trial_ids"], trials.trial_ids)
                np.testing.assert_array_equal(cache["choice"], labels)
                scores = cache["choice_log_probabilities"]
                np.testing.assert_equal(scores.shape, (len(labels), 8))
                ranked = np.argsort(-scores, axis=1, kind="stable")
                for k in (1, 2):
                    hits[model, k] = (ranked[:, :k] == labels[:, None]).any(axis=1)
            matrix = np.column_stack(list(hits.values())).astype(int)
            unit, (low, high) = intervals(matrix, np.ones_like(matrix), val["sessions"])
            for i, ((model, k), hit) in enumerate(hits.items()):
                expected = (main["final_by_condition"][name][f"choice_top{k}"] if model == "full"
                            else history["validation"][name][f"top{k}"])
                np.testing.assert_allclose(hit.mean(), expected, rtol=0, atol=1e-12)
                rows.append(dict(
                    monkey=job.monkey.capitalize(), condition=CONDITIONS[names.index(name)],
                    dataset=name, model=model, top=k, correct=hit.sum(), trials=len(hit),
                    rate=hit.mean(), low=low[i], high=high[i], unit=unit, chance=k / 8,
                ))
    return pd.DataFrame(rows)


def render(table, *, fig=None, origin=(0, 0)):
    tests = paired_results(table)
    width, height = 89, 123
    if fig is None:
        fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    panel = Panel(fig, (*origin, width, height), "a")
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(MONKEYS):
        ax = panel.chart(16.5, 3.3 + i * 57.5, 70.5, 50.5)
        data = table[table.monkey == monkey].set_index(["model", "top", "condition"])
        ax.set(xlim=(-.32, 4.32), ylim=(0, 1.14), xticks=x, xticklabels=CONDITIONS,
               yticks=np.arange(6) / 5, ylabel="Choice accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        add_rows(ax, tests.loc[monkey], ("top1", "top2"))
        ax.grid(axis="y", color="#E2E8EB", lw=.45)
        ax.set_axisbelow(True)
        ax.text(-.192, .5, monkey, transform=ax.transAxes, ha="center", va="center",
                rotation=90, fontsize=7.4, weight="bold")
        if i:
            ax.set_xlabel("Contrast")
        for model, label, style, marker in MODELS:
            for k in (1, 2):
                color = COLORS[f"top{k}"]
                values = data.loc[model, k, :].loc[list(CONDITIONS)]
                y = values.rate.to_numpy()
                ax.errorbar(x, y, yerr=[y - values.low, values.high - y], fmt="none",
                            color=color, elinewidth=.65, capsize=1.5, capthick=.65, zorder=3)
                ax.plot(x, y, ls=style, color=color, marker=marker, lw=1, ms=3.3,
                        mfc=color if style == "-" else "white", mew=.7, zorder=4,
                        label=f"{label} (Top {k})")
        for k in (1, 2):
            ax.axhline(k / 8, color=COLORS[f"top{k}"], lw=.75, ls=(0, (1.5, 1.8)),
                       label=f"Chance (Top {k})")
        if not i:
            ax.legend(loc="lower center", bbox_to_anchor=(.5, .016), ncol=3, fontsize=5.25,
                      borderpad=0, borderaxespad=0, handlelength=1.75, handletextpad=.45,
                      columnspacing=1.15, labelspacing=.28)
    return fig


def main():
    table = collect()
    TABLES.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"{NAME}.csv", index=False, float_format="%.12g")
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig = render(table)
        for fmt in ("pdf", "png", "svg"):
            fig.savefig(OUTPUT / f"{NAME}.{fmt}", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
