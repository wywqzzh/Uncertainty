"""Figure 3b. Run with PYTHONPATH=src:. python -m paper.figure3.panel_b."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.measurements import CONDITIONS
from paper.figure2.panels import PLOT_STYLE, Panel
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.stop_auc import AUC_STYLES, auc_rows
from paper.figure3.significance import COLORS, add_rows, paired_results
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import validation_path
from uncertainty.paths import FITS
from uncertainty.training.history_stop import load_condition

NAME = "b_stop_auc"
MODELS = (("full", "Belief-guided", "-", "o"), ("history", "History STOP", "--", "s"))


def collect():
    """Match frozen belief-guided and constrained six-parameter history predictions."""
    rows = []
    for job in jobs(15):
        path = job.path(FITS)
        main = joblib.load(path)
        data, _ = validation_inputs(main, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in data.items():
            history = load_condition(name)
            for key in ("split", "input_sha256"):
                if main[key][name] != history[key]:
                    raise ValueError(f"Unmatched {key} for {name}")
            val = part["subsets"]["validation"]
            predictions = {
                "full": joblib.load(validation_path(path.parent, name)),
                "history": history["predictions"],
            }
            for model, cache in predictions.items():
                for row in auc_rows(val, cache):
                    rows.append(dict(monkey=job.monkey.capitalize(), condition=CONDITIONS[names.index(name)],
                                     dataset=name, model=model, trials=len(cache["lengths"]), **row))
    return pd.DataFrame(rows)


def render(table, *, fig=None, origin=(0, 0)):
    tests = paired_results(table)
    width, height = 89, 123
    if fig is None:
        fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    panel = Panel(fig, (*origin, width, height), "b")
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(MONKEYS):
        ax = panel.chart(16.5, 3.3 + i * 57.5, 70.5, 50.5)
        data = table[table.monkey == monkey].set_index(["model", "metric", "condition"])
        ax.set(xlim=(-.32, 4.32), ylim=(.37, 1.087), xticks=x, xticklabels=CONDITIONS,
               yticks=np.arange(4, 11) / 10, ylabel="Stop decision (AUC)")
        add_rows(ax, tests.loc[monkey], ("roc_auc", "id_auc"))
        ax.grid(axis="y", color="#E2E8EB", lw=.45)
        ax.set_axisbelow(True)
        ax.text(-.192, .5, monkey, transform=ax.transAxes, ha="center", va="center",
                rotation=90, fontsize=7.4, weight="bold")
        if i:
            ax.set_xlabel("Contrast")
        for model, label, style, marker in MODELS:
            for metric, title, _ in AUC_STYLES:
                color = COLORS[metric]
                values = data.loc[model, metric, :].loc[list(CONDITIONS)]
                y = values.rate.to_numpy()
                ax.errorbar(x, y, yerr=[y - values.low, values.high - y], fmt="none",
                            color=color, elinewidth=.65, capsize=1.5, capthick=.65, zorder=3)
                ax.plot(x, y, ls=style, color=color, marker=marker, lw=1,
                        ms=3.2 if model == "full" else 3.8,
                        mfc=color if style == "-" else "white", mew=.7,
                        zorder=5 if model == "full" else 4, label=f"{label} ({title})")
        ax.axhline(.5, color="#737c85", lw=.8, ls=":", label="Chance")
        if not i:
            ax.legend(loc="lower center", bbox_to_anchor=(.5, .028), ncol=3, fontsize=5.25,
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
