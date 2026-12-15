"""Detailed, validation-only accuracy draft. Run with python -m paper.figure2.prediction_accuracy."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import group_dir, validation_path
from uncertainty.paths import FITS

from .measurements import CONDITIONS, TABLES, event_counts, intervals
from .panels import GREY, INK, OUTPUT, PLOT_STYLE, TEAL


def collect_accuracy():
    reference = pd.read_csv(FITS / "validation.csv").set_index("dataset")
    rows = []
    for job in jobs(15):
        path = job.path(FITS)
        record = joblib.load(path)
        tree = joblib.load(group_dir(FITS / "tree_history", job.monkey, job.group) / "fit.joblib")
        for key in ("split", "input_sha256", "monkey", "group"):
            if record[key] != tree[key]:
                raise ValueError(f"Unpaired fits for {job.monkey}/{job.group}: {key}")
        prepared, _ = validation_inputs(record, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, data in prepared.items():
            val = data["subsets"]["validation"]
            cache = joblib.load(validation_path(path.parent, name))
            counts = event_counts(val["trials"], cache, tree["state_dict"])
            hits, totals = (np.column_stack(c) for c in zip(*counts.values()))
            unit, (lo, hi) = intervals(hits, totals, val["sessions"])
            rate = hits.sum(0) / totals.sum(0)
            np.testing.assert_allclose(
                rate, reference.loc[name, list(counts)].to_numpy(float), rtol=0, atol=1e-10
            )
            for i, metric in enumerate(counts):
                rows.append(dict(
                    monkey=job.monkey.capitalize(), condition=CONDITIONS[names.index(name)],
                    dataset=name, metric=metric, correct=hits[:, i].sum(), events=totals[:, i].sum(),
                    rate=rate[i], low=lo[i], high=hi[i], unit=unit,
                ))
    results = pd.DataFrame(rows)
    if set(results.dataset) != set(reference.index) or results.duplicated(["dataset", "metric"]).any():
        raise ValueError("Incomplete or duplicated validation groups")
    return results


def render(table):
    columns = (
        ("Next fixation", (
            ("belief_search_transition_top1", "Belief-guided search · Top 1", TEAL, "o", "-"),
            ("belief_search_transition_top2", "Belief-guided search · Top 2", TEAL, "o", "--"),
            ("tree_transition_top1", "Tree + History · Top 1", GREY, "s", "-"),
            ("tree_transition_top2", "Tree + History · Top 2", GREY, "s", "--"),
        )),
        ("Stop decision", (
            ("belief_search_continue_top1", "Continue", GREY, "s", "--"),
            ("belief_search_stop_top1", "Overall", TEAL, "o", "-"),
            ("belief_search_terminal_stop_top1", "Terminal stop", "#AD4160", "^", "-"),
        )),
        ("Path choice", (
            ("belief_search_choice_top1", "Top 1", TEAL, "o", "-"),
            ("belief_search_choice_top2", "Top 2", TEAL, "o", "--"),
        )),
    )
    fig, axes = plt.subplots(2, 3, figsize=(183 / 25.4, 104 / 25.4))
    fig.subplots_adjust(left=.093, right=.988, bottom=.111, top=.919, wspace=.21, hspace=.235)
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(("Xixi", "Yaya")):
        rows = table.loc[table.monkey == monkey].set_index(["metric", "condition"])
        for j, (title, curves) in enumerate(columns):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title, fontsize=8, pad=6)
            else:
                ax.set_xlabel("Contrast")
            if j == 0:
                ax.set_ylabel("Accuracy")
                ax.text(-.27, .5, monkey, transform=ax.transAxes, ha="center", va="center",
                        rotation=90, fontsize=8, weight="bold", color=INK)
            ax.set(xticks=x, xticklabels=CONDITIONS, xlim=(-.35, 4.35),
                   yticks=np.arange(6) / 5, ylim=(0, 1.035))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#E2E8EB", lw=.45)
            ax.set_axisbelow(True)
            handles = []
            for key, label, color, marker, ls in curves:
                data = rows.loc[key].loc[list(CONDITIONS)]
                y = data.rate.to_numpy()
                ax.errorbar(x, y, yerr=[y - data.low, data.high - y], fmt="none",
                            color=color, elinewidth=.63, capsize=1.4, capthick=.63, zorder=3)
                size = 4.1 if key == "tree_transition_top2" else 3.05
                line, = ax.plot(x, y, color=color, marker=marker, lw=1.05, ms=size,
                                ls=ls, mfc="white" if ls == "--" else color, mew=.65,
                                zorder=4 if marker == "o" else 3, label=label)
                handles.append(line)
            ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(.012, .018),
                      fontsize=5.65, handlelength=2.1, labelspacing=.33,
                      frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    return fig


def main():
    table = collect_accuracy()
    folder = OUTPUT / "drafts"
    folder.mkdir(parents=True, exist_ok=True)
    (TABLES / "drafts").mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "drafts/prediction_accuracy.csv", index=False, float_format="%.12g")
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig = render(table)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(folder / f"prediction_accuracy.{ext}", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
