"""Paired validation draft for Fig. 2d. Run with python -m paper.figure2.hybrid_validation."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from paper.figure1.panel_a import register_fonts
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import validation_path
from uncertainty.paths import FITS

from .measurements import CONDITIONS, TABLES, event_counts, intervals
from .panels import GREY, INK, OUTPUT, PANELS, PLOT_STYLE, TEAL, Panel, draw_accuracy_grid

MODELS = {
    "belief_search": ("Belief-guided", TEAL, "o"),
    "hybrid": ("Hybrid", GREY, "s"),
}
NAME = "d_validation_hybrid"


def collect():
    reference = pd.read_csv(FITS / "validation.csv").set_index("dataset")
    rows = []
    for job in jobs(15):
        other = next(jobs(17, job.monkey, job.group))
        paths = {"belief_search": job.path(FITS), "hybrid": other.path(FITS)}
        records = {key: joblib.load(path) for key, path in paths.items()}
        main, hybrid = records["belief_search"], records["hybrid"]
        for key in ("split", "input_sha256", "monkey", "group"):
            if main[key] != hybrid[key]:
                raise ValueError(f"Unpaired fits for {job.monkey}/{job.group}: {key}")
        prepared, _ = validation_inputs(main, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in prepared.items():
            val = part["subsets"]["validation"]
            caches = {k: joblib.load(validation_path(p.parent, name)) for k, p in paths.items()}
            np.testing.assert_array_equal(caches["belief_search"]["choice"], caches["hybrid"]["choice"])
            counts, metadata = {}, {}
            for model, cache in caches.items():
                epoch = records[model]["best_epoch"]
                epoch_key = "best_epoch" if model == "belief_search" else "hybrid_best_epoch"
                if epoch != reference.at[name, epoch_key]:
                    raise ValueError(f"Unexpected best epoch for {model}/{name}")
                events = event_counts(val["trials"], cache, policy=model)
                counts.update(events)
                metadata.update(dict.fromkeys(events, (model, epoch)))
            hits, totals = (np.column_stack(c) for c in zip(*counts.values()))
            unit, (lo, hi) = intervals(hits, totals, val["sessions"])
            rates = hits.sum(0) / totals.sum(0)
            np.testing.assert_allclose(
                rates, reference.loc[name, list(counts)].to_numpy(float), rtol=0, atol=1e-10
            )
            for i, metric in enumerate(counts):
                model, epoch = metadata[metric]
                rows.append(dict(
                    monkey=job.monkey.capitalize(), condition=CONDITIONS[names.index(name)],
                    dataset=name, model=model, best_epoch=epoch, metric=metric,
                    correct=hits[:, i].sum(), events=totals[:, i].sum(),
                    rate=rates[i], low=lo[i], high=hi[i], unit=unit,
                ))
    table = pd.DataFrame(rows)
    if set(table.dataset) != set(reference.index) or table.duplicated(["dataset", "metric"]).any():
        raise ValueError("Incomplete or duplicated validation groups")
    return table


def legend(ax, column, handles):
    symbols = [Line2D([], [], ls="none", marker=m, color=c, ms=3.1, label=label)
               for label, c, m in MODELS.values()]
    styles = [("Overall", "-"), ("Continue", "--"), ("Stop", ":")] if column == 1 else [
        ("Top 1", "-"), ("Top 2", "--")
    ]
    lines = [Line2D([], [], color=INK, ls=ls, lw=1, label=s) for s, ls in styles]
    ax.legend(
        handles=lines if column == 1 else symbols + lines,
        loc="lower left", bbox_to_anchor=(.012, .018), ncol=len(styles),
        fontsize=5.6, handlelength=1.7, handletextpad=.4, columnspacing=1,
        labelspacing=.36, frameon=True, facecolor="white", edgecolor="none", framealpha=1,
    )


def render(table):
    def curves(*metrics):
        return [(f"{model}_{metric}", color, marker, style)
                for model, (_, color, marker) in MODELS.items() for metric, style in metrics]

    columns = (
        ("Next fixation", curves(("transition_top1", "-"), ("transition_top2", "--"))),
        ("Stop decision", curves(("continue_top1", "--"), ("stop_top1", "-"),
                                 ("terminal_stop_top1", ":"))),
        ("Path choice", curves(("choice_top1", "-"), ("choice_top2", "--"))),
    )
    width, height = PANELS["d_validation"][2:]
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    panel = Panel(fig, (0, 0, width, height), "d")
    # Separate the paired confidence intervals even when path-choice rates coincide.
    draw_accuracy_grid(panel, table, columns, legend, offsets={TEAL: -.065, GREY: .065})
    return fig


def main():
    table = collect()
    for folder in (TABLES / "drafts", OUTPUT / "drafts"):
        folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "drafts" / f"{NAME}.csv", index=False, float_format="%.12g")
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig = render(table)
        for fmt in ("png", "pdf", "svg"):
            fig.savefig(OUTPUT / "drafts" / f"{NAME}.{fmt}", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
