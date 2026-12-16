"""Figure 3c. Run with PYTHONPATH=src:. python -m paper.figure3.panel_c."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.measurements import CONDITIONS, event_counts, intervals
from paper.figure2.panels import INK, PLOT_STYLE, Panel
from paper.figure3.paired_comparison import compare, holm, swap_pvalues
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.figure3.significance import COLORS, add_rows
from paper.stop_auc import auc_rows
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import validation_path
from uncertainty.models.tree_search import N_ALTERNATIVES
from uncertainty.paths import FITS

NAME = "c_belief_vs_hybrid"
COLUMNS = (
    ("transition", "Next fixation", ("top1", "top2")),
    ("stop", "Stop decision (AUC)", ("roc_auc", "id_auc")),
    ("choice", "Path choice", ("top1", "top2")),
)
MODELS = (("belief", "Belief-guided", "-", "o"), ("hybrid", "Hybrid", "--", "s"))


def condition_rows(val, belief, hybrid, ref):
    """Hold observed histories fixed. Both alternative readouts belong to the same Hybrid fit."""
    trials = val["trials"]
    indices = ("transition_top1", "transition_top2", "choice_top1", "choice_top2")
    hits = []
    auc = {}
    for model, pred in (("belief_search", belief), ("hybrid", hybrid)):
        events = event_counts(trials, pred, policy=model, include_stop=False)
        counts = [events[f"{model}_{k}"] for k in indices]
        h, n = (np.column_stack(arr) for arr in zip(*counts))
        if hits:
            np.testing.assert_array_equal(totals, n)
        totals = n
        hits.append(h)
        expected = [ref[f"{model}_{k}"] for k in indices]
        np.testing.assert_allclose(h.sum(0) / n.sum(0), expected, rtol=0, atol=1e-10)
        auc[model] = {r["metric"]: r for r in auc_rows(val, pred)}
    np.testing.assert_equal(totals[:, 0].sum(), ref["transitions"])
    np.testing.assert_equal(trials.trial_count, ref["validation_trials"])
    # Joint resampling preserves the pairing and recomputes the transition denominator.
    delta = hits[0] - hits[1]
    unit, (low, high) = intervals(np.column_stack([*hits, delta]), np.tile(totals, (1, 3)),
                                  val["sessions"])
    labels, groups = np.unique(val["sessions"], return_inverse=True)
    if len(labels) == 1:
        groups = np.arange(trials.trial_count)
    effects = np.zeros((groups.max() + 1, 2), dtype=int)
    np.add.at(effects, groups, delta[:, :2])
    p, draws, method = swap_pvalues(effects)
    tests = {r["metric"]: r for r in compare(val, belief, hybrid, hybrid)}
    for j, key in enumerate(indices):
        stage, metric = key.split("_")
        n = totals[:, j].sum()
        rates = [h[:, j].sum() / n for h in hits]
        if stage == "choice":
            test = tests[metric]
            np.testing.assert_allclose(rates, [test["belief"], test["history"]], atol=1e-12)
            np.testing.assert_allclose([low[j+8], high[j+8]], [test["low"], test["high"]], atol=1e-12)
        yield dict(stage=stage, metric=metric, belief=rates[0], hybrid=rates[1],
                   belief_low=low[j], belief_high=high[j], hybrid_low=low[j+4], hybrid_high=high[j+4],
                   difference=rates[0] - rates[1], low=low[j+8], high=high[j+8],
                   p=p[j] if stage == "transition" else tests[metric]["p"],
                   unit=unit, units=len(effects), method=method, permutations=draws,
                   events=n, chance=int(metric[-1]) / (N_ALTERNATIVES if stage == "transition" else 8))
    for metric in ("roc_auc", "id_auc"):
        test = tests[metric]
        a, b = auc["belief_search"][metric], auc["hybrid"][metric]
        np.testing.assert_allclose([test["belief"], test["history"]], [a["rate"], b["rate"]], atol=1e-12)
        assert a["pairs"] == b["pairs"]
        yield dict(stage="stop", metric=metric, belief=a["rate"], hybrid=b["rate"],
                   belief_low=a["low"], belief_high=a["high"], hybrid_low=b["low"], hybrid_high=b["high"],
                   difference=test["difference"], low=test["low"], high=test["high"], p=test["p"],
                   unit=unit, units=len(effects), method=method, permutations=draws,
                   pairs=a["pairs"], chance=.5)


def collect():
    reference = pd.read_csv(FITS / "validation.csv").set_index("dataset")
    rows = []
    for job in jobs(15):
        alt = next(jobs(17, job.monkey, job.group))
        paths = job.path(FITS), alt.path(FITS)
        main, hybrid = map(joblib.load, paths)
        for key in ("split", "input_sha256", "monkey", "group"):
            if main[key] != hybrid[key]:
                raise ValueError(f"Unmatched {key} for {job.monkey}/{job.group}")
        prepared, _ = validation_inputs(main, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in prepared.items():
            ref = reference.loc[name]
            np.testing.assert_array_equal([main["best_epoch"], hybrid["best_epoch"]],
                                          [ref.best_epoch, ref.hybrid_best_epoch])
            caches = [joblib.load(validation_path(path.parent, name)) for path in paths]
            val = part["subsets"]["validation"]
            for row in condition_rows(val, *caches, ref):
                rows.append(dict(monkey=job.monkey.capitalize(), condition=CONDITIONS[names.index(name)],
                                 dataset=name, trials=val["trials"].trial_count, **row))
    table = pd.DataFrame(rows)
    assert len(table) == 60 and not table.duplicated(["dataset", "stage", "metric"]).any()
    # The Hybrid comparison is a separate family from the history-only tests in 3a/b.
    table["p_holm"] = holm(table.p.to_numpy())
    table["significant"] = table.p_holm < .05
    return table


def legend(ax, stage, metrics):
    labels = ("ROC-AUC", "I/D AUC") if stage == "stop" else ("Top 1", "Top 2")
    handles = [Line2D([], [], ls=ls, marker=marker, color=INK, lw=.9, ms=3.1,
                      mfc=INK if ls == "-" else "white", mew=.6, label=label)
               for _, label, ls, marker in MODELS]
    handles += [Line2D([], [], color=COLORS[m], lw=1.2, label=l) for m, l in zip(metrics, labels)]
    if stage == "stop":
        handles.append(Line2D([], [], color="#737c85", lw=.8, ls=":", label="Chance"))
    else:
        handles += [Line2D([], [], color=COLORS[m], lw=.75, ls=(0, (1.5, 1.8)),
                           label=f"Chance ({l})") for m, l in zip(metrics, labels)]
    y = {"transition": .174, "stop": .018, "choice": .253}[stage]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, y), ncol=3, fontsize=5.15,
              handlelength=1.55, handletextpad=.38, borderpad=.18, columnspacing=.95,
              labelspacing=.3, frameon=True, facecolor="white", edgecolor="none", framealpha=1)


def render(table, *, fig=None, origin=(0, 0)):
    width, height = 183, 108
    if fig is None:
        fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    panel = Panel(fig, (*origin, width, height), "c")
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(MONKEYS):
        for j, (stage, title, metrics) in enumerate(COLUMNS):
            ax = panel.chart(17.1 + 57.3*j, 7 + 49.5*i, 48.9, 41.5)
            rows = table[(table.monkey == monkey) & (table.stage == stage)].set_index(["metric", "condition"])
            ax.set(xticks=x, xticklabels=CONDITIONS, xlim=(-.35, 4.35))
            ax.tick_params(axis="x", labelsize=5.55)
            if not i:
                ax.set_title(title, fontsize=7.3, pad=4.5)
            else:
                ax.set_xlabel("Contrast")
            if not j:
                ax.set_ylabel("Accuracy")
                ax.text(-.285, .5, monkey, transform=ax.transAxes, ha="center", va="center",
                        rotation=90, fontsize=7.4, weight="bold")
            if stage == "stop":
                ax.set(ylim=(.34, 1.09), yticks=np.arange(4, 11)/10)
                ax.axhline(.5, color="#737c85", lw=.8, ls=":")
            else:
                ax.set(ylim=(0, 1.14), yticks=np.arange(6)/5)
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#E2E8EB", lw=.45)
            ax.set_axisbelow(True)
            add_rows(ax, rows, metrics)
            for metric in metrics:
                data = rows.loc[metric].loc[list(CONDITIONS)]
                color = COLORS[metric]
                if stage != "stop":
                    ax.axhline(data.chance.iloc[0], color=color, lw=.75, ls=(0, (1.5, 1.8)))
                for model, _, style, marker in MODELS:
                    y = data[model].to_numpy()
                    main = model == "belief"
                    ax.errorbar(x, y, yerr=[y-data[model+"_low"], data[model+"_high"]-y], fmt="none",
                                color=color, elinewidth=.6, capsize=1.25 if main else 1.85,
                                capthick=.6, zorder=3)
                    ax.plot(x, y, color=color, ls=style, marker=marker, ms=2.75 if main else 4.35,
                            lw=.9 if main else 1.05, mfc=color if main else "white", mew=.63,
                            zorder=5 if main else 4)
            if not i:
                legend(ax, stage, metrics)
    return fig


def main():
    table = collect()
    TABLES.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"{NAME}.csv", index=False, float_format="%.12g")
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig = render(table)
        for fmt in ("png", "pdf", "svg"):
            fig.savefig(OUTPUT / f"{NAME}.{fmt}", dpi=600)
        plt.close(fig)
    print(table.groupby(["stage", "metric"]).agg(
        {"belief": "mean", "hybrid": "mean", "difference": "mean", "significant": "sum"}))


if __name__ == "__main__":
    main()
