"""Figure 3c. Run with PYTHONPATH=src:. python -m paper.figure3.panel_c."""

from paper.samples import prediction_table
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.measurements import CONDITIONS, event_counts, intervals
from paper.figure2.panels import INK, PLOT_STYLE, Panel
from paper.figure3.paired_comparison import compare, swap_pvalues
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.figure3.prediction_bars import COLORS, DELTA, LABELS, bars
from paper.figure3.significance import symbol
from paper.stop_auc import auc_rows
from uncertainty.models.tree_search import N_ALTERNATIVES

NAME = "c_belief_vs_hybrid"
COLUMNS = (
    ("transition", "Next fixation", ("top1", "top2")),
    ("stop", "Stop decision", ("roc_auc", "id_auc")),
    ("choice", "Path choice", ("top1", "top2")),
)


def condition_rows(val, belief, hybrid):
    """Hold observed histories fixed. Both alternative readouts belong to the same Hybrid fit."""
    trials = val["trials"]
    indices = ("transition_top1", "transition_top2", "choice_top1", "choice_top2")
    hits = []
    auc = {}
    for model, pred in (("belief_search", belief), ("hybrid", hybrid)):
        events = event_counts(trials, pred, policy=model)
        counts = [events[f"{model}_{k}"] for k in indices]
        h, n = (np.column_stack(arr) for arr in zip(*counts))
        if hits:
            np.testing.assert_array_equal(totals, n)
        totals = n
        hits.append(h)
        auc[model] = {r["metric"]: r for r in auc_rows(val, pred)}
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


def difference_bars(ax, rows, metrics, *, stop):
    """Each bar and its paired interval use the same units and reference model."""
    x = np.arange(len(CONDITIONS))
    scale = 1 if stop else 100
    ax.set(xticks=x, xticklabels=CONDITIONS, xlim=(-.55, 4.55))
    if stop:
        ax.set(ylim=(-.04, .16), yticks=np.arange(-1, 5) * .04, ylabel="Δ AUC")
    else:
        ax.set(ylim=(-5, 20), yticks=range(-5, 21, 5), ylabel="Δ Accuracy (pp)")
    ax.grid(axis="y", color="#E1E8EC", lw=.45)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#4B6070", lw=.55, zorder=2)
    ax.tick_params(labelsize=5.45)
    for metric, offset in zip(metrics, (-DELTA, DELTA), strict=True):
        data = rows.loc[metric].loc[list(CONDITIONS)]
        estimates = data[["difference", "low", "high"]].to_numpy() * scale
        positions = x + offset
        bars(ax, positions, estimates, COLORS[metric])
        for pos, top, p in zip(positions, estimates[:, 2], data.p_holm, strict=True):
            mark = symbol(p)
            if mark:
                ax.annotate(mark, (pos, top), xytext=(0, .6), textcoords="offset points",
                            ha="center", va="bottom", fontsize=5.6, weight="bold", zorder=5)


def render(table, *, fig=None, origin=(0, 0)):
    width, height = 183, 108
    if fig is None:
        fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    panel = Panel(fig, (*origin, width, height), "c")
    panel.text(98.15, 3.6, "Belief − Hybrid", size=7.8, weight="bold")
    for j, (stage, title, metrics) in enumerate(COLUMNS):
        left, w = 16.8 + 57.6 * j, 47.5
        stop = stage == "stop"
        for i, monkey in enumerate(MONKEYS):
            top, h = 15 + 45 * i, 36.5
            ax = panel.chart(left, top, w, h)
            rows = table[(table.monkey == monkey) & (table.stage == stage)]
            difference_bars(ax, rows.set_index(["metric", "condition"], verify_integrity=True),
                            metrics, stop=stop)
            if not j:
                panel.text(3.6, top + h/2, monkey, rotation=90, size=8, weight="bold")
            if i:
                ax.set_xlabel("Contrast")
            else:
                ax.set_title(title, fontsize=7.2)
                handles = [Patch(facecolor=COLORS[m], label=LABELS[m]) for m in metrics]
                ax.legend(handles=handles, loc="upper right", ncol=2, fontsize=5.6,
                          borderpad=.15, borderaxespad=.55, handlelength=1.15, columnspacing=1.1)
    return fig


def main():
    table = prediction_table(TABLES / f"{NAME}.csv")
    OUTPUT.mkdir(parents=True, exist_ok=True)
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
