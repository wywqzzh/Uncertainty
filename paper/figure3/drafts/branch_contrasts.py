"""Figure 3 f/g/i by condition. Run python -m paper.figure3.drafts.branch_contrasts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.measurements import CONDITIONS
from paper.figure2.panels import PLOT_STYLE, Panel
from paper.figure3.drafts.branch_levels import GEOM, MEASURES, level_counts
from paper.figure3.drafts.branch_overlay import LEVEL2
from paper.figure3.drafts.branch_search import LENGTHS, PANELS, counts, get_blocks
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.figure3.panels_dg import SOURCES, canvas, decorate

NAME = "fgi_by_contrast"
BINS = PANELS["descend"][0]
RELATIVE = PANELS["share"][0]
STEPS = tuple(range(2, 8))


def measures(gaze, lengths, rewards, paths):
    # Reuse exactly the pooled definitions for the grouped reward and sibling comparisons.
    first, _, _, matched, *other = level_counts(gaze, lengths, rewards, paths)
    second = counts(gaze, lengths, rewards, paths, descent_level=2)[0]
    by_level = dict(zip(MEASURES, other, strict=True))
    valid = np.arange(gaze.shape[-1]) < lengths[..., None]
    cur, nxt = gaze[..., :-1], gaze[..., 1:]
    a, b, t = np.nonzero(valid[..., 1:] & (cur <= 2) & (cur != nxt))
    node, target = cur[a, b, t], nxt[a, b, t]
    # Additional breakdown of L1 descent into direct child and skip to grandchild.
    direct = first.copy()
    direct[..., 0] = 0
    group = (rewards[b, node-1].astype(int)-1)//2
    np.add.at(direct[..., 0], (b, node-1, group), GEOM.descendants[node, target] & (target <= 6))
    valid[..., 1:] &= cur != nxt
    deep = valid & (gaze > 2)
    n = deep.sum(-1)
    both = (deep & GEOM.descendants[1, gaze]).any(-1) & (deep & GEOM.descendants[2, gaze]).any(-1)
    by_length = np.stack([np.column_stack([((n == k) & both).sum(0), (n == k).sum(0)])
                          for k in STEPS], axis=1)
    np.testing.assert_array_equal(by_length[:, -len(LENGTHS):], matched)
    return first, second, by_level["relative_l1"], by_level["relative_l2"], by_length, direct


def divide(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def matched_descent(moves):
    # Same node overlap weights as the pooled figure, recomputed for this contrast.
    den = moves[..., 1]
    lo, hi = den[:, 0, :, 0], den[:, 0, :, 2]
    w = lo*hi / np.maximum(lo+hi, 1)
    w *= (den[..., [0, 2]] > 0).all(axis=(1, 3))
    # Missing strata have zero weight. Do not turn an absent middle group into a zero rate.
    rates = divide(moves[..., 0], den)
    weight = w[:, None, :, None] * np.isfinite(rates)
    return divide((np.nan_to_num(rates)*weight).sum(2), weight.sum(2)), den[0].sum(1)


def summarize(subject, condition, block, rng, repeats=10_000):
    sessions, ids = np.unique(block[0], return_inverse=True)
    unit = "session" if len(sessions) > 1 else "trial"
    if unit == "trial":
        ids = np.arange(len(ids))
    units = ids.max()+1
    weights = rng.multinomial(units, np.full(units, 1/units), size=repeats)
    weights = np.vstack([np.ones(units), weights])

    def resample(field):
        values = block[field]
        cells = np.zeros((units, *values.shape[1:]))
        np.add.at(cells, ids, values)
        return (weights @ cells.reshape(units, -1)).reshape(repeats+1, *cells.shape[1:])

    def records(metric, groups, rates, sizes):
        for k, group in enumerate(groups):
            row = dict(subject=subject, condition=condition, metric=metric, group=group,
                       unit=unit, units=units)
            for j, source in enumerate((*SOURCES, "observed_minus_model")):
                if source in SOURCES:
                    row[source+"_n"] = int(sizes[j, k])
                    samples = rates[:, j, k]
                else:
                    samples = rates[:, 0, k] - rates[:, 1, k]
                valid = samples[1:][np.isfinite(samples[1:])]
                row[source] = samples[0]
                row[source+"_low"], row[source+"_high"] = (
                    np.quantile(valid, [.025, .975]) if len(valid) >= .95*repeats else (np.nan, np.nan)
                )
            yield row

    for level in (1, 2):
        rates, sizes = matched_descent(resample(level))
        yield from records(f"grouped_l{level}", BINS, rates, sizes)
        yield from records(f"change_l{level}", ["high-low"], rates[:, :, 2:] - rates[:, :, :1],
                           sizes[:, [0, 2]].sum(1, keepdims=True))
        if level == 1:
            direct, _ = matched_descent(resample(6))
            yield from records("direct_l1", BINS, direct, sizes)
            yield from records("skip_l1", BINS, rates-direct, sizes)
    for field, metric, labels in [(3, "relative_l1", RELATIVE), (4, "relative_l2", RELATIVE),
                                  (5, "both_length", tuple(map(str, STEPS)))]:
        totals = resample(field)
        yield from records(metric, labels, divide(totals[..., 0], totals[..., 1]), totals[0, ..., 1])


def collect():
    rng = np.random.default_rng(1234)
    rows = []
    for subject in MONKEYS:
        blocks = get_blocks(subject, measures, conditions=CONDITIONS)
        for condition, block in zip(CONDITIONS, blocks, strict=True):
            rows.extend(summarize(subject, condition, block, rng))
    return pd.DataFrame(rows)


PLOTS = {
    "f": ("descend", "Node reward", "P(descend)", ("grouped_l1", "grouped_l2")),
    "g": ("gaze_share", "Relative reward", "Descendant gaze share", ("relative_l1", "relative_l2")),
    "i": ("both_branches", "Fixations at L2–3", "P(both branches)", ("both_length",)),
}


def render(table, letter):
    _, xlabel, ylabel, metrics = PLOTS[letter]
    height = 98 if letter == "i" else 92
    fig = canvas(183, height)
    panel = Panel(fig, (0, 0, 183, height), letter)
    for j, condition in enumerate(CONDITIONS):
        lengths = (2, 3, 4) if condition == "No mask" else LENGTHS
        ticks = {"f": BINS, "g": RELATIVE, "i": tuple(map(str, lengths))}[letter]
        x = np.arange(len(ticks))
        for i, subject in enumerate(MONKEYS):
            ax = panel.chart(17 + 33.55*j, 7.5 + (42 if letter == "i" else 39)*i, 30, 33.3)
            decorate(ax, subject if not j else None, -.46)
            ax.set(xlim=(-.35, len(x)-.65), xticks=x, xticklabels=ticks)
            if letter == "g":
                ax.set(ylim=(.15, .85), yticks=np.arange(2, 9)/10)
            else:
                ax.set(ylim=(-.025, 1.035), yticks=np.arange(6)/5)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not j:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis="y", labelleft=False, length=0)
            if not i:
                ax.set_title("No mask" if not j else f"c = {condition}", fontsize=7)
            part = table[(table.subject == subject) & (table.condition == condition)]
            for level, metric in enumerate(metrics):
                data = part[part.metric == metric].set_index("group").loc[list(ticks)]
                for source, (label, color, marker) in (LEVEL2 if level else SOURCES).items():
                    real = source == "monkey"
                    y = data[source].to_numpy()
                    err = np.stack([y-data[source+"_low"], data[source+"_high"]-y])
                    ax.errorbar(x, y, yerr=err, color=color, marker=marker,
                                ls="-" if real else "--", mfc=color if real else "white",
                                mew=.65, lw=.92, ms=3.05, capsize=1.3, elinewidth=.62,
                                label=label if letter == "i" else f"L{level+1} · {label}")
            if letter == "i":
                for k, n in enumerate(data.monkey_n):
                    ax.text(k, -.182, str(n), ha="center", va="center", color="#526474",
                            fontsize=5.2, transform=ax.get_xaxis_transform())
                if not j:
                    ax.text(-.08, -.182, "n", ha="right", va="center", color="#526474",
                            fontsize=5.2, transform=ax.transAxes)
            if (i, j) == {"f": (0, 1), "g": (1, 2), "i": (0, 2)}[letter]:
                ax.legend(loc="lower left" if letter == "f" else "upper left", fontsize=5.1,
                          handlelength=1.55, labelspacing=.25, borderaxespad=.18, borderpad=.23,
                          frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    panel.text(99, height-3.6, xlabel)
    return fig


def draw(table):
    directory = OUTPUT / "drafts" / NAME
    directory.mkdir(parents=True, exist_ok=True)
    register_fonts()
    with plt.rc_context(PLOT_STYLE), PdfPages(directory / "fgi_by_contrast.pdf") as pages:
        for letter, (slug, *_) in PLOTS.items():
            fig = render(table, letter)
            pages.savefig(fig)
            for fmt in ("pdf", "svg", "png"):
                fig.savefig(directory / f"{letter}_{slug}.{fmt}", dpi=450)
            plt.close(fig)


if __name__ == "__main__":
    frame = collect()
    (TABLES / "drafts" / NAME).mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / "drafts" / NAME / "metrics.csv", index=False)
    draw(frame)
