"""Search in the two first-level subtrees, masked validation trials and closed-loop draws.

Run PYTHONPATH=src:. python -m paper.figure3.drafts.branch_search.
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.measurements import CONDITIONS
from paper.figure2.panels import PLOT_STYLE, Panel
from paper.figure3.behavior import simulation
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.figure3.panels_dg import SOURCES, canvas, decorate
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FITS

MASK = CONDITIONS[1:]
LENGTHS = (4, 5, 6, 7)
NAME = "fi_branch_search"
PANELS = {
    "descend": (("1–2", "3–4", "5–6"), "First-level reward", "P(descend)"),
    "share": (("Lower", "Higher"), "First-level reward", "Gaze share (L2–3)"),
    "both_contrast": (MASK, "Contrast", "P(both branches)"),
    "both_length": (tuple(map(str, LENGTHS)), "Fixations at L2–3", "P(both branches)"),
}


def counts(gaze, lengths, rewards, paths, *, descent_level=1):
    """Sum within task. Keep trajectories without deep gaze in overall coverage only."""
    valid = np.arange(gaze.shape[-1]) < lengths[..., None]
    if np.any(valid & ((gaze < 1) | (gaze > 14))):
        raise ValueError("Invalid gaze node")
    root = np.zeros(15, dtype=int)
    parent = np.zeros(15, dtype=int)
    for path in paths:
        root[path] = path[0]
        parent[path[2]] = path[1]
    first, last, ancestor = {1: (1, 2, root), 2: (3, 6, parent)}[descent_level]
    # Adjacent repeats have only one exit. STOP and the centre are not moves.
    start, end = gaze[..., :-1], gaze[..., 1:]
    a, b, t = np.nonzero(valid[..., 1:] & (start >= first) & (start <= last) & (start != end))
    node, target = start[a, b, t], end[a, b, t]
    reward_bin = (rewards[b, node-1].astype(int) - 1) // 2
    moves = np.zeros((len(rewards), last-first+1, 3, 2), dtype=int)
    np.add.at(moves, (b, node-first, reward_bin, 0), ancestor[target] == node)
    np.add.at(moves, (b, node-first, reward_bin, 1), 1)

    valid[..., 1:] &= start != end
    deep = valid & (gaze > 2)
    n = deep.sum(-1)
    left = (deep & (root[gaze] == 1)).sum(-1)
    both = (left > 0) & (left < n)
    high = np.where(rewards[:, 0] > rewards[:, 1], left, n-left)
    eligible = (n > 0) & (rewards[:, 0] != rewards[:, 1])
    fraction = np.divide(high, n, out=np.zeros_like(high, dtype=float), where=eligible)
    def pair(num, den):
        return np.stack([num.sum(0), den.sum(0)], axis=-1)

    coverage = pair(both, np.ones_like(both))
    share = pair(fraction, eligible)
    matched = np.stack([pair(both & (n == k), n == k) for k in LENGTHS], axis=1)
    return moves, share, coverage, matched


def get_blocks(monkey, measure=counts, *, conditions=MASK):
    names = group_datasets(SUBJECTS[monkey.lower()])
    blocks = {}
    for job in jobs(15, monkey.lower()):
        fit = joblib.load(job.path(FITS))
        for name, part in validation_inputs(fit, "cpu")[0].items():
            condition = CONDITIONS[names.index(name)]
            if condition not in conditions:
                continue
            val, paths = part["subsets"]["validation"], part["geometry"].paths
            tr = val["trials"]
            gaze, lengths, _ = simulation("belief_search", fit, name, tr, paths)
            if len(lengths) != 128:
                raise ValueError("Expected 128 closed-loop draws per task")
            real = measure(tr.fixations[None], tr.lengths[None], tr.node_values, paths)
            simulated = measure(gaze, lengths, tr.node_values, paths)
            blocks[condition] = (val["sessions"], *[np.stack(pair, axis=1)
                                                    for pair in zip(real, simulated, strict=True)])
    return [blocks[c] for c in conditions]


def summarize(monkey, blocks, rng, repeats=10_000):
    sessions = np.unique(np.concatenate([block[0] for block in blocks]))
    weights = rng.multinomial(len(sessions), np.full(len(sessions), 1/len(sessions)), size=repeats)
    weights = np.vstack([np.ones(len(sessions)), weights])

    def resample(field):
        # Each bootstrap row uses the same sessions across all contrasts and sources.
        cells = np.zeros((len(sessions), len(MASK), *blocks[0][field].shape[1:]))
        for j, block in enumerate(blocks):
            np.add.at(cells[:, j], np.searchsorted(sessions, block[0]), block[field])
        return np.einsum("bi,i...->b...", weights, cells, optimize=True)

    def ratio(values):
        num, den = values[..., 0], values[..., 1]
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    # Contrast × current node matching, using the same high/low overlap as Figure 4.
    moves = resample(1)
    den = moves[..., 1]
    lo, hi = den[:, :, 0, :, 0], den[:, :, 0, :, 2]
    overlap = lo*hi / np.maximum(lo+hi, 1)
    overlap *= (den[..., [0, 2]] > 0).all(axis=(2, 4))
    w = overlap / overlap.sum(axis=(1, 2), keepdims=True)
    descend = (np.nan_to_num(ratio(moves)) * w[:, :, None, :, None]).sum(axis=(1, 3))
    share = resample(2).sum(1)
    higher = ratio(share)
    coverage = resample(3)
    matched = resample(4).sum(1)
    outputs = {
        "descend": (descend, den[0].sum(axis=(0, 2))),
        "share": (np.stack([1-higher, higher], axis=-1), np.repeat(share[0, :, 1:], 2, axis=1)),
        "both_contrast": (ratio(coverage).transpose(0, 2, 1), coverage[0, ..., 1].T),
        "both_length": (ratio(matched), matched[0, ..., 1]),
        "both_all": (ratio(coverage.sum(1))[..., None], coverage[0, ..., 1].sum(0)[:, None]),
        "descend_change": ((descend[..., 2]-descend[..., 0])[..., None],
                           den[0].sum(axis=(0, 2))[:, [0, 2]].sum(axis=1, keepdims=True)),
    }
    for metric, (rates, n) in outputs.items():
        groups = PANELS[metric][0] if metric in PANELS else ("pooled",)
        for i, group in enumerate(groups):
            pair = rates[:, :, i]
            if np.isfinite(pair).mean() < .99:
                raise ValueError(f"Insufficient bootstrap support for {metric} {group}")
            row = dict(subject=monkey, metric=metric, group=group, sessions=len(sessions))
            for j, key in enumerate((*SOURCES, "observed_minus_model")):
                if key in SOURCES:
                    row[key+"_n"] = int(n[j, i])
                    samples = pair[:, j]
                else:
                    samples = pair[:, 0] - pair[:, 1]
                row[key] = samples[0]
                row[key+"_low"], row[key+"_high"] = np.nanquantile(samples[1:], [.025, .975])
            yield row


def render(table, compact=False):
    height = 55 if compact else 96
    fig = canvas(183, height)
    for j, (metric, (ticks, xlabel, ylabel)) in enumerate(PANELS.items()):
        left = 0 if not j else 5.2+44.4*j
        panel = Panel(fig, (left, 0, 49.6 if not j else 44.4, height), "fghi"[j])
        for i, monkey in enumerate(MONKEYS):
            rows = table[(table.subject == monkey) & (table.metric == metric)].set_index("group").loc[list(ticks)]
            if not compact or i == 0:
                ax = panel.chart(16.5 if not j else 11.3, 4 if compact else 4 + 43*i,
                                 31.3, 39.5 if compact else 35.8)
                decorate(ax, monkey if not j and not compact else None, -.45)
            x = np.arange(len(ticks))
            ax.set(xticks=x, xticklabels=ticks, ylabel=ylabel, xlim=(-.35, x[-1]+.35))
            if metric == "descend":
                ax.set(ylim=(.42, 1.02), yticks=np.arange(5, 11)/10)
            elif metric == "share":
                ax.set(ylim=(.2, .8), yticks=np.arange(2, 9)/10)
            else:
                ax.set(ylim=(0, 1.035), yticks=np.arange(6)/5)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(axis="x", labelsize=5.5)
            for src, (name, color, marker) in SOURCES.items():
                if compact:
                    color = MONKEYS[monkey][0]
                    name = f"{monkey} · {name}"
                y = rows[src].to_numpy()
                ax.errorbar(x, y, yerr=[y-rows[src+"_low"], rows[src+"_high"]-y],
                            color=color, marker=marker, ls="-" if src == "monkey" else "--",
                            mfc=color if src == "monkey" else "white", ms=3.1, lw=.95,
                            capsize=1.45, elinewidth=.65, mew=.65, label=name)
            if i:
                ax.set_xlabel(xlabel)
            if compact and j == 2 and i == 1:
                ax.legend(loc="center", bbox_to_anchor=(.5, .65), fontsize=5.05,
                          handlelength=1.8, borderaxespad=.1, labelspacing=.28)
            if not compact and not i and not j:
                ax.legend(loc="upper left", fontsize=5.3, handlelength=1.8, borderaxespad=.32)
    return fig


if __name__ == "__main__":
    rng = np.random.default_rng(1234)
    results = pd.DataFrame([row for m in MONKEYS for row in summarize(m, get_blocks(m), rng)])
    (TABLES / "drafts").mkdir(parents=True, exist_ok=True)
    results.to_csv(TABLES / f"drafts/{NAME}.csv", index=False)
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        (OUTPUT / "drafts").mkdir(parents=True, exist_ok=True)
        for compact, suffix in ((False, ""), (True, "_compact")):
            fig = render(results, compact)
            for fmt in ("png", "pdf", "svg"):
                fig.savefig(OUTPUT / f"drafts/{NAME}{suffix}.{fmt}", dpi=450)
            plt.close(fig)
    print(results[["subject","monkey","metric","group","monkey_n","belief_search_n",
                   "monkey_low","monkey_high","belief_search","observed_minus_model"]].round(4).to_string(index=False))
