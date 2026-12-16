"""Exploratory Figure 3f/g: following up a branch that costs one point up front.

Run PYTHONPATH=src:. python -m paper.figure3.drafts.planning. Leaves formal panels untouched.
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
from uncertainty.data.datasets import SUBJECTS, group_datasets, path_targets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FITS


def behavior(gaze, lengths, choices, side, paths):
    # Rows are simulated draws or a single observed sequence, columns are tasks.
    valid = np.arange(gaze.shape[-1]) < lengths[..., None]
    valid[..., 1:] &= gaze[..., 1:] != gaze[..., :-1]
    deep = valid & (gaze > 2)
    root = np.zeros(15, dtype=int)
    for path in paths:
        root[path] = path[0]
    count = deep.sum(-1)
    target = (deep & (root[gaze] == side[None, :, None])).sum(-1)
    # Conditional mean of within-trajectory shares, excluding trajectories with no deep gaze.
    share = target / np.maximum(count, 1)
    chosen = paths[choices, 0] == side
    return np.stack([share.mean(0), (count > 0).mean(0), chosen.mean(0), np.ones(len(side))], axis=1)


def collect(*, all_costs=False):
    pieces = []
    for job in jobs(15):
        fit = joblib.load(job.path(FITS))
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in validation_inputs(fit, "cpu")[0].items():
            val, geom = part["subsets"]["validation"], part["geometry"]
            tr, paths = val["trials"], geom.paths
            r = tr.node_values
            side = r[:, :2].argmin(1) + 1
            cost = np.abs(r[:, 0] - r[:, 1]).astype(int)
            keep = cost > 0 if all_costs else cost == 1
            tail = r[:, paths[:, 1:] - 1].sum(-1)
            future = np.column_stack([tail[:, paths[:, 0] == j].max(1) for j in (1, 2)])
            idx = np.arange(len(side))
            gap = future[idx, side-1] - future[idx, 2-side]
            if (gap[keep] == cost[keep]).any():
                raise ValueError("Unexpected tie in the optimal first branch")
            obs = behavior(tr.fixations[None], tr.lengths[None], path_targets(tr, geom)[None], side, paths)
            sim = behavior(*simulation("belief_search", fit, name, tr, paths), side, paths)
            frame = pd.DataFrame(np.column_stack([obs, sim]), columns=[
                f"{src}_{metric}" for src in SOURCES for metric in ("gaze", "eligible", "choice", "all")
            ])
            frame["monkey"] = job.monkey.capitalize()
            frame["condition"] = CONDITIONS[names.index(name)]
            frame["session"] = val["sessions"]
            frame["gap"] = gap
            frame["cost"] = cost
            pieces.append(frame.loc[keep])
    return pd.concat(pieces, ignore_index=True)


def summarize(d, bins, labels, contrast, rng):
    # Resample sessions jointly across both models, all bins and both measures.
    units = d.session if d.session.nunique() > 1 else d.index
    ids, names = pd.factorize(units)
    cells = np.zeros((len(names), len(labels), 8))
    np.add.at(cells, (ids, bins), d.iloc[:, :8].to_numpy())
    weights = rng.multinomial(len(names), np.full(len(names), 1/len(names)), size=10_000)
    sums = np.vstack([np.ones(len(names)), weights]) @ cells.reshape(len(names), -1)
    sums = sums.reshape(len(sums), len(labels), 2, 2, 2)
    ratios = np.divide(sums[..., 0], sums[..., 1], out=np.full_like(sums[..., 0], np.nan),
                       where=sums[..., 1] > 0)
    groups = [(label, ratios[:, i], bins == i) for i, label in enumerate(labels)]
    groups.append(("difference", ratios[:, -1]-ratios[:, 0], np.ones(len(d), bool)))
    for label, estimates, mask in groups:
        for j, source in enumerate(SOURCES):
            for k, metric in enumerate(("gaze", "choice")):
                x = estimates[:, j, k]
                lo, hi = np.nanquantile(x[1:], [.025, .975])
                yield dict(monkey=d.monkey.iloc[0], condition=contrast, group=label, metric=metric,
                           source=source, trials=int(mask.sum()), estimate=x[0], low=lo, high=hi,
                           observed_eligible=int(d.loc[mask, "monkey_eligible"].sum()))


def stats(frame):
    rng = np.random.default_rng(1234)
    rows = []
    for monkey in MONKEYS:
        d = frame[frame.monkey == monkey]
        mask = d[d.condition != "No mask"]
        bins = np.searchsorted([-.5, 1, 2.5], mask.gap)
        rows.extend(summarize(mask, bins, ("≤−1", "0", "2", "≥3"), "Mask", rng))
        for c in CONDITIONS:
            sub = d[d.condition == c]
            rows.extend(summarize(sub, (sub.gap > 1).astype(int), ("worse", "better"), c, rng))
    return pd.DataFrame(rows)


def draw(table, by_condition):
    fig = canvas(133, 103)
    for j, metric in enumerate(("gaze", "choice")):
        panel = Panel(fig, (66.5*j, 0, 66.5, 103), "fg"[j])
        for i, monkey in enumerate(MONKEYS):
            ax = panel.chart(16, 3.6 + 46.5*i, 48, 40)
            decorate(ax, monkey, -.277)
            part = table[(table.monkey == monkey) & (table.metric == metric)]
            if by_condition:
                part = part[(part.condition != "Mask") & (part.group == "difference")]
                labels, key = CONDITIONS, "condition"
                ax.axhline(0, ls=":", lw=.6, color="#687584")
                ax.set(ylim=(-.15, .83), yticks=np.arange(5)/5,
                       ylabel=("Change in gaze share" if not j else "Change in choice rate"))
            else:
                part = part[(part.condition == "Mask") & (part.group != "difference")]
                labels, key = ("≤−1", "0", "2", "≥3"), "group"
                ax.set(ylim=(.2, .73) if not j else (0, 1), ylabel=("Gaze share (L2–3)" if not j
                                                                    else "P(choose lower first reward)"))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            x = np.arange(len(labels))
            ax.set(xticks=x, xticklabels=labels, xlim=(-.38, len(labels)-.62))
            for src, (name, color, marker) in SOURCES.items():
                sub = part[part.source == src].set_index(key).loc[list(labels)]
                y = sub.estimate.to_numpy()
                ax.errorbar(x, y, yerr=[y-sub.low, sub.high-y], color=color, marker=marker,
                            ls="-" if src == "monkey" else "--", lw=1, ms=3.2, capsize=1.5,
                            elinewidth=.65, mew=.65, mfc=color if src == "monkey" else "white", label=name)
            if i:
                ax.set_xlabel("Contrast" if by_condition else "Future reward advantage")
            else:
                ax.legend(loc="upper right" if by_condition else "upper left", borderaxespad=.4)
    dest = OUTPUT / "drafts"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / ("fg_planning_contrast.png" if by_condition else "fg_planning.png"), dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    result = stats(collect())
    (TABLES / "drafts").mkdir(exist_ok=True)
    result.to_csv(TABLES / "drafts/fg_planning.csv", index=False)
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        draw(result, False)
        draw(result, True)
