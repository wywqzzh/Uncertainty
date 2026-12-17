"""Figure 5d. Stopping after finding a valuable path with low reward entropy."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import INK, PLOT_STYLE, TEAL
from uncertainty.belief.statistics import entropy, node_value

from .panel_a import SOURCES, belief_batches, paired_sequences
from .panels_ab import OUTPUT, TABLES, paired_intervals, standardized_rates
from .plot_mechanisms import CONTRASTS, trace
from .stop_events import SUBJECTS, check_predictions

STEM = "d_policy_uncertainty"
VALUE_MIN = 11.5
VALUE_SPLIT = 12.5
MAX_ENTROPY = 0.5
CUTS = (0.4, 0.6)
LABELS = ("<0.4", "0.4–0.6", "≥0.6")
BANDS = ("11.5–12.5", "≥12.5")
STRATA = ["condition", "step", "value_band"]


def path_summary(path_mu, path_entropy):
    """Use entropy of the highest-mean path, averaging over exact ties as in panel C."""
    value = path_mu.amax(-1)
    tied = (path_mu - value[:, None]).abs() <= 1e-10
    return value, (path_entropy * tied).sum(-1) / tied.sum(-1)


@torch.inference_mode()
def decision_counts(gaze, lengths, values, model, condition):
    """Count decisions using the policy for a hypothetical next fixation, even at STOP."""
    counts = np.zeros((len(values), lengths.max(initial=0), 2, 3, 2), dtype=np.int64)
    for task, step, ended, node, belief in belief_batches(gaze, lengths, values, model, condition):
        mean = (belief * model.belief.value_levels).sum(-1)
        path_mu = mean[:, model.path.path_nodes].sum(-1)
        high = path_mu.amax(-1) >= VALUE_MIN
        if not high.any():
            continue
        pmf = model.path.reward_distributions(belief[high])
        best, h_best = path_summary(path_mu[high], entropy(pmf))
        certain = h_best <= MAX_ENTROPY
        if not certain.any():
            continue
        idx = torch.where(high)[0][certain]
        h = entropy(belief[idx])
        features = torch.cat((node_value(mean[idx]), h), dim=-1)
        pi = model.fixation_log_probs(features[:, None], node[idx])[:, 0].exp()
        u = (pi * h).sum(-1).numpy()
        rows = idx.numpy()
        key = (
            task[rows],
            step[rows] - 1,
            (best[certain].numpy() >= VALUE_SPLIT).astype(int),
            np.digitize(u, CUTS),
        )
        np.add.at(counts[..., 0], key, ended[rows])
        np.add.at(counts[..., 1], key, 1)
    return counts


def check_observed(counts, trials, validation):
    """Compare every selected observed prefix with the independent Figure 5 event cache."""
    d = validation[(validation.best >= VALUE_MIN) & (validation.best_path >= 1 - MAX_ENTROPY)]
    task = pd.Index(trials.trial_ids).get_indexer(d.trial)
    if (task < 0).any():
        raise ValueError("Unmatched validation task")
    key = (
        task,
        d.step.to_numpy() - 1,
        (d.best >= VALUE_SPLIT).to_numpy(int),
        np.digitize(1 - d.policy_node, CUTS),
    )
    expected = np.zeros_like(counts)
    expected[key] = np.column_stack([d.stop, np.ones(len(d))])
    np.testing.assert_array_equal(counts, expected)


def collect():
    events = pd.read_pickle(TABLES / "risk_sets.pkl.gz")
    check_predictions(events)
    val = events[events.split.eq("validation")]
    frames = []
    for monkey, contrast, name, data, _, model, k, sim in paired_sequences(mask_only=True):
        tr = data["trials"]
        sessions, day = np.unique(data["sessions"], return_inverse=True)
        inputs = ((tr.fixations[None], tr.lengths[None]), (sim["fixations"], sim["lengths"]))
        for source, (gaze, lengths) in zip(SOURCES, inputs, strict=True):
            counts = decision_counts(gaze, lengths, tr.node_values, model, k)
            if source == SOURCES[0]:
                check_observed(counts, tr, val[val.dataset.eq(name)])
            block = np.zeros((len(sessions), *counts.shape[1:]), dtype=np.int64)
            np.add.at(block, day, counts)
            i, t, v, b = np.nonzero(block[..., 1])
            stops, n = block[i, t, v, b].T
            frames.append(
                pd.DataFrame(
                    dict(
                        monkey=monkey,
                        condition=contrast,
                        step=t + 1,
                        value_band=np.array(BANDS)[v],
                        session=sessions[i],
                        source=source,
                        bin=b,
                        stops=stops,
                        decisions=n,
                    )
                )
            )
        print(name, "checked", flush=True)
    return pd.concat(frames, ignore_index=True)


def summarize(data, *, repeats=10_000, seed=1234, min_count=1):
    """Compare low, medium and high uncertainty at common contrast, step and value band."""
    if set(data.condition) != set(CONTRASTS) or data.monkey.nunique() != 1:
        raise ValueError("Expected four mask conditions for one monkey")
    monkey = data.monkey.iloc[0]
    groups, strata = pd.factorize(pd.MultiIndex.from_frame(data[STRATA]), sort=True)
    days, sessions = pd.factorize(data.session, sort=True)
    sources = pd.Categorical(data.source, categories=SOURCES).codes
    clusters = np.zeros((len(sessions), len(strata), 2, 3, 2), dtype=np.int64)
    np.add.at(clusters, (days, groups, sources, data.bin), data[["stops", "decisions"]].to_numpy())
    totals = clusters.sum(axis=0)
    keep = (totals[..., 1] >= min_count).all(axis=(1, 2))
    if not keep.any():
        raise ValueError("No common strata for both sources and all three uncertainty bins")
    estimate, weights = standardized_rates(totals[keep])
    low, high = paired_intervals(clusters[:, keep], repeats, seed)
    w = np.zeros(len(strata))
    w[keep] = weights
    rows, cells = [], []
    for s, src in enumerate(SOURCES):
        for b, label in enumerate(LABELS):
            key = dict(monkey=monkey, source=src, bin=b, uncertainty=label)
            stops, n = totals[keep, s, b].sum(0)
            rows.append(
                dict(
                    **key,
                    estimate=estimate[s, b],
                    low=low[s, b],
                    high=high[s, b],
                    stops=stops,
                    decisions=n,
                    eligible=totals[:, s, b, 1].sum(),
                    strata=keep.sum(),
                    sessions=len(sessions),
                    bootstraps=repeats,
                )
            )
            for j, (c, t, v) in enumerate(strata):
                cells.append(
                    dict(
                        **key,
                        condition=c,
                        step=t,
                        value_band=v,
                        stops=totals[j, s, b, 0],
                        decisions=totals[j, s, b, 1],
                        included=keep[j],
                        weight=w[j],
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(cells)


def analyze():
    data = collect()
    TABLES.mkdir(parents=True, exist_ok=True)
    data.to_csv(TABLES / f"{STEM}_sessions.csv", index=False)
    results = [summarize(data[data.monkey.eq(m)]) for m in SUBJECTS]
    table = pd.concat([r[0] for r in results], ignore_index=True)
    cells = pd.concat([r[1] for r in results], ignore_index=True)
    table.to_csv(TABLES / f"{STEM}.csv", index=False)
    cells.to_csv(TABLES / f"{STEM}_strata.csv", index=False)
    print(table.to_string(index=False), flush=True)
    return table


def draw(table):
    register_fonts()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        width, height = 2.65, 3.68
        fig = plt.figure(figsize=(width, height))
        fig.text(0.045 / width, 0.982, "d", fontsize=10, weight="bold", va="top")
        for row, monkey in enumerate(SUBJECTS):
            bottom = (2.035, 0.54)[row]
            ax = fig.add_axes([0.63 / width, bottom / height, 1.88 / width, 1.32 / height])
            fig.text(
                0.091 / width,
                (bottom + 0.66) / height,
                monkey,
                fontsize=7.5,
                weight="bold",
                ha="center",
                va="center",
                rotation=90,
            )
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dfe6ea", lw=0.5)
            for j, source in enumerate(SOURCES):
                line = table[table.monkey.eq(monkey) & table.source.eq(source)].sort_values("bin")
                bars = trace(ax, line.bin, line, (INK, TEAL)[j], bool(j), source)
                # Retain the model dashes and the observed point at near-identical rates.
                if j:
                    bars.lines[0].set_zorder(3.2)
                else:
                    ax.plot(line.bin, line.estimate, "o", color=INK, ms=2.7, mew=0, zorder=4)
            ax.set_xticks(range(3), LABELS)
            ax.set_xlim(-0.32, 2.32)
            ax.set_yticks(np.arange(4) * 0.2)
            ax.set_ylim(-0.025, 0.70)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not row:
                ax.tick_params(labelbottom=False)
                ax.legend(
                    loc="upper right",
                    borderaxespad=0.35,
                    handlelength=1.9,
                    frameon=True,
                    edgecolor="none",
                    facecolor="white",
                    framealpha=1,
                )
            else:
                ax.set_xlabel("Policy-weighted node uncertainty", labelpad=5)
        fig.text(
            0.26 / width,
            0.53,
            "Adjusted probability of stopping",
            ha="center",
            va="center",
            rotation=90,
            fontsize=7,
        )
        for ext in ("png", "pdf"):
            fig.savefig(OUTPUT / f"{STEM}.{ext}", dpi=400, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    table = pd.read_csv(TABLES / f"{STEM}.csv") if args.plot_only else analyze()
    draw(table)
