"""Figure 5a–b. Standardize stopping curves to observed contrast and fixation step."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import INK, PLOT_STYLE, TEAL
from uncertainty.paths import FIGURES

from .panel_a import SOURCES, paired_counts, rates
from .plot_mechanisms import CONTRASTS, LABELS, trace
from .stop_events import DATA as TABLES, SUBJECTS, check_predictions
from .stop_mechanisms import BINS

OUTPUT = FIGURES / "paper/figure5"
STEMS = ("a_stop_by_reward", "b_stop_by_expected_reward")


def standardized_rates(counts):
    """Use the monkey's distribution over strata for both sources and every reward bin.

    The last four dimensions are stratum, source, reward bin and (stops, decisions).
    Inputs contain only strata with observations in every source and bin.
    """
    n = counts[..., 0, :, 1].sum(axis=-1)
    weights = n / n.sum(axis=-1, keepdims=True)
    return (rates(counts) * weights[..., None, None]).sum(axis=-3), weights


def paired_intervals(clusters, repeats, seed):
    """Positive session multipliers keep even sparse common strata in every replicate."""
    rng = np.random.default_rng(seed)
    samples = np.empty((repeats, *clusters.shape[2:4]))
    flat = clusters.reshape(len(clusters), -1).astype(float)
    for start in range(0, repeats, 250):
        batch = samples[start : start + 250]
        multipliers = rng.exponential(size=(len(batch), len(clusters)))
        counts = (multipliers @ flat).reshape(len(batch), *clusters.shape[1:])
        batch[:] = standardized_rates(counts)[0]
    return np.quantile(samples, [0.025, 0.975], axis=0)


def pooled_counts(parts, term, *, repeats=10_000, seed=1234):
    """Match exact contrast and step across all five bins and both data sources."""
    if len(parts) != len(CONTRASTS) or {p[1] for p in parts} != set(CONTRASTS):
        raise ValueError("Expected one dataset per mask contrast")
    (monkey,) = {p[0] for p in parts}
    (draws,) = {p[5] for p in parts}
    sessions = np.unique(np.concatenate([p[3] for p in parts]))
    tasks = sum(len(p[3]) for p in parts)
    contributing = np.zeros((len(SOURCES), len(LABELS[term])), dtype=int)
    strata, blocks = [], []
    for _, contrast, _, days, counts, _, _ in parts:
        contributing += (counts[..., 1] > 0).any(axis=2).sum(axis=0)
        # Keep the same day together across tasks, simulated repeats and contrasts.
        block = np.zeros((len(sessions), *counts.shape[1:]), dtype=np.int64)
        np.add.at(block, np.searchsorted(sessions, days), counts)
        blocks.append(block.swapaxes(1, 2))
        strata.extend((contrast, t + 1) for t in range(counts.shape[2]))
    clusters = np.concatenate(blocks, axis=1)
    totals = clusters.sum(axis=0)
    keep = (totals[..., 1] > 0).all(axis=(1, 2))
    if not keep.any():
        raise ValueError(f"No common contrast and step for {monkey} ({term})")
    estimate, weights = standardized_rates(totals[keep])
    low, high = paired_intervals(clusters[:, keep], repeats, seed)
    all_weights = np.zeros(len(strata))
    all_weights[keep] = weights

    rows, cells = [], []
    for s, source in enumerate(SOURCES):
        for b, reward in enumerate(LABELS[term]):
            key = dict(monkey=monkey, source=source, bin=b, reward=reward)
            stops, decisions = totals[:, s, b].sum(axis=0)
            kept_stops, kept_decisions = totals[keep, s, b].sum(axis=0)
            rows.append(
                dict(
                    **key,
                    condition="Mask",
                    stops=stops,
                    decisions=decisions,
                    raw_estimate=stops / decisions,
                    included_stops=kept_stops,
                    included_decisions=kept_decisions,
                    strata=keep.sum(),
                    estimate=estimate[s, b],
                    low=low[s, b],
                    high=high[s, b],
                    sessions=len(sessions),
                    tasks=tasks,
                    contributing_tasks=contributing[s, b],
                    draws=draws if s else 1,
                    bootstrap_unit="session",
                    valid_bootstraps=repeats,
                )
            )
            for k, (contrast, step) in enumerate(strata):
                cells.append(
                    dict(
                        **key,
                        condition=contrast,
                        step=step,
                        stops=totals[k, s, b, 0],
                        decisions=totals[k, s, b, 1],
                        included=keep[k],
                        weight=all_weights[k],
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(cells)


def reward_curves(term, validation):
    parts = list(paired_counts(belief=term == "best", mask_only=True, by_step=True))
    tables, strata = [], []
    for monkey in SUBJECTS:
        tab, cells = pooled_counts([part for part in parts if part[0] == monkey], term)
        # Independent reference: true prefixes previously replayed for the STOP analyses.
        d = validation[validation.monkey.eq(monkey) & validation[term].notna()]
        keys = ["condition", "step", "bin"]
        grouped = (
            d.assign(bin=np.digitize(d[term], BINS[term])).groupby(keys).stop.agg(["sum", "size"])
        )
        observed = (
            cells[cells.source.eq(SOURCES[0]) & cells.decisions.gt(0)].set_index(keys).sort_index()
        )
        pd.testing.assert_index_equal(observed.index, grouped.index)
        np.testing.assert_array_equal(observed[["stops", "decisions"]], grouped)
        tables.append(tab)
        strata.append(cells)
    return pd.concat(tables, ignore_index=True), pd.concat(strata, ignore_index=True)


def analyze():
    frame = pd.read_pickle(TABLES / "risk_sets.pkl.gz")
    check_predictions(frame)  # Verify the source weights and the STOP probabilities before use.
    validation = frame[frame.split.eq("validation")]
    TABLES.mkdir(exist_ok=True, parents=True)
    for term, stem in zip(("seen", "best"), STEMS, strict=True):
        table, cells = reward_curves(term, validation)
        table.to_csv(TABLES / f"{stem}.csv", index=False)
        cells.to_csv(TABLES / f"{stem}_strata.csv", index=False)
        print(stem, "standardized", flush=True)


def reward_panel(ax, tab, term, row):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6ea", lw=0.5)
    for j, source in enumerate(SOURCES):
        line = tab[tab.source.eq(source)].sort_values("bin")
        trace(ax, line.bin, line, (INK, TEAL)[j], bool(j), source)
    ax.set_xlim(-0.36, 4.36)
    ax.set_xticks(range(5), LABELS[term])
    ax.set_yticks(np.arange(5) * 0.1 if term == "seen" else np.arange(7) * 0.05)
    ax.set_ylim(0, 0.475 if term == "seen" else 0.315)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if row == 0:
        ax.tick_params(labelbottom=False)
    else:
        if term == "best":
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
        ax.set_xlabel(
            "Highest reward of fully viewed paths"
            if term == "seen"
            else "Highest expected path reward"
        )
        ax.xaxis.set_label_coords(0.5, -0.32)


def draw(table, panel):
    axis_width = (1.77, 1.82)[panel]
    left = (0.63, 0.64)[panel]
    width, height = left + axis_width + 0.135, 3.68
    fig = plt.figure(figsize=(width, height))
    fig.text(0.045 / width, 0.982, "ab"[panel], fontsize=10, weight="bold", va="top")
    for row, monkey in enumerate(SUBJECTS):
        bottom = (2.035, 0.54)[row]
        ax = fig.add_axes([left / width, bottom / height, axis_width / width, 1.32 / height])
        tab = table[table.monkey.eq(monkey)]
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
        reward_panel(ax, tab, ("seen", "best")[panel], row)
        if not row:
            ax.legend(loc="upper left", borderaxespad=0.35, handlelength=1.9)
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
        fig.savefig(OUTPUT / f"{STEMS[panel]}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)


def plot():
    register_fonts()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(PLOT_STYLE):
        for panel, stem in enumerate(STEMS):
            draw(pd.read_csv(TABLES / f"{stem}.csv"), panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Use saved statistics")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.plot_only:
        analyze()
    plot()
