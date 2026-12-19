#!/usr/bin/env python
"""Compare objective choice quality and search length across mask contrasts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from analysis.behavior.observable import bootstrap_weights, paired_frames, raw_curve
from analysis.behavior.plot_observable import COLORS, LABELS
from analysis.parameters.baseline import GROUPS, dataset_name
from uncertainty.paths import BASELINE_DIR, BASELINE_FIGURES, simulation_path
from uncertainty.task import make_geometry

CONTRASTS = (0.0625, 0.125, 0.25, 1.0)


def trial_metrics(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Reward-rank success includes every path tied at the rank cutoff."""
    paths = make_geometry(1.0).paths - 1
    values = np.asarray(frame.node_values.tolist(), dtype=float)
    rewards = values[:, paths].sum(axis=-1)
    chosen = np.asarray(frame.chosen_path.tolist(), dtype=int) - 1
    chosen_reward = np.take_along_axis(values, chosen, axis=1).sum(axis=1)
    ordered = np.sort(rewards, axis=1)
    return pd.DataFrame(
        dict(
            source=source,
            trial_uid=frame.trial_uid.to_numpy(),
            session_id=frame.session_id.astype(str).to_numpy(),
            top1=(chosen_reward == ordered[:, -1]).astype(float),
            top2=(chosen_reward >= ordered[:, -2]).astype(float),
            length=frame.fixation_seq.map(len).to_numpy(),
            chosen_reward=chosen_reward,
            best_reward=ordered[:, -1],
            second_reward=ordered[:, -2],
        )
    )


def summarize(trials: pd.DataFrame, samples: int, seed: int) -> pd.DataFrame:
    parts = []
    for group, rows in trials.groupby("group", sort=False):
        sessions = sorted(rows.session_id.unique())
        # One set of draws across contrasts and sources preserves session pairing.
        weights = bootstrap_weights(sessions, samples, seed)
        for metric in ("top1", "top2", "length"):
            curves = raw_curve(rows, "contrast", metric, "contrast", CONTRASTS, sessions, weights)
            parts.append(pd.DataFrame(curves).assign(group=group))
    return pd.concat(parts, ignore_index=True)


def plot_summary(
    summary: pd.DataFrame,
    output: Path,
    samples: int,
    seed: int,
    max_fixations: int,
    policy: str = "stochastic",
    simulation_seed: int = 1234,
) -> None:
    groups = [group for group in GROUPS if group in set(summary.group)]
    fig, axes = plt.subplots(
        len(groups), 2, figsize=(12, 3.8 * len(groups) + 1.4), sharex="row", sharey="col", squeeze=False
    )
    positions = np.arange(len(CONTRASTS))
    for row, group in enumerate(groups):
        data = summary.loc[summary.group == group]
        for column, metrics in enumerate((("top1", "top2"), ("length",))):
            ax = axes[row, column]
            for source in ("real", "model"):
                for metric in metrics:
                    part = (
                        data.loc[(data.source == source) & (data.metric == metric)]
                        .set_index("x")
                        .reindex(CONTRASTS)
                    )
                    style, marker = ("--", "s") if metric == "top2" else ("-", "o")
                    valid = part.n_sessions >= 2
                    ax.plot(
                        positions,
                        part["mean"],
                        color=COLORS[source],
                        linestyle=style,
                        marker=marker,
                        linewidth=1.8,
                        markersize=5,
                    )
                    ax.fill_between(
                        positions,
                        np.where(valid, part.lower, np.nan),
                        np.where(valid, part.upper, np.nan),
                        color=COLORS[source],
                        alpha=0.12,
                    )
            counts = (
                data.loc[(data.source == "real") & (data.metric == "length")]
                .set_index("x")
                .reindex(CONTRASTS)
                .n
            )
            labels = [f"{contrast:g}\nn={int(n):,}" for contrast, n in zip(CONTRASTS, counts)]
            ax.set_xticks(positions, labels, fontsize=9)
            ax.tick_params(labelbottom=True)
            ax.set_xlabel("Shape contrast")
            ax.set_title(f"{group} · {'Path selection' if column == 0 else 'Exploration length'}")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.18)
            if column == 0:
                ax.set_ylabel("High-value path selection")
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.set_ylabel("Mean fixation count")
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    length_peak = summary.loc[summary.metric == "length", ["mean", "upper"]].max().max()
    axes[0, 1].set_ylim(0, 1.1 * length_peak)
    rank_handles = [
        Line2D([], [], color="#555555", linestyle=style, marker=marker, label=label)
        for label, style, marker in (("Top-1", "-", "o"), ("Top-2", "--", "s"))
    ]
    axes[0, 0].legend(handles=rank_handles, loc="lower right", frameon=False)
    source_handles = [
        Line2D([], [], color=COLORS[source], linewidth=2, label=LABELS[source])
        for source in ("real", "model")
    ]
    fig.legend(
        handles=source_handles, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False
    )
    fig.suptitle("Choice quality and exploration across contrast", fontsize=15, y=0.985)
    footer = (
        f"All paired legal mask trials; n per source. Pointwise 95% paired session-bootstrap intervals ({samples} draws, seed {seed}).\n"
        "Reward-rank Top-2 includes ties at the second-highest path reward; this is task performance, not prediction accuracy.\n"
        f"Contrast conditions were fitted separately. {policy.capitalize()} simulation: seed {simulation_seed}, maximum {max_fixations} fixations; baseline datasets excluded."
    )
    fig.text(0.025, 0.025, footer, fontsize=8, color="#444444", va="bottom")
    fig.subplots_adjust(left=0.085, right=0.98, top=0.88, bottom=0.13, hspace=0.43, wspace=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--simulation-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=BASELINE_FIGURES / "summary")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--policy", choices=("deterministic", "stochastic"), default="stochastic")
    parser.add_argument("--simulation-seed", type=int, default=1234)
    args = parser.parse_args(argv)
    simulation = args.simulation_dir or args.result_dir
    output = args.output_dir
    parts = []
    for group, (monkey, batch) in GROUPS.items():
        for contrast in CONTRASTS:
            dataset = dataset_name(group, f"{contrast:g}")
            if not simulation_path(
                simulation, dataset, args.policy, args.max_fixations, args.simulation_seed
            ).is_file():
                continue
            real, model = paired_frames(
                dataset,
                simulation,
                policy=args.policy,
                max_fixations=args.max_fixations,
                seed=args.simulation_seed,
            )
            for source, frame in (("real", real), ("model", model)):
                parts.append(
                    trial_metrics(frame, source).assign(
                        group=group, monkey=monkey, batch=batch, contrast=contrast, dataset=dataset
                    )
                )
    trials = pd.concat(parts, ignore_index=True)
    summary = summarize(trials, args.bootstrap_samples, args.seed)
    data_dir = args.result_dir / "summary"
    data_dir.mkdir(parents=True, exist_ok=True)
    trials.to_csv(data_dir / "contrast_trials.csv", index=False)
    summary.to_csv(data_dir / "contrast_summary.csv", index=False)
    pd.DataFrame(
        [
            dict(
                seed=args.seed,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_unit="session",
                simulation_dir=str(simulation),
                max_fixations=args.max_fixations,
                split="all",
                top2="chosen true path reward >= second-highest true path reward; ties included",
            )
        ]
    ).to_csv(data_dir / "contrast_metadata.csv", index=False)
    figure = output / "3.1_contrast_summary.png"
    plot_summary(
        summary,
        figure,
        args.bootstrap_samples,
        args.seed,
        args.max_fixations,
        args.policy,
        args.simulation_seed,
    )
    print(figure, flush=True)
    print(summary[["group", "source", "metric", "x", "mean", "lower", "upper", "n"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
