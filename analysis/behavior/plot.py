#!/usr/bin/env python
"""Plot selected model-based mechanisms on paired real and simulated histories."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from analysis.behavior.plot_observable import COLORS, STYLES, panel_grid
from analysis.parameters.baseline import (
    CONDITIONS,
    GROUPS,
    OBSERVATION_STYLES,
    dataset_name,
)
from uncertainty.paths import BASELINE_DIR, BASELINE_FIGURES

LABELS = {"real": "Real history", "model": "Simulated history"}


def draw_trajectory(
    panel,
    summary: pd.DataFrame,
    metrics: list[tuple[str, str, str]],
    alignment: str,
    title: str,
    ylabel: str,
    min_trials: int,
    percentage: bool = False,
) -> None:
    ax, count_ax = panel
    data = summary.loc[summary.alignment == alignment]
    shown = 0
    for source in ("real", "model"):
        for metric, _, style in metrics:
            part = data.loc[(data.source == source) & (data.metric == metric)].sort_values("position")
            valid = part.n_trials >= min_trials
            shown += int(valid.sum())
            mean = np.where(valid, part["mean"], np.nan)
            interval = valid & (part.n_sessions >= 2)
            line = STYLES[source][0] if len(metrics) == 1 else style
            ax.plot(part.position, mean, color=COLORS[source], linestyle=line, linewidth=1.8)
            ax.fill_between(
                part.position,
                np.where(interval, part.lower, np.nan),
                np.where(interval, part.upper, np.nan),
                color=COLORS[source],
                alpha=0.10,
            )
        counts = data.loc[(data.source == source) & (data.metric == metrics[0][0])].sort_values("position")
        count_ax.plot(
            counts.position,
            counts.n_trials,
            color=COLORS[source],
            linestyle=STYLES[source][0],
            linewidth=1.3,
        )
    if not shown:
        ax.text(
            0.5,
            0.5,
            f"No estimates with n ≥ {min_trials}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#666666",
        )
    ax.axhline(0, color="#888888", linewidth=0.7)
    if alignment == "relative_step":
        ax.axvline(0, color="#888888", linewidth=0.7)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=9)
    count_ax.set_ylabel("Eligible trials", fontsize=8)
    count_ax.set_xlabel(
        "Completed fixations" if alignment == "step" else "Fixations relative to stop", fontsize=9
    )
    count_ax.set_ylim(bottom=0)
    count_ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    if percentage:
        ax.yaxis.set_major_formatter(PercentFormatter(1))


def save_figure(
    fig,
    metrics: dict,
    dataset: str,
    output_dir: Path,
    filename: str,
    title: str,
    min_trials: int,
    note: str,
) -> None:
    meta = metrics["metadata"].iloc[0]
    handles = [
        Line2D(
            [], [], color=COLORS[source], marker=STYLES[source][1], linestyle="none", label=LABELS[source]
        )
        for source in ("real", "model")
    ]
    fig.suptitle(f"{title} | {dataset}", fontsize=14, y=0.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, frameon=False)
    footer = (
        f"Paired legal trials, {meta['split']} split; beliefs for both sources are model-inferred. "
        f"Pointwise 95% session-bootstrap intervals (≥2 sessions); n ≥ {min_trials}.\n"
        f"{note}\n"
        f"Changing trial cohorts; no padding. Simulation cap: {int(meta['max_fixations'])} fixations "
        f"({int(meta['model_at_cap'])} capped trials in saved histories); stochastic stops need not cross zero log-odds."
    )
    fig.text(0.025, 0.025, footer, fontsize=8, va="bottom", color="#444444")
    path = output_dir / dataset / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_information(metrics: dict, dataset: str, output_dir: Path, min_trials: int) -> None:
    fig, panels = panel_grid(1, 2, (15, 6.5), top=0.80)
    for panel, metric, title, ylabel in zip(
        panels,
        ("information", "information_increment"),
        ("Cumulative node entropy reduction", "Node entropy reduction per fixation"),
        ("Entropy reduction from center", "Entropy reduction per fixation"),
    ):
        draw_trajectory(
            panel,
            metrics["trajectory_summary"],
            [(metric, title, "-")],
            "step",
            title,
            ylabel,
            min_trials,
            percentage=True,
        )
    note = (
        "Entropy differences are divided by 14 log(6); center is the post-center-observation state.\n"
        "The increment at t=0 is undefined. Realized entropy can increase; these are posterior summaries, not observed information intake."
    )
    save_figure(
        fig, metrics, dataset, output_dir, "4.2_belief_dynamics.png", "Belief dynamics", min_trials, note
    )


def plot_stop(metrics: dict, dataset: str, output_dir: Path, min_trials: int) -> None:
    fig, panels = panel_grid(2, 2, (15, 11), top=0.84)
    combinations = (
        ("stop_log_odds", "step", "Absolute STOP log-odds", "Log-odds (stop / continue)"),
        ("stop_log_odds", "relative_step", "Endpoint aligned", "Log-odds (stop / continue)"),
        ("stop_increment", "step", "Belief update per fixation", "Change in STOP log-odds"),
        ("stop_increment", "relative_step", "Endpoint aligned updates", "Change in STOP log-odds"),
    )
    for panel, (metric, alignment, title, ylabel) in zip(panels, combinations):
        draw_trajectory(
            panel,
            metrics["trajectory_summary"],
            [(metric, title, "-")],
            alignment,
            title,
            ylabel,
            min_trials,
        )
    for row in range(2):
        axes = [panel[0] for panel in panels[2 * row : 2 * row + 2]]
        lower, upper = min(axis.get_ylim()[0] for axis in axes), max(axis.get_ylim()[1] for axis in axes)
        for axis in axes:
            axis.set_ylim(lower, upper)
    for column, alignment in enumerate(("step", "relative_step")):
        summary = metrics["trajectory_summary"]
        eligible = summary.loc[
            (summary.alignment == alignment)
            & (summary.metric == "stop_log_odds")
            & (summary.n_trials >= min_trials),
            "position",
        ]
        if len(eligible):
            for panel in panels[column::2]:
                panel[1].set_xlim(eligible.min() - 0.3, eligible.max() + 0.3)
    note = (
        "STOP depends only on node beliefs; there is no time input or separate time contribution.\n"
        "Top zero corresponds to p(STOP)=0.5 for an individual state; bottom zero is no update effect. "
        "The increment at the center is undefined. Endpoint alignment is retrospective."
    )
    save_figure(
        fig, metrics, dataset, output_dir, "4.4_stop_evidence.png", "Belief-driven STOP", min_trials, note
    )


def plot_stop_diagnostics(metrics: dict, dataset: str, output_dir: Path, min_trials: int) -> None:
    """Compare terminal and continuing trials at the same fixation count."""
    fig, panels = panel_grid(1, 3, (18, 6.5), top=0.80)
    summary = metrics["stop_diagnostics"]
    belief_label = "Belief-network STOP log-odds"
    groups = (("stop", "Stop", "-", "o"), ("continue", "Continue", "--", "s"))
    for source, (ax, count_ax) in zip(("real", "model"), panels[:2]):
        part = summary.loc[summary.source == source].sort_values("step")
        steps = part.step.to_numpy()
        for group, label, style, marker in groups:
            count = part[f"n_{group}"].to_numpy()
            valid = count >= min_trials
            ax.plot(
                steps,
                np.where(valid, part[f"{group}_mean"], np.nan),
                color=COLORS[source],
                linestyle=style,
                marker=marker,
                markersize=3.5,
                linewidth=1.8,
                label=label,
            )
            ax.fill_between(
                steps,
                np.where(valid, part[f"{group}_lower"], np.nan),
                np.where(valid, part[f"{group}_upper"], np.nan),
                color=COLORS[source],
                alpha=0.10,
            )
            count_ax.plot(
                steps,
                count,
                color=COLORS[source],
                linestyle=style,
                marker=marker,
                markersize=2.5,
                linewidth=1.2,
            )
        ax.axhline(0, color="#888888", linewidth=0.7)
        ax.set(title=LABELS[source], ylabel=belief_label)
        ax.legend(frameon=False, fontsize=9)
        count_ax.set(xlabel="Completed fixations", ylabel="Group n", ylim=(0, None))
        count_ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    limits = (
        min(panel[0].get_ylim()[0] for panel in panels[:2]),
        max(panel[0].get_ylim()[1] for panel in panels[:2]),
    )
    for ax, _ in panels[:2]:
        ax.set_ylim(*limits)

    ax, count_ax = panels[2]
    for source in ("real", "model"):
        part = summary.loc[summary.source == source].sort_values("step")
        steps = part.step.to_numpy()
        count = np.minimum(part.n_stop, part.n_continue).to_numpy()
        valid = count >= min_trials
        style, marker = STYLES[source]
        ax.plot(
            steps,
            np.where(valid, part.auc, np.nan),
            color=COLORS[source],
            linestyle=style,
            marker=marker,
            markersize=3.5,
            linewidth=1.8,
        )
        ax.fill_between(
            steps,
            np.where(valid, part.auc_lower, np.nan),
            np.where(valid, part.auc_upper, np.nan),
            color=COLORS[source],
            alpha=0.10,
        )
        count_ax.plot(
            steps,
            count,
            color=COLORS[source],
            linestyle=style,
            marker=marker,
            markersize=2.5,
            linewidth=1.2,
        )
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set(title="Within-step discrimination", ylabel="STOP AUC", ylim=(0, 1))
    count_ax.set(xlabel="Completed fixations", ylabel="Smaller group n", ylim=(0, None))
    count_ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    for _, count_ax in panels:
        count_ax.set_xlim(-0.5, summary.step.max() + 0.5)
    note = (
        "At each step: STOP = terminal states; CONTINUE = nonterminal states. States at the cap are excluded for both histories.\n"
        "AUC uses the belief contribution within each step (chance = 0.5), not classification accuracy; both groups require n >= "
        f"{min_trials}. Shading shows session-bootstrap intervals, not trial variability."
    )
    save_figure(
        fig,
        metrics,
        dataset,
        output_dir,
        "4.5_conditional_stop_diagnostics.png",
        "Conditional STOP diagnostics",
        min_trials,
        note,
    )


def plot_stop_trials(metrics: dict, dataset: str, output_dir: Path, seed: int = 1234) -> None:
    """Sample paired trials by real sequence length, without inspecting STOP scores."""
    rows = metrics["trajectories"]
    keys = ["session_id", "trial_uid"]
    initial = rows.loc[rows.step == 0]
    real = initial.loc[initial.source == "real", keys + ["length"]]
    simulated = initial.loc[initial.source == "model", keys]
    paired = real.merge(simulated, on=keys).sort_values(["length", *keys])
    rng = np.random.default_rng(seed)
    selected = []
    for group in np.array_split(np.arange(len(paired)), 3):
        selected.extend(sorted(rng.choice(group, size=min(2, len(group)), replace=False)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    for ax, index in zip(axes.flat, selected):
        trial = paired.iloc[index]
        part = rows.loc[(rows.session_id == trial.session_id) & (rows.trial_uid == trial.trial_uid)]
        lengths = {}
        for source in ("real", "model"):
            trajectory = part.loc[part.source == source].sort_values("step")
            style, marker = STYLES[source]
            ax.plot(
                trajectory.step,
                trajectory.stop_log_odds,
                color=COLORS[source],
                linestyle=style,
                marker=marker,
                markersize=3,
                linewidth=1.7,
            )
            terminal = trajectory.iloc[-1]
            ax.plot(
                terminal.step,
                terminal.stop_log_odds,
                color=COLORS[source],
                marker=marker,
                markersize=8,
                linestyle="none",
            )
            lengths[source] = int(terminal.step)
        ax.axhline(0, color="#888888", linestyle=":", linewidth=1)
        ax.set_title(
            f"Session {trial.session_id} | Trial {trial.trial_uid}\n"
            f"Real T={lengths['real']}; simulated T={lengths['model']}",
            fontsize=10,
        )
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(axis="y", alpha=0.15)
    for ax in list(axes.flat)[len(selected) :]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Completed fixations")
    for ax in axes[:, 0]:
        ax.set_ylabel("STOP log-odds (stop / continue)")
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[source],
            linestyle=STYLES[source][0],
            marker=STYLES[source][1],
            label=LABELS[source],
        )
        for source in ("real", "model")
    ]
    fig.suptitle(f"Single-trial STOP trajectories | {dataset}", fontsize=14, y=0.98)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.subplots_adjust(top=0.82, bottom=0.17, hspace=0.38, wspace=0.12)
    note = (
        f"Two trials sampled per real-length tertile, seed={seed}; selection does not use STOP scores. "
        "Both histories replay the same task through the fitted model.\n"
        "t=0 is after center observation; enlarged markers indicate saved endpoints "
        "(a simulation endpoint at the cap may be forced).\n"
        "Zero marks p(STOP)=0.5. Actual and stochastic stops need not cross zero. "
        "These are belief-driven scores, not a separate DDM accumulator."
    )
    fig.text(0.025, 0.035, note, fontsize=9, va="bottom", color="#444444")
    path = output_dir / dataset / "4.6_single_trial_stop_evidence.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_dataset(
    metrics: dict, dataset: str, output_dir: Path, min_trials: int = 20, example_seed: int = 1234
) -> None:
    for plot in (plot_information, plot_stop, plot_stop_diagnostics):
        plot(metrics, dataset, output_dir, min_trials)
    plot_stop_trials(metrics, dataset, output_dir, example_seed)


def plot_stop_summary(
    metrics_dir: Path, output_dir: Path, min_trials: int = 20, xixi_reference: str = "Xixi5_dedup"
) -> None:
    """Compare combined, real and simulated trajectories across three batches."""
    groups = ("Xixi BHV", "Yaya MVB", "Yaya BHV")
    fig, axes = plt.subplots(3, 3, figsize=(18, 13), sharex=True, sharey=True)
    last_step = 0
    for column, group in enumerate(groups):
        subject, batch = GROUPS[group]
        for condition in CONDITIONS:
            path = (
                metrics_dir
                / dataset_name(group, condition, xixi_reference)
                / "model_based"
                / "trajectory_summary.csv"
            )
            if not path.exists():
                continue
            summary = pd.read_csv(path)
            summary = summary.loc[(summary.alignment == "step") & (summary.metric == "stop_log_odds")]
            color = OBSERVATION_STYLES[condition][0]
            for source in ("real", "model"):
                part = summary.loc[summary.source == source].sort_values("position")
                valid = part.n_trials >= min_trials
                if valid.any():
                    last_step = max(last_step, int(part.loc[valid, "position"].max()))
                style, marker = STYLES[source]
                source_row = 1 if source == "real" else 2
                for row in (0, source_row):
                    axes[row, column].plot(
                        part.position,
                        np.where(valid, part["mean"], np.nan),
                        color=color,
                        linestyle=style,
                        marker=marker,
                        markersize=3.5,
                        linewidth=1.8,
                    )
        axes[0, column].set_title("Xixi" if subject == "Xixi" else f"Yaya {batch.upper()}", fontsize=12)
        axes[-1, column].set_xlabel("Completed fixations")
        for axis in axes[:, column]:
            axis.axhline(0, color="#888888", linestyle=":", linewidth=1)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.15)
    for row, label in enumerate(("Combined", "Real history", "Simulated history")):
        axes[row, 0].set_ylabel(f"{label}\nMean STOP log-odds (stop / continue)")
    axes[0, 0].set_xlim(-0.3, last_step + 0.3)
    conditions = [
        Line2D(
            [],
            [],
            color=OBSERVATION_STYLES[condition][0],
            linewidth=2,
            label="Reference" if condition == "pooled" else f"c={condition}",
        )
        for condition in CONDITIONS
    ]
    sources = [
        Line2D(
            [],
            [],
            color="#555555",
            linestyle=STYLES[source][0],
            marker=STYLES[source][1],
            label=LABELS[source],
        )
        for source in ("real", "model")
    ]
    fig.suptitle("Mean STOP evidence", fontsize=15, y=0.98)
    fig.legend(handles=conditions, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=5, frameon=False)
    fig.legend(handles=sources, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=2, frameon=False)
    note = (
        "All paired legal trials; both histories use model-inferred beliefs. "
        f"Mean of individual log-odds, not logit of mean probability; n >= {min_trials}; intervals omitted.\n"
        "t=0 is after center observation. Each step includes only trials reaching that state; "
        "the trial cohort changes with fixation count.\n"
        f"Reference: {xixi_reference.removesuffix('_dedup')} for Xixi; the same Yaya20 for both Yaya batches. "
        "Reference is not assigned a mask contrast. These scores are not a separate DDM accumulator."
    )
    fig.text(0.025, 0.025, note, fontsize=8, va="bottom", color="#444444")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.12, wspace=0.12, hspace=0.16)
    path = output_dir / "summary" / "4.1_mean_stop_evidence.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--metrics-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--min-trials", type=int, default=20)
    parser.add_argument("--example-seed", type=int, default=1234)
    parser.add_argument("--xixi-reference", choices=("Xixi5_dedup", "Xixi15_dedup"), default="Xixi5_dedup")
    args = parser.parse_args(argv)
    metrics_dir = args.metrics_dir or BASELINE_DIR
    output_dir = args.output_dir or BASELINE_FIGURES
    datasets = args.datasets or sorted(
        path.parent.parent.name for path in metrics_dir.glob("*/model_based/mechanism_metrics.joblib")
    )
    for dataset in dict.fromkeys(datasets):
        print(f"plot {dataset}", flush=True)
        metrics = joblib.load(metrics_dir / dataset / "model_based" / "mechanism_metrics.joblib")
        plot_dataset(metrics, dataset, output_dir, args.min_trials, args.example_seed)
    plot_stop_summary(metrics_dir, output_dir, args.min_trials, args.xixi_reference)
    print(output_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
