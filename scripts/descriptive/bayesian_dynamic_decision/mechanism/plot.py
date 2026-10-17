#!/usr/bin/env python
"""Plot selected model-based mechanisms on paired real and simulated histories."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.common import RESULT_DIR
from scripts.descriptive.bayesian_dynamic_decision.mechanism.plot_observable import COLORS, STYLES, panel_grid


LABELS = {"real": "Real history", "model": "Simulated history"}
STOP_COMPONENTS = [("stop_log_odds", "Total", "-"),
                   ("stop_time", "Time baseline", "--"),
                   ("stop_belief", "Belief contribution", ":")]


def draw_trajectory(panel, summary: pd.DataFrame, metrics: list[tuple[str, str, str]],
                    alignment: str, title: str, ylabel: str, min_trials: int,
                    percentage: bool = False) -> None:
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
            ax.fill_between(part.position, np.where(interval, part.lower, np.nan),
                            np.where(interval, part.upper, np.nan), color=COLORS[source], alpha=.10)
        counts = data.loc[(data.source == source) & (data.metric == metrics[0][0])].sort_values("position")
        count_ax.plot(counts.position, counts.n_trials, color=COLORS[source],
                      linestyle=STYLES[source][0], linewidth=1.3)
    if not shown:
        ax.text(.5, .5, f"No estimates with n ≥ {min_trials}", transform=ax.transAxes,
                ha="center", va="center", color="#666666")
    ax.axhline(0, color="#888888", linewidth=.7)
    if alignment == "relative_step":
        ax.axvline(0, color="#888888", linewidth=.7)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=9)
    count_ax.set_ylabel("Eligible trials", fontsize=8)
    count_ax.set_xlabel("Completed fixations" if alignment == "step" else "Fixations relative to stop", fontsize=9)
    count_ax.set_ylim(bottom=0)
    count_ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    if percentage:
        ax.yaxis.set_major_formatter(PercentFormatter(1))


def save_figure(fig, metrics: dict, dataset: str, output_dir: Path,
                filename: str, title: str, min_trials: int, note: str) -> None:
    meta = metrics["metadata"].iloc[0]
    handles = [Line2D([], [], color=COLORS[source], marker=STYLES[source][1],
                      linestyle="none", label=LABELS[source]) for source in ("real", "model")]
    fig.suptitle(f"{title} | {dataset}", fontsize=14, y=.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .955), ncol=2, frameon=False)
    footer = (f"Paired legal trials, {meta['split']} split; beliefs for both sources are model-inferred. "
              f"Pointwise 95% session-bootstrap intervals (≥2 sessions); n ≥ {min_trials}.\n"
              f"{note}\n"
              f"Changing trial cohorts; no padding. Simulation cap: {int(meta['max_fixations'])} fixations "
              f"({int(meta['model_at_cap'])} capped endpoints included); stochastic stops need not cross zero log-odds.")
    fig.text(.025, .025, footer, fontsize=8, va="bottom", color="#444444")
    path = output_dir / dataset / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_information(metrics: dict, dataset: str, output_dir: Path, min_trials: int) -> None:
    fig, panels = panel_grid(1, 2, (15, 6.5), top=.80)
    for panel, metric, title, ylabel in zip(
            panels, ("information", "information_increment"),
            ("Cumulative node entropy reduction", "Node entropy reduction per fixation"),
            ("Entropy reduction from center", "Entropy reduction per fixation")):
        draw_trajectory(panel, metrics["trajectory_summary"], [(metric, title, "-")],
                        "step", title, ylabel, min_trials, percentage=True)
    note = ("Entropy differences are divided by 14 log(6); center is the post-center-observation state.\n"
            "The increment at t=0 is undefined. Realized entropy can increase; these are posterior summaries, not observed information intake.")
    save_figure(fig, metrics, dataset, output_dir, "1_belief_dynamics.png", "Belief dynamics", min_trials, note)


def plot_choice(metrics: dict, dataset: str, output_dir: Path, min_trials: int) -> None:
    fig, panels = panel_grid(1, 2, (15, 6.5), top=.80)
    for panel, alignment, title in zip(panels, ("step", "relative_step"), ("Fixation aligned", "Stop aligned")):
        draw_trajectory(panel, metrics["trajectory_summary"], [("chosen_evidence", "Chosen path", "-")],
                        alignment, title, "Expected reward advantage", min_trials)
    limits = (min(panel[0].get_ylim()[0] for panel in panels),
              max(panel[0].get_ylim()[1] for panel in panels))
    for ax, _ in panels:
        ax.set_ylim(*limits)
    note = ("Final chosen path posterior mean reward minus the largest alternative-path posterior mean reward.\n"
            "Final choice is used only for retrospective alignment. This quantity is neither the fitted choice logit nor a DDM accumulator.")
    save_figure(fig, metrics, dataset, output_dir, "2_relative_path_value.png", "Relative path value", min_trials, note)


def plot_stop(metrics: dict, dataset: str, output_dir: Path, min_trials: int) -> None:
    fig, panels = panel_grid(1, 2, (15, 6.5), top=.80)
    for panel, alignment, title in zip(panels, ("step", "relative_step"), ("Fixation aligned", "Stop aligned")):
        draw_trajectory(panel, metrics["trajectory_summary"], STOP_COMPONENTS,
                        alignment, title, "Log-odds (stop / continue)", min_trials)
    limits = (min(panel[0].get_ylim()[0] for panel in panels),
              max(panel[0].get_ylim()[1] for panel in panels))
    for ax, _ in panels:
        ax.set_ylim(*limits)
    handles = [Line2D([], [], color="#555555", linestyle=style, label=label)
               for _, label, style in STOP_COMPONENTS]
    panels[0][0].legend(handles=handles, frameon=False, fontsize=9)
    note = ("Total STOP log-odds = time baseline + belief contribution; the decomposition is exact.\n"
            "At a fixed step the baseline is identical by definition; its agreement is not independent evidence of behavioral validity.")
    save_figure(fig, metrics, dataset, output_dir, "3_stop_decomposition.png", "Stop decomposition", min_trials, note)


def plot_dataset(metrics: dict, dataset: str, output_dir: Path, min_trials: int = 20) -> None:
    for plot in (plot_information, plot_choice, plot_stop):
        plot(metrics, dataset, output_dir, min_trials)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--metrics-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--min-trials", type=int, default=20)
    args = parser.parse_args(argv)
    base = RESULT_DIR / "mechanism_comparison" / "model_based" / "all"
    metrics_dir = args.metrics_dir or base / "data"
    output_dir = args.output_dir or base / "figs"
    datasets = args.datasets or sorted(path.parent.name for path in metrics_dir.glob("*/mechanism_metrics.joblib"))
    for dataset in dict.fromkeys(datasets):
        print(f"plot {dataset}", flush=True)
        metrics = joblib.load(metrics_dir / dataset / "mechanism_metrics.joblib")
        plot_dataset(metrics, dataset, output_dir, args.min_trials)
    print(output_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
