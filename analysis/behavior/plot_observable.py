#!/usr/bin/env python
"""Plot paired task-and-behavior statistics without reconstructing beliefs."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import SubFigure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from analysis.behavior.observable import FULL_ATTENTION_BINS
from uncertainty.paths import BASELINE_DIR, BASELINE_FIGURES

COLORS = {"real": "#222222", "model": "#1f77b4"}
LABELS = {"real": "Real", "model": "Simulated"}
STYLES = {"real": ("-", "o"), "model": ("--", "s")}
REWARD_BINS = ["low1-2", "mid3-4", "high5-6"]
PATH_REWARD_BINS = ["low3-7", "mid8-10", "high11-18"]
GAP_BINS = ["0 (tie)", "1", "2", "3+"]


def panel_grid(rows: int, columns: int, size: tuple[float, float], top: float = 0.87, figure=None):
    """One estimate axis and one contributing-count axis per panel."""
    fig = figure if figure is not None else plt.figure(figsize=size)
    margins = (
        {} if figure is not None else dict(left=0.07, right=0.98, bottom=max(0.14, 1.32 / size[1]), top=top)
    )
    outer = fig.add_gridspec(rows, columns, hspace=0.53, wspace=0.30, **margins)
    panels = []
    for cell in outer:
        inner = cell.subgridspec(2, 1, height_ratios=[3.7, 1.1], hspace=0.07)
        ax = fig.add_subplot(inner[0])
        count_ax = fig.add_subplot(inner[1], sharex=ax)
        ax.tick_params(labelbottom=False)
        for axis in (ax, count_ax):
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.18)
        count_ax.set_ylabel("Eligible n", fontsize=8)
        count_ax.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
        count_ax.tick_params(labelsize=8)
        panels.append((ax, count_ax))
    return fig, panels


def select_curve(curves: pd.DataFrame, analysis: str, metric: str, series: str = "all") -> pd.DataFrame:
    return curves.loc[(curves.analysis == analysis) & (curves.metric == metric) & (curves.series == series)]


def draw_curve(
    panel,
    data: pd.DataFrame,
    title: str,
    ylabel: str,
    xlabel: str,
    min_count: int,
    order: list[str | int] | None = None,
    labels: list[str] | None = None,
    probability: bool = False,
) -> None:
    ax, count_ax = panel
    shown = 0
    available_n = 0
    for source in ("real", "model"):
        part = data.loc[data.source == source].copy()
        if order is None:
            part["position"] = pd.to_numeric(part.x)
            part = part.sort_values("position")
        else:
            part = part.set_index("x").reindex(order).reset_index()
            part["position"] = np.arange(len(order))
        x = part.position.to_numpy(dtype=float)
        n = part.n.to_numpy(dtype=float)
        available_n += int(np.nansum(n))
        valid = (n >= min_count) & np.isfinite(part["mean"].to_numpy(dtype=float))
        mean = np.where(valid, part["mean"], np.nan).astype(float)
        lower = np.where(valid & (part.n_sessions >= 2), part.lower, np.nan).astype(float)
        upper = np.where(valid & (part.n_sessions >= 2), part.upper, np.nan).astype(float)
        style, marker = STYLES[source]
        ax.plot(x, mean, linestyle=style, marker=marker, markersize=4, linewidth=1.8, color=COLORS[source])
        ax.fill_between(x, lower, upper, color=COLORS[source], alpha=0.12)
        count_ax.plot(
            x, n, linestyle=style, marker=marker, markersize=2.5, linewidth=1.2, color=COLORS[source]
        )
        shown += int(valid.sum())
    if shown == 0:
        message = "No shared support" if available_n == 0 else f"No estimates with n ≥ {min_count}"
        ax.text(
            0.5,
            0.5,
            message,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color="#666666",
        )
    strata = int(data.strata.max()) if len(data) else 0
    if strata:
        ax.text(
            0.98,
            1.025,
            f"Shared strata: {strata}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#666666",
        )
    ax.set_title(title, fontsize=11, pad=22 if strata else 8)
    ax.set_ylabel(ylabel, fontsize=9)
    count_ax.set_xlabel(xlabel, fontsize=9)
    count_ax.set_ylim(bottom=0)
    if order is not None:
        count_ax.set_xticks(np.arange(len(order)), labels or order)
        count_ax.set_xlim(-0.25, len(order) - 0.75)
    else:
        count_ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    if probability:
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    else:
        ax.set_ylim(bottom=0)


def save_figure(
    fig, metrics: dict, dataset: str, output_dir: Path, filename: str, title: str, min_count: int, note: str
) -> None:
    meta = metrics["metadata"].iloc[0]
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[source],
            linestyle=STYLES[source][0],
            marker=STYLES[source][1],
            markersize=4,
            label=LABELS[source],
        )
        for source in ("real", "model")
    ]
    fig.suptitle(f"{title} | {dataset}", fontsize=14, y=0.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, frameon=False)
    footer = (
        f"Paired legal trials, {meta['split']} split; pointwise 95% session-bootstrap intervals (≥2 sessions); estimates require n ≥ {min_count}.\n"
        f"{note}\n"
        "Stimulus rewards and recorded fixations only; no inferred beliefs. Missing support is left blank."
    )
    if isinstance(fig, SubFigure):
        # One compact method note per block; a shared legend belongs to the outer figure.
        fig.legends[-1].remove()
        fig.supxlabel(footer, fontsize=7)
        return
    fig.text(0.03, 0.025, footer, fontsize=8.5, color="#444444", va="bottom")
    path = output_dir / dataset / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_stop(metrics: dict, dataset: str, output_dir: Path, min_count: int, *, figure=None) -> None:
    curves = metrics["curves"]
    fig, panels = panel_grid(1, 2, (14, 6.2), top=0.80, figure=figure)
    distribution = select_curve(curves, "fixation_count", "probability")
    draw_curve(
        panels[0],
        distribution,
        "Fixation count distribution",
        "Trial proportion",
        "Fixation count",
        min_count,
        probability=True,
    )
    peak = distribution.loc[distribution.n >= min_count, ["mean", "upper"]].max().max()
    if pd.notna(peak):
        panels[0][0].set_ylim(0, min(1.0, max(0.1, 1.15 * peak)))
    draw_curve(
        panels[1],
        select_curve(curves, "complete_hazard", "stop"),
        "Best fully fixated path reward",
        "Matched stop probability",
        "True path reward",
        min_count,
        order=PATH_REWARD_BINS,
        labels=["3–7", "8–10", "11–18"],
        probability=True,
    )
    meta = metrics["metadata"].iloc[0]
    cap = int(meta["max_fixations"])
    note = (
        "Length probabilities use all paired trials; n is the denominator, not the frequency in each bin.\n"
        f"Simulation cap: {cap} fixations ({int(meta['model_at_cap'])} capped endpoints); saved lengths are shown without tail pooling.\n"
        f"Reward-conditioned STOP uses t < {cap}, matching exact step, completed-path count and last node; only states with a fully fixated path enter."
    )
    save_figure(fig, metrics, dataset, output_dir, "3.1_stopping.png", "Stopping", min_count, note)


def plot_search(metrics: dict, dataset: str, output_dir: Path, min_count: int, *, figure=None) -> None:
    fig, panels = panel_grid(1, 5, (21, 6.2), top=0.79, figure=figure)
    definitions = [("descend", depth, f"Descend · depth {depth}") for depth in (1, 2)]
    definitions += [("switch_side", depth, f"Switch branch · depth {depth}") for depth in (1, 2, 3)]
    for panel, (metric, depth, title) in zip(panels, definitions):
        draw_curve(
            panel,
            select_curve(metrics["curves"], "reward_search", metric, f"depth{depth}"),
            title,
            "Matched probability",
            "True last-node reward",
            min_count,
            order=REWARD_BINS,
            labels=["1–2", "3–4", "5–6"],
            probability=True,
        )
    cap = int(metrics["metadata"].iloc[0]["max_fixations"])
    note = (
        "Continue states only; exact fixation step, last node and first-visit status are matched across both sources and reward groups.\n"
        f"Descend means any strict descendant; switch means the opposite root branch. Only t < {cap}; no descend panel for leaves."
    )
    save_figure(
        fig,
        metrics,
        dataset,
        output_dir,
        "3.2_reward_guided_search.png",
        "Reward-guided search",
        min_count,
        note,
    )


def plot_choice(metrics: dict, dataset: str, output_dir: Path, min_count: int, *, figure=None) -> None:
    fig, panels = panel_grid(1, 2, (16, 6.6), top=0.81, figure=figure)
    draw_curve(
        panels[0],
        select_curve(metrics["curves"], "difficulty", "optimal"),
        "Optimal choice by task difficulty",
        "Optimal-choice probability",
        "Best − second-best true path reward",
        min_count,
        order=GAP_BINS,
        labels=["0 (tie)", "1", "2", "≥3"],
        probability=True,
    )
    labels = [str(value).replace("-", "−") for value in FULL_ATTENTION_BINS]
    labels[0], labels[-1] = "≤" + labels[0], "≥" + labels[-1]
    draw_curve(
        panels[1],
        select_curve(metrics["curves"], "gaze_choice", "choose_left", "full"),
        "Full-sequence gaze and choice",
        "Matched probability of choosing left",
        "Fixation count: left − right branch",
        min_count,
        order=list(FULL_ATTENTION_BINS),
        labels=labels,
        probability=True,
    )
    note = (
        "Optimal choice includes all tied maxima and all paired trials. Gaze–choice matches the exact left-minus-right best true path reward.\n"
        "Gaze bins: integer differences −8 to 8, pooling tails; bins with <20 raw trials in either source do not enter matching.\n"
        "Matching is recomputed per bootstrap draw; n counts trials in shared support. Full-sequence associations may include choice preparation."
    )
    save_figure(fig, metrics, dataset, output_dir, "3.3_choice.png", "Final choice", min_count, note)


def plot_dataset(metrics: dict, dataset: str, output_dir: Path, min_count: int = 20) -> None:
    for plot in (plot_stop, plot_search, plot_choice):
        plot(metrics, dataset, output_dir, min_count)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Data directory containing <dataset>/observable/observable_metrics.joblib.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--min-count", type=int, default=20)
    args = parser.parse_args(argv)
    input_dir = args.input_dir or BASELINE_DIR
    output_dir = args.output_dir or BASELINE_FIGURES
    datasets = args.datasets or sorted(
        path.parent.parent.name for path in input_dir.glob("*/observable/observable_metrics.joblib")
    )
    for dataset in dict.fromkeys(datasets):
        print(f"plot {dataset}", flush=True)
        metrics = joblib.load(input_dir / dataset / "observable" / "observable_metrics.joblib")
        plot_dataset(metrics, dataset, output_dir, args.min_count)
    print(output_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
