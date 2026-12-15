#!/usr/bin/env python
"""Figure 3: conditional predictions of the non-DDM baseline and joint F8-8 agents."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

from paper.figure1.analyze import CONDITIONS, GROUPS
from paper.figure1.plot import axes_in, heading, set_style
from paper.figures2_6.common import DATA, FIGURES
from paper.figures2_6.plot_common import clean, error, grid, save
from paper.style import (
    COLORS,
    INK,
    LABELS,
    MODEL_LINES,
    MODEL_NAMES,
    MONKEY_MARKERS,
    PAPER_MODELS,
    condition_handles,
    legend,
    model_handles,
    monkey_handles,
    monkey_label,
)

OUT = FIGURES / "figure3"
MODELS = PAPER_MODELS
LINE_STYLES = MODEL_LINES


def architecture(fig, rect, data):
    ax = axes_in(fig, rect, [0, 0, 1, 1])
    ax.axis("off")

    def box(x, y, w, h, text, color="#F4F4F4", size=6):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.012", ec="#777777", fc=color, lw=0.6)
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)

    def arrow(start, end):
        ax.annotate(
            "",
            end,
            start,
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=0.65, mutation_scale=6),
        )

    box(
        0.16, 0.72, 0.68, 0.23, "Observation → Bayesian belief (14 × 6)\n14 means + 14 normalized entropies"
    )
    box(
        0.03,
        0.33,
        0.40,
        0.23,
        "28 node + 15 location features\nFixation: 43 → 14 linear",
        "#F0F5F9",
        size=5.7,
    )
    box(
        0.56,
        0.33,
        0.42,
        0.23,
        "Path scores from 28 features\n28 → 8(tanh) → 8(tanh) → 8",
        "#F0F5F9",
        size=5.7,
    )
    arrow((0.23, 0.71), (0.23, 0.58))
    arrow((0.77, 0.71), (0.77, 0.58))
    ax.text(0.22, 0.20, "Continue → fixation", ha="center", va="center", fontsize=5.7)
    ax.annotate(
        "",
        (0.15, 0.83),
        (0.03, 0.45),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=0.6, mutation_scale=6, connectionstyle="arc3,rad=-.45"),
    )
    arrow((0.77, 0.32), (0.77, 0.25))
    ax.text(
        0.77,
        0.18,
        r"$v_t=s_t-\rho s_{t-1}$" + "\n" + r"$dE_p=v_{t,p}\,du+dW_p$",
        ha="center",
        va="center",
        fontsize=6,
    )
    ax.text(0.77, 0.045, r"First passage → STOP + choice", ha="center", fontsize=5.6)
    ax.text(0.01, -0.09, r"$b^-_t=r b_{t-1}+(1-r)b_{\rm prior}$", fontsize=5.8)


def sharing(fig, rect, data):
    ax = axes_in(fig, rect, [0.35, 0.34, 0.64, 0.60])
    values = np.zeros((5, 5))
    values[-1] = np.arange(1, 6)
    ax.imshow(
        values,
        cmap=ListedColormap(["#DCE7F0", *[COLORS[c] for c in CONDITIONS]]),
        vmin=0,
        vmax=5,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_xticks(range(5), ["No\nmask", *LABELS[1:]], fontsize=5.1)
    ax.set_yticks(
        range(5), ["q near, a far", "Fixation network", "Score network", "B, ρ, r", "γ"], fontsize=5.5
    )
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    for y in range(4):
        ax.text(2, y, "shared", ha="center", va="center", fontsize=5.8)
    for x in range(5):
        ax.text(x, 4, f"γ{x + 1}", ha="center", va="center", fontsize=5.2, color="white")


def condition_axis(ax, data, monkey, metric, *, percent=True, chance=None):
    view = data.loc[(data.monkey == monkey) & (data.metric == metric)]
    for i, model in enumerate(MODELS):
        part = view.loc[view.model == model]
        part = part.set_index("condition").loc[list(CONDITIONS)]
        x = np.arange(5) + (i - 0.5) * 0.13
        ax.plot(x, part["mean"], color="#555555", ls=LINE_STYLES[model], lw=0.75)
        for position, (condition, row) in zip(x, part.iterrows()):
            error(ax, position, row, COLORS[condition], MONKEY_MARKERS[monkey])
            if model == "forgetting":
                ax.lines[-1].set_markerfacecolor("white")
    ax.set_xlim(-0.42, 4.42)
    ax.set_xticks(range(5), LABELS, rotation=30, ha="right", fontsize=5.8)
    ax.set_xlabel("Contrast", labelpad=2)
    if percent:
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
    else:
        ax.set_ylim(0, max(3.4, data.loc[data.metric == metric, "upper"].max() * 1.08))
    clean(ax, percent)
    if percent:
        ax.set_yticks([0, 0.5, 1])
    if chance is not None:
        ax.axhline(chance, ls=":", color="#999999", lw=0.6)


def fixation(fig, rect, data):
    steps = pd.read_csv(DATA / "figure3/fixation_steps.csv")
    axes = grid(fig, rect, 1, 2, left=0.10, right=0.01, gap_x=0.17, bottom=0.22, top=0.055)
    for ax, monkey in zip(axes[0], GROUPS):
        for condition in CONDITIONS:
            for model in MODELS:
                part = steps.loc[
                    steps.monkey.eq(monkey)
                    & steps.condition.eq(condition)
                    & steps.model.eq(model)
                    & steps.n.ge(20)
                ].sort_values("step")
                ax.fill_between(
                    part.step, part.lower, part.upper, color=COLORS[condition], alpha=0.055, lw=0
                )
                ax.plot(
                    part.step,
                    part["mean"],
                    color=COLORS[condition],
                    ls=LINE_STYLES[model],
                    marker=MONKEY_MARKERS[monkey],
                    ms=1.8,
                    lw=0.75,
                    mfc="white" if model == "forgetting" else COLORS[condition],
                    mew=0.5,
                )
        ax.axhline(1 / 14, color="#999999", lw=0.5, ls=":")
        monkey_label(ax, monkey)
        ax.set_xlabel("Fixation", fontsize=5.7, labelpad=1.5)
        ax.set_ylabel("Fixation accuracy", fontsize=5.7, labelpad=2)
        ax.set_xticks([1, 5, 10])
        ax.set_xlim(0.7, 10.3)
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_yticks([0, 0.5, 1])
    legend(axes[0, 0], condition_handles(), loc="lower left", ncol=2, fontsize=4.0)
    legend(axes[0, 1], model_handles(), loc="lower left", fontsize=4.4)


def combined_accuracy(fig, rect, data, metric, *, chance=None):
    """Both models and monkeys share one condition axis."""
    ax = grid(fig, rect, 1, 1, left=0.23, right=0.01, bottom=0.24, top=0.055)[0, 0]
    for j, monkey in enumerate(GROUPS):
        for i, model in enumerate(MODELS):
            part = (
                data.loc[data.monkey.eq(monkey) & data.model.eq(model) & data.metric.eq(metric)]
                .set_index("condition")
                .loc[list(CONDITIONS)]
            )
            x = np.arange(5) + (j - 0.5) * 0.20 + (i - 0.5) * 0.08
            ax.plot(x, part["mean"], color="#555555", ls=LINE_STYLES[model], lw=0.7)
            for position, (condition, point) in zip(x, part.iterrows()):
                color = COLORS[condition]
                ax.vlines(position, point.lower, point.upper, color=color, lw=0.5)
                ax.plot(
                    position,
                    point["mean"],
                    marker=MONKEY_MARKERS[monkey],
                    ms=2.7,
                    mew=0.65,
                    color=color,
                    mfc="white" if model == "forgetting" else color,
                )
    if chance is not None:
        ax.axhline(chance, color="#999999", lw=0.5, ls=":")
    ax.set_xlim(-0.4, 4.4)
    ax.set_xticks(range(5), ["No\nmask", *LABELS[1:]], rotation=45, ha="right", fontsize=5.1)
    ax.set_xlabel("Contrast", fontsize=5.7, labelpad=1.5)
    ax.set_ylabel("STOP accuracy" if metric == "stop_top1" else "Choice accuracy", fontsize=5.7, labelpad=2)
    ax.set_ylim(0, 1)
    clean(ax, True)
    ax.set_yticks([0, 0.5, 1])
    legend(ax, monkey_handles() + model_handles(), loc="lower left", fontsize=4.0)


def stopping(fig, rect, data):
    combined_accuracy(fig, rect, data, "stop_top1")


def choice(fig, rect, data):
    combined_accuracy(fig, rect, data, "choice_top1", chance=1 / 8)


def fixation_gain(fig, rect, data):
    gains = pd.read_csv(DATA / "figure3/fixation_gain.csv")
    gains = gains.loc[gains.model.isin(MODELS)]
    displayed = gains.loc[gains.n >= 20]
    lower = min(0.0, displayed.lower.min() * 100)
    upper = max(0.0, displayed.upper.max() * 100)
    padding = max(2.0, (upper - lower) * 0.08)
    axes = grid(fig, rect, 2, 1, left=0.16, right=0.02, bottom=0.09, top=0.035, gap_y=0.20)
    for ax, monkey in zip(axes[:, 0], GROUPS):
        for condition in CONDITIONS:
            for model in MODELS:
                part = gains.loc[
                    gains.monkey.eq(monkey) & gains.condition.eq(condition) & gains.model.eq(model)
                ].sort_values("step")
                keep = part.n >= 20
                ax.fill_between(
                    part.step,
                    (part.lower * 100).where(keep),
                    (part.upper * 100).where(keep),
                    color=COLORS[condition],
                    alpha=0.055,
                    lw=0,
                )
                ax.plot(
                    part.step,
                    (part["mean"] * 100).where(keep),
                    color=COLORS[condition],
                    ls=LINE_STYLES[model],
                    marker=MONKEY_MARKERS[monkey],
                    ms=1.8,
                    lw=0.75,
                    mfc="white" if model == "forgetting" else COLORS[condition],
                    mew=0.5,
                )
        ax.axhline(0, color="#999999", lw=0.6, ls=":")
        monkey_label(ax, monkey)
        ax.set_xlabel("Fixation", fontsize=5.7, labelpad=1.5)
        ax.set_ylabel("Gain (pp)", fontsize=5.7)
        ax.set_xlim(1.7, 10.3)
        ax.set_xticks([2, 5, 10])
        ax.set_ylim(lower - padding, upper + padding)
        clean(ax)
    legend(axes[0, 0], condition_handles(), loc="lower left", ncol=3, fontsize=4.7)
    legend(axes[1, 0], model_handles(), loc="upper right", fontsize=4.7)


def observation(fig, rect, data):
    curves = pd.read_csv(DATA / "figure3/observation.csv")
    axes = grid(fig, rect, 2, 1, left=0.16, right=0.01, bottom=0.09, top=0.035, gap_y=0.20)
    for ax, monkey in zip(axes[:, 0], GROUPS):
        for condition in CONDITIONS:
            for model in MODELS:
                part = curves.loc[
                    curves.monkey.eq(monkey) & curves.condition.eq(condition) & curves.model.eq(model)
                ].sort_values("distance")
                ax.plot(
                    part.distance,
                    part.q,
                    color=COLORS[condition],
                    ls=LINE_STYLES[model],
                    lw=0.9,
                    marker=MONKEY_MARKERS[monkey],
                    markevery=40,
                    ms=2.1,
                    mfc="white" if model == "forgetting" else COLORS[condition],
                    mew=0.5,
                )
        ax.axhline(1 / 6, color="#999999", lw=0.6, ls=":")
        monkey_label(ax, monkey)
        ax.set_xlabel("Distance", fontsize=5.7)
        ax.set_ylabel("q(d)", fontsize=5.7)
        ax.set_xlim(0, part.maximum_distance.iloc[0])
        ax.set_ylim(0, 1.1)
        clean(ax)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    legend(axes[0, 0], condition_handles(), loc="upper right", fontsize=4.5)
    legend(axes[1, 0], model_handles(), loc="upper right", fontsize=4.5)


def trial_examples(fig, rect, data):
    examples = joblib.load(DATA / "figure3/prediction_examples.joblib")
    for column, monkey in enumerate(GROUPS):
        example = examples[monkey]
        length = example["length"]
        left = 0.08 + column * 0.505
        width = 0.355
        fig.text(
            rect[0] + (left + width / 2) * rect[2],
            rect[1] + 0.97 * rect[3],
            f"{monkey} · c = 0.0625 · T = {length}",
            ha="center",
            va="bottom",
            fontsize=5.8,
        )
        for i, model in enumerate(MODELS):
            ax = axes_in(fig, rect, [left, (0.73, 0.48)[i], width, 0.18])
            image = ax.imshow(
                example["models"][model]["fixation"].T,
                origin="upper",
                aspect="auto",
                extent=(-0.5, length - 0.5, 14.5, 0.5),
                cmap="Blues",
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            ax.axvspan(length - 0.5, length + 0.5, color="#ECECEC", lw=0)
            ax.plot(
                np.arange(length),
                example["fixation_seq"],
                "o",
                ms=1.9,
                mfc="white",
                mec="#222222",
                mew=0.45,
            )
            ax.set_xlim(-0.5, length + 0.5)
            ax.set_yticks([1, 7, 14])
            ax.set_xticks([])
            ax.set_ylabel("Node", fontsize=5.2, labelpad=1)
            ax.set_title(MODEL_NAMES[model], loc="left", fontsize=5.2, pad=1)
            ax.tick_params(length=1.5, labelsize=4.8, pad=1)
            ax.spines[["top", "right"]].set_visible(False)

        ax = axes_in(fig, rect, [left, 0.245, width, 0.16])
        for i, model in enumerate(MODELS):
            ax.plot(
                np.arange(length + 1),
                example["models"][model]["stop"],
                color=INK,
                ls=("-", "--")[i],
                lw=0.8,
            )
        ax.axvline(length, ls=":", lw=0.6, color="#222222")
        ax.plot(length, 1, "v", color="#222222", ms=2.6)
        ax.set_xlim(-0.5, length + 0.5)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(np.unique(np.r_[np.arange(0, length + 1, max(1, int(np.ceil(length / 4)))), length]))
        ax.set_yticks([0, 1])
        ax.set_ylabel("P(stop)", fontsize=5.2, labelpad=1)
        ax.set_xlabel("Completed fixations", fontsize=5, labelpad=1)
        clean(ax)
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=4.8, pad=1)
        if column == 0:
            legend(ax, model_handles(), loc="upper left", fontsize=4.8)

        ax = axes_in(fig, rect, [left, 0.08, width, 0.10])
        for i, model in enumerate(MODELS):
            ax.bar(
                np.arange(1, 9) + (i - 0.5) * 0.34,
                example["models"][model]["choice"],
                width=0.32,
                edgecolor=INK,
                facecolor=INK if i == 0 else "white",
                linestyle=("-", "--")[i],
                lw=0.65,
            )
        ax.axvspan(example["choice"] + 0.55, example["choice"] + 1.45, color="#EEEEEE", lw=0, zorder=0)
        ax.plot(example["choice"] + 1, 1.03, "v", ms=2.6, color="#222222", clip_on=False)
        ax.set_xlim(0.4, 8.6)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(range(1, 9))
        ax.set_ylabel("P(path)", fontsize=5.2, labelpad=1)
        ax.set_xlabel("Path", fontsize=4.8, labelpad=0.5)
        clean(ax)
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=4.8, pad=1)
    colorbar = fig.colorbar(image, cax=axes_in(fig, rect, [0.967, 0.48, 0.010, 0.43]), ticks=[0, 0.5, 1])
    colorbar.set_label("Fixation probability", fontsize=5.1, labelpad=2)
    colorbar.ax.tick_params(labelsize=4.8, length=1.5, pad=1)


def predictive_loss(fig, rect, data):
    axes = grid(fig, rect, 1, 2, left=0.075, right=0.015, gap_x=0.17, bottom=0.25, top=0.15)
    for ax, monkey in zip(axes[0], GROUPS):
        condition_axis(ax, data, monkey, "score", percent=False)
        monkey_label(ax, monkey)
        ax.set_ylabel("Predictive NLL score")
    handles = model_handles()
    legend(axes[0, 0], handles, loc="upper left")


PANELS = [
    ("a", "Fixation accuracy", fixation),
    ("b", "STOP accuracy", stopping),
    ("c", "Choice accuracy", choice),
    ("d", "Fixation accuracy gain", fixation_gain),
    ("e", "Observation function", observation),
]
LAYOUT = [
    (0.055, 0.69, 0.435, 0.275),
    (0.515, 0.69, 0.205, 0.275),
    (0.745, 0.69, 0.205, 0.275),
    (0.055, 0.045, 0.435, 0.590),
    (0.515, 0.045, 0.435, 0.590),
]
DEFERRED_PANELS = [
    ("a", "Bayesian inference and eight-path commitment", architecture),
    ("b", "Shared parameters across conditions", sharing),
    ("g", "Trial-level prediction examples", trial_examples),
]


def archive_previous():
    """Retain the superseded descriptive Figure 3 as a supplementary record."""
    names = [
        "figure3_stopping_and_choice",
        "panels/a_empirical_hazard",
        "panels/b_completion_stop",
        "panels/c_difficulty_effort",
        "panels/d_difficulty_quality",
        "panels/e_attention_choice",
    ]
    for name in names:
        for suffix in ("png", "pdf", "svg"):
            path = OUT / f"{name}.{suffix}"
            if path.exists():
                dest = OUT / "supplementary/behavioral_signatures" / path.relative_to(OUT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.rename(dest)
    caption = OUT / "figure3_caption.md"
    dest = OUT / "supplementary/behavioral_signatures/figure3_caption.md"
    if caption.exists() and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        caption.rename(dest)


def run():
    set_style()
    archive_previous()
    data = pd.read_csv(DATA / "figure3/prediction_metrics.csv")
    data = data.loc[data.model.isin(MODELS)]
    assert set(data.model) == set(MODELS)
    fig = plt.figure(figsize=(183 / 25.4, 220 / 25.4))
    for (letter, title, function), rect in zip(PANELS, LAYOUT):
        heading(fig, rect, letter, title)
        function(fig, rect, data)
    save(fig, OUT / "figure3_model_and_prediction")
    for letter, title, function in PANELS:
        width = 183 if function in (fixation, observation) else 90
        height = 125 if function in (fixation_gain, observation) else 85
        fig = plt.figure(figsize=(width / 25.4, height / 25.4))
        rect = (0.075, 0.09, 0.87, 0.86)
        heading(fig, rect, letter, title)
        function(fig, rect, data)
        save(fig, OUT / "panels" / f"{letter}_{function.__name__}")
    for letter, title, function in DEFERRED_PANELS:
        height = 125 if function is trial_examples else 85
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        rect = (0.075, 0.22, 0.87, 0.65)
        heading(fig, rect, letter, title)
        function(fig, rect, data)
        save(fig, OUT / "supplementary/deferred_panels" / f"{letter}_{function.__name__}")
    fig = plt.figure(figsize=(183 / 25.4, 85 / 25.4))
    rect = (0.075, 0.18, 0.87, 0.69)
    heading(fig, rect, "S", "Held-out predictive NLL")
    predictive_loss(fig, rect, data)
    save(fig, OUT / "supplementary/predictive_loss")
    from paper.figures2_6.captions import CAPTIONS

    (OUT / "figure3_caption.md").write_text(CAPTIONS[3])
    manifest = dict(
        figure="figure3_model_and_prediction",
        models=list(MODELS),
        panels={letter: function.__name__ for letter, _, function in PANELS},
        deferred_panels={letter: function.__name__ for letter, _, function in DEFERRED_PANELS},
        table=str(DATA / "figure3/prediction_metrics.csv"),
        fixation_table=str(DATA / "figure3/fixation_steps.csv"),
        fixation_gain_table=str(DATA / "figure3/fixation_gain.csv"),
        fixation_gain_events=str(DATA / "figure3/fixation_gain_events.csv"),
        observation_table=str(DATA / "figure3/observation.csv"),
        example_selection=str(DATA / "figure3/example_selection.csv"),
        example_predictions=str(DATA / "figure3/prediction_examples.joblib"),
        accuracy_layout="a=1x2: monkey columns, both models overlaid; b/c=one axis; d/e=2x1: monkey rows, both models overlaid",
        visual_encoding=dict(
            contrast_colors=COLORS,
            monkey_markers=MONKEY_MARKERS,
            model_lines=LINE_STYLES,
            legends="inside axes",
        ),
        formats=["png", "pdf", "svg"],
        width_mm=183,
        height_mm=220,
        png_dpi=450,
    )
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
