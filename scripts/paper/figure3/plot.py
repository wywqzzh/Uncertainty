#!/usr/bin/env python
"""Figure 3: conditional predictions of the non-DDM baseline and joint F8-8 agents."""

from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from scripts.paper.figure1.plot import set_style, heading, axes_in
from scripts.paper.figures2_6.common import DATA, FIGURES, CONDITIONS, GROUPS, VARIANTS
from scripts.paper.figures2_6.plot_common import COLORS, LABELS, grid, error, clean, save
from scripts.paper.style import (
    MONKEY_MARKERS, INK, legend, condition_handles, model_handles, monkey_handles, monkey_label,
)
from scripts.paper.figure3.analyze import NON_DDM, MODELS

OUT = FIGURES / "figure3"
MODEL_GROUPS = (VARIANTS, (NON_DDM,))
GROUP_NAMES = ("DDM", "Non-DDM")
LINE_STYLES = {"no_forgetting": "-", "forgetting": "--", NON_DDM: ":"}


def architecture(fig, rect, data):
    ax = axes_in(fig, rect, [0, 0, 1, 1])
    ax.axis("off")

    def box(x, y, w, h, text, color="#F4F4F4", size=6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.012",
                                   ec="#777777", fc=color, lw=.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)

    def arrow(start, end):
        ax.annotate("", end, start, xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", lw=.65, mutation_scale=6))

    box(.16, .72, .68, .23,
        "Observation → Bayesian belief (14 × 6)\n14 means + 14 normalized entropies")
    box(.03, .33, .40, .23,
        "28 node + 15 location features\nFixation: 43 → 14 linear", "#F0F5F9", size=5.7)
    box(.56, .33, .42, .23,
        "Path scores from 28 features\n28 → 8(tanh) → 8(tanh) → 8", "#F0F5F9", size=5.7)
    arrow((.23, .71), (.23, .58))
    arrow((.77, .71), (.77, .58))
    ax.text(.22, .20, "Continue → fixation", ha="center", va="center", fontsize=5.7)
    ax.annotate("", (.15, .83), (.03, .45), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", lw=.6, mutation_scale=6,
                                connectionstyle="arc3,rad=-.45"))
    arrow((.77, .32), (.77, .25))
    ax.text(.77, .18, r"$v_t=s_t-\rho s_{t-1}$" + "\n" + r"$dE_p=v_{t,p}\,du+dW_p$",
            ha="center", va="center", fontsize=6)
    ax.text(.77, .045, r"First passage → STOP + choice", ha="center", fontsize=5.6)
    ax.text(.01, -.09, r"$b^-_t=r b_{t-1}+(1-r)b_{\rm prior}$", fontsize=5.8)


def sharing(fig, rect, data):
    ax = axes_in(fig, rect, [.35, .34, .64, .60])
    values = np.zeros((5, 5))
    values[-1] = np.arange(1, 6)
    ax.imshow(values, cmap=ListedColormap(["#DCE7F0", *[COLORS[c] for c in CONDITIONS]]),
              vmin=0, vmax=5, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(5), ["No\nmask", *LABELS[1:]], fontsize=5.1)
    ax.set_yticks(range(5), ["q near, a far", "Fixation network", "Score network", "B, ρ, optional r", "γ"], fontsize=5.5)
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
        x = np.arange(5) + (i - 1) * .13
        ax.plot(x, part["mean"], color="#555555", ls=LINE_STYLES[model], lw=.75)
        for position, (condition, row) in zip(x, part.iterrows()):
            error(ax, position, row, COLORS[condition], MONKEY_MARKERS[monkey])
            if model == "forgetting":
                ax.lines[-1].set_markerfacecolor("white")
    ax.set_xlim(-.42, 4.42)
    ax.set_xticks(range(5), LABELS, rotation=30, ha="right", fontsize=5.8)
    ax.set_xlabel("Contrast", labelpad=2)
    if percent:
        ax.set_ylim(0, 1)
        ax.set_yticks([0, .5, 1])
    else:
        ax.set_ylim(0, max(3.4, data.loc[data.metric == metric, "upper"].max() * 1.08))
    clean(ax, percent)
    if percent:
        ax.set_yticks([0, .5, 1])
    if chance is not None:
        ax.axhline(chance, ls=":", color="#999999", lw=.6)


def fixation(fig, rect, data):
    steps = pd.read_csv(DATA / "figure3/fixation_steps.csv")
    axes = grid(fig, rect, 2, 2, left=.10, right=.01, gap_x=.17,
                gap_y=.28, bottom=.14, top=.035)
    for row, models in enumerate(MODEL_GROUPS):
        for ax, monkey in zip(axes[row], GROUPS):
            for condition in CONDITIONS:
                for model in models:
                    part = steps.loc[(steps.monkey == monkey) & (steps.condition == condition)
                                     & (steps.model == model) & (steps.n >= 20)].sort_values("step")
                    ax.fill_between(part.step, part.lower, part.upper, color=COLORS[condition], alpha=.055, lw=0)
                    ax.plot(part.step, part["mean"], color=COLORS[condition], ls=LINE_STYLES[model],
                            marker=MONKEY_MARKERS[monkey], ms=1.8, lw=.75,
                            mfc="white" if model == "forgetting" else COLORS[condition], mew=.5)
            ax.axhline(1 / 14, color="#999999", lw=.5, ls=":")
            monkey_label(ax, monkey)
            ax.set_xlabel("Fixation", fontsize=5.7, labelpad=1.5)
            ax.set_ylabel(GROUP_NAMES[row] + "\nFixation accuracy", fontsize=5.7, labelpad=2)
            ax.set_xticks([1, 5, 10])
            ax.set_xlim(.7, 10.3)
            ax.set_ylim(0, 1)
            clean(ax, True)
            ax.set_yticks([0, .5, 1])
    legend(axes[0, 0], condition_handles(), loc="lower left", ncol=3, fontsize=4.1)
    legend(axes[0, 1], model_handles(), loc="lower left", fontsize=4.4)


def combined_accuracy(fig, rect, data, metric, *, chance=None):
    """DDM above the non-DDM baseline; both monkeys on each condition axis."""
    axes = grid(fig, rect, 2, 1, left=.23, right=.01, bottom=.14,
                top=.035, gap_y=.28)
    for row, models in enumerate(MODEL_GROUPS):
        ax = axes[row, 0]
        for j, monkey in enumerate(GROUPS):
            for i, model in enumerate(models):
                part = data.loc[(data.monkey == monkey) & (data.model == model)
                                & (data.metric == metric)].set_index("condition").loc[list(CONDITIONS)]
                x = np.arange(5) + (j - .5) * .20 + (i - (len(models) - 1) / 2) * .08
                ax.plot(x, part["mean"], color="#555555", ls=LINE_STYLES[model], lw=.7)
                for position, (condition, point) in zip(x, part.iterrows()):
                    color = COLORS[condition]
                    ax.vlines(position, point.lower, point.upper, color=color, lw=.5)
                    ax.plot(position, point["mean"], marker=MONKEY_MARKERS[monkey], ms=2.7, mew=.65,
                            color=color, mfc="white" if model == "forgetting" else color)
        if chance is not None:
            ax.axhline(chance, color="#999999", lw=.5, ls=":")
        ax.set_xlim(-.4, 4.4)
        ax.set_xticks(range(5), ["No\nmask", *LABELS[1:]], rotation=45, ha="right", fontsize=5.1)
        ax.set_xlabel("Contrast", fontsize=5.7, labelpad=1.5)
        metric_label = "STOP accuracy" if metric == "stop_top1" else "Choice accuracy"
        ax.set_ylabel(GROUP_NAMES[row] + "\n" + metric_label, fontsize=5.7, labelpad=2)
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_yticks([0, .5, 1])
        handles = monkey_handles() + (model_handles() if row == 0 else [])
        legend(ax, handles, loc="lower left", fontsize=4.0)


def stopping(fig, rect, data):
    combined_accuracy(fig, rect, data, "stop_top1")


def choice(fig, rect, data):
    combined_accuracy(fig, rect, data, "choice_top1", chance=1 / 8)


def fixation_gain(fig, rect, data):
    gains = pd.read_csv(DATA / "figure3/fixation_gain.csv")
    displayed = gains.loc[gains.n >= 20]
    lower = min(0., displayed.lower.min() * 100)
    upper = max(0., displayed.upper.max() * 100)
    padding = max(2., (upper - lower) * .08)
    axes = grid(fig, rect, 4, 1, left=.16, right=.02, bottom=.07, top=.025, gap_y=.10)
    for row, (models, monkey) in enumerate((models, monkey) for models in MODEL_GROUPS for monkey in GROUPS):
        ax = axes[row, 0]
        for condition in CONDITIONS:
            for model in models:
                part = gains.loc[(gains.monkey == monkey) & (gains.condition == condition)
                                 & (gains.model == model)].sort_values("step")
                keep = part.n >= 20
                ax.fill_between(part.step, (part.lower * 100).where(keep),
                                (part.upper * 100).where(keep), color=COLORS[condition], alpha=.055, lw=0)
                ax.plot(part.step, (part["mean"] * 100).where(keep), color=COLORS[condition],
                        ls=LINE_STYLES[model], marker=MONKEY_MARKERS[monkey], ms=1.8, lw=.75,
                        mfc="white" if model == "forgetting" else COLORS[condition], mew=.5)
        ax.axhline(0, color="#999999", lw=.6, ls=":")
        monkey_label(ax, monkey)
        ax.set_xlabel("Fixation", fontsize=5.7, labelpad=1.5)
        ax.set_ylabel(GROUP_NAMES[row // 2] + "\nGain (pp)", fontsize=5.7)
        ax.set_xlim(1.7, 10.3)
        ax.set_xticks([2, 5, 10])
        ax.set_ylim(lower - padding, upper + padding)
        clean(ax)
    legend(axes[0, 0], condition_handles(), loc="lower left", ncol=3, fontsize=4.7)
    legend(axes[1, 0], model_handles(), loc="upper right", fontsize=4.7)


def observation(fig, rect, data):
    curves = pd.read_csv(DATA / "figure3/observation.csv")
    axes = grid(fig, rect, 2, 2, left=.14, right=.01, bottom=.07, top=.025, gap_y=.18, gap_x=.22)
    for row, monkey in enumerate(GROUPS):
        for col, models in enumerate(MODEL_GROUPS):
            ax = axes[row, col]
            for condition in CONDITIONS:
                for model in models:
                    part = curves.loc[(curves.monkey == monkey) & (curves.condition == condition)
                                      & (curves.model == model)].sort_values("distance")
                    ax.plot(part.distance, part.q, color=COLORS[condition], ls=LINE_STYLES[model], lw=.9,
                            marker=MONKEY_MARKERS[monkey], markevery=40, ms=2.1,
                            mfc="white" if model == "forgetting" else COLORS[condition], mew=.5)
            ax.axhline(1 / 6, color="#999999", lw=.6, ls=":")
            ax.set_xlabel("Distance", fontsize=5.7)
            ax.set_ylabel(monkey + "\nq(d)", fontsize=5.7)
            ax.set_title(GROUP_NAMES[col], fontsize=6, pad=4)
            ax.set_xlim(0, part.maximum_distance.iloc[0])
            ax.set_ylim(0, 1.1)
            clean(ax)
            ax.set_yticks([0, .25, .5, .75, 1])
    legend(axes[0, 0], condition_handles(), loc="upper right", fontsize=4.5)
    legend(axes[1, 0], model_handles(), loc="upper right", fontsize=4.5)


def trial_examples(fig, rect, data):
    examples = joblib.load(DATA / "figure3/prediction_examples.joblib")
    for column, monkey in enumerate(GROUPS):
        example = examples[monkey]
        length = example["length"]
        left = .08 + column * .505
        width = .355
        fig.text(rect[0] + (left + width / 2) * rect[2], rect[1] + .97 * rect[3],
                 f"{monkey} · c = 0.0625 · T = {length}", ha="center", va="bottom", fontsize=5.8)
        for i, model in enumerate(VARIANTS):
            ax = axes_in(fig, rect, [left, (.73, .48)[i], width, .18])
            image = ax.imshow(example["models"][model]["fixation"].T, origin="upper", aspect="auto",
                              extent=(-.5, length - .5, 14.5, .5), cmap="Blues", vmin=0, vmax=1,
                              interpolation="nearest")
            ax.axvspan(length - .5, length + .5, color="#ECECEC", lw=0)
            ax.plot(np.arange(length), example["fixation_seq"], "o", ms=1.9,
                    mfc="white", mec="#222222", mew=.45)
            ax.set_xlim(-.5, length + .5)
            ax.set_yticks([1, 7, 14])
            ax.set_xticks([])
            ax.set_ylabel("Node", fontsize=5.2, labelpad=1)
            ax.set_title("No forgetting" if i == 0 else "Forgetting", loc="left", fontsize=5.2, pad=1)
            ax.tick_params(length=1.5, labelsize=4.8, pad=1)
            ax.spines[["top", "right"]].set_visible(False)

        ax = axes_in(fig, rect, [left, .245, width, .16])
        for i, model in enumerate(VARIANTS):
            ax.plot(np.arange(length + 1), example["models"][model]["stop"],
                    color=INK, ls=("-", "--")[i], lw=.8)
        ax.axvline(length, ls=":", lw=.6, color="#222222")
        ax.plot(length, 1, "v", color="#222222", ms=2.6)
        ax.set_xlim(-.5, length + .5)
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

        ax = axes_in(fig, rect, [left, .08, width, .10])
        for i, model in enumerate(VARIANTS):
            ax.bar(np.arange(1, 9) + (i - .5) * .34, example["models"][model]["choice"],
                   width=.32, edgecolor=INK,
                   facecolor=INK if i == 0 else "white",
                   linestyle=("-", "--")[i], lw=.65)
        ax.axvspan(example["choice"] + .55, example["choice"] + 1.45, color="#EEEEEE", lw=0, zorder=0)
        ax.plot(example["choice"] + 1, 1.03, "v", ms=2.6, color="#222222", clip_on=False)
        ax.set_xlim(.4, 8.6)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(range(1, 9))
        ax.set_ylabel("P(path)", fontsize=5.2, labelpad=1)
        ax.set_xlabel("Path", fontsize=4.8, labelpad=.5)
        clean(ax)
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=4.8, pad=1)
    colorbar = fig.colorbar(image, cax=axes_in(fig, rect, [.967, .48, .010, .43]), ticks=[0, .5, 1])
    colorbar.set_label("Fixation probability", fontsize=5.1, labelpad=2)
    colorbar.ax.tick_params(labelsize=4.8, length=1.5, pad=1)


def predictive_loss(fig, rect, data):
    axes = grid(fig, rect, 1, 2, left=.075, right=.015, gap_x=.17, bottom=.25, top=.15)
    for ax, monkey in zip(axes[0], GROUPS):
        condition_axis(ax, data, monkey, "score", percent=False)
        monkey_label(ax, monkey)
        ax.set_ylabel("Predictive NLL score")
    handles = model_handles() + [Line2D([], [], color=INK, ls=":", label="Non-DDM")]
    legend(axes[0, 0], handles, loc="upper left")


PANELS = [
    ("a", "Fixation accuracy", fixation),
    ("b", "STOP accuracy", stopping),
    ("c", "Choice accuracy", choice),
    ("d", "Fixation accuracy gain", fixation_gain),
    ("e", "Observation function", observation),
]
LAYOUT = [
    (.055, .645, .435, .325),
    (.515, .645, .205, .325),
    (.745, .645, .205, .325),
    (.055, .035, .435, .560),
    (.515, .035, .435, .560),
]
DEFERRED_PANELS = [
    ("a", "Bayesian inference and eight-path commitment", architecture),
    ("b", "Shared parameters across conditions", sharing),
    ("g", "Trial-level prediction examples", trial_examples),
]


def archive_previous():
    """Retain the superseded descriptive Figure 3 as a supplementary record."""
    names = ["figure3_stopping_and_choice", "panels/a_empirical_hazard", "panels/b_completion_stop",
             "panels/c_difficulty_effort", "panels/d_difficulty_quality", "panels/e_attention_choice"]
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
    assert set(data.model) == set(MODELS)
    fig = plt.figure(figsize=(183 / 25.4, 270 / 25.4))
    for (letter, title, function), rect in zip(PANELS, LAYOUT):
        heading(fig, rect, letter, title)
        function(fig, rect, data)
    save(fig, OUT / "figure3_model_and_prediction")
    for letter, title, function in PANELS:
        width = 183 if function in (fixation, observation) else 90
        height = 200 if function is fixation_gain else 130
        fig = plt.figure(figsize=(width / 25.4, height / 25.4))
        rect = (.075, .09, .87, .86)
        heading(fig, rect, letter, title)
        function(fig, rect, data)
        save(fig, OUT / "panels" / f"{letter}_{function.__name__}")
    for letter, title, function in DEFERRED_PANELS:
        height = 125 if function is trial_examples else 85
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        rect = (.075, .22, .87, .65)
        heading(fig, rect, letter, title)
        function(fig, rect, data)
        save(fig, OUT / "supplementary/deferred_panels" / f"{letter}_{function.__name__}")
    fig = plt.figure(figsize=(183 / 25.4, 85 / 25.4))
    rect = (.075, .18, .87, .69)
    heading(fig, rect, "S", "Held-out predictive NLL")
    predictive_loss(fig, rect, data)
    save(fig, OUT / "supplementary/predictive_loss")
    from scripts.paper.figures2_6.captions import CAPTIONS
    (OUT / "figure3_caption.md").write_text(CAPTIONS[3])
    manifest = dict(
        figure="figure3_model_and_prediction", models=list(MODELS),
        panels={letter: function.__name__ for letter, _, function in PANELS},
        deferred_panels={letter: function.__name__ for letter, _, function in DEFERRED_PANELS},
        table=str(DATA / "figure3/prediction_metrics.csv"),
        fixation_table=str(DATA / "figure3/fixation_steps.csv"),
        fixation_gain_table=str(DATA / "figure3/fixation_gain.csv"),
        fixation_gain_events=str(DATA / "figure3/fixation_gain_events.csv"),
        observation_table=str(DATA / "figure3/observation.csv"),
        example_selection=str(DATA / "figure3/example_selection.csv"),
        example_predictions=str(DATA / "figure3/prediction_examples.joblib"),
        accuracy_layout="a=2x2, b/c=2x1: DDM above non-DDM; d=4x1: DDM Xixi/Yaya then non-DDM Xixi/Yaya; e=2x2: monkey rows, DDM/non-DDM columns",
        visual_encoding=dict(contrast_colors=COLORS, monkey_markers=MONKEY_MARKERS,
                             model_lines=LINE_STYLES, legends="inside axes"),
        formats=["png", "pdf", "svg"], width_mm=183, height_mm=270, png_dpi=450,
    )
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
