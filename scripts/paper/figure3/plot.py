#!/usr/bin/env python
"""Figure 3: joint F8-8 architecture and held-out prediction, with/without forgetting."""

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
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from scripts.paper.figure1.plot import set_style, heading, axes_in
from scripts.paper.figures2_6.common import DATA, FIGURES, CONDITIONS, GROUPS, VARIANTS
from scripts.paper.figures2_6.plot_common import COLORS, LABELS, grid, error, clean, save
from scripts.paper.style import (
    MONKEY_MARKERS, INK, legend, condition_handles, model_handles, monkey_handles, monkey_label,
)

OUT = FIGURES / "figure3"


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
    for i, model in enumerate(VARIANTS):
        part = view.loc[view.model == model]
        part = part.set_index("condition").loc[list(CONDITIONS)]
        x = np.arange(5) + (i - .5) * .13
        ax.plot(x, part["mean"], color="#555555", ls=("-", "--")[i], lw=.75)
        for position, (condition, row) in zip(x, part.iterrows()):
            error(ax, position, row, COLORS[condition], MONKEY_MARKERS[monkey])
            if i:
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
    axes = grid(fig, rect, 1, 2, left=.09, right=.01, gap_x=.16, bottom=.18, top=.03)
    for ax, monkey in zip(axes[0], GROUPS):
        for condition in CONDITIONS:
            for i, model in enumerate(VARIANTS):
                part = steps.loc[(steps.monkey == monkey) & (steps.condition == condition)
                                 & (steps.model == model) & (steps.n >= 20)].sort_values("step")
                ax.fill_between(part.step, part.lower, part.upper, color=COLORS[condition], alpha=.055, lw=0)
                ax.plot(part.step, part["mean"], color=COLORS[condition], ls=("-", "--")[i],
                        marker=MONKEY_MARKERS[monkey], ms=1.8, lw=.75,
                        mfc=COLORS[condition] if i == 0 else "white", mew=.5)
        ax.axhline(1 / 14, color="#999999", lw=.5, ls=":")
        monkey_label(ax, monkey)
        ax.set_xlabel("Fixation")
        ax.set_ylabel("Fixation accuracy")
        ax.set_xticks([1, 5, 10])
        ax.set_xlim(.7, 10.3)
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_yticks([0, .5, 1])
    legend(axes[0, 0], condition_handles(), loc="lower left", ncol=2, bbox_to_anchor=(.02, .10))
    legend(axes[0, 1], model_handles(), loc="lower left", bbox_to_anchor=(.02, .10))


def combined_accuracy(fig, rect, data, metric, *, chance=None):
    """Both monkeys, both models, on one condition axis."""
    ax = grid(fig, rect, 1, 1, left=.19, right=.01, bottom=.18, top=.03)[0, 0]
    for j, monkey in enumerate(GROUPS):
        for i, model in enumerate(VARIANTS):
            part = data.loc[(data.monkey == monkey) & (data.model == model)
                            & (data.metric == metric)].set_index("condition").loc[list(CONDITIONS)]
            x = np.arange(5) + (j - .5) * .20 + (i - .5) * .08
            ax.plot(x, part["mean"], color="#555555", ls=("-", "--")[i], lw=.7)
            for position, (condition, row) in zip(x, part.iterrows()):
                color = COLORS[condition]
                mean, lower, upper = (float(row[k]) for k in ("mean", "lower", "upper"))
                ax.vlines(position, lower, upper, color=color, lw=.5)
                ax.plot(position, mean, marker=MONKEY_MARKERS[monkey], ms=2.7, mew=.65,
                        color=color, mfc=color if i == 0 else "white")
    if chance is not None:
        ax.axhline(chance, color="#999999", lw=.5, ls=":")
    ax.set_xlim(-.4, 4.4)
    ax.set_xticks(range(5), ["No\nmask", *LABELS[1:]], rotation=45, ha="right", fontsize=5.3)
    ax.set_xlabel("Contrast")
    ax.set_ylabel("STOP accuracy" if metric == "stop_top1" else "Choice accuracy")
    ax.set_ylim(0, 1)
    clean(ax, True)
    ax.set_yticks([0, .5, 1])
    legend(ax, monkey_handles() + model_handles(), loc="lower left", ncol=1, fontsize=4.9,
           bbox_to_anchor=(.02, .135 if chance is not None else .02))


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
    axes = grid(fig, rect, 2, 1, left=.16, right=.02, bottom=.10, top=.02, gap_y=.16)
    for ax, monkey in zip(axes[:, 0], GROUPS):
        for condition in CONDITIONS:
            for i, model in enumerate(VARIANTS):
                part = gains.loc[(gains.monkey == monkey) & (gains.condition == condition)
                                 & (gains.model == model)].sort_values("step")
                keep = part.n >= 20
                ax.fill_between(part.step, (part.lower * 100).where(keep),
                                (part.upper * 100).where(keep), color=COLORS[condition], alpha=.055, lw=0)
                ax.plot(part.step, (part["mean"] * 100).where(keep), color=COLORS[condition],
                        ls=("-", "--")[i], marker=MONKEY_MARKERS[monkey], ms=1.8, lw=.75,
                        mfc=COLORS[condition] if i == 0 else "white", mew=.5)
        ax.axhline(0, color="#999999", lw=.6, ls=":")
        monkey_label(ax, monkey)
        ax.set_xlabel("Fixation")
        ax.set_ylabel("Gain (pp)")
        ax.set_xlim(1.7, 10.3)
        ax.set_xticks([2, 5, 10])
        ax.set_ylim(lower - padding, upper + padding)
        clean(ax)
    legend(axes[0, 0], condition_handles(), loc="lower left", ncol=3)
    legend(axes[1, 0], model_handles(), loc="upper right")


def observation(fig, rect, data):
    curves = pd.read_csv(DATA / "figure3/observation.csv")
    axes = grid(fig, rect, 2, 1, left=.16, right=.02, bottom=.10, top=.02, gap_y=.16)
    for ax, monkey in zip(axes[:, 0], GROUPS):
        for condition in CONDITIONS:
            for i, model in enumerate(VARIANTS):
                part = curves.loc[(curves.monkey == monkey) & (curves.condition == condition)
                                  & (curves.model == model)].sort_values("distance")
                ax.plot(part.distance, part.q, color=COLORS[condition], ls=("-", "--")[i], lw=.9,
                        marker=MONKEY_MARKERS[monkey], markevery=40, ms=2.1,
                        mfc=COLORS[condition] if i == 0 else "white", mew=.5)
        ax.axhline(1 / 6, color="#999999", lw=.6, ls=":")
        monkey_label(ax, monkey)
        ax.set_xlabel("Distance")
        ax.set_ylabel("q(d)")
        ax.set_xlim(0, part.maximum_distance.iloc[0])
        ax.set_ylim(0, 1.1)
        clean(ax)
        ax.set_yticks([0, .25, .5, .75, 1])
    legend(axes[0, 0], condition_handles(), loc="upper right", ncol=3)
    legend(axes[1, 0], model_handles(), loc="upper right")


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
    legend(axes[0, 0], model_handles(), loc="upper left")


PANELS = [
    ("a", "Fixation accuracy", fixation),
    ("b", "STOP accuracy", stopping),
    ("c", "Choice accuracy", choice),
    ("d", "Fixation accuracy gain", fixation_gain),
    ("e", "Observation function", observation),
]
LAYOUT = [
    (.055, .735, .435, .230),
    (.515, .735, .205, .230),
    (.745, .735, .205, .230),
    (.055, .045, .435, .625),
    (.515, .045, .435, .625),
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
    assert set(data.model) == set(VARIANTS)
    fig = plt.figure(figsize=(183 / 25.4, 164 / 25.4))
    for (letter, title, function), rect in zip(PANELS, LAYOUT):
        heading(fig, rect, letter, title)
        function(fig, rect, data)
    save(fig, OUT / "figure3_model_and_prediction")
    for letter, title, function in PANELS:
        width = 183 if function is fixation else 90
        height = 120 if function in (fixation_gain, observation) else 75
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
        figure="figure3_model_and_prediction", models=list(VARIANTS),
        panels={letter: function.__name__ for letter, _, function in PANELS},
        deferred_panels={letter: function.__name__ for letter, _, function in DEFERRED_PANELS},
        table=str(DATA / "figure3/prediction_metrics.csv"),
        fixation_table=str(DATA / "figure3/fixation_steps.csv"),
        fixation_gain_table=str(DATA / "figure3/fixation_gain.csv"),
        fixation_gain_events=str(DATA / "figure3/fixation_gain_events.csv"),
        observation_table=str(DATA / "figure3/observation.csv"),
        example_selection=str(DATA / "figure3/example_selection.csv"),
        example_predictions=str(DATA / "figure3/prediction_examples.joblib"),
        accuracy_layout="top: a=Xixi,Yaya; b=overall STOP; c=choice; bottom: d=gain beneath a, e=observation, each with Xixi above Yaya",
        visual_encoding=dict(contrast_colors=COLORS, monkey_markers=MONKEY_MARKERS,
                             model_lines={"no_forgetting": "-", "forgetting": "--"}, legends="inside axes"),
        formats=["png", "pdf", "svg"], width_mm=183, height_mm=164, png_dpi=450,
    )
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
