"""Figures 4–5: held-out prediction and closed-loop generative checks."""

from matplotlib.patches import FancyBboxPatch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scripts.paper.figures2_6.plot_common import (
    FIGURES,
    GROUPS,
    CONDITIONS,
    COLORS,
    LABELS,
    MODEL_COLORS,
    MODEL_NAMES,
    CONDITION_NAMES,
    table,
    grid,
    clean,
    band,
    error,
    render,
    save,
    heading,
    axes_in,
    model_legend,
)


def model_diagram(fig, rect):
    ax = axes_in(fig, rect, [0, 0, 1, 1])
    ax.axis("off")
    boxes = [
        (0.05, 0.75, 0.90, 0.17, "Categorical belief: 14 nodes × 6 values"),
        (0.02, 0.39, 0.43, 0.21, "Fixation\n43 → 14 linear"),
        (0.52, 0.39, 0.46, 0.21, "Path scores s\n28 → 8 → 8 → 8"),
        (0.52, 0.04, 0.46, 0.20, "Eight diffusion races\nFirst hit → STOP + choice"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.012",
                transform=ax.transAxes,
                ec="#555555",
                fc="#F8F8F8",
                lw=0.6,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, transform=ax.transAxes, ha="center", va="center", fontsize=6)
    for start, end in [
        ((0.25, 0.75), (0.25, 0.61)),
        ((0.75, 0.75), (0.75, 0.61)),
        ((0.95, 0.39), (0.95, 0.25)),
    ]:
        ax.annotate(
            "",
            end,
            start,
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=0.7, mutation_scale=6),
        )
    ax.text(
        0.25,
        0.20,
        "Look at one node\nUpdate all node beliefs",
        ha="center",
        va="center",
        fontsize=5.7,
        transform=ax.transAxes,
    )
    ax.text(0.75, 0.31, r"$v_t=s_t-\rho s_{t-1}$", ha="center", fontsize=6, transform=ax.transAxes)
    ax.text(
        0.23,
        0.045,
        "Non-DDM comparator:\nseparate STOP / choice",
        ha="center",
        fontsize=5,
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        -0.05,
        r"$dE_p=v_p\,du+dW_p$; one shared boundary $B$",
        ha="center",
        fontsize=6,
        transform=ax.transAxes,
    )


def parameter_sharing(fig, rect):
    ax = axes_in(fig, rect, [0.34, 0.18, 0.62, 0.69])
    matrix = np.zeros((5, 5))
    matrix[-1] = np.arange(1, 6)
    from matplotlib.colors import ListedColormap

    ax.imshow(
        matrix,
        cmap=ListedColormap(["#B8D1E2", *[COLORS[c] for c in CONDITIONS]]),
        vmin=0,
        vmax=5,
        aspect="auto",
    )
    ax.set_xticks(range(5), LABELS, rotation=35, ha="right", fontsize=5.5)
    ax.set_yticks(
        range(5), ["q near, a far", "Fixation weights", "Score network", "B, ρ, [r]", "γ"], fontsize=5.5
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    for y in range(4):
        ax.text(2, y, "shared", ha="center", va="center", fontsize=5.5)
    ax.text(2, 4, "condition-specific", ha="center", va="center", fontsize=5.2, color="white")
    fig.text(
        rect[0] + rect[2] / 2,
        rect[1] - 0.015,
        "Separate fit per monkey: 1,001 / 1,002 parameters\nNon-DDM comparator: 1,339 per condition",
        ha="center",
        fontsize=5.8,
        linespacing=1.4,
    )


def prediction_loss(fig, rect):
    data = table(4, "metrics")
    dif = table(4, "differences")
    axes = grid(fig, rect, 1, 4, left=0.045, gap_x=0.075, bottom=0.25, top=0.13)
    for j, monkey in enumerate(GROUPS):
        ax = axes[0, 2 * j]
        for k, m in enumerate(("no_forgetting", "forgetting", "non_ddm_per_condition")):
            for c, condition in enumerate(CONDITIONS):
                row = data.loc[
                    (data.monkey == monkey)
                    & (data.model == m)
                    & (data.metric == "score")
                    & (data.condition == condition)
                ].iloc[0]
                error(ax, c + (k - 1) * 0.16, row, MODEL_COLORS[m], ("o", "s", "^")[k])
        ax.set_title(f"{monkey} · total", fontsize=6)
        ax.set_xticks(range(5), LABELS, rotation=45, ha="right")
        ax.set_ylabel("Predictive NLL score" if j == 0 else "")
        ax = axes[0, 2 * j + 1]
        for k, (metric, color) in enumerate(
            [("fixation_nll", "#555555"), ("stop_nll", "#009E73"), ("choice_nll", "#CC79A7")]
        ):
            for c, condition in enumerate(CONDITIONS):
                row = dif.loc[
                    (dif.monkey == monkey) & (dif.metric == metric) & (dif.condition == condition)
                ].iloc[0]
                error(ax, c + (k - 1) * 0.19, row, color, ("o", "s", "^")[k])
        ax.axhline(0, color="#888888", ls=":", lw=0.5)
        ax.set_title(f"{monkey} · components", fontsize=6)
        ax.set_xticks(range(5), LABELS, rotation=45, ha="right")
        ax.set_ylabel("ΔNLL (forgetting − DDM)")
        if j == 0:
            ax.legend(
                handles=[
                    Line2D([], [], color=c, marker=m, lw=0, ms=2.5, label=l)
                    for l, c, m in [
                        ("Fixation", "#555555", "o"),
                        ("STOP", "#009E73", "s"),
                        ("Choice", "#CC79A7", "^"),
                    ]
                ],
                fontsize=4.8,
                frameon=False,
                loc="upper right",
            )


def fixation_accuracy(fig, rect):
    data = table(4, "fixation_steps")
    axes = grid(fig, rect, 1, 2, left=0.10, gap_x=0.24, bottom=0.25, top=0.12)
    for ax, monkey in zip(axes[0], GROUPS):
        for model in ("no_forgetting", "forgetting", "train_transition"):
            part = data.loc[(data.monkey == monkey) & (data.model == model) & data.n.ge(20)]
            curve = part.groupby("x")["mean"].mean().reset_index()
            band(
                ax,
                curve,
                MODEL_COLORS[model],
                style="--" if model == "forgetting" else ":" if model == "train_transition" else "-",
            )
        ax.set_title(monkey, loc="left")
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_xlabel("Predicted visit number")
        ax.set_xticks([1, 5, 10])
    axes[0, 0].set_ylabel("Top-1 accuracy")
    axes[0, 1].text(0.03, 0.04, "Dotted: TRAIN transition", fontsize=4.8, transform=axes[0, 1].transAxes)


def choice_accuracy(fig, rect):
    data = table(4, "metrics")
    axes = grid(fig, rect, 1, 2, left=0.10, gap_x=0.24, bottom=0.25, top=0.12)
    for ax, monkey in zip(axes[0], GROUPS):
        for k, model in enumerate(("no_forgetting", "forgetting", "train_frequency")):
            for c, condition in enumerate(CONDITIONS):
                row = data.loc[
                    (data.monkey == monkey)
                    & (data.model == model)
                    & (data.metric == "choice_top1")
                    & (data.condition == condition)
                ].iloc[0]
                error(ax, c + (k - 1) * 0.18, row, MODEL_COLORS[model], ("o", "s", "^")[k])
        ax.set_title(monkey, loc="left")
        ax.set_xticks(range(5), LABELS, rotation=45, ha="right")
        ax.set_ylim(0, 1)
        clean(ax, True)
    axes[0, 0].set_ylabel("Choice top-1")
    axes[0, 1].text(
        0.04, 0.04, "Grey: TRAIN choice frequency", fontsize=4.5, transform=axes[0, 1].transAxes
    )


def stop_prediction(fig, rect):
    data = table(4, "metrics")
    cal = table(4, "calibration")
    axes = grid(fig, rect, 1, 6, left=0.04, gap_x=0.055, bottom=0.25, top=0.16)
    for j, monkey in enumerate(GROUPS):
        for k, metric in enumerate(("terminal_recall", "continue_specificity")):
            ax = axes[0, 3 * j + k]
            for m, model in enumerate(("no_forgetting", "forgetting")):
                for c, condition in enumerate(CONDITIONS):
                    row = data.loc[
                        (data.monkey == monkey)
                        & (data.model == model)
                        & (data.metric == metric)
                        & (data.condition == condition)
                    ].iloc[0]
                    error(ax, c + (m - 0.5) * 0.18, row, MODEL_COLORS[model], ("o", "s")[m])
            ax.set_ylim(0, 1)
            clean(ax, True)
            ax.set_xticks(range(5), LABELS, rotation=60, ha="right", fontsize=5)
            ax.set_title(
                monkey + "\n" + ("Terminal recall" if k == 0 else "Continue specificity"), fontsize=5.7
            )
        ax = axes[0, 3 * j + 2]
        for model in ("no_forgetting", "forgetting"):
            # Draw each condition separately; do not turn an average calibration
            # curve into a pooled calibration estimate.
            for condition in CONDITIONS:
                part = cal.loc[
                    (cal.monkey == monkey) & (cal.model == model) & (cal.condition == condition)
                ].sort_values("x")
                ax.plot(
                    part.x,
                    part["mean"],
                    color=MODEL_COLORS[model],
                    ls="--" if model == "forgetting" else "-",
                    lw=0.6,
                    alpha=0.65,
                )
        ax.plot([0, 1], [0, 1], color="#888888", lw=0.6, ls=":")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_title(monkey + "\nSTOP calibration", fontsize=5.7)
        ax.set_xlabel("Predicted probability", fontsize=5.5)
        ax.set_xticks([0, 0.5, 1])


def count_distributions(fig, rect):
    data = table(5, "counts")
    conditions = CONDITIONS
    axes = grid(
        fig,
        rect,
        2,
        len(conditions),
        left=0.045,
        gap_x=0.045,
        bottom=0.15,
        top=0.10,
        gap_y=0.28,
    )
    for i, monkey in enumerate(GROUPS):
        for j, c in enumerate(conditions):
            ax = axes[i, j]
            for model in ("real", "no_forgetting", "forgetting"):
                part = data.loc[
                    (data.monkey == monkey) & (data.condition == c) & (data.model == model)
                ].sort_values("x")
                ax.plot(
                    part.x,
                    part["mean"],
                    color=MODEL_COLORS[model],
                    ls="--" if model == "forgetting" else "-",
                    marker="." if model == "real" else None,
                    ms=2.5,
                    lw=0.75,
                )
            ax.set_title(monkey + " · " + CONDITION_NAMES[c], fontsize=6)
            ax.set_xlim(0, 30)
            ax.set_ylim(0, 0.55)
            clean(ax, True)
            ax.set_xticks([0, 10, 20, 30])
            if j == 0:
                ax.set_ylabel("Probability")
            if i == 1:
                ax.set_xlabel("Node visits")


def count_quantiles(fig, rect):
    data = table(5, "quantiles")
    axes = grid(fig, rect, 1, 2, left=0.12, gap_x=0.25, bottom=0.25, top=0.12)
    for ax, monkey in zip(axes[0], GROUPS):
        for c in CONDITIONS:
            for model in ("no_forgetting", "forgetting"):
                part = data.loc[(data.monkey == monkey) & (data.condition == c) & (data.model == model)]
                ax.plot(
                    part.observed,
                    part.simulated,
                    color=COLORS[c],
                    marker="o" if model == "no_forgetting" else "s",
                    mfc=COLORS[c] if model == "no_forgetting" else "white",
                    ms=2.4,
                    lw=0.55,
                    ls="-" if model == "no_forgetting" else "--",
                )
        ax.plot([0, 25], [0, 25], ls=":", color="#888888", lw=0.6)
        ax.set_xlim(0, 25)
        ax.set_ylim(0, 25)
        ax.set_title(monkey, loc="left")
        ax.set_xlabel("Observed quantiles")
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([0, 10, 20])
    axes[0, 0].set_ylabel("Simulated quantiles")
    axes[0, 0].legend(
        handles=[
            Line2D([], [], color="#444444", marker=m, mfc=f, lw=0, ms=3, label=l)
            for m, f, l in [("o", "#444444", "DDM"), ("s", "white", "Forgetting")]
        ],
        loc="lower right",
        fontsize=5,
        frameon=False,
    )


def behavioral_effects(fig, rect):
    data = table(5, "effects")
    axes = grid(fig, rect, 2, 4, left=0.045, gap_x=0.07, bottom=0.18, top=0.10, gap_y=0.32)
    effects = ("descend_depth1", "descend_depth2", "completed_reward_stop", "attention_choice")
    titles = ("Descent · depth 1", "Descent · depth 2", "Reward → STOP", "Attention → choice")
    for i, monkey in enumerate(GROUPS):
        for j, (effect, title) in enumerate(zip(effects, titles)):
            ax = axes[i, j]
            for k, model in enumerate(("real", "no_forgetting", "forgetting")):
                for c, condition in enumerate(CONDITIONS):
                    row = data.loc[
                        (data.monkey == monkey)
                        & (data.model == model)
                        & (data.effect == effect)
                        & (data.condition == condition)
                    ].iloc[0]
                    error(ax, c + (k - 1) * 0.18, row, MODEL_COLORS[model], ("o", "s", "^")[k])
            for c, condition in enumerate(CONDITIONS):
                part = data.loc[
                    (data.monkey == monkey) & (data.condition == condition) & (data.effect == effect)
                ]
                if part["mean"].isna().all():
                    ax.text(
                        c, 0.04, "n/a", transform=ax.get_xaxis_transform(), ha="center", fontsize=4.5
                    )
            ax.axhline(0, color="#AAAAAA", lw=0.5, ls=":")
            ax.set_title(f"{monkey} · {title}", fontsize=5.7)
            ax.set_xticks(range(5), LABELS, rotation=45, ha="right", fontsize=5.3)
            ax.set_xlim(-.45, 4.45)
            clean(ax, True)
            if j == 0:
                ax.set_ylabel("Probability difference")


def generated_choice_quality(fig, rect):
    data = table(5, "quality")
    axes = grid(fig, rect, 1, 2, left=0.12, gap_x=0.25, bottom=0.25, top=0.12)
    for ax, monkey in zip(axes[0], GROUPS):
        for c in CONDITIONS:
            rows = data.loc[(data.monkey == monkey) & (data.condition == c)].set_index("model")
            real = rows.loc["real"]
            for model in ("no_forgetting", "forgetting"):
                row = rows.loc[model]
                m = "o" if model == "no_forgetting" else "s"
                ax.errorbar(
                    real["mean"],
                    row["mean"],
                    xerr=[[max(0, real["mean"] - real.lower)], [max(0, real.upper - real["mean"])]],
                    yerr=[[max(0, row["mean"] - row.lower)], [max(0, row.upper - row["mean"])]],
                    fmt=m,
                    color=COLORS[c],
                    mfc=COLORS[c] if m == "o" else "white",
                    ms=3,
                    lw=0.5,
                )
        ax.plot([0.2, 1], [0.2, 1], ls=":", lw=0.5, color="#888888")
        ax.set_xlim(0.2, 1)
        ax.set_ylim(0.2, 1)
        ax.set_title(monkey, loc="left")
        ax.set_xlabel("Observed optimal choice")
        clean(ax, True)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 0].set_ylabel("Simulated optimal choice")
    axes[0, 1].legend(
        handles=[
            Line2D([], [], color="#444444", marker=m, mfc=f, lw=0, ms=3, label=l)
            for m, f, l in [("o", "#444444", "DDM"), ("s", "white", "Forgetting")]
        ],
        loc="upper left",
        fontsize=5,
        frameon=False,
    )


def distribution_table():
    data = table(5, "distances")
    rows = []
    for monkey in GROUPS:
        for condition in CONDITIONS:
            part = data.loc[(data.monkey == monkey) & (data.condition == condition)].set_index(
                ["model", "metric"]
            )
            values = [monkey, LABELS[CONDITIONS.index(condition)]]
            for model in ("no_forgetting", "forgetting"):
                values += [
                    f"{part.loc[(model,metric),'mean']:.3f}"
                    for metric in (
                        "wasserstein",
                        "mean_count_difference",
                        "tail_ge12_difference",
                        "truncation",
                    )
                ]
            rows.append(values)
    fig, ax = plt.subplots(figsize=(183 / 25.4, 90 / 25.4))
    ax.axis("off")
    columns = [
        "Monkey",
        "Contrast",
        "W1",
        "Δmean T",
        "Δtail ≥12",
        "Truncated",
        "W1",
        "Δmean T",
        "Δtail ≥12",
        "Truncated",
    ]
    tab = ax.table(
        cellText=rows, colLabels=columns, cellLoc="center", loc="center", bbox=[0, 0.10, 1, 0.74]
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(5.6)
    for (row, col), cell in tab.get_celld().items():
        cell.set_linewidth(0.3)
        cell.set_edgecolor("#BBBBBB")
        if row == 0:
            cell.set_facecolor("#F0F0F0")
    ax.text(0.37, 0.89, "DDM", ha="center", fontsize=7, transform=ax.transAxes)
    ax.text(0.79, 0.89, "DDM + forgetting", ha="center", fontsize=7, transform=ax.transAxes)
    ax.text(
        0.5,
        0.03,
        "Matched TEST tasks; simulation − observed differences. Tail and truncation are proportions.",
        ha="center",
        fontsize=5.6,
        transform=ax.transAxes,
    )
    save(fig, FIGURES / "figure5/panels/b_distribution_statistics")


def run():
    render(
        4,
        "figure4_model_and_prediction",
        [
            ("a", "Bayesian inference and diffusion races", model_diagram),
            ("b", "Parameters shared across contrasts", parameter_sharing),
            ("c", "Held-out predictive loss", prediction_loss),
            ("d", "Fixation prediction", fixation_accuracy),
            ("e", "Final choice prediction", choice_accuracy),
            ("f", "STOP discrimination and calibration", stop_prediction),
        ],
        [
            (0.06, 0.77, 0.42, 0.16),
            (0.55, 0.77, 0.40, 0.16),
            (0.06, 0.52, 0.89, 0.18),
            (0.06, 0.30, 0.42, 0.16),
            (0.55, 0.30, 0.40, 0.16),
            (0.06, 0.075, 0.89, 0.16),
        ],
        height=215,
        legend="model",
    )
    render(
        5,
        "figure5_closed_loop_behavior",
        [
            ("a", "Matched-test-task search-length distributions", count_distributions),
            ("b", "Distribution quantiles", count_quantiles),
            ("c", "Reward- and attention-dependent behavior", behavioral_effects),
            ("d", "Choice quality on the same tasks", generated_choice_quality),
        ],
        [
            (0.06, 0.69, 0.89, 0.25),
            (0.06, 0.495, 0.89, 0.13),
            (0.06, 0.23, 0.89, 0.205),
            (0.06, 0.065, 0.89, 0.105),
        ],
        height=240,
        legend="both",
    )
    distribution_table()


if __name__ == "__main__":
    run()
