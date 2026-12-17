"""Figure 3d–g and full Figure 3. Run with PYTHONPATH=src:. python -m paper.figure3.panels_dg."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.style import GRID, INK, MONKEYS, SOURCES
from paper.figure2.measurements import CONDITIONS
from paper.figure2.panels import PLOT_STYLE, Panel
from paper.figure3 import branch_behavior, panel_a, panel_b, panel_c
from paper.figure3.behavior import collect
from paper.figure3.prediction_bars import AB_HEIGHT
from paper.samples import prediction_table
from paper.figure3.panel_a import OUTPUT, TABLES

NAMES = {
    "d": "d_fixation_distribution",
    "e": "e_objective_choice",
    "f": "f_descend",
    "g": "g_gaze_share",
}
D_HEIGHT, E_HEIGHT, FG_HEIGHT = 78, 56, 98
C_TOP = AB_HEIGHT + 2
PREDICTION_HEIGHT = C_TOP + 108 + 2
HALF_WIDTH = 183 / 2


def canvas(width, height):
    return plt.figure(figsize=(width / 25.4, height / 25.4))


def decorate(ax, monkey, offset):
    ax.grid(axis="y", color=GRID, lw=.45)
    ax.set_axisbelow(True)
    if monkey:
        ax.text(offset, .5, monkey, transform=ax.transAxes, ha="center", va="center",
                rotation=90, fontsize=7.4, weight="bold")


def legend(ax, letter, sources):
    handles = []
    for source, (label, color, marker) in sources.items():
        model = source == "belief_search"
        handles.append(Line2D(
            [], [], color=color, marker=marker, ms=3, mew=.6, lw=.95, label=label,
            ls="none" if letter == "e" else ("--" if model else "-"),
            mfc="white" if model and letter == "d" else color,
        ))
    if letter == "e":
        handles.extend([Line2D([], [], color=INK, lw=.95, ls=style, label=name)
                        for name, style in (("Optimal", "-"), ("Top 2 by reward", "--"))])
    loc = "lower center" if letter == "e" else "upper right"
    ax.legend(handles=handles, loc=loc, ncol=2 if letter == "e" else 1,
              fontsize=5.1 if letter == "d" else 5.3, handlelength=1.5, handletextpad=.45, borderpad=.32,
              columnspacing=.9, labelspacing=.32, frameon=True, facecolor="white",
              edgecolor="none", framealpha=1)


def distribution(fig, pmf, top=0):
    panel = Panel(fig, (0, top, 183, D_HEIGHT), "d")
    for i, monkey in enumerate(MONKEYS):
        for j, condition in enumerate(CONDITIONS):
            ax = panel.chart(17.1 + 33.4*j + (1 if j else 0), 7 + 32*i,
                             28.2 if j else 27.6, 27.5)
            rows = pmf[(pmf.monkey == monkey) & (pmf.condition == condition)]
            end = 20 if j else 10
            ticks = np.linspace(0, end, 5 if j else 6, dtype=int)
            labels = [str(k) for k in ticks]
            if j:
                labels[-1] += "+"
            ax.set(xlim=(-.4, end+.4), xticks=ticks, xticklabels=labels,
                   ylim=(0, .28 if j else .54),
                   yticks=np.arange(6)*(.05 if j else .1))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(labelsize=5.5)
            if j > 1:
                ax.tick_params(axis="y", labelleft=False, length=0)
            if not i:
                ax.set_title(condition if not j else f"c = {condition}", fontsize=7.2)
            if not j:
                ax.set_ylabel("Probability")
            decorate(ax, monkey if not j else None, -.48)
            for source, (_, color, marker) in reversed(SOURCES.items()):
                group = rows[rows.source == source]
                if not j and group.fixations.max() > end:
                    raise ValueError("Expand the No mask axis to include all trials")
                y = np.bincount(group.fixations.clip(upper=end), weights=group.probability,
                                minlength=end+1)
                np.testing.assert_allclose(y.sum(), 1)
                model = source == "belief_search"
                ax.plot(np.arange(end+1), y, lw=.86, marker=marker, color=color,
                        ls="--" if model else "-", ms=2.6 if model else 1.9,
                        mew=.55 if model else .23, mec=color if model else "white",
                        mfc="white" if model else color)
            if not i and not j:
                legend(ax, "d", SOURCES)
    panel.text(98.5, 73.8, "Number of fixations")


def objective_choice(fig, table, top=0):
    panel = Panel(fig, (0, top, 183, E_HEIGHT), "e")
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(MONKEYS):
        ax = panel.chart(16.5 + HALF_WIDTH*i, 7, 73, 38)
        ax.set(xlim=(-.42, 4.42), xticks=x, xticklabels=CONDITIONS, ylabel="Choice by reward rank",
               ylim=(0, 1.04), yticks=np.arange(6)/5)
        ax.set_title(monkey, fontsize=7.2)
        ax.set_xlabel("Contrast")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        decorate(ax, None, 0)
        rows = table[table.monkey == monkey].set_index(["metric", "source", "condition"]).sort_index()
        for metric in ("top1", "top2"):
            for k, (source, (_, color, marker)) in enumerate(reversed(SOURCES.items())):
                group = rows.loc[metric, source, :].loc[list(CONDITIONS)]
                y = group.estimate.to_numpy()
                open_marker = metric == "top2"
                ax.errorbar(x, y, yerr=[y-group.low, group.high-y], fmt="none", color=color,
                            elinewidth=.62, capsize=1.8-.28*k, capthick=.6, zorder=2)
                ax.plot(x, y, ls="--" if open_marker else "-", marker=marker, color=color,
                        ms=3.8-.48*k, mfc="white" if open_marker else color,
                        mec=color if open_marker else "white", mew=.65 if open_marker else .35,
                        lw=.95, zorder=3+k)
        if not i:
            legend(ax, "e", SOURCES)


MAIN = {
    "f": ("grouped_l1", branch_behavior.BINS, "First-level reward", "P(fixate a descendant)"),
    "g": ("relative_l1", branch_behavior.RELATIVE, "First-level reward", "Descendant gaze share"),
}


def plot_pair(ax, data, level=None):
    for source, (label, color, marker) in SOURCES.items():
        real = source == "monkey"
        if level == 2:
            marker = "^" if real else "D"
        y = data[source].to_numpy()
        err = np.stack([y-data[source+"_low"], data[source+"_high"]-y])
        ax.errorbar(np.arange(len(y)), y, yerr=err, color=color, marker=marker,
                    ls="-" if real else "--", mfc=color if real else "white",
                    mew=.65, lw=.92, ms=3.05, capsize=1.3, elinewidth=.62,
                    label=f"L{level} · {label}" if level else label)


def branch_panel(fig, table, letter, left=0, top=0):
    metric, ticks, xlabel, ylabel = MAIN[letter]
    panel = Panel(fig, (left, top, HALF_WIDTH, FG_HEIGHT), letter)
    for i, subject in enumerate(MONKEYS):
        for j, condition in enumerate(("No mask", "Mask")):
            ax = panel.chart(16.5 + j*38.5, 7 + i*43, 34.5, 36.5)
            decorate(ax, subject if not j else None, -.375)
            ax.set(xlim=(-.33, len(ticks)-.67), xticks=np.arange(len(ticks)), xticklabels=ticks)
            if letter == "f":
                ax.set(ylim=(.15, 1.035), yticks=np.arange(1, 6)/5)
            else:
                ax.set(ylim=(.2, .8), yticks=np.arange(2, 9)/10)
            ax.tick_params(axis="x", labelsize=5.8)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not j:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis="y", labelleft=False, length=0)
            if not i:
                ax.set_title(condition, fontsize=7.2)
            rows = table[(table.subject == subject) & (table.condition == condition)
                         & (table.metric == metric)]
            plot_pair(ax, rows.set_index("group").loc[list(ticks)])
            if not i and not j:
                ax.legend(loc="upper left" if letter == "g" else "lower left", fontsize=5.5, handlelength=1.6,
                          labelspacing=.3, borderaxespad=.45, borderpad=.3)
    panel.text(53, FG_HEIGHT-3.8, xlabel)


PLOTS = {
    "f": ("descend", "Node reward", "P(fixate a descendant)", ("grouped_l1", "grouped_l2")),
    "g": ("gaze_share", "Relative reward", "Descendant gaze share", ("relative_l1", "relative_l2")),
    "h": ("branch_coverage", "Contrast", "P(both branches)", ("both_contrast",)),
    "i": ("both_branches", "Fixations at L2–3", "P(both branches)", ("both_length",)),
}


def detail(table, letter):
    _, xlabel, ylabel, metrics = PLOTS[letter]
    height = 98 if letter == "i" else 92
    fig = canvas(183, height)
    panel = Panel(fig, (0, 0, 183, height), letter)
    for j, condition in enumerate(CONDITIONS):
        lengths = (2, 3, 4) if condition == "No mask" else (4, 5, 6, 7)
        ticks = {"f": branch_behavior.BINS, "g": branch_behavior.RELATIVE, "i": tuple(map(str, lengths))}[letter]
        x = np.arange(len(ticks))
        for i, subject in enumerate(MONKEYS):
            ax = panel.chart(17 + 33.55*j, 7.5 + (42 if letter == "i" else 39)*i, 30, 33.3)
            decorate(ax, subject if not j else None, -.46)
            ax.set(xlim=(-.35, len(x)-.65), xticks=x, xticklabels=ticks)
            if letter == "g":
                ax.set(ylim=(.15, .85), yticks=np.arange(2, 9)/10)
            else:
                ax.set(ylim=(-.025, 1.035), yticks=np.arange(6)/5)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not j:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis="y", labelleft=False, length=0)
            if not i:
                ax.set_title("No mask" if not j else f"c = {condition}", fontsize=7)
            part = table[(table.subject == subject) & (table.condition == condition)]
            for level, metric in enumerate(metrics):
                data = part[part.metric == metric].set_index("group").loc[list(ticks)]
                plot_pair(ax, data, level+1 if letter != "i" else None)
            if letter == "i":
                for k, n in enumerate(data.monkey_n):
                    ax.text(k, -.182, str(n), ha="center", va="center", color="#526474",
                            fontsize=5.2, transform=ax.get_xaxis_transform())
                if not j:
                    ax.text(-.08, -.182, "n", ha="right", va="center", color="#526474",
                            fontsize=5.2, transform=ax.transAxes)
            if (i, j) == {"f": (0, 1), "g": (1, 2), "i": (0, 2)}[letter]:
                ax.legend(loc="lower left" if letter == "f" else "upper left", fontsize=5.1,
                          handlelength=1.55, labelspacing=.25, borderaxespad=.18, borderpad=.23,
                          frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    panel.text(99, height-3.6, xlabel)
    return fig


def coverage(table):
    fig = canvas(68, 101)
    panel = Panel(fig, (0, 0, 68, 101), "h")
    for i, subject in enumerate(MONKEYS):
        ax = panel.chart(16, 3.5 + 46*i, 50, 39.8)
        decorate(ax, subject, -.27)
        ax.set(xticks=np.arange(5), xticklabels=CONDITIONS, xlim=(-.38, 4.38),
               ylim=(-.025, 1.035), yticks=np.arange(6)/5, ylabel="P(both branches)")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        plot_pair(ax, table[table.subject == subject].set_index("condition").loc[list(CONDITIONS)])
        if i:
            ax.set_xlabel("Contrast")
        else:
            ax.legend(loc="upper left", fontsize=5.4)
    return fig


def supplements(table):
    for directory in (OUTPUT, TABLES):
        (directory / "supp").mkdir(exist_ok=True)
    for letter, (slug, _, _, metrics) in PLOTS.items():
        sub = table[table.condition.isin(CONDITIONS) & table.metric.isin(metrics)]
        name = f"{letter}_{slug}" + ("_by_contrast" if letter != "h" else "")
        sub.to_csv(TABLES / "supp" / f"{name}.csv", index=False)
        fig = coverage(sub) if letter == "h" else detail(sub, letter)
        fig.savefig(OUTPUT / "supp" / f"{name}.png", dpi=450)
        plt.close(fig)


def predictions(fig):
    for module, origin in ((panel_a, (0, 0)), (panel_b, (94, 0)), (panel_c, (0, C_TOP))):
        previous = prediction_table(TABLES / f"{module.NAME}.csv")
        module.render(previous, fig=fig, origin=origin)


def combined(table, pmf, branches, full):
    offset = PREDICTION_HEIGHT if full else 0
    fig = canvas(183, offset + D_HEIGHT + E_HEIGHT + FG_HEIGHT)
    if full:
        predictions(fig)
    distribution(fig, pmf, offset)
    objective_choice(fig, table, top=offset+D_HEIGHT)
    for j, letter in enumerate("fg"):
        branch_panel(fig, branches, letter, left=HALF_WIDTH*j, top=offset+D_HEIGHT+E_HEIGHT)
    return fig


def save(fig, name):
    for fmt in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT / f"{name}.{fmt}", dpi=600)
    plt.close(fig)


def main():
    table, pmf = collect()
    TABLES.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pmf.to_csv(TABLES / f"{NAMES['d']}.csv", index=False, float_format="%.12g")
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig = canvas(183, D_HEIGHT)
        distribution(fig, pmf)
        save(fig, NAMES["d"])
        choice = table[table.metric.isin(["top1", "top2"])]
        choice.to_csv(TABLES / f"{NAMES['e']}.csv", index=False, float_format="%.12g")
        fig = canvas(183, E_HEIGHT)
        objective_choice(fig, choice)
        save(fig, NAMES["e"])
        branches = branch_behavior.collect()
        for letter, (metric, *_) in MAIN.items():
            sub = branches[(branches.metric == metric) & branches.condition.isin(["No mask", "Mask"])]
            sub.to_csv(TABLES / f"{NAMES[letter]}.csv", index=False)
            fig = canvas(HALF_WIDTH, FG_HEIGHT)
            branch_panel(fig, sub, letter)
            save(fig, NAMES[letter])
        supplements(branches)
        behavior = combined(choice, pmf, branches, False)
        with PdfPages(OUTPUT / "figure3_print.pdf") as pdf:
            first = canvas(183, PREDICTION_HEIGHT)
            predictions(first)
            first.savefig(OUTPUT / "abc_prediction.png", dpi=400)
            pdf.savefig(first)
            plt.close(first)
            pdf.savefig(behavior)
        save(behavior, "dg_behavior")
        save(combined(choice, pmf, branches, True), "figure3")
    print(f"Figure 3 and supplements saved to {OUTPUT}")


if __name__ == "__main__":
    main()
