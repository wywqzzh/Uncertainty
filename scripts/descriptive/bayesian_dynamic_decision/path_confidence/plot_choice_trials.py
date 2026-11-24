"""Shared drawing functions for the paired terminal-belief trial figures."""

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

CHOSEN = "#0072b2"
OPTIMAL = "#d55e00"
BELIEF = "#708da1"
OTHER = "#aab2b8"
PATH_COLORS = ["#7b3294", "#009e73", "#56b4e9", "#cc79a7", "#8c564b", "#777777"]


def path_colors(example):
    """Keep monkey choice blue and every objectively best path orange."""
    others = iter(PATH_COLORS)
    return [CHOSEN if p == example["choice"] else OPTIMAL if example["best"][p] else next(others)
            for p in range(8)]


def path_edges(path):
    return list(zip([0, *path[:-1]], path))


def draw_tree(axis, geometry, example):
    coordinates = geometry.coordinates / geometry.distances[0, 1]
    edges = {edge for path in geometry.paths for edge in path_edges(path)}
    for start, end in sorted(edges):
        axis.plot(*coordinates[[start, end]].T, color="#c8cdd0", lw=2, zorder=0)
    highlights = [(example["choice"], CHOSEN, "-")]
    highlights += [(int(p), OPTIMAL, "--") for p in np.flatnonzero(example["best"])]
    for path, color, linestyle in highlights:
        for start, end in path_edges(geometry.paths[path]):
            axis.plot(*coordinates[[start, end]].T, color=color, lw=2.6,
                      linestyle=linestyle, zorder=1)
    axis.scatter([0], [0], s=34, color="#444444", zorder=3)
    chosen_leaf = geometry.paths[example["choice"], -1]
    best_leaves = geometry.paths[example["best"], -1]
    for node in range(1, 15):
        x, y = coordinates[node]
        color = CHOSEN if node == chosen_leaf else OPTIMAL if node in best_leaves else "#555555"
        axis.add_patch(Circle((x, y), .115, facecolor="white", edgecolor=color, lw=2, zorder=3))
        axis.text(x, y, str(node), ha="center", va="center", fontsize=10, weight="bold", zorder=4)
        axis.text(x, y - .17, f"r={example['node_values'][node - 1]:g}",
                  ha="center", va="center", fontsize=8, color="#444444")
        if node == chosen_leaf:
            axis.scatter([x + .19], [y + .06], marker="o", s=56,
                         facecolors="none", edgecolors=CHOSEN, linewidths=1.8, zorder=4)
        if node in best_leaves:
            axis.scatter([x + .19], [y + .06], marker="*", s=95, color=OPTIMAL, zorder=4)
        small = axis.inset_axes([x - .36, y - .52, .72, .27], transform=axis.transData)
        small.bar(np.arange(1, 7), example["belief"][node - 1], color=BELIEF, width=.8)
        small.set(xlim=(.4, 6.6), ylim=(0, 1), xticks=range(1, 7), yticks=(0, 1))
        small.tick_params(labelsize=6.5, length=1.5, pad=1)
        small.spines[["top", "right"]].set_visible(False)
        for spine in small.spines.values():
            spine.set_linewidth(.5)
    axis.set(xlim=(-3.35, 3.35), ylim=(-2.20, 1.95), aspect="equal")
    axis.axis("off")
    axis.set_title("Node beliefs at the observed stopping state", fontsize=14, pad=9)
    axis.legend(handles=[
        Line2D([], [], color=CHOSEN, marker="o", markerfacecolor="white", label="Monkey choice"),
        Line2D([], [], color=OPTIMAL, marker="*", linestyle="--", label="Objective best"),
    ], loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False, fontsize=10)


def draw_paths(labels, heat, probability, geometry, example):
    for axis in (labels, heat, probability):
        axis.set_ylim(7.5, -.5)
    labels.set_xlim(0, 1)
    labels.axis("off")
    labels.set_title("Path / reward / mean", fontsize=12, pad=14)
    image = heat.imshow(example["path_belief"] * 100, cmap="Blues", aspect="auto",
                        vmin=0, vmax=100, extent=(2.5, 18.5, 7.5, -.5))
    heat.set(xticks=range(3, 19), yticks=[], xlabel="Path total reward")
    heat.set_title("Path belief  P(R = r)", fontsize=14, pad=14)
    heat.tick_params(axis="x", labelsize=10)
    colors = path_colors(example)
    for p, path in enumerate(geometry.paths):
        chosen, best = p == example["choice"], example["best"][p]
        color = CHOSEN if chosen else OPTIMAL if best else "#333333"
        if chosen:
            labels.scatter([.035], [p], marker="o", s=48, facecolors="none", edgecolors=CHOSEN, lw=1.8)
        if best:
            labels.scatter([.035], [p], marker="*", s=82, color=OPTIMAL)
        labels.text(.10, p - .12, f"P{p + 1}: " + "–".join(map(str, path)), color=color,
                    va="center", fontsize=11, weight="bold" if chosen or best else "normal")
        labels.text(.10, p + .18, f"R={example['rewards'][p]:g}   μ={example['mean'][p]:.2f}",
                    va="center", fontsize=10, color="#555555")
        for j, mass in enumerate(example["path_belief"][p] * 100):
            heat.text(j + 3, p, f"{mass:.0f}", ha="center", va="center", fontsize=9,
                      color="white" if mass > 55 else "#333333")
        heat.add_patch(Rectangle((example["rewards"][p] - .5, p - .5), 1, 1,
                                 fill=False, edgecolor="black", linewidth=1))
        if chosen or best:
            heat.add_patch(Rectangle((2.5, p - .49), 16, .98, fill=False, edgecolor=color, lw=2))
        probability.barh(p, example["probability"][p], height=.60, color=colors[p],
                         alpha=1 if chosen or best else .7)
        probability.text(example["probability"][p] + .015, p, f"{example['probability'][p]:.1%}",
                         va="center", fontsize=10, color=color)
    heat.set_xticks(np.arange(2.5, 19), minor=True)
    heat.set_yticks(np.arange(-.5, 8), minor=True)
    heat.grid(which="minor", color="white", linewidth=.6)
    heat.tick_params(which="minor", length=0)
    probability.set(xlim=(0, 1.15), xticks=(0, .5, 1), yticks=range(8),
                    yticklabels=[f"P{p + 1}" for p in range(8)], xlabel="Choice probability")
    probability.set_title("Path choice", fontsize=14, pad=14)
    probability.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    probability.spines[["top", "right", "left"]].set_visible(False)
    probability.tick_params(axis="y", length=0)
    probability.grid(axis="x", alpha=.15)
    return image


def draw_reward_curves(axis, geometry, example, upper):
    """Draw raw discrete probabilities on one shared reward axis."""
    rewards = np.arange(3, 19)
    colors = path_colors(example)
    for p, path in enumerate(geometry.paths):
        chosen, best = p == example["choice"], bool(example["best"][p])
        label = f"P{p + 1}: " + "–".join(map(str, path))
        if chosen:
            label += "  (Monkey)"
        if best:
            label += "  (Best)"
        axis.plot(rewards, example["path_belief"][p], color=colors[p],
                  linewidth=2.8 if chosen or best else 1.5,
                  linestyle="--" if best else "-",
                  marker="*" if best else "o" if chosen else ".",
                  markersize=8 if best else 4.5,
                  alpha=1. if chosen or best else .8,
                  zorder=3 if chosen or best else 2, label=label)
    axis.set(xlabel="Path total reward", ylabel="Probability",
             xticks=rewards, xlim=(2.8, 18.2), ylim=(0, upper))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.18)
    axis.legend(loc="best", ncol=2, frameon=False, fontsize=9.5)
