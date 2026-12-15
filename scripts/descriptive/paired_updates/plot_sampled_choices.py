"""Plot observation and decision weights of the three fitted choice models."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from scripts.descriptive.paired_updates.compare_choices import STYLE
from scripts.descriptive.paired_updates.plot_parameters import (
    ANIMALS,
    GROUPS,
    LEVELS,
    OUTPUT,
    coefficients,
    gaze_plot,
    read_fits,
    save,
)
from scripts.descriptive.paired_updates.fit import EXPECTED_OUTPUT
from uncertainty.task import make_geometry

MODELS = ('sampled', 'sampled_depth', 'sampled_node')
NAMES = ('Path mean & entropy', 'Depth weights', 'Node weights')
TITLES = ('No mask', 'c = 1', 'c = 0.25 / 0.125 / 0.0625')
POS, NEG, INK = '#077F78', '#C55928', '#243749'


def observation(records, out, models=MODELS):
    geom = make_geometry(1.0)
    dmax = geom.distances.max() / geom.distances[0, 1]
    x = np.linspace(0, dmax, 401)
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.066, right=0.992, top=0.865, bottom=0.11, wspace=0.115, hspace=0.17)
    table = pd.read_csv(out / 'validation.csv', dtype={'contrast': str}).set_index(
        ['monkey', 'scope', 'contrast']
    )
    for i, animal in enumerate(ANIMALS):
        axes[i, 0].set_ylabel(animal.capitalize() + '\nP(correct observation)', fontsize=11)
        for j, level in enumerate(LEVELS):
            ax = axes[i, j]
            if i == 0:
                ax.set_title('No mask' if j == 0 else 'c = ' + level, weight='bold', pad=9)
            ax.axvline(1, ls=':', color='#A1A9AD', lw=1)
            ax.axhline(1 / 6, ls=':', color='#A1A9AD', lw=1)
            tx, ty = (0.315, 0.385) if j == 0 else (0.565, 0.89)
            ax.text(tx, ty, 'q(1)          γ', transform=ax.transAxes, fontsize=9, weight='bold')
            for k, (model, (scope, (name, color, marker))) in enumerate(zip(models, STYLE.items())):
                p = records[model, animal, GROUPS[min(j, 2)]][1]
                assert p['a_far'] == 0 and p['q_near'] == 1
                gamma = p['gamma'][max(0, j - 2)]
                q1 = 1 / 6 + 5 / 6 * (1 - 1 / dmax) ** gamma
                ref = table.loc[(animal, scope, level)]
                np.testing.assert_allclose([q1, gamma], [ref.q1, ref.gamma], rtol=1e-10)
                ax.plot(
                    x,
                    1 / 6 + 5 / 6 * (1 - x / dmax) ** gamma,
                    label=name,
                    color=color,
                    lw=[2.7, 2.1, 1.8][k],
                    ls=['-', '--', '-.'][k],
                )
                ax.plot(1, q1, marker=marker, ms=6.5 - k, color=color, mec='white', mew=0.6, zorder=4 + k)
                ax.text(
                    tx,
                    ty - 0.087 * (k + 1),
                    f'{q1:.1%}  {gamma:.2f}',
                    color=color,
                    fontsize=9,
                    transform=ax.transAxes,
                    family='DejaVu Sans Mono',
                )
            ax.set(xlim=(-0.06, dmax + 0.06), ylim=(0.115, 1.025), xticks=np.arange(6))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=0.17)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc='upper center',
        ncol=3,
        frameon=False,
        handlelength=3,
        fontsize=11,
    )
    fig.supxlabel('Distance in branch lengths', fontsize=11)
    save(fig, out, 'observation')


def signed(records, model, animal, group):
    p = records[model, animal, group][1]
    return np.array([p['alpha'], -np.asarray(p['penalty'])])


def choice(records, out, models=MODELS):
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), sharey='col')
    fig.subplots_adjust(left=0.057, right=0.987, top=0.864, bottom=0.105, hspace=0.2, wspace=0.14)
    for j, group in enumerate(GROUPS):
        axes[0, j].set_title(TITLES[j], fontsize=12, pad=9, weight='bold')
        for i, animal in enumerate(ANIMALS):
            ax = axes[i, j]
            if j == 0:
                ax.set_ylabel(animal.capitalize() + '\nChoice coefficient', fontsize=11)
            node = signed(records, models[2], animal, group)
            depth = signed(records, models[1], animal, group)
            ax.axvspan(2.5, 6.5, color='#F0F4F7', zorder=0)
            ax.axhline(0, color=INK, lw=0.9)
            for k, color in enumerate((POS, NEG)):
                ax.bar(np.arange(1, 15), node[k], width=0.69, color=color, zorder=2)
                ax.hlines(
                    depth[k],
                    [0.55, 2.55, 6.55],
                    [2.45, 6.45, 14.45],
                    color=INK,
                    lw=1.8,
                    linestyle='--',
                    zorder=3,
                )
            ax.set(xlim=(0.4, 14.6), xticks=range(1, 15))
            ax.margins(y=0.12)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=0.22)
            ax.tick_params(axis='x', length=0)
    fig.legend(
        handles=[
            Patch(color=POS, label='Node mean  α'),
            Patch(color=NEG, label='Node entropy  −λ'),
            Line2D([], [], ls='--', lw=1.8, color=INK, label='Depth model'),
        ],
        frameon=False,
        loc='upper center',
        ncol=3,
        fontsize=11,
    )
    fig.supxlabel('Node ID', fontsize=11)
    save(fig, out, 'parameters_choice')


def tree(records, out, models=MODELS):
    geom = make_geometry(1.0)
    pos = geom.coordinates
    edges = {(a, b) for path in geom.paths for a, b in zip([0, *path], path)}
    fig, axes = plt.subplots(2, 3, figsize=(17.4, 8.3))
    fig.subplots_adjust(left=0.048, right=0.992, top=0.855, bottom=0.02, hspace=0.07, wspace=0.045)
    for i, animal in enumerate(ANIMALS):
        for j, group in enumerate(GROUPS):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(TITLES[j], weight='bold', pad=9)
            if j == 0:
                ax.set_ylabel(animal.capitalize(), weight='bold', fontsize=13)
            for a, b in sorted(edges):
                ax.plot(*pos[[a, b]].T, color='#ABBBC3', lw=2.2, zorder=0)
            ax.scatter(0, 0, s=27, color=INK)
            weights = signed(records, models[2], animal, group)
            for n, (x, y) in enumerate(pos[1:], 1):
                ax.text(
                    x,
                    y + 0.235,
                    str(n),
                    va='center',
                    ha='center',
                    color=INK,
                    weight='bold',
                    fontsize=9.2,
                    bbox=dict(boxstyle='circle,pad=.17', fc='white', ec='#8499A5', lw=0.8),
                )
                for k, color in enumerate((POS, NEG)):
                    label = f'{weights[k,n-1]:+.2f}'.replace('-', '−')
                    ax.text(
                        x,
                        y - 0.005 - 0.205 * k,
                        label,
                        ha='center',
                        va='center',
                        fontsize=9.5,
                        color=color,
                        weight='bold',
                        bbox=dict(fc='white', ec='none', pad=0.55),
                    )
            ax.set(xlim=(-3.35, 3.35), ylim=(-1.92, 1.99), xticks=[], yticks=[], aspect='equal')
            ax.spines[:].set_visible(False)
    fig.legend(
        handles=[Patch(color=POS, label='Mean weight  α'), Patch(color=NEG, label='Entropy weight  −λ')],
        frameon=False,
        loc='upper center',
        ncol=2,
        fontsize=11,
    )
    save(fig, out, 'node_weights_tree')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--expected-unit', action='store_true')
    args = parser.parse_args()
    args.output = args.output or (EXPECTED_OUTPUT if args.expected_unit else OUTPUT)
    models = ('expected', 'expected_depth', 'expected_node') if args.expected_unit else MODELS
    records = read_fits(args.output, models)
    out = args.output / 'choice_comparison'
    plt.rcParams.update(
        {
            'pdf.fonttype': 42,
            'text.color': INK,
            'axes.labelcolor': INK,
            'xtick.color': INK,
            'ytick.color': INK,
        }
    )
    observation(records, out, models)
    choice(records, out, models)
    tree(records, out, models)
    gaze_plot(records, out, models, NAMES)
    coefficients(records, out, True, models, NAMES)


if __name__ == '__main__':
    main()
