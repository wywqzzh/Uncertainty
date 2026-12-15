"""Plot the three decision readouts from paired validation-selected checkpoints."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from uncertainty.experiments.registry import GROUPS, OUTPUT

MODELS = ('expected', 'sampled')
ROWS = ('Expected update', 'Sampled update  ·  K = 8')
ANIMALS = ('xixi', 'yaya')
COLORS = ('#24638A', '#CC6424')
GROUP_LABELS = ('No mask', 'c = 1', 'Low contrasts')
LEVELS = ('reference', '1', '0.25', '0.125', '0.0625')
LABELS = ('No mask', '1', '0.25', '0.125', '0.0625')


def read_fits(root, models=MODELS):
    records = {}
    for method in models:
        for monkey in ANIMALS:
            levels = []
            for group in GROUPS:
                rec = joblib.load(root / method / monkey / group / 'fit.joblib')
                kind, _, scope = method.partition('_')
                assert (rec['method'], rec['monkey'], rec['group']) == (kind, monkey, group)
                assert rec['config']['model'].get('choice_scope', 'path') == (scope or 'path')
                state = rec['state_dict']
                assert state['gaze.weight'].shape == (14, 43)
                p = rec['parameters']
                levels.extend(rec['config']['model']['joint_contrast']['contrasts'])
                np.testing.assert_allclose(np.exp(state['log_choice']), [p['alpha'], p['penalty']])
                np.testing.assert_allclose(np.exp(state['belief.log_gamma']), p['gamma'])
                np.testing.assert_allclose(state['belief.memory_retention'], p['retention'])
                np.testing.assert_allclose(
                    np.exp(state['log_certainty']).T,
                    [p['policy_confirmation_weight'], p['path_confirmation_weight']],
                )
                for name in ('count_weight', 'stop_bias'):
                    np.testing.assert_allclose(state[name], p[name])
                records[method, monkey, group] = (state['gaze.weight'].T, p)
            assert tuple(levels) == LEVELS
    return records


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=210, bbox_inches='tight', pad_inches=0.13)
    plt.close(fig)


def gaze_plot(records, out, models=MODELS, rows=ROWS):
    fig, axes = plt.subplots(len(models), 6, figsize=(16, 6 * len(models)))
    fig.subplots_adjust(left=0.094, right=0.99, bottom=0.14, top=0.915, hspace=0.26, wspace=0.15)
    vmax = np.ceil(max(np.abs(w).max() for w, _ in records.values()))
    norm = AsinhNorm(linear_width=1, vmin=-vmax, vmax=vmax)
    for col in range(6):
        animal, g = divmod(col, 3)
        pos = axes[0, col].get_position()
        if g == 1:
            fig.text(
                (pos.x0 + pos.x1) / 2,
                0.98,
                ANIMALS[animal].capitalize(),
                ha='center',
                va='top',
                fontsize=16,
                weight='bold',
                color=COLORS[animal],
            )
        for i, method in enumerate(models):
            ax = axes[i, col]
            w, p = records[method, ANIMALS[animal], GROUPS[g]]
            im = ax.imshow(w, cmap='RdBu_r', norm=norm, interpolation='nearest', aspect='auto')
            if i == 0:
                ax.set_title(GROUP_LABELS[g] if g < 2 else '0.25 / 0.125 / 0.0625', fontsize=11, pad=8)
            ax.set_xticks(range(14), range(1, 15), fontsize=7.5)
            ax.tick_params(length=0, pad=3)
            for y in (13.5, 27.5):
                ax.axhline(y, lw=1.1, color='#263949')
            if col == 0:
                ax.set_yticks(
                    [0, 6, 13, 14, 20, 27, 28, 35, 42], [1, 7, 14, 1, 7, 14, 0, 7, 14], fontsize=7
                )
                for y, label in zip((6.5, 20.5, 35), ('Mean', 'Entropy', 'Position')):
                    ax.text(
                        -0.16,
                        y,
                        label,
                        transform=ax.get_yaxis_transform(),
                        ha='center',
                        va='center',
                        rotation=90,
                        fontsize=10,
                    )
                ax.text(
                    -0.49,
                    0.5,
                    rows[i],
                    transform=ax.transAxes,
                    ha='center',
                    va='center',
                    rotation=90,
                    fontsize=13,
                    weight='bold',
                )
            else:
                ax.set_yticks([])
            gamma = ' / '.join(f'{x:.2f}' for x in p['gamma'])
            ax.text(
                0.5,
                -0.061,
                f"r = {p['retention']:.4f}\nγ = {gamma}",
                transform=ax.transAxes,
                ha='center',
                va='top',
                linespacing=1.4,
                fontsize=9.5,
            )
    mid = 0.5 * (axes[0, 2].get_position().x1 + axes[0, 3].get_position().x0)
    fig.add_artist(
        plt.Line2D([mid, mid], [0.083, 0.963], color='#BBC5CB', lw=0.9, transform=fig.transFigure)
    )
    fig.text(0.54, 0.064, 'Next fixation target (1–14)', ha='center', fontsize=11)
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.327, 0.018, 0.426, 0.012]),
        orientation='horizontal',
        ticks=[-vmax, -10, -5, -2, -1, 0, 1, 2, 5, 10, vmax],
        format="%g",
    )
    bar.ax.tick_params(labelsize=9, length=3)
    bar.set_label('Weight  (asinh colour scale)', fontsize=10)
    save(fig, out, 'parameters_fixation')


def coefficient_label(x):
    if 0 < abs(x) < 0.001:
        return f'{x:.1e}'.replace('e-0', 'e−')
    return format(x, '.3f' if abs(x) < 0.1 else '.2f').replace('-', '−')


def coefficients(records, out, stop, models=MODELS, rows=ROWS):
    if stop:
        specs = [
            ('stop_bias', 'Intercept  $b$'),
            ('policy_confirmation_weight', 'Node certainty  $η_N$'),
            ('path_confirmation_weight', 'Path certainty  $η_P$'),
            ('count_weight', 'Fixation count  $β$'),
        ]
        labels = LABELS
    else:
        specs = [('alpha', 'Path mean  $α$'), ('penalty', 'Path entropy  $−λ$')]
        labels = GROUP_LABELS
    fig, axes = plt.subplots(
        len(models), len(specs), figsize=(15.8, 3.85 * len(models)) if stop else (11.2, 5.9), sharex='col'
    )
    fig.subplots_adjust(
        left=0.105 if stop else 0.177,
        right=0.985,
        top=0.855,
        bottom=0.083,
        hspace=0.22 if stop else 0.32,
        wspace=0.115,
    )
    fig.legend(
        handles=[Patch(color=c, label=m.capitalize()) for m, c in zip(ANIMALS, COLORS)],
        loc='upper center',
        ncol=2,
        frameon=False,
        fontsize=11,
        handlelength=1.3,
    )
    for col, (key, title) in enumerate(specs):
        values = np.array(
            [
                [np.hstack([records[method, animal, g][1][key] for g in GROUPS]) for animal in ANIMALS]
                for method in models
            ]
        )
        if key == 'penalty':
            values = -values
        neg = np.all(values <= 0)
        limit = abs(values).max() * (1.25 if stop else 1.19)
        for i, method in enumerate(models):
            ax = axes[i, col]
            if i == 0:
                ax.set_title(title, pad=10, fontsize=13)
            y = np.arange(len(labels))
            for j, color in enumerate(COLORS):
                yc = y + (j - 0.5) * 0.36
                ax.barh(yc, values[i, j], height=0.295, color=color, zorder=2)
                for pos, x in zip(yc, values[i, j]):
                    ax.annotate(
                        coefficient_label(x),
                        (x, pos),
                        xytext=(-4 if neg else 4, 0),
                        textcoords='offset points',
                        color=color,
                        fontsize=9 if stop else 10,
                        va='center',
                        ha='right' if neg else 'left',
                    )
            ax.set_ylim(len(labels) - 0.47, -0.53)
            ax.set_xlim((-limit, 0) if neg else (0, limit))
            ax.set_yticks(y, labels if col == 0 else [''] * len(labels))
            ax.xaxis.set_major_locator(MaxNLocator(5, prune='lower' if neg else 'upper'))
            ax.grid(axis='x', color='#E4E9EC', lw=0.75)
            ax.axvline(0, color='#637680', lw=1.2)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelbottom=True, labelsize=10, pad=5)
            if col == 0:
                ax.set_ylabel(rows[i], fontsize=12, weight='bold', labelpad=13)
    save(fig, out, 'parameters_stop' if stop else 'parameters_choice')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    records = read_fits(args.output)
    out = args.output / 'summary'
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            'pdf.fonttype': 42,
            'font.family': 'DejaVu Sans',
            'text.color': '#1C3140',
            'axes.labelcolor': '#1C3140',
            'xtick.color': '#314453',
            'ytick.color': '#314453',
        }
    )
    gaze_plot(records, out)
    coefficients(records, out, True)
    coefficients(records, out, False)


if __name__ == '__main__':
    main()
