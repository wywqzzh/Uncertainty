"""One figure family per part of the recovery analysis."""

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from uncertainty.task import make_geometry

from .metrics import BLOCKS, CONDITIONS, GROUPS, METRICS, MONKEYS, STOP, q

INK = '#172E40'
BLUE = '#0073A6'
MUTE = '#567080'
GRID = '#DCE5EB'
G_NAMES = ['No mask', 'c = 1', 'Low × 3']
C_NAMES = ['No mask', '1', '0.25', '0.125', '0.0625']
S_NAMES = [
    r'Bias  $b$',
    r'Node certainty  $\eta_N$',
    r'Path certainty  $\eta_P$',
    r'Fixation count  $\beta_t$',
]
BLOCK_COLORS = ['#0073A6', '#D16A24', '#128470', '#574996']
STYLE = {
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11.5,
    'axes.titleweight': 'bold',
    'axes.titlepad': 9,
    'axes.edgecolor': '#ABC0CA',
    'axes.labelcolor': INK,
    'axes.linewidth': 0.7,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'axes.spines.left': False,
    'axes.axisbelow': True,
    'xtick.color': MUTE,
    'ytick.color': MUTE,
    'xtick.major.size': 0,
    'ytick.major.size': 0,
    'xtick.major.pad': 6,
    'ytick.major.pad': 5,
    'text.color': INK,
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'figure.facecolor': 'white',
}


def save(fig, folder, name, book):
    for ext in ('png', 'pdf'):
        fig.savefig(folder / f'{name}.{ext}', dpi=190, bbox_inches='tight', pad_inches=0.16)
    book.savefig(fig, bbox_inches='tight', pad_inches=0.16)
    plt.close(fig)


def legend(n, oracle=True):
    entries = []
    if oracle:
        entries.append(
            Line2D([], [], ls='none', marker='D', color=INK, ms=5, label='Generating value')
        )
    entries.extend(
        [
            Line2D(
                [],
                [],
                ls='none',
                marker='o',
                color=BLUE,
                alpha=0.32,
                ms=5,
                label=f'Individual fits  (n = {n})',
            ),
            Line2D(
                [],
                [],
                ls='-',
                color=BLUE,
                marker='o',
                markeredgecolor='white',
                ms=7,
                label='Mean ± SD',
            ),
        ]
    )
    return entries


def header(fig, title, handles):
    fig.text(0.015, 0.985, title, ha='left', va='top', fontsize=16, weight='bold')
    fig.legend(
        handles=handles,
        loc='upper right',
        bbox_to_anchor=(0.995, 0.989),
        ncol=len(handles),
        columnspacing=1.3,
        handletextpad=0.4,
        handlelength=1.4,
        borderaxespad=0,
        fontsize=10,
    )


def axes_grid(nr, nc, w=15, h=6.3, top=0.84, hs=0.52):
    fig, axs = plt.subplots(nr, nc, figsize=(w, h), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.99, top=top, bottom=0.088, hspace=hs, wspace=0.28)
    return fig, axs


def style(ax, labels, title=None, ylab=None, pct=False):
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=9)
    ax.set_xlim(-0.48, len(labels) - 0.52)
    ax.grid(axis='y', color=GRID, lw=0.65)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if title:
        ax.set_title(title)
    if ylab:
        ax.set_ylabel(ylab, weight='bold', fontsize=12, labelpad=9)
    if pct:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.margins(y=0.17)


def dots(ax, x, values, color=BLUE, width=0.12):
    a = np.asarray(values)
    spread = np.linspace(-width, width, len(a))
    ax.scatter(x + spread, a, s=17, fc=color, ec='none', alpha=0.32, zorder=3)
    err = a.std(ddof=1) if len(a) > 1 else 0.0
    ax.errorbar(
        x,
        a.mean(),
        yerr=err,
        fmt='o',
        ms=6.5,
        color=color,
        mec='white',
        mew=1,
        capsize=3,
        elinewidth=1.5,
        zorder=4,
    )


def compare_values(ax, x, sub, sign=1):
    ref = sign * sub.truth.to_numpy()
    est = sign * sub.estimate.to_numpy()
    refx, estx = x - 0.13, x + 0.1
    if len(ref) > 1 and np.ptp(ref) > 1e-10:
        ax.errorbar(refx, ref.mean(), ref.std(ddof=1), color=INK, lw=1.3, capsize=3, zorder=2)
    ax.plot([refx, estx], [ref.mean(), est.mean()], color='#9CADB7', lw=1, zorder=1)
    ax.scatter(refx, ref.mean(), marker='D', s=32, fc=INK, ec='white', lw=0.6, zorder=5)
    dots(ax, estx, est)


def grouped(ax, table, parameter):
    d = table[table.parameter == parameter]
    shared = parameter == 'retention'
    by = 'group' if shared else 'condition'
    for x, key in enumerate(GROUPS if shared else CONDITIONS):
        compare_values(ax, x, d[d[by] == key])


def observation(s, folder, book, n):
    fig, axes = axes_grid(2, 3, 13.5, 6.4)
    header(fig, '01    Observation and memory', legend(n))
    for i, animal in enumerate(MONKEYS):
        for k, (par, title) in enumerate(
            [
                ('gamma', r'Decay  $\gamma$'),
                ('q1', r'Correct observation  $q(1)$'),
                ('retention', r'Memory retention  $r$'),
            ]
        ):
            ax = axes[i, k]
            grouped(ax, s[s.monkey == animal], par)
            style(
                ax,
                G_NAMES if k == 2 else C_NAMES,
                title if i == 0 else None,
                animal.title() if k == 0 else None,
                pct=k == 1,
            )
            if k == 2:
                ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:.3f}'))
                ax.set_ylim(top=max(1.0, ax.get_ylim()[1]))
    save(fig, folder, '1.1_observation_memory', book)

    fig, axes = axes_grid(2, 5, 16.4, 5.8, top=0.82, hs=0.4)
    header(
        fig,
        '01    Observation curves',
        [
            Line2D([], [], color=INK, lw=1.8, ls='--', label='Generating curve'),
            Line2D([], [], color=BLUE, lw=2, label='Mean recovered curve'),
            mpl.patches.Patch(facecolor=BLUE, alpha=0.18, label='±1 SD across fits'),
        ],
    )
    diameter = make_geometry(1.0).distances.max()
    d = np.linspace(0, diameter, 220)
    for i, animal in enumerate(MONKEYS):
        for j, c in enumerate(CONDITIONS):
            ax = axes[i, j]
            frame = s[(s.monkey == animal) & (s.condition == c) & (s.parameter == 'gamma')]
            ref = q(frame.truth.iloc[0], d, diameter)
            est = q(frame.estimate.to_numpy()[:, None], d, diameter)
            mu = est.mean(0)
            sd = est.std(0, ddof=1) if n > 1 else 0
            ax.axhline(1 / 6, color=MUTE, lw=0.65, ls=':')
            ax.axvline(1, color=GRID, lw=0.85)
            ax.fill_between(d, mu - sd, mu + sd, color=BLUE, alpha=0.2, lw=0)
            ax.plot(d, mu, color=BLUE, lw=2.2)
            ax.plot(d, ref, color=INK, ls='--', lw=1.4)
            ax.set(
                xlim=(0, diameter),
                ylim=(0.11, 1.035),
                xticks=[0, 1, 2, 3, 4, 5],
                yticks=[1 / 6, 0.5, 0.75, 1],
            )
            ax.set_yticklabels(['1/6', '0.5', '0.75', '1'])
            if i == 0:
                ax.set_title(C_NAMES[j] if not j else 'c = ' + c)
            if not j:
                ax.set_ylabel(animal.title() + r'    $q(d)$', weight='bold', fontsize=11)
            ax.grid(axis='y', color=GRID, lw=0.7)
    fig.supxlabel('Distance in branch lengths', y=-0.02, fontsize=11)
    save(fig, folder, '1.2_observation_curves', book)


def choice(s, folder, book, n):
    fig, axes = axes_grid(2, 3, 13.5, 6.5)
    header(fig, '03    Choice weights by depth', legend(n))
    labels = [rf'$\alpha_{i}$' for i in (1, 2, 3)] + [rf'$-\lambda_{i}$' for i in (1, 2, 3)]
    for i, animal in enumerate(MONKEYS):
        for j, g in enumerate(GROUPS):
            ax = axes[i, j]
            part = s[(s.monkey == animal) & (s.group == g)]
            for k in range(6):
                key = ('alpha_' if k < 3 else 'penalty_') + str(1 + k % 3)
                compare_values(ax, k, part[part.parameter == key], 1 if k < 3 else -1)
            ax.axhline(0, color=MUTE, lw=0.8)
            ax.axvline(2.5, color=GRID, lw=1.0)
            style(ax, labels, G_NAMES[j] if i == 0 else None, animal.title() if j == 0 else None)
    save(fig, folder, '3_choice_weights', book)


def stop(s, correlations, folder, book, n):
    fig, axes = axes_grid(2, 4, 15.5, 6.6)
    header(fig, '04    Stopping weights', legend(n))
    for i, animal in enumerate(MONKEYS):
        for j, key in enumerate(STOP):
            ax = axes[i, j]
            grouped(ax, s[s.monkey == animal], key)
            style(ax, C_NAMES, S_NAMES[j] if not i else None, animal.title() if not j else None)
            if j in (2, 3):
                ax.axhline(0, color=GRID, lw=0.7)
    save(fig, folder, '4.1_stop_weights', book)
    fig, axes = axes_grid(2, 5, 16.5, 6.9, top=0.84, hs=0.39)
    fig.subplots_adjust(right=0.94, wspace=0.3)
    fig.text(
        0.018, 0.97, '04    Correlation of estimation errors', fontsize=16, weight='bold', va='top'
    )
    fig.text(
        0.94,
        0.96,
        f'Within condition   ·   {n} replicates   ·   Pearson r',
        fontsize=10,
        ha='right',
        va='top',
        color=MUTE,
    )
    keys = ['retention', 'gamma', *STOP]
    labels = [r'$r$', r'$\gamma$', r'$b$', r'$\eta_N$', r'$\eta_P$', r'$\beta_t$']
    for i, animal in enumerate(MONKEYS):
        for j, c in enumerate(CONDITIONS):
            ax = axes[i, j]
            a = np.full((6, 6), np.nan)
            for row in correlations[
                (correlations.monkey == animal) & (correlations.condition == c)
            ].itertuples():
                a[keys.index(row.first), keys.index(row.second)] = row.correlation
            a = a[1:, :-1]
            im = ax.imshow(a, vmin=-1, vmax=1, cmap='RdBu_r')
            for y, x in zip(*np.tril_indices(5)):
                val = a[y, x]
                ax.text(
                    x,
                    y,
                    f'{val:.2f}'.replace('-', '−') if np.isfinite(val) else '–',
                    fontsize=9,
                    ha='center',
                    va='center',
                    color='white' if abs(val) > 0.64 else INK,
                )
            ax.set_xticks(range(5), labels[:-1])
            ax.set_yticks(range(5), labels[1:])
            ax.spines['bottom'].set_visible(False)
            if not j:
                ax.set_ylabel(animal.title(), weight='bold', fontsize=12, labelpad=8)
            if not i:
                ax.set_title(C_NAMES[j] if not j else 'c = ' + c)
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.955, 0.165, 0.009, 0.615]), ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cb.outline.set_visible(False)
    save(fig, folder, '4.2_error_correlations', book)


def gaze_summary(blocks, policy, folder, book):
    fig, axes = axes_grid(2, 4, 15.7, 6.5)
    header(
        fig,
        '02    Fixation weights and policy',
        [
            Line2D([], [], ls='none', marker='o', color=color, ms=6, label=name)
            for name, color in zip(['Value', 'Entropy', 'Position', 'All weights'], BLOCK_COLORS)
        ]
        + [
            Line2D(
                [],
                [],
                color=BLUE,
                lw=1.4,
                marker='o',
                mec='white',
                label='Policy on matched states',
            )
        ],
    )
    names = [
        'Weight correlation',
        'Relative matrix error',
        'Policy distance (TV)',
        'Top-1 agreement',
    ]
    for i, animal in enumerate(MONKEYS):
        for j, key in enumerate(('correlation', 'relative_error', 'tv', 'agreement')):
            ax = axes[i, j]
            if j < 2:
                for x, g in enumerate(GROUPS):
                    t = blocks[(blocks.monkey == animal) & (blocks.group == g)]
                    for k, (b, color) in enumerate(zip(BLOCKS, BLOCK_COLORS)):
                        dots(ax, x + (k - 1.5) * 0.21, t[t.block == b][key], color, width=0.06)
            else:
                for x, c in enumerate(CONDITIONS):
                    dots(ax, x, policy[(policy.monkey == animal) & (policy.condition == c)][key])
            style(
                ax,
                G_NAMES if j < 2 else C_NAMES,
                names[j] if not i else None,
                animal.title() if not j else None,
                pct=j != 0,
            )
    for j in range(4):
        a = axes[:, j]
        lims = [min(ax.get_ylim()[0] for ax in a), max(ax.get_ylim()[1] for ax in a)]
        if j in (0, 3):
            lims[1] = max(lims[1], 1.005)
        else:
            lims[0] = min(lims[0], 0)
        for ax in a:
            ax.set_ylim(lims)
    save(fig, folder, '2.1_fixation_recovery', book)


def gaze_heatmaps(matrices, folder, book):
    for animal in MONKEYS:
        for group, name in zip(GROUPS, G_NAMES):
            key = animal + '_' + group
            fig, axes = axes_grid(3, 4, 14, 10.7, top=0.895, hs=0.36)
            fig.subplots_adjust(left=0.057, bottom=0.065, right=0.972, wspace=0.38)
            fig.text(
                0.018,
                0.981,
                f'02    Fixation matrix     /     {animal.title()}    ·    {name}',
                fontsize=16,
                weight='bold',
                va='top',
            )
            fig.text(
                0.98,
                0.975,
                'Rows centered across the 14 predicted locations',
                va='top',
                ha='right',
                color=MUTE,
            )
            for i, (block, sl) in enumerate(list(BLOCKS.items())[:3]):
                w = matrices[key][:, sl, :]
                ref = w[0]
                fit = w[1:]
                vals = [
                    ref,
                    fit.mean(0),
                    np.abs(fit - ref).mean(0),
                    fit.std(0, ddof=1) if len(fit) > 1 else np.zeros_like(ref),
                ]
                scale = max(np.abs(vals[0]).max(), np.abs(vals[1]).max())
                err = max(vals[2].max(), vals[3].max())
                for j, arr in enumerate(vals):
                    ax = axes[i, j]
                    cap = scale if j < 2 else err
                    im = ax.imshow(
                        arr,
                        cmap='RdBu_r' if j < 2 else 'YlOrBr',
                        interpolation='nearest',
                        vmin=-cap if j < 2 else 0,
                        vmax=cap,
                    )
                    ax.set_xticks(np.arange(14), np.arange(1, 15), fontsize=8)
                    ax.set_yticks(
                        np.arange(len(ref)),
                        range(1, 15) if i < 2 else ['0', *range(1, 15)],
                        fontsize=8,
                    )
                    if j == 0:
                        ax.set_ylabel(
                            ['Node value', 'Node entropy', 'Previous location'][i], weight='bold'
                        )
                    if i == 0:
                        ax.set_title(
                            [
                                'Generating weights',
                                'Mean recovered',
                                'Mean absolute error',
                                'SD of recovered',
                            ][j]
                        )
                    ax.spines['bottom'].set_visible(False)
                    if j in (1, 3):
                        cb = fig.colorbar(im, cax=ax.inset_axes([1.045, 0.03, 0.041, 0.94]))
                        cb.locator = MaxNLocator(nbins=5)
                        cb.update_ticks()
                        cb.ax.tick_params(labelsize=8)
                        cb.outline.set_visible(False)
            fig.supxlabel('Predicted fixation node', y=0.017, fontsize=11)
            save(fig, folder, '2.2_gaze_' + key, book)


def behavior(scores, folder, book, n):
    fig, axes = axes_grid(4, 4, 15.8, 11.2, top=0.90, hs=0.56)
    header(
        fig,
        '05    Prediction on simulated validation trials',
        [
            Line2D([], [], ls='none', marker='D', color=INK, ms=5, label='Generating model ± SD'),
            Line2D([], [], ls='none', marker='o', color=BLUE, ms=6, label='Refitted model ± SD'),
            Line2D(
                [],
                [],
                ls='none',
                marker='o',
                alpha=0.32,
                color=BLUE,
                ms=5,
                label=f'Individual fits  (n = {n})',
            ),
        ],
    )
    names = [
        'Fixation Top-1',
        'Choice Top-1',
        'Overall STOP accuracy',
        'Terminal STOP recall',
        'Fixation NLL / event',
        'Choice NLL / trial',
        'Stopping-time NLL / trial',
        'Validation score',
    ]
    for i, animal in enumerate(MONKEYS):
        for j, metric in enumerate(METRICS):
            k = j // 4
            ax = axes[i + k * 2, j % 4]
            for x, c in enumerate(CONDITIONS):
                piece = scores[
                    (scores.monkey == animal) & (scores.metric == metric) & (scores.condition == c)
                ]
                compare_values(ax, x, piece)
            style(
                ax,
                C_NAMES,
                names[j] if i == 0 else None,
                animal.title() if j % 4 == 0 else None,
                pct=k == 0,
            )
    for j in range(4):
        for row in (0, 2):
            pair = axes[row : row + 2, j]
            lims = [min(ax.get_ylim()[0] for ax in pair), max(ax.get_ylim()[1] for ax in pair)]
            for ax in pair:
                ax.set_ylim(lims)
    save(fig, folder, '5.1_validation_performance', book)

    fig, axes = axes_grid(2, 4, 15.6, 6.5)
    header(fig, '05    Accuracy difference from generating model', legend(n, oracle=False))
    for i, animal in enumerate(MONKEYS):
        for j, metric in enumerate(METRICS[:4]):
            ax = axes[i, j]
            for x, c in enumerate(CONDITIONS):
                piece = scores[
                    (scores.monkey == animal) & (scores.metric == metric) & (scores.condition == c)
                ]
                dots(ax, x, 100 * piece.error)
            ax.axhline(0, lw=0.9, color=INK, ls='--')
            style(
                ax,
                C_NAMES,
                names[j] if i == 0 else None,
                animal.title() + '   (pp)' if j == 0 else None,
            )
    for col in axes.T:
        distance = max(np.abs(ax.get_ylim()).max() for ax in col)
        for ax in col:
            ax.set_ylim(-distance, distance)
    save(fig, folder, '5.2_accuracy_differences', book)


def time_diagnostic(t, folder, book):
    fig, axes = axes_grid(2, 5, 16, 5.9, top=0.82, hs=0.45)
    header(
        fig,
        '04    STOP time coefficient during refitting',
        [
            Line2D([], [], color=INK, lw=1.6, ls='--', label='Generating value'),
            Line2D([], [], color=BLUE, lw=1.3, label='Individual fits'),
            Line2D(
                [], [], color='#BD5027', ls='none', marker='o', ms=5, label='Validation selection'
            ),
        ],
    )
    for i, animal in enumerate(MONKEYS):
        for j, c in enumerate(CONDITIONS):
            ax = axes[i, j]
            peak = max(0.04, 1.07 * t[t.condition == c][["truth", "estimate"]].max().max())
            part = t[(t.monkey == animal) & (t.condition == c)]
            for _, fit in part.groupby('job'):
                ax.plot(fit.epoch, fit.estimate, lw=1.05, color=BLUE, alpha=0.47)
            best = part[part.selected]
            ax.scatter(best.epoch, best.estimate, fc='#BD5027', ec='white', lw=0.5, s=20, zorder=5)
            ax.axhline(part.truth.iloc[0], ls='--', lw=1.45, color=INK)
            ax.set_xticks([0, 500, 1000])
            ax.set_xlim(-18, 1025)
            ax.set_ylim(bottom=-0.035 * peak, top=peak)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(axis='y', color=GRID, lw=0.7)
            if not j:
                ax.set_ylabel(animal.title() + r'    $\beta_t$', weight='bold', fontsize=11)
            if not i:
                ax.set_title(C_NAMES[j] if not j else 'c = ' + c)
    fig.supxlabel('Training epoch', y=-0.02, fontsize=11)
    save(fig, folder, '4.3_time_coefficient_by_epoch', book)


def draw(summary, folder):
    folder.mkdir(parents=True, exist_ok=True)

    def load(name):
        return pd.read_csv(summary / f'{name}.csv', dtype={'condition': str})

    s = load('scalars')
    n = s['repeat'].nunique()
    with mpl.rc_context(STYLE), PdfPages(folder / 'experiment_a.pdf') as book:
        observation(s, folder, book, n)
        gaze_summary(load('gaze_blocks'), load('gaze_policy'), folder, book)
        with np.load(summary / 'gaze_centered.npz') as matrices:
            gaze_heatmaps(matrices, folder, book)
        choice(s, folder, book, n)
        stop(s, load('error_correlations'), folder, book, n)
        time_diagnostic(load('time_weights'), folder, book)
        behavior(load('behavior'), folder, book, n)
