"""Two-sided tests across ten independent recovery replicates for figure 4.2."""

import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t
from threadpoolctl import threadpool_limits

from .data import DATA, FIGS
from .metrics import STOP

KEYS = ['retention', 'gamma', *STOP]


def tests(summary):
    df = pd.read_csv(summary / 'scalars.csv', dtype={'condition': str})
    pairs = pd.read_csv(summary / 'error_correlations.csv', dtype={'condition': str})
    assert len(pairs) == 150 and (pairs.n == 10).all()
    n = 10
    ix = np.tril_indices(len(KEYS), -1)
    blocks = []
    for (animal, group, condition), sub in pairs.groupby(
        ['monkey', 'group', 'condition'], sort=False
    ):
        matched = df[(df.monkey == animal) & (df.group == group)]
        block = matched[matched.condition.isin([condition, 'shared'])]
        x = block.pivot(index='job', columns='parameter', values='error')[KEYS].to_numpy()
        assert x.shape == (n, len(KEYS))
        x -= x.mean(axis=0)
        x /= np.linalg.norm(x, axis=0)
        r = x.T @ x
        assert list(zip(sub['first'], sub['second'])) == [(KEYS[i], KEYS[j]) for i, j in zip(*ix)]
        np.testing.assert_allclose(r[ix], sub.correlation, atol=1e-12)
        blocks.append((sub.index, x, np.abs(r) - 1e-13, np.zeros_like(r, dtype=int)))
    # Absolute Pearson r including ties. Each permutation pairs one column with
    # each of the others. Reuse the same permutations within every block.
    permutations = itertools.permutations(range(n))
    total = math.factorial(n)
    batch = 30240
    with threadpool_limits(limits=1, user_api='blas'):
        for offset in range(0, total, batch):
            order = np.fromiter(permutations, dtype=(np.intp, n), count=min(batch, total - offset))
            for _, x, threshold, hits in blocks:
                for j in range(len(KEYS) - 1):
                    sim = x[:, j][order] @ x[:, j + 1 :]
                    hits[j + 1 :, j] += (np.abs(sim) >= threshold[j + 1 :, j]).sum(axis=0)
    for index, _, _, hits in blocks:
        pairs.loc[index, 'p_perm'] = hits[ix] / total
    r = pairs.correlation.abs()
    pairs['p_pearson'] = 2 * t.sf(r * np.sqrt((n - 2) / (1 - r * r)), n - 2)
    for method in ('perm', 'pearson'):
        p = pairs['p_' + method].to_numpy()
        pairs['q_' + method] = false_discovery_control(p, method='bh')
        order = np.argsort(p)
        holm = np.empty(len(p))
        holm[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
        pairs['holm_' + method] = holm
    return pairs


def plot(results):
    from .plots import STYLE, INK, MUTE, MONKEYS, CONDITIONS, mpl, plt
    from matplotlib.patches import Rectangle

    labels = [r'$r$', r'$\gamma$', r'$b$', r'$\eta_N$', r'$\eta_P$', r'$\beta_t$']
    with mpl.rc_context(STYLE):
        fig, axs = plt.subplots(2, 5, figsize=(16.5, 7.2))
        fig.subplots_adjust(
            left=0.052, right=0.938, top=0.83, bottom=0.07, wspace=0.33, hspace=0.43
        )
        fig.text(0.018, 0.959, '04    Correlation of estimation errors', fontsize=16, weight='bold')
        fig.text(
            0.018,
            0.91,
            'Pearson r   ·   10 replicates per cell   ·   Two-sided exact permutation tests   ·   150 comparisons',
            color=MUTE,
        )
        fig.text(
            0.957, 0.952, 'Gold outline   BH–FDR < 0.05', ha='right', weight='bold', color='#936000'
        )
        fig.text(0.957, 0.91, '*   Also passes Holm correction at 0.05', ha='right', color=INK)
        for i, animal in enumerate(MONKEYS):
            for j, c in enumerate(CONDITIONS):
                ax = axs[i, j]
                sub = results[(results.monkey == animal) & (results.condition == c)]
                cells = np.full((5, 5), np.nan)
                for row in sub.itertuples():
                    y, x = KEYS.index(row.first) - 1, KEYS.index(row.second)
                    cells[y, x] = row.correlation
                    if row.q_perm < 0.05:
                        ax.add_patch(
                            Rectangle(
                                (x - 0.45, y - 0.45), 0.9, 0.9, ec='#FFBE31', fc='none', lw=2.2
                            )
                        )
                    if row.holm_perm < 0.05:
                        ax.text(
                            x + 0.27,
                            y - 0.23,
                            '*',
                            ha='center',
                            va='center',
                            fontsize=10,
                            weight='bold',
                            color='white',
                        )
                    ax.text(
                        x,
                        y,
                        f'{row.correlation:.2f}'.replace('-', '−'),
                        ha='center',
                        va='center',
                        fontsize=9,
                        color='white' if abs(row.correlation) > 0.62 else INK,
                        weight='bold' if row.q_perm < 0.05 else 'normal',
                    )
                im = ax.imshow(cells, vmin=-1, vmax=1, cmap='RdBu_r')
                ax.set_xticks(range(5), labels[:-1])
                ax.set_yticks(range(5), labels[1:])
                ax.spines['bottom'].set_visible(False)
                if not i:
                    ax.set_title('No mask' if j == 0 else 'c = ' + c)
                if not j:
                    ax.set_ylabel(animal.title(), weight='bold', fontsize=12, labelpad=10)
        cb = fig.colorbar(
            im, cax=fig.add_axes([0.951, 0.135, 0.009, 0.625]), ticks=[-1, -0.5, 0, 0.5, 1]
        )
        cb.outline.set_visible(False)
        for ext in ('png', 'pdf'):
            fig.savefig(
                FIGS / f'4.2_error_correlations_significance.{ext}',
                dpi=190,
                bbox_inches='tight',
                pad_inches=0.18,
            )
        plt.close(fig)


if __name__ == '__main__':
    folder = DATA / 'summary'
    results = tests(folder)
    results.to_csv(folder / 'error_correlations_significance.csv', index=False)
    plot(results)
    print((results.filter(regex=r'^(q_|p_|holm_)') < 0.05).sum())
    print(results.nsmallest(10, 'p_perm').round(7).to_string(index=False))
