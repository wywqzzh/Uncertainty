"""Plot one 43 × 14 fixation matrix per fitted policy."""
from argparse import ArgumentParser
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from matplotlib.colors import AsinhNorm
from matplotlib.ticker import NullLocator

from scripts.descriptive.bayesian_dynamic_decision.common import ROOT
from scripts.descriptive.tree_history_search.fit_stop_a3 import LOW_CONTRASTS, LOW_JOINT_ROOT
from scripts.descriptive.tree_history_search.plot_stop_a3 import CONDITIONS, configure_plots
from matplotlib import pyplot as plt


OUTPUT = LOW_JOINT_ROOT / 'seed1234' / 'summary'
MONKEYS = ('xixi', 'yaya')
GROUPS = {'No mask': 'No mask', '1': 'Contrast 1', LOW_CONTRASTS[0]: 'Three low contrasts'}
BLOCKS = [('Node value', 'value', range(1, 15)),
          ('Node entropy', 'entropy', range(1, 15)),
          ('Current location', 'position', range(15))]


def read_weights(output):
    """Check the export against each selected checkpoint and put inputs on the rows."""
    fits = pd.read_csv(output / 'parameters.csv', dtype={'condition': str})
    files = fits.set_index(['monkey', 'condition'], verify_integrity=True).checkpoint
    readout = pd.read_csv(output / 'fixation_readout.csv', dtype={'condition': str})
    readout = readout.set_index(['monkey', 'condition', 'target'], verify_integrity=True).sort_index()
    features = [f'{key}_{i}' for _, key, ids in BLOCKS for i in ids]
    weights = {}
    for monkey in MONKEYS:
        for c in CONDITIONS:
            fit = joblib.load(ROOT / files.loc[monkey, c])
            assert fit['monkey'] == monkey
            labels = fit['config']['model']['joint_contrast']['contrasts']
            assert ('reference' if c == 'No mask' else c) in labels
            w = fit['state_dict']['policy.gaze.fixation_head.weight']
            table = readout.loc[monkey, c]
            np.testing.assert_array_equal(table.index, np.arange(1, 15))
            np.testing.assert_allclose(w, table[features].to_numpy(), rtol=0, atol=1e-13)
            weights[monkey, c] = w.T
        for c in LOW_CONTRASTS[1:]:
            assert files.loc[monkey, c] == files.loc[monkey, LOW_CONTRASTS[0]]
            np.testing.assert_array_equal(weights[monkey, c], weights[monkey, LOW_CONTRASTS[0]])
    return weights


def plot_weights(output=OUTPUT, *, differences=False):
    weights = read_weights(output)
    configure_plots()
    if differences:
        titles = {(a, b): f'{GROUPS[a]} − {GROUPS[b]}' for a, b in combinations(GROUPS, 2)}
        weights = {(m, (a, b)): weights[m, a] - weights[m, b] for m in MONKEYS for a, b in titles}
        filename = 'fixation_weight_differences'
    else:
        titles = GROUPS
        filename = 'fixation_weights'
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 13.9))
    fig.subplots_adjust(left=.119, right=.884, top=.956, bottom=.064, wspace=.14, hspace=.095)
    # Compress only the colour scale so large location weights do not hide value weights.
    limit = np.ceil(max(np.abs(w).max() for w in weights.values()))
    norm = AsinhNorm(linear_width=.45, vmin=-limit, vmax=limit)
    labels = [str(i) for _, _, ids in BLOCKS for i in ids]
    for row, monkey in enumerate(MONKEYS):
        for col, (c, title) in enumerate(titles.items()):
            ax = axes[row, col]
            ax.grid(False)
            im = ax.imshow(weights[monkey, c], cmap='RdBu_r', norm=norm, origin='upper',
                           aspect='auto', interpolation='none')
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=13 if differences else 14, pad=11)
            ax.set_xticks(range(14), range(1, 15), fontsize=8.5)
            ax.set_yticks(range(43), labels, fontsize=7.4)
            ax.tick_params(length=0, pad=3, colors='#324253')
            for boundary in (13.5, 27.5):
                ax.axhline(boundary, lw=2.7, color='white')
                ax.axhline(boundary, lw=.65, color='#536679')
            if not col:
                for (label, _, _), mid in zip(BLOCKS, (6.5, 20.5, 35)):
                    ax.text(-.119, mid, label, rotation=90, transform=ax.get_yaxis_transform(),
                            va='center', ha='center', fontsize=11, color='#324253')
                ax.text(-.314, .5, monkey.capitalize(), transform=ax.transAxes, fontsize=17,
                        weight='bold', rotation=90, va='center', ha='center', color='#172d44')
    fig.text(.5025, .017, 'Next fixation node', ha='center', fontsize=13)
    cax = fig.add_axes([.921, .26, .016, .5])
    bar = fig.colorbar(im, cax=cax)
    positive = [x for x in (.5, 1, 3, 6) if x < limit] + [limit]
    ticks = [-x for x in reversed(positive)] + [0, *positive]
    bar.set_ticks(ticks, labels=[f'{v:g}'.replace('-', '−') for v in ticks])
    cax.yaxis.set_minor_locator(NullLocator())
    bar.outline.set_visible(False)
    cax.set_title('Δ weight' if differences else 'Weight', fontsize=11, pad=10)
    cax.tick_params(length=3, colors='#324253')
    cax.text(.5, -.026, 'asinh scale', transform=cax.transAxes, va='top', ha='center',
             color='#536679', fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'{filename}.{ext}', dpi=210, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--differences', action='store_true',
                        help='Compare the three separately fitted policies within each monkey.')
    plot_weights(differences=parser.parse_args().differences)
