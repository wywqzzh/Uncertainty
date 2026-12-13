"""Observation accuracy by condition for the retained sampled update fits."""
from argparse import ArgumentParser

import joblib
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scripts.descriptive.bayesian_dynamic_decision.common import ROOT
from scripts.descriptive.bayesian_dynamic_decision.plot import observation_accuracy
from scripts.descriptive.tree_history_search.fit_stop_a3 import LOW_JOINT_ROOT
from scripts.descriptive.tree_history_search.plot_stop_a3 import CONDITIONS, configure_plots
from scripts.paper.style import COLORS, CONDITION_NAMES
from uncertainty.task import make_geometry
from matplotlib import pyplot as plt


OUTPUT = LOW_JOINT_ROOT / 'seed1234' / 'summary'
COLORS_BY_LABEL = {CONDITION_NAMES[key]: color for key, color in COLORS.items()}
LINES = {'No mask': '-', '1': '-', '0.25': '-', '0.125': (0, (4, 2.8)), '0.0625': (0, (1, 2))}


def observation_table(ax, rows):
    """Key each curve to its parameters and its probability at one edge length."""
    table = ax.inset_axes([.305, .345, .666, .447])
    table.set(xlim=(0, 1), ylim=(0, 6))
    table.set(xticks=[], yticks=[], facecolor='white')
    table.spines[:].set_visible(False)
    table.axhspan(5, 6, color='#edf2f6')
    table.hlines([5, 0], 0, 1, color='#bdc9d4', lw=.8)
    columns = [.14, .49, .692, .904]
    for x, label in zip(columns, ['Contrast', r'$\gamma$', r'$a_{\rm far}$', r'$q(1)$']):
        table.text(x, 5.52, label, va='center', ha='left' if x == columns[0] else 'center',
                   color='#223649', fontsize=11, weight='bold')
    for j, row in enumerate(rows.itertuples()):
        c = row.Index
        y = 4.5 - j
        table.plot([.025, .116], [y,y], color=COLORS_BY_LABEL[c], ls=LINES[c], lw=2.5)
        far = f'{row.a_far:.3f}' if c == 'No mask' else '0 (fixed)'
        entries = [c, f'{row.gamma:.3f}', far, f'{row.q1:.2%}']
        for x, label in zip(columns, entries):
            table.text(x, y, label, va='center', ha='left' if x == columns[0] else 'center',
                       color='#223649', fontsize=10.5, weight='bold' if x == columns[-1] else 'normal')


def plot_observation(output=OUTPUT):
    data = pd.read_csv(output / 'parameters.csv', dtype={'condition': str})
    configure_plots()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.55), sharey=True)
    fig.subplots_adjust(left=.068, right=.98, bottom=.145, top=.88, wspace=.115)
    for ax, monkey in zip(axes, ('xixi', 'yaya')):
        rows = data[data.monkey == monkey].set_index('condition', verify_integrity=True).loc[CONDITIONS]
        ax.axvline(1, color='#a8b4bf', lw=1, ls='--', zorder=1)
        ax.axhline(1/6, color='#748290', lw=1, ls=':', zorder=1)
        for row in rows.itertuples():
            fit = joblib.load(ROOT / row.checkpoint)
            j = fit['config']['model']['joint_contrast']['datasets'].index(row.dataset)
            geom = make_geometry(**fit['config']['task'])
            dmax = geom.distances.max() / geom.distances[0, 1]
            p = dict(q_near=row.q_near, a_far=row.a_far, gamma=row.gamma)
            for key, value in p.items():
                values = np.atleast_1d(fit['parameters'][key])
                np.testing.assert_allclose(value, values[j if len(values) > 1 else 0], rtol=1e-12)
            assert row.q_near == 1 and (row.Index == 'No mask' or row.a_far == 0)
            np.testing.assert_allclose(observation_accuracy(1., dmax, **p), row.q1, rtol=1e-12)
            # Both endpoints need resolution, especially the steep No mask tail.
            d = dmax * (1 - np.cos(np.linspace(0., np.pi, 1401))) / 2
            ax.plot(d, observation_accuracy(d, dmax, **p), color=COLORS_BY_LABEL[row.Index],
                    ls=LINES[row.Index], lw=2.35, dash_capstyle='round')
        ax.set_title(monkey.capitalize(), loc='left', fontsize=16, pad=12)
        ax.text(1., 1.035, rf'$q_{{\rm near}}=1$ (fixed)     $D={dmax:.3f}$',
                ha='right', va='bottom', transform=ax.transAxes, fontsize=10.5, color='#465967')
        ax.set(xlim=(0, dmax), ylim=(0, 1.035), xticks=[0, 1, 2, 3, 4, 5, dmax],
               xticklabels=['0','1','2','3','4','5',r'$D$'], yticks=np.arange(6)/5)
        ax.set_xlabel('Distance from fixation (edge lengths)', fontsize=11, labelpad=7)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.text(dmax * .99, .111, 'Chance  16.67%', ha='right', color='#526574', fontsize=10)
        observation_table(ax, rows)
    axes[0].set_ylabel(r'Correct observation probability  $q(d)$', fontsize=11, labelpad=9)
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'observation_qd.{ext}', dpi=210, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    ArgumentParser(description=__doc__).parse_args()
    plot_observation()
