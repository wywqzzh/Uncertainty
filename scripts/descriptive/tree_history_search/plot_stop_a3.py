"""Compare expected and sampled belief updates on the same validation tasks."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

CONDITIONS = ['No mask', '1', '0.25', '0.125', '0.0625']
COMPARISON = {'path_entropy': ('Expected update', '#213251'),
              'A3': ('Sampled update', '#be5717')}
ACCURACIES = {'fixation_top1': 'Fixation Top-1', 'choice_top1': 'Path choice Top-1',
              'stop_top1': 'Overall STOP accuracy', 'terminal_stop_top1': 'Terminal STOP recall'}
COEFFICIENTS = {'stop_bias': 'Bias  $b$', 'policy_confirmation_weight': 'Node certainty  $\\eta_N$',
                'path_confirmation_weight': 'Path certainty  $\\eta_P$', 'count_weight': 'Fixation count  $\\beta$'}


def finish(fig, first, output, name, legend_columns):
    fig.legend(*first.get_legend_handles_labels(),ncol=legend_columns,loc='upper center',
               bbox_to_anchor=(.5,.947),frameon=False,columnspacing=1.65,handlelength=2.65)
    for ext in ('png','pdf'):
        fig.savefig(output/f'{name}.{ext}',dpi=190)
    plt.close(fig)


def plot_counts(results, output, monkey):
    fig, axes = plt.subplots(2,5,figsize=(17.7,6.8))
    fig.subplots_adjust(left=.052,right=.99,top=.83,bottom=.11,wspace=.24,hspace=.33)
    fig.suptitle(f'{monkey.capitalize()}   /   Stopping and exploration',x=.052,y=.98,ha='left',weight='bold',fontsize=15)
    mask_limit = max(14, *(hazard.index[hazard.n>=10].max() for _,hazard,_ in
                          (results[c] for c in CONDITIONS[1:])))
    mask_tail = max(15, 3 * int(np.ceil(mask_limit / 3)))
    for col,c in enumerate(CONDITIONS):
        _, hazard, pmf = results[c]
        title = 'No mask' if not col else f'Contrast {c}'
        axes[0,col].set_title(title,loc='left',pad=8)
        tail = 8 if not col else mask_tail
        shown = pmf[list(COMPARISON)+['observed']].iloc[:tail+1].copy()
        shown.iloc[-1] = pmf[shown.columns].iloc[tail:].sum()
        for row,table in enumerate((hazard[hazard.n>=10],shown)):
            ax = axes[row,col]
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            for label, (name, color) in ({'observed': ('Observed', '#191d22')} | COMPARISON).items():
                ref = label == 'path_entropy'
                ax.plot(table.index, table[label], label=name, color=color,
                        marker={'observed': 'o', 'path_entropy': 'D', 'A3': 's'}[label],
                        ms=4 if ref else 3.4, mfc='white' if ref else color,
                        lw=1.7, ls='-.' if ref else '-', zorder=4 if label=='observed' else 3)
            if row:
                step = 3 if col else 2
                ax.set_xticks(range(0,tail+1,step), [*map(str,range(0,tail,step)), f'{tail}+'])
                ax.set_xlabel('Number of fixations')
                ax.set_ylim(-.008,.26 if col else .53)
                ax.set_yticks(np.arange(6)*(.05 if col else .10))
            else:
                ax.set_xticks(range(0,mask_limit+1,2) if col else range(6))
                ax.set_xlim(-.32,mask_limit+.32 if col else 5.25)
                ax.set_ylim(-.03,1.03)
                ax.set_xlabel('Completed fixations')
            if col>1:
                ax.tick_params(labelleft=False)
    axes[0,0].set_ylabel('Conditional STOP')
    axes[1,0].set_ylabel('Fraction of trials')
    finish(fig, axes[0,0], output, 'stop_by_count',len(COMPARISON)+1)


def configure_plots():
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.grid':True,'axes.grid.axis':'y','axes.axisbelow':True,
                         'grid.color':'#e1e6eb','grid.linewidth':.7,'axes.edgecolor':'#81909b',
                         'axes.titleweight':'bold','axes.titlesize':11,'pdf.fonttype':42})


def plot_comparison(table, output, monkey, *, parameters=False):
    fields = COEFFICIENTS if parameters else ACCURACIES
    title = 'STOP coefficients' if parameters else 'Validation accuracy'
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8))
    fig.subplots_adjust(left=.074, right=.975, top=.835, bottom=.085, wspace=.20, hspace=.36)
    fig.suptitle(f'{monkey.capitalize()}   /   {title}', x=.074, y=.984, ha='left', weight='bold', fontsize=15)
    for ax, (key, label) in zip(axes.flat, fields.items()):
        ax.set_title(label, loc='left', pad=9)
        ax.axvspan(-.46, .46, color='#f0f3f7', zorder=0)
        series = table[key].unstack('variant').loc[CONDITIONS]
        for tag, (name, color) in COMPARISON.items():
            values = series[tag].to_numpy()
            if key == 'count_weight' and tag == 'path_entropy':
                # The original STOP rule contains no elapsed-count term.
                continue
            offset = 0. if key == 'count_weight' else (.07 if tag == 'A3' else -.07)
            style = dict(color=color, lw=1.85, ms=5.5, mew=1.35,
                         marker='s' if tag == 'A3' else 'D',
                         mfc=color if tag == 'A3' else 'white',
                         ls='-' if tag == 'A3' else '-.')
            ax.plot(np.arange(1,5)+offset, values[1:], label=name, **style)
            ax.plot([offset*1.65], values[:1], **style)
        if parameters:
            for i, c in enumerate(CONDITIONS):
                y = table.loc[(c,'A3'), key]
                above = key == 'count_weight' or y >= series.loc[c,'path_entropy']
                x = i if key == 'count_weight' else (i+.07 if i else .1155)
                ax.annotate(f'{y:.3f}', (x, y),
                            xytext=(0, 9 if above else -10), textcoords='offset points',
                            va='bottom' if above else 'top', ha='center', fontsize=9, color='#924310')
            if key == 'count_weight':
                ax.text(.98,.93,f"{COMPARISON['A3'][0]} only", transform=ax.transAxes,
                        ha='right', va='top', color='#526276', fontsize=9)
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            if key == 'fixation_top1':
                ax.yaxis.set_major_locator(MultipleLocator(.03))
        ax.set_xticks(range(5), CONDITIONS)
        ax.set_xlim(-.46, 4.42)
        ax.margins(y=.16 if parameters else .11)
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel('Contrast')
    finish(fig, axes[0,0], output, 'stop_parameters' if parameters else 'validation_by_contrast',
           len(COMPARISON))


def plot_report(results, output, monkey):
    configure_plots()
    table = pd.concat({c: frames[0] for c, frames in results.items()}, names=['condition', 'variant'])
    plot_comparison(table, output, monkey)
    plot_comparison(table, output, monkey, parameters=True)
    plot_counts(results, output, monkey)
