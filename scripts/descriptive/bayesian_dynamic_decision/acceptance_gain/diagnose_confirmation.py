"""Post-hoc uncertainty/return-to-node audit using frozen TRAIN and VALIDATION.

The minimum-entropy hypothesis was identified in representation probes; this
is exploratory validation, not an untouched TEST or a new production model.
"""

import argparse
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import json
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import OUTPUT, checkpoint_path, prepare_conditions
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.diagnose import evaluate
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.diagnose_representation import fit_linear


def history_features(record):
    """Counts use only the fixation prefix through the current state."""
    _, tensors = prepare_conditions(record, ('train', 'validation'), 'cpu')
    frames = []
    for dataset, subsets in tensors.items():
        for subset, values in subsets.items():
            sequences, lengths = values.fixations.numpy(), values.lengths.numpy()
            n = len(lengths)
            counts = np.zeros((n, 14), dtype=int)
            for time in range(sequences.shape[1] + 1):
                previous = np.zeros(n, dtype=int) if time == 0 else sequences[:, time - 1]
                active = lengths >= time
                if time:
                    counts[np.arange(n)[active], previous[active] - 1] += 1
                revisit = (previous > 0) & (counts[np.arange(n), np.maximum(previous - 1, 0)] >= 2)
                frames.append(pd.DataFrame(dict(dataset=dataset, subset=subset,
                    trial=np.arange(n)[active], time=time, revisit=revisit[active],
                    any_repeat=(counts.max(1) >= 2)[active], unique=(counts > 0).sum(1)[active])))
    return pd.concat(frames, ignore_index=True)


def scores_and_metrics(frame, output):
    train = frame.subset.eq('train').to_numpy()
    mg = frame[['m', 'gain']].to_numpy()
    candidates = dict(mg=mg, mean_entropy=np.c_[mg, frame.node_entropy],
        min_entropy=np.c_[mg, frame.min_h], time=np.c_[mg, frame.time],
        min_entropy_time=np.c_[mg, frame.min_h, frame.time],
        revisit=np.c_[mg, frame.revisit], min_entropy_revisit=np.c_[mg, frame.min_h, frame.revisit])
    scores, rows, parameters = {}, [], {}
    for name, features in candidates.items():
        predict, parameters[name] = fit_linear(features[train], frame.terminal.to_numpy()[train], frame.weight.to_numpy()[train])
        scores[name] = predict(features)
        for dataset in ['all', *frame.dataset.unique()]:
            mask = ~train
            if dataset != 'all':
                mask = mask & frame.dataset.eq(dataset).to_numpy()
            metrics = evaluate(frame.loc[mask], scores[name][mask])
            metrics['stopping_nll'] *= frame.dataset.nunique() if dataset != 'all' else 1
            rows.append(dict(probe=name, dataset=dataset, **metrics))
    # This learned probe has the same sign constraints as the proposed simple extension.
    coefficient = parameters['min_entropy']['coefficient']
    assert coefficient[0] > 0 and coefficient[1] < 0 and coefficient[2] < 0
    (output / 'confirmation_parameters.json').write_text(json.dumps(parameters, indent=2) + '\n')
    pd.DataFrame(rows).to_csv(output / 'confirmation_metrics.csv', index=False)
    return scores, pd.DataFrame(rows)


def summarize(frame, scores, output):
    validation = frame[frame.subset == 'validation']
    rows, strata, bootstrap = [], [], []
    for dataset, part in validation.groupby('dataset', sort=False):
        for terminal, selected in part.groupby('terminal'):
            rows.append(dict(dataset=dataset, terminal=bool(terminal), n=len(selected),
                revisit=float(selected.revisit.mean()), root=float(selected.previous.isin([1, 2]).mean()),
                revisit_root=float((selected.revisit & selected.previous.isin([1, 2])).mean()),
                min_h=float(selected.min_h.mean())))
        for time, selected in part.groupby('time'):
            if selected.terminal.nunique() == 2:
                strata.append(dict(dataset=dataset, time=int(time), n=len(selected),
                    terminal=int(selected.terminal.sum()), auc_min_h=roc_auc_score(selected.terminal, -selected.min_h),
                    auc_m=roc_auc_score(selected.terminal, selected.m), auc_gain=roc_auc_score(selected.terminal, -selected.gain)))
        indices = part.index.to_numpy()
        target = part.terminal.to_numpy()
        trial_ids, trial_index = np.unique(part.trial, return_inverse=True)
        n = len(trial_ids)
        old, new = scores['mg'][indices], scores['min_entropy'][indices]
        difference = np.logaddexp(0, new) - target * new - np.logaddexp(0, old) + target * old
        trial_nll = np.bincount(trial_index, weights=difference, minlength=n)
        recall = np.bincount(trial_index, weights=target * ((new > 0).astype(float) - (old > 0)), minlength=n)
        rng = np.random.default_rng(1234)
        draws = rng.integers(n, size=(2000, n))
        for name, values in [('stop_nll_change', trial_nll), ('terminal_recall_change', recall)]:
            lo, hi = np.quantile(values[draws].mean(1), [.025, .975])
            bootstrap.append(dict(dataset=dataset, metric=name, difference=float(values.mean()), low=float(lo), high=float(hi)))
    pd.DataFrame(rows).to_csv(output / 'history_signals.csv', index=False)
    pd.DataFrame(strata).to_csv(output / 'within_time_auc.csv', index=False)
    pd.DataFrame(bootstrap).to_csv(output / 'confirmation_bootstrap.csv', index=False)


def plot(frame, metrics, representation_metrics, output):
    dataset = 'Xixi_mask_bhv-c0.0625_dedup'
    selected = metrics[metrics.dataset == dataset].set_index('probe')
    old = representation_metrics.query('source == "baseline" and probe == "saved" and subset == "validation"')
    old = old[old.dataset == dataset].iloc[0]
    nn = representation_metrics.query('source == "candidate" and probe == "mlp_nodes" and subset == "validation"')
    nn = nn[nn.dataset == dataset].iloc[0]
    choices = [selected.loc[k] for k in ('mg', 'time', 'mean_entropy', 'min_entropy')] + [nn, old]
    labels = ['Acceptance\n+ gain', '+ Count', '+ Mean\nentropy', '+ Minimum\nentropy', 'Frozen\n28–16–2', 'Old\nbaseline']
    colors = ['#999999', '#D6A44A', '#7D9EB8', '#D65F43', '#387CA3', '#5A5A5A']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for ax, metric, title in zip(axes[0], ['terminal_accuracy', 'continue_accuracy'],
            ['Terminal STOP recall', 'False STOP among continue states']):
        values = np.array([row[metric] for row in choices])
        if metric == 'continue_accuracy':
            values = 1. - values
        ax.bar(np.arange(len(values)), values, color=colors, width=.7)
        for i, value in enumerate(values):
            ax.text(i, value + (.008 if metric == 'terminal_accuracy' else .001), f'{value:.1%}', ha='center', fontsize=9)
        ax.set_xticks(np.arange(len(values)), labels, fontsize=9)
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, .65 if metric == 'terminal_accuracy' else .08)
    part = frame[(frame.dataset == dataset) & (frame.subset == 'validation')]
    bins = np.array([0, .1, .125, .15, .175, .2, .25, .3, .4, 1.01])
    risk_rows = []
    for start, color in zip((3, 5, 7, 9), ('#4477AA', '#66AA77', '#CC8844', '#AA4477')):
        group = part[part.time.between(start, start + 1)].copy()
        group['bin'] = pd.cut(group.min_h, bins, include_lowest=True)
        result = group.groupby('bin', observed=True).agg(x=('min_h', 'mean'), y=('terminal', 'mean'), n=('terminal', 'size'))
        result = result[result.n >= 20]
        axes[1, 0].plot(result.x, result.y, 'o-', color=color, label=f't={start}–{start+1}')
        risk_rows.append(result.assign(time_group=f'{start}-{start+1}').reset_index())
    axes[1, 0].set(xlabel='Minimum node entropy', ylabel='Observed STOP fraction', xlim=(.08, .4), ylim=(0, 1))
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].legend(loc='upper right', frameon=False)
    signals = pd.read_csv(output / 'history_signals.csv')
    datasets = list(frame.dataset.unique())
    for terminal, color, label in ((False, '#4477AA', 'Continue'), (True, '#D65F43', 'Terminal')):
        y = signals[signals.terminal == terminal].set_index('dataset').loc[datasets, 'revisit']
        axes[1, 1].plot(np.arange(5), y, 'o-', color=color, label=label)
    axes[1, 1].set_xticks(np.arange(5), ['Reference', '1', '0.25', '0.125', '0.0625'])
    axes[1, 1].set(xlabel='Contrast', ylabel='Current fixation revisits a seen node', ylim=(0, .8))
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].legend(loc='upper left', frameon=False)
    for label, ax in zip('abcd', axes.flat):
        ax.text(-.1, 1.04, label, transform=ax.transAxes, weight='bold', fontsize=13)
    fig.savefig(output / '1_confirmation_diagnosis.png', dpi=200)
    fig.savefig(output / '1_confirmation_diagnosis.pdf')
    plt.close(fig)
    pd.concat(risk_rows).to_csv(output / 'minimum_entropy_conditional_stop.csv', index=False)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    path = checkpoint_path(OUTPUT, 'xixi_bhv', True)
    output = path.parent / 'diagnosis' / 'representation'
    saved = joblib.load(output / 'features.joblib')
    source = saved['frame']
    frame = source[source.source == 'candidate'].copy()
    history = history_features(joblib.load(path))
    frame = frame.merge(history, on=['dataset', 'subset', 'trial', 'time'], validate='one_to_one')
    frame['min_h'] = frame[[f'h{i}' for i in range(1, 15)]].min(axis=1)
    scores, metrics = scores_and_metrics(frame, output)
    summarize(frame, scores, output)
    old = source[(source.source == 'baseline') & (source.subset == 'validation')]
    old = old[['dataset', 'subset', 'trial', 'time', 'saved_score']].rename(columns={'saved_score': 'baseline_score'})
    paired = frame.merge(old, on=['dataset', 'subset', 'trial', 'time'], validate='one_to_one')
    rows = []
    for dataset, part in paired.groupby('dataset', sort=False):
        terminal = part[part.terminal]
        for revisit, selected in terminal.groupby('revisit'):
            rows.append(dict(dataset=dataset, revisit=bool(revisit), n=len(selected),
                baseline_terminal_recall=float((selected.baseline_score > 0).mean()),
                fraction_of_correct_terminals=float((selected.baseline_score > 0).sum() / (terminal.baseline_score > 0).sum())))
    pd.DataFrame(rows).to_csv(output / 'baseline_by_revisit.csv', index=False)
    plot(frame, metrics, pd.read_csv(output / 'metrics.csv'), output)
    joblib.dump(dict(frame=frame, scores=scores), output / 'confirmation.joblib', compress=3)
    (output / 'confirmation_status.json').write_text(json.dumps(dict(status='complete', test_opened=False,
        production_model_changed=False, new_coefficient_count=1,
        feature='minimum of 14 normalized node entropies',
        selection_note='Post-hoc hypothesis from exploratory TRAIN/VALIDATION probes; not confirmatory TEST evidence.',
        loss='Equal-condition full stopping-time NLL per trial; no class weighting.'), indent=2) + '\n')


if __name__ == '__main__':
    main()
