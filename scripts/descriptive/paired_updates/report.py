"""Audit paired validation predictions and compare closed-loop fixation counts."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.paired_updates.fit import (
    GROUPS,
    METHODS,
    OUTPUT,
    SEED,
    build_model,
    choice_metrics,
    initialize,
    load_weights,
    prepare_conditions,
    stop_metrics,
    validation_metrics,
)
from uncertainty.bayesian_dynamic_decision.paired_updates import simulate
from uncertainty.task import make_geometry

CONDITIONS = ['reference', '1', '0.25', '0.125', '0.0625']
LABELS = ['No mask', '1', '0.25', '0.125', '0.0625']
STYLE = {'expected': ('Expected', '#007D73', 's'), 'sampled': ('Sampled K=8', '#B14A25', 'o')}
CAP, REPEATS = 30, 128
METRICS = [
    'fixation_top1',
    'fixation_top2',
    'choice_top1',
    'choice_top2',
    'stop_top1',
    'terminal_stop_top1',
    'continue_top1',
    'fixation_nll',
    'stopping_time_nll',
    'choice_nll',
    'score',
    'count_tv',
]


def audit(pred, trials, labels, metrics):
    np.testing.assert_array_equal(pred['trial_ids'], trials.trial_ids)
    np.testing.assert_array_equal(pred['lengths'], trials.lengths)
    np.testing.assert_array_equal(pred['choice'], labels)
    for key in ('fixation', 'stop', 'choice'):
        p = pred[key + '_log_probabilities']
        np.testing.assert_allclose(np.exp(p).sum(-1), 1.0, atol=1e-10, rtol=0)
    measured = validation_metrics(pred['fixation_log_probabilities'], trials)
    measured.update(
        stop_metrics(torch.as_tensor(pred['stop_log_probabilities']), torch.tensor(trials.lengths))
    )
    choice = choice_metrics(torch.as_tensor(pred['choice_log_probabilities']), torch.as_tensor(labels))
    measured.update({'choice_' + key: value for key, value in choice.items()})
    measured['score'] = sum(measured[key + '_nll'] for key in ('fixation', 'stopping_time', 'choice'))
    for key, x in measured.items():
        np.testing.assert_allclose(x, metrics[key], atol=1e-10, rtol=0)


def check_records(a, b):
    for key in ['split', 'replay_seeds', 'initial', 'parameter_count', 'init_seed', 'selection_seed']:
        assert a[key] == b[key], key
    for key, val in a['initial_state_dict'].items():
        np.testing.assert_array_equal(val, b['initial_state_dict'][key])
    for r in (a, b):
        cfg = r['config']['training']
        assert r['schema_version'] == 'paired-belief-updates-v1'
        assert r['epochs'] == len(r['history']) == cfg['max_epochs']
        assert cfg['train_draws'] == (8 if r['method'] == 'sampled' else 0)
        assert cfg['terminal_weight'] == cfg['choice_weight'] == 2
        assert all(np.isfinite(e['train_loss'] + e['mean_grad_norm']) for e in r['history'])
        best = min((x for x in r['history'] if 'score' in x), key=lambda x: x['score'])
        assert best['epoch'] == r['best_epoch']
        assert min(r['parameters']['count_weight']) >= 1e-6


def closed_loop(path, model, values, trials, j, smoke):
    repeats = 2 if smoke else REPEATS
    # Same trial order, same sensory and action uniforms for paired comparisons.
    output = simulate(model, values.repeat(repeats, 1), j, SEED, CAP)
    arrays = {k: v.cpu().numpy().reshape(repeats, len(values), *v.shape[1:]) for k, v in output.items()}
    if not smoke:
        np.savez_compressed(path / 'simulation.npz', trial_ids=trials.trial_ids, seed=SEED, cap=CAP, **arrays)
    counts = arrays['lengths']
    observed = trials.lengths
    support = max(CAP, int(observed.max()))

    def pmf(x):
        return np.bincount(x.flatten(), minlength=support + 1) / x.size

    real, generated = pmf(observed), pmf(counts)
    return (
        dict(
            observed_mean=observed.mean(),
            mean_count=counts.mean(),
            truncation=arrays['truncated'].mean(),
            count_tv=0.5 * np.abs(real - generated).sum(),
        ),
        pd.DataFrame(dict(count=np.arange(support + 1), observed=real, simulated=generated)),
    )


@torch.no_grad()
def collect(root, device, smoke):
    rows, dist, curves = [], [], []
    for monkey in ('xixi', 'yaya'):
        for group in GROUPS:
            folders = {key: root / key / monkey / group for key in METHODS}
            if smoke:
                fits = {key: initialize(monkey, group, key)[1] for key in METHODS}
            else:
                fits = {key: joblib.load(folder / 'fit.joblib') for key, folder in folders.items()}
                check_records(*fits.values())
            prepared, data = prepare_conditions(
                fits['sampled'], ('validation',), device, trial_limit=8 if smoke else None
            )
            geom = make_geometry(**fits['expected']['config']['task'])
            dmax = float(geom.distances.max() / geom.distances[0, 1])
            for method, rec in fits.items():
                model = build_model(rec['config']).to(device).eval()
                if not smoke:
                    load_weights(model, rec)
                    for key, x in model.settings().items():
                        np.testing.assert_allclose(x, rec['parameters'][key], rtol=1e-12, atol=1e-12)
                    for e in rec['history']:
                        curves.append(
                            dict(
                                method=method,
                                monkey=monkey,
                                group=group,
                                epoch=e['epoch'],
                                train_loss=e['train_loss'],
                                validation_score=e.get('score', np.nan),
                            )
                        )
                params = model.settings()
                for j, (name, parts) in enumerate(data.items()):
                    trials = prepared[name]['subsets']['validation']['trials']
                    d = parts['validation']
                    out = folders[method] / 'validation' / name
                    contrast = rec['config']['model']['joint_contrast']['contrasts'][j]
                    metrics = {}
                    if not smoke:
                        metrics = dict(rec['final_by_condition'][name])
                        pred = joblib.load(out / 'predictions.joblib')
                        audit(pred, trials, d.choices.cpu().numpy(), metrics)
                        if method == 'sampled':
                            metrics['terminal_ess_p10'], metrics['terminal_ess_median'] = np.quantile(
                                pred['ess'], [0.1, 0.5]
                            )
                    behavior, pmf = closed_loop(out, model, d.value_indices, trials, j, smoke)
                    q1 = float(model.belief.observation_kernels(j)[0, 0].diagonal().mean())
                    fields = {k: v[j] if isinstance(v, list) else v for k, v in params.items()}
                    rows.append(
                        dict(
                            monkey=monkey,
                            contrast=contrast,
                            group=group,
                            method=method,
                            dataset=name,
                            trials=len(trials.lengths),
                            fixations=int(trials.lengths.sum()),
                            epoch=rec.get('best_epoch'),
                            epochs=rec['epochs'],
                            dmax=dmax,
                            q1=q1,
                            **fields,
                            **metrics,
                            **behavior,
                        )
                    )
                    dist.append(pmf.assign(monkey=monkey, contrast=contrast, method=method))
    return pd.DataFrame(rows), pd.concat(dist, ignore_index=True), pd.DataFrame(curves)


def save(fig, out, name):
    for ax in fig.axes:
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', alpha=0.18, lw=0.6)
        ax.set_axisbelow(True)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=170, bbox_inches='tight')
    plt.close(fig)


def plot(table, counts, out):
    metrics = [
        ('fixation_top1', 'Next fixation'),
        ('choice_top1', 'Path choice'),
        ('stop_top1', 'STOP overall'),
        ('terminal_stop_top1', 'Terminal STOP'),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 6.6), sharey='col', layout='constrained')
    for i, monkey in enumerate(('xixi', 'yaya')):
        axes[i, 0].set_ylabel(monkey.capitalize(), weight='bold', fontsize=12)
        for j, (key, label) in enumerate(metrics):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(label, weight='bold', pad=9)
            for method, (name, col, marker) in STYLE.items():
                vals = table[(table.monkey == monkey) & (table.method == method)].set_index('contrast')
                ax.plot(
                    range(5), vals.loc[CONDITIONS, key], color=col, marker=marker, label=name, lw=1.8, ms=5
                )
            ax.set_xticks(range(5), LABELS, fontsize=9)
            ax.set_xlim(-0.45, 4.32)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if key == 'terminal_stop_top1':
                ax.set_yticks(np.arange(0.66, 0.85, 0.03))
            ax.margins(y=0.20)
    axes[0, 0].legend(frameon=False, fontsize=9, loc='best')
    save(fig, out, 'accuracy')
    for count in (False, True):
        fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.6), sharey=not count, layout='constrained')
        for i, monkey in enumerate(('xixi', 'yaya')):
            axes[i, 0].set_ylabel(monkey.capitalize(), weight='bold', fontsize=12)
            for j, c in enumerate(CONDITIONS):
                ax = axes[i, j]
                if i == 0:
                    ax.set_title(LABELS[j] if j == 0 else 'c = ' + c, weight='bold', pad=8)
                for method, (name, col, marker) in STYLE.items():
                    row = table[
                        (table.monkey == monkey) & (table.contrast == c) & (table.method == method)
                    ].iloc[0]
                    if count:
                        sub = counts[
                            (counts.monkey == monkey) & (counts.contrast == c) & (counts.method == method)
                        ]
                        if method == 'expected':
                            ax.plot(sub['count'], sub.observed, color='#222831', label='Observed', lw=2.2)
                        ax.plot(
                            sub['count'],
                            sub.simulated,
                            label=name,
                            color=col,
                            lw=1.65,
                            linestyle='--' if method == 'sampled' else '-',
                        )
                    else:
                        x = np.linspace(0, row.dmax, 301)
                        ax.plot(
                            x, 1 / 6 + 5 / 6 * (1 - x / row.dmax) ** row.gamma, color=col, label=name, lw=2
                        )
                        ax.scatter(1, row.q1, color=col, marker=marker, s=24, zorder=3)
                        ax.text(
                            0.29 if j == 0 else 0.97,
                            (0.31 if j == 0 else 0.71) - 0.12 * (method == 'sampled'),
                            f'q(1)  {row.q1:.1%}',
                            transform=ax.transAxes,
                            ha='left' if j == 0 else 'right',
                            color=col,
                        )
                if not count:
                    ax.set_ylim(0.12, 1.03)
                    ax.axvline(1, color='#889398', lw=0.7, ls=':', zorder=0)
                    ax.set_xticks(range(6))
                else:
                    ax.set_xlim(-0.3, CAP + 0.3)
                    ax.set_ylim(bottom=0)
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0, 0].legend(loc='upper right', frameon=False, fontsize=8)
        fig.supxlabel('Fixation count' if count else 'Distance in branch lengths', fontsize=11)
        save(fig, out, 'fixation_counts' if count else 'observation')


def plot_history(curves, out):
    # Both objectives use the same split within a column, but have different scales.
    fig, axes = plt.subplots(4, 3, figsize=(12, 9.6), sharex=True, layout='constrained')
    for i, monkey in enumerate(('xixi', 'yaya')):
        for j, group in enumerate(GROUPS):
            panel = curves[(curves.monkey == monkey) & (curves.group == group)]
            for k, (metric, label) in enumerate(
                (('train_loss', 'Training loss'), ('validation_score', 'Validation NLL'))
            ):
                ax = axes[2 * i + k, j]
                if k == 0:
                    ax.set_title(
                        monkey.capitalize() + '  ·  ' + ['No mask', 'c = 1', 'Three low contrasts'][j],
                        fontsize=11,
                    )
                if j == 0:
                    ax.set_ylabel(label)
                for method, (name, color, _) in STYLE.items():
                    xy = panel[panel.method == method].dropna(subset=[metric])
                    ax.plot(xy.epoch, xy[metric], color=color, label=name, lw=1.25)
                    if k == 1:
                        best = xy.loc[xy[metric].idxmin()]
                        ax.scatter(best.epoch, best[metric], color=color, s=25, zorder=4)
                ax.set_xticks([0, 250, 500, 750, 1000])
    axes[0, 0].legend(frameon=False, fontsize=9, loc='upper right')
    fig.supxlabel('Epoch', fontsize=11)
    save(fig, out, 'convergence')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--device', default='cuda')
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    table, counts, curves = collect(args.output, args.device, args.smoke_test)
    if args.smoke_test:
        print('Simulation checks', len(table))
        return
    out = args.output / 'summary'
    out.mkdir(exist_ok=True)
    table.to_csv(out / 'validation.csv', index=False)
    counts.to_csv(out / 'fixation_counts.csv', index=False)
    curves.to_csv(out / 'history.csv', index=False)
    summary = table.groupby(['monkey', 'method'])[METRICS].mean()
    summary.to_csv(out / 'condition_means.csv')
    print(summary.round(5).to_string())
    plot(table, counts, out)
    plot_history(curves, out)


if __name__ == '__main__':
    main()
