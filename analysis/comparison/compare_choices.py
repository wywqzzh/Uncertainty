"""Compare all three choice readouts on paired validation trials, preserving the original reports."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from analysis.comparison.paired import CAP, CONDITIONS, LABELS, METRICS, REPEATS, closed_loop, save
from uncertainty.data.datasets import prepare_conditions
from uncertainty.evaluation.validation import audit
from uncertainty.experiments.integrity import state_digest
from uncertainty.experiments.paired import build_model, initialize, load_weights
from uncertainty.experiments.registry import CHOICES, EXPECTED_OUTPUT, GROUPS, OUTPUT, SEED, fit_dir

STYLE = {
    'path': ('Path mean & entropy', '#59667E', 'o'),
    'depth': ('Depth weights', '#00796B', '^'),
    'node': ('Node weights', '#BD4C1B', 's'),
}


def check_fit(rec, reference, scope):
    assert rec['config']['model'].get('choice_scope', 'path') == scope
    assert (
        rec['method'] == reference['method']
        and rec['epochs'] == len(rec['history']) == rec['config']['training']['max_epochs']
    )
    for field in ('monkey', 'group', 'split', 'init_seed', 'selection_seed', 'replay_seeds'):
        assert rec[field] == reference[field], field
    assert rec['config']['training'] == reference['config']['training']
    assert rec['config']['training']['train_draws'] == (8 if rec['method'] == 'sampled' else 0)
    assert (
        rec['parameter_count'] - reference['parameter_count'] == {'path': 0, 'depth': 4, 'node': 26}[scope]
    )
    for key, value in rec['initial_state_dict'].items():
        if key != 'log_choice':
            np.testing.assert_array_equal(value, reference['initial_state_dict'][key])
    best = min((r for r in rec['history'] if 'score' in r), key=lambda r: r['score'])
    assert rec['best_epoch'] == best['epoch']
    assert all(np.isfinite(e['train_loss'] + e['mean_grad_norm']) for e in rec['history'])


def saved_simulation(folder, trials, record):
    with np.load(folder / 'simulation.npz') as sim:
        np.testing.assert_array_equal(sim['trial_ids'], trials.trial_ids)
        if "state_sha256" in sim and sim["state_sha256"].item() != state_digest(record['state_dict']):
            raise ValueError(f"Stale simulation for {folder}")
        if sim['seed'] != SEED or sim['cap'] != CAP:
            raise ValueError(f"Incorrect simulation settings for {folder}")
        lengths = sim['lengths']
        assert lengths.shape == (REPEATS, len(trials.trial_ids))
        np.testing.assert_array_equal(lengths, (sim['fixations'] > 0).sum(-1))
        np.testing.assert_array_equal(sim['truncated'], sim['choice'] < 0)
        support = max(CAP, int(trials.lengths.max())) + 1
        p = np.bincount(lengths.ravel(), minlength=support) / lengths.size
        q = np.bincount(trials.lengths, minlength=support) / len(trials.lengths)
        return dict(
            count_tv=np.abs(p - q).sum() / 2,
            mean_count=lengths.mean(),
            observed_mean=trials.lengths.mean(),
            truncation=sim['truncated'].mean(),
        )


@torch.no_grad()
def collect(root, device, smoke, method='sampled'):
    rows, params, curves = [], [], []
    for monkey in ('xixi', 'yaya'):
        for group in GROUPS:
            if smoke:
                _, reference = initialize(monkey, group, method, unit_weights=method == 'expected')
            else:
                reference = joblib.load(fit_dir(root, method, monkey, group) / 'fit.joblib')
                assert reference['method'] == method
            prepared, data = prepare_conditions(
                reference, ('validation',), device, trial_limit=8 if smoke else None
            )
            for scope in CHOICES:
                folder = fit_dir(root, method, monkey, group, scope)
                if smoke:
                    model, rec = initialize(
                        monkey, group, method, choice=scope, unit_weights=method == 'expected'
                    )
                else:
                    rec = joblib.load(folder / 'fit.joblib')
                    check_fit(rec, reference, scope)
                    model = build_model(rec['config'])
                    load_weights(model, rec)
                model.to(device).eval()
                state = model.settings()
                meta = dict(monkey=monkey, group=group, scope=scope)
                for idx, (a, p) in enumerate(
                    zip(np.atleast_1d(state['alpha']), np.atleast_1d(state['penalty'])), 1
                ):
                    params.append(dict(**meta, index=idx, mean_weight=a, entropy_weight=-p))
                for h in rec['history']:
                    curves.append(
                        dict(
                            **meta,
                            epoch=h['epoch'],
                            train_loss=h['train_loss'],
                            validation_score=h.get('score', np.nan),
                        )
                    )
                for j, (name, parts) in enumerate(data.items()):
                    trials = prepared[name]['subsets']['validation']['trials']
                    d = parts['validation']
                    path = folder / 'validation' / name
                    contrast = rec['config']['model']['joint_contrast']['contrasts'][j]
                    if smoke:
                        closed_loop(path, model, d.value_indices, trials, j, True)
                        continue
                    scores = rec['final_by_condition'][name]
                    pred = joblib.load(path / 'predictions.joblib')
                    audit(pred, trials, d.choices.cpu().numpy(), scores)
                    if not (path / 'simulation.npz').exists():
                        closed_loop(path, model, d.value_indices, trials, j, False)
                    sim = saved_simulation(path, trials, rec)
                    trial_nll = scores['score'] + scores['fixation_nll'] * (trials.lengths.mean() - 1)
                    q1 = float(model.belief.observation_kernels(j)[0, 0].diagonal().mean())
                    rows.append(
                        dict(
                            **meta,
                            contrast=contrast,
                            dataset=name,
                            trials=len(trials.lengths),
                            fixations=int(trials.lengths.sum()),
                            epoch=rec['best_epoch'],
                            parameter_count=rec['parameter_count'],
                            q1=q1,
                            retention=state['retention'],
                            gamma=state['gamma'][j],
                            full_trial_nll=trial_nll,
                            **scores,
                            **sim,
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(params), pd.DataFrame(curves)


def plot(df, out):
    metrics = [
        ('fixation_top1', 'Next fixation'),
        ('choice_top1', 'Path choice'),
        ('stop_top1', 'STOP overall'),
        ('terminal_stop_top1', 'Terminal STOP'),
        ('fixation_nll', 'Fixation NLL'),
        ('choice_nll', 'Choice NLL'),
        ('stopping_time_nll', 'Stopping time NLL'),
        ('score', 'Combined score'),
    ]
    for i, filename in enumerate(('accuracy', 'nll')):
        fig, axes = plt.subplots(2, 4, figsize=(15, 6.9), sharey='col')
        fig.subplots_adjust(left=0.062, right=0.99, wspace=0.26, hspace=0.24, top=0.86, bottom=0.07)
        for row, monkey in enumerate(('xixi', 'yaya')):
            axes[row, 0].set_ylabel(monkey.capitalize(), weight='bold', fontsize=12)
            for ax, (key, label) in zip(axes[row], metrics[i * 4 : i * 4 + 4]):
                if row == 0:
                    ax.set_title(label, weight='bold', pad=9)
                for k, (title, color, marker) in STYLE.items():
                    vals = (
                        df[(df.monkey == monkey) & (df.scope == k)]
                        .set_index('contrast')
                        .loc[CONDITIONS, key]
                    )
                    ax.plot(range(5), vals, color=color, marker=marker, label=title, lw=1.65, ms=5)
                ax.set_xticks(range(5), LABELS, fontsize=9)
                ax.set_xlim(-0.44, 4.32)
                ax.margins(y=0.13)
                if i == 0:
                    ax.yaxis.set_major_formatter(PercentFormatter(1))
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False)
        save(fig, out, filename)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--expected-unit', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    args.output = args.output or (EXPECTED_OUTPUT if args.expected_unit else OUTPUT)
    torch.set_num_threads(1)
    table, params, curves = collect(
        args.output, args.device, args.smoke_test, 'expected' if args.expected_unit else 'sampled'
    )
    if args.smoke_test:
        print('Readout & simulation smoke test passed')
        return
    out = args.output / 'choice_comparison'
    out.mkdir(exist_ok=True)
    assert len(table) == 30 and table.groupby('dataset').scope.nunique().eq(3).all()
    table.to_csv(out / 'validation.csv', index=False)
    params.to_csv(out / 'weights.csv', index=False)
    curves.to_csv(out / 'history.csv', index=False)
    keys = METRICS + ['full_trial_nll', 'mean_count', 'observed_mean', 'truncation']
    for by, filename in [
        (['scope'], 'overall'),
        (['monkey', 'scope'], 'subjects'),
        (['group', 'scope'], 'groups'),
    ]:
        summary = table.groupby(by)[keys].mean()
        summary.to_csv(out / f'{filename}.csv')
        if filename == 'overall':
            print(summary.round(5).to_string())
    plot(table, out)


if __name__ == '__main__':
    main()
