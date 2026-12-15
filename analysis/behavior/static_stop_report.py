"""Summarize the exhaustive STOP screen on held-out validation histories."""

from argparse import ArgumentParser

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from analysis.behavior.static_stop import BASE, KEYS, NAMES, ORIGINAL, TERMS, features
from uncertainty.data.datasets import prepare_conditions
from uncertainty.experiments.paired import build_model, load_weights
from uncertainty.experiments.registry import GROUPS, OUTPUT, SEED

ROOT = OUTPUT / 'static_stop'
FULL = NAMES[-1]
METHODS = ('expected', 'sampled')
TITLES = ('Expected update', 'Sampled update · K = 8')
METRICS = ['stop_nll', 'terminal', 'continuing', 'overall']
CAP, REPS = 30, 128


@torch.no_grad()
def simulate_counts(model, values, j, coefficients):
    """Roll out one common potential gaze sequence, stopping each rule at its own first hit."""
    device = values.device
    w = torch.as_tensor(coefficients.T.copy(), device=device)
    values = values.repeat(REPS, 1)
    n = len(values)
    rng = torch.Generator(device=device).manual_seed(SEED)
    u = torch.rand(n, CAP + 1, 16, device=device, dtype=torch.double, generator=rng)
    result = torch.full((n, w.size(1)), CAP + 1, dtype=torch.uint8, device=device)
    for ix in torch.arange(n, device=device).split(32768):
        prev = torch.zeros_like(ix)
        b = None
        for t in range(CAP + 1):
            random = u[ix, t]
            st, _ = model.states(
                values[ix],
                prev[:, None],
                (prev >= 0)[:, None],
                random[:, None, :14, None].contiguous(),
                j,
                initial=b,
            )
            b = st[:, 0]
            x, g, _ = features(model, b, prev, torch.full_like(prev, t), j)
            halt = (x[:, 0] @ w).sigmoid() > random[:, 14, None]
            old = result[ix]
            result[ix] = torch.where(halt & (old > t), t, old)
            alive = (result[ix] > t).any(1)
            ix = ix[alive]
            if not len(ix):
                break
            prev = (g[alive, 0].exp().cumsum(-1) <= random[alive, 15, None]).sum(1).clamp_max(13) + 1
            b = b[alive]
    return result.cpu().numpy()


def closed_loop(device):
    rows = []
    for method in METHODS:
        for monkey in ('xixi', 'yaya'):
            for group in GROUPS:
                parent = OUTPUT / method / monkey / group
                rec = joblib.load(parent / 'fit.joblib')
                model = build_model(rec['config']).to(device).eval().requires_grad_(False)
                load_weights(model, rec)
                _, data = prepare_conditions(rec, ('validation',), device)
                for j, (name, parts) in enumerate(data.items()):
                    d = parts['validation']
                    table = pd.read_csv(ROOT / 'conditions' / f'{method}_{name}.csv')
                    counts = simulate_counts(model, d.value_indices, j, table[list(KEYS)].to_numpy())
                    old = np.load(parent / 'validation' / name / 'simulation.npz')
                    np.testing.assert_array_equal(
                        counts[:, -1], (old['lengths'] + old['truncated']).ravel()
                    )
                    table['truncation'] = (counts > CAP).mean(0)
                    counts = counts.clip(max=CAP)
                    observed = d.lengths.cpu().numpy()
                    size = max(CAP, observed.max()) + 1
                    empirical = np.bincount(observed, minlength=size) / len(observed)
                    pmf = np.array([np.bincount(seq, minlength=size) / len(seq) for seq in counts.T])
                    table['count_tv'] = np.abs(pmf - empirical).sum(1) * 0.5
                    table['mean_count'] = counts.mean(0)
                    table['observed_count'] = observed.mean()
                    rows.append(table)
                    print(method, name, 'simulation verified', flush=True)
    return pd.concat(rows, ignore_index=True)


def summarize(df, metrics):
    assert len(df) == 20 * 65 and not df.duplicated(['method', 'dataset', 'model']).any()
    assert set(df.model) == set(NAMES + [ORIGINAL])
    agg = {k: 'mean' for k in metrics}
    if 'bic' in df:
        agg.update(aic=lambda x: x.sum(min_count=1), bic=lambda x: x.sum(min_count=1))
    summary = df.groupby(['method', 'model', 'n_terms'], as_index=False).agg(agg)
    summary['has_N3'] = summary.model.str.contains('N3')
    for key in ('stop_nll', 'terminal'):
        ref = summary[summary.model == BASE].set_index('method')[key]
        summary['delta_' + key] = summary[key] - summary.method.map(ref)
    return summary.sort_values(['method', 'stop_nll'])


def paired_intervals(summary):
    # Stratified paired trial resampling, conditional on the already fitted parameters.
    rows = []
    for method in METHODS:
        rng = np.random.default_rng(SEED)
        reference = NAMES.index(BASE)
        targets = ['N3', FULL, 'N1+N2+P1+P2+P3', ORIGINAL]
        boot = np.zeros((3000, len(targets)))
        inputs = list(sorted((ROOT / 'conditions').glob(f'{method}_*.npz')))
        assert len(inputs) == 10
        for f in inputs:
            with np.load(f) as saved:
                ids = saved['models'].tolist()
                values = saved['nll']
                assert ids == NAMES + [ORIGINAL]
            diff = values[:, [ids.index(k) for k in targets]] - values[:, [reference]]
            for i in range(0, len(boot), 100):
                indices = rng.integers(0, len(diff), size=(100, len(diff)))
                boot[i : i + 100] += diff[indices].mean(1) / len(inputs)
        table = summary[summary.method == method].set_index('model')
        for name, (lo, hi) in zip(targets, np.quantile(boot, [0.025, 0.975], axis=0).T):
            rows.append(
                dict(
                    method=method,
                    model=name,
                    reference=BASE,
                    delta_stop_nll=table.loc[name, 'delta_stop_nll'],
                    lower=lo,
                    upper=hi,
                )
            )
    return pd.DataFrame(rows)


def figures(summary):
    def save(fig, name):
        for ext in ('pdf', 'png'):
            fig.savefig(ROOT / f'{name}.{ext}', dpi=190, bbox_inches='tight')
        plt.close(fig)

    colors = ['#23658B', '#C55B23']
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.2), layout='constrained', sharex='col', sharey='col')
    for i, method in enumerate(METHODS):
        df = summary[(summary.method == method) & (summary.model != ORIGINAL)]
        for j, (metric, title) in enumerate(
            [
                ('stop_nll', 'STOP NLL / trial ↓'),
                ('terminal', 'Terminal STOP ↑'),
                ('count_tv', 'Fixation count TV ↓'),
            ]
        ):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title, weight='bold')
            if j == 0:
                ax.set_ylabel(TITLES[i], weight='bold')
            for n, part in df.groupby('n_terms'):
                for tag, g in part.groupby('has_N3'):
                    offset = np.linspace(-0.12, 0.12, len(g)) if len(g) > 1 else np.zeros(1)
                    pos = n + offset + ((0.14 if tag else -0.14) if 0 < n < 6 else 0)
                    ax.scatter(pos, g[metric], s=20, alpha=0.8, color=colors[int(tag)])
                    selected = g.model.to_numpy() == BASE
                    if selected.any():
                        ax.scatter(
                            pos[selected],
                            g.loc[selected, metric],
                            s=140,
                            facecolor='none',
                            edgecolor='#14242E',
                            lw=1.3,
                            zorder=5,
                        )
            ax.set_xticks(range(7))
            ax.grid(axis='y', alpha=0.23)
            ax.spines[['right', 'top']].set_visible(False)
            if j == 1:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if i == 1:
                ax.set_xlabel('Number of certainty terms')
    ax = axes[0, 0]
    for label, c in zip(('Without N3', 'With N3'), colors):
        ax.scatter([], [], s=22, color=c, label=label)
    ax.scatter([], [], s=65, facecolors='none', edgecolor='#14242E', label=BASE)
    ax.legend(loc='center', frameon=False, fontsize=9)
    save(fig, 'all_subsets')

    fig, axes = plt.subplots(1, 2, figsize=(12.7, 5.4), layout='constrained')
    for method, title, ax in zip(METHODS, TITLES, axes):
        df = summary[summary.method == method].set_index('model')
        grid = np.empty((6, 6))
        for i, a in enumerate(TERMS):
            for j, b in enumerate(TERMS):
                name = '+'.join(sorted({a, b}))
                grid[i, j] = df.loc['Time', 'stop_nll'] - df.loc[name, 'stop_nll']
        im = ax.imshow(grid, cmap='Blues', vmin=0, vmax=0.8)
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f'{v:.3f}', ha='center', va='center', color='white' if v > 0.5 else '#20323e')
        tick_names = (
            'N1  Mean node',
            'N2  Max node',
            'N3  Gaze-weighted node',
            'P1  Mean path',
            'P2  Max path',
            'P3  Choice-weighted path',
        )
        ax.set_xticks(range(6), TERMS)
        ax.set_yticks(range(6), tick_names if method == 'expected' else TERMS)
        ax.set_title(title, weight='bold', pad=12)
    fig.colorbar(im, ax=axes, label='STOP NLL reduction vs. time only (nats / trial)', shrink=0.82)
    save(fig, 'single_and_pair')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda')
    p.add_argument('--reuse-simulations', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    path = ROOT / 'by_condition.csv'
    if args.reuse_simulations:
        data = pd.read_csv(path)
    else:
        data = closed_loop(args.device)
        data.to_csv(path, index=False)
    metrics = METRICS + ['count_tv', 'truncation', 'mean_count', 'observed_count']
    summary = summarize(data, metrics)
    summary.to_csv(ROOT / 'summary.csv', index=False)
    data.groupby(['method', 'monkey', 'model'])[metrics].mean().to_csv(ROOT / 'by_monkey.csv')
    raw = pd.concat([pd.read_csv(p) for p in (ROOT / 'unweighted').glob('*.csv')])
    summarize(raw, METRICS).to_csv(ROOT / 'unweighted_summary.csv', index=False)
    paired_intervals(summary).to_csv(ROOT / 'paired_intervals.csv', index=False)
    figures(summary)


if __name__ == '__main__':
    main()
