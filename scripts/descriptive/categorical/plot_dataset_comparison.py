#!/usr/bin/env python
"""Compare saved local, linear or mlp categorical readout diagnostics.

Each input is a dataset's fit directory. Saved readouts are replayed as-is
(missing means local); linear/mlp weights use separate matrix plots.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.descriptive.categorical import plot_diagnostics as diagnostics
from uncertainty.categorical import observation_accuracy, parse_model_config, run_model
from uncertainty.task import make_geometry
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def load_dataset(directory: Path, label: str, data_dir: Path) -> dict:
    results = diagnostics._load_results(directory)
    selected = diagnostics._select_first_basin(results)
    best = selected[0]
    geometry = make_geometry(best['config']['task']['scale'])
    model = parse_model_config(best['config']['model'])
    path = data_dir / f"{best['dataset']}.joblib"
    if best['dataset'] == "Xixi_mask_8" or best['dataset'].startswith("Xixi_mask_8_"):
        path = data_dir / "Xixi_mask_8" / f"{best['dataset']}.joblib"
    elif not path.exists() and best['dataset'].startswith(("Xixi_mask_bhv-", "Yaya_mask_bhv-")):
        path = data_dir / best['dataset'].split('-', 1)[0] / f"{best['dataset']}.joblib"
    data = diagnostics.load_data(path, geometry, model)
    metrics = diagnostics.replay_metrics(
        [best], data, geometry, model, diagnostics._load_trial_paths(path, data.trial_ids))
    params = diagnostics._params(best)
    run = run_model(data, geometry, model, params)
    observed, predicted, counts = diagnostics.switch_run_metrics(data, run, geometry.side)
    calibration = best.get('switch_calibration')
    status = ('static switch (+/-1)' if model.switch_mode == 'static' else
              'dataset-calibrated switch' if calibration else 'fixed dynamic switch constants')
    if model.path_choice_gain:
        status += '\nTrue-value / final-choice conditioned model'
    print(f"{label}: seed={best['fit_seed']}, selected={len(selected)}/{len(results)}, "
          f"Top-1={metrics['overall_accuracy'][0]:.4%}, Top-2={metrics['overall_top2'][0]:.4%}", flush=True)
    return dict(label=label, subject=best['dataset'].split('_', 1)[0],
                title=f"{label}\nseed {best['fit_seed']} | {status}",
                metrics=metrics, model=model, params=params, geometry=geometry,
                selected=selected, total=len(results), calibration=calibration,
                observed=observed, predicted=predicted, counts=counts)


def save(figure, output: Path, name: str, note: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figure.supxlabel(note, fontsize=9)
    figure.savefig(output / name, dpi=170, facecolor='white')
    plt.close(figure)
    print(f"saved {output / name}", flush=True)


def switch_contribution(model, coefficient: float, positions: np.ndarray) -> np.ndarray:
    """Opposite-side minus same-side logit from the switch feature alone."""
    if model.switch_mode == 'static':
        return np.full(len(positions), 2 * coefficient, dtype=float)
    return 2*coefficient*np.expm1((positions-model.switch_center)/model.switch_tau)


def plot_comparison(items: list[dict], output: Path) -> None:
    n = len(items)
    colors = ['#287b9b', '#c05843', '#458651', '#835ca3', '#ad7c18',
              '#cf6b9c', '#607d8b', '#79604c', '#17a589']
    longest = max(len(item['metrics']['step_count']) for item in items)
    fig, axes = plt.subplots(3, n, figsize=(5*n, 13), squeeze=False, layout='constrained')
    fig.suptitle('Prediction across datasets', fontsize=16)
    for column, item in enumerate(items):
        m = item['metrics']
        ax = axes[0, column]
        values = [m['overall_accuracy'][0], m['overall_top2'][0]]
        ax.bar(['Top-1', 'Top-2'], values, color=colors[:2])
        for x, y in enumerate(values):
            ax.text(x, y+.02, f'{y:.2%}', ha='center')
        ax.set(title=item['title'], ylim=(0, 1), ylabel='Accuracy')
        mean_nll = m['replay_nll'][0] / m['step_count'].sum()
        ax.set_xlabel(f"{int(m['step_count'].sum()):,} predictions | NLL/prediction={mean_nll:.3f}")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax = axes[1, column]
        steps = np.arange(1, len(m['step_count'])+1)
        for key, name, color in zip(('accuracy', 'top2_accuracy'), ('Top-1', 'Top-2'), colors):
            ax.plot(steps, m[key][0], 'o-', label=name, color=color)
        ax.set(xlabel='Actual fixation number', ylabel='Accuracy', ylim=(0, 1), xlim=(.5, longest+.5))
        ax.set_xticks(steps, [f'{step}\nn={count}' for step, count in zip(steps, m['step_count'])],
                      fontsize=7, rotation=60, ha='right')
        ax.axvline(2, color='gray', ls=':', alpha=.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
        ax = axes[2, column]
        im = ax.imshow(m['confusion'][0], vmin=0, vmax=1, cmap='Blues')
        ax.set(xlabel='Predicted node', ylabel='Actual node', title='Row-normalized confusion')
        ax.set_xticks(range(14), range(1, 15), fontsize=8)
        ax.set_yticks(range(14), range(1, 15), fontsize=8)
    fig.colorbar(im, ax=list(axes[2]), shrink=.75, label='Probability')
    save(fig, output, 'prediction_comparison.png',
         'Best total-objective seed per dataset; in-sample teacher forcing. Later steps include only remaining trials.')

    fig = plt.figure(figsize=(5*n, 12), layout='constrained')
    grid = fig.add_gridspec(3, n)
    subjects = list(dict.fromkeys(item.get('subject', 'All datasets') for item in items))
    observation_grid = grid[0, :].subgridspec(1, len(subjects))
    overlays = {subject: fig.add_subplot(observation_grid[0, index])
                for index, subject in enumerate(subjects)}
    fig.suptitle('Observation and belief across datasets', fontsize=16)
    terminal_axes = []
    for col, item in enumerate(items):
        color = colors[col % len(colors)]
        p, model = item['params'], item['model']
        maximum = item['geometry'].distances.max()
        distances = np.linspace(0, maximum, 301)
        overlay = overlays[item.get('subject', 'All datasets')]
        overlay.plot(distances, observation_accuracy(distances, maximum, p.q_near, p.a_far, p.gamma),
                     label=f"{item['label']} (gamma={p.gamma:.2f})", color=color)
        b = item['metrics']['beliefs']
        ax = fig.add_subplot(grid[1, col])
        states = np.arange(len(b['overall_mean']))
        ax.plot(states, b['overall_mean'], 'o-', color=color)
        ax.fill_between(states, b['overall_low'], b['overall_high'], color=color, alpha=.2)
        ax.set(title=item['label'], ylabel='Entropy / log(6)', ylim=(0, 1), xlim=(-.5, longest+1.5))
        ax.set_xticks(range(longest+2), ['Prior', 'Center']+[f'F{i}' for i in range(1, longest+1)], rotation=60)
        ax = fig.add_subplot(grid[2, col])
        terminal_axes.append(ax)
        im = ax.imshow(b['terminal_mean'], cmap='Blues', vmin=0, vmax=1)
        for row in range(6):
            for column in range(6):
                mean, std = b['terminal_mean'][row, column], b['terminal_std'][row, column]
                ax.text(column, row, f'{mean:.2f}\n+/-{std:.2f}', ha='center', va='center',
                        fontsize=7, color='white' if mean>.55 else 'black')
        ax.set(title='Belief after last fixation', xlabel='Believed value', ylabel='True value')
        ax.set_xticks(range(6), model.value_levels)
        ax.set_yticks(range(6), model.value_levels)
    for subject, overlay in overlays.items():
        overlay.axhline(1/6, color='gray', ls=':', label='Uniform: 1/6')
        overlay.set(title=subject, xlabel='Task distance', ylabel='q(d)', ylim=(0, 1))
        overlay.legend()
    fig.colorbar(im, ax=terminal_axes, shrink=.75, label='Mean belief')
    save(fig, output, 'belief_observation_comparison.png',
         'Best objective seed. Shading: 95% trial-bootstrap CI; terminal cells: mean +/- trial-node SD. Empty trials excluded from terminal belief.')

    for index, item in enumerate(items):
        diagnostics.plot_readout_weights(item['selected'], output / f"readout_{index + 1}", item['label'],
                                         'Linear: mean weights. MLP: best objective seed. Not a stability estimate.')
    names = list(dict.fromkeys(key for item in items for key in diagnostics._flat_params(item['selected'][0])
                              if not key.startswith('readout_')))
    samples = [np.array([[diagnostics._flat_params(r).get(key, np.nan) for key in names]
                        for r in item['selected']]) for item in items]
    limit = max(float(np.nanmax(np.abs(s.mean(0))+s.std(0))) for s in samples)*1.08
    rmax = max(len(item['counts']) for item in items)
    contributions = [switch_contribution(item['model'], item['params'].beta_switch,
                     np.arange(1, len(item['counts'])+1)) for item in items]
    ymin = min(0., min(v.min() for v in contributions)); ymax = max(0., max(v.max() for v in contributions))
    pad = max((ymax-ymin)*.08, .01)
    fig, axes = plt.subplots(3, n, figsize=(5*n, 17), squeeze=False, layout='constrained',
                             gridspec_kw={'height_ratios': [2, 1, 1]})
    fig.suptitle('Parameters and switching across datasets', fontsize=16)
    for col, (item, values) in enumerate(zip(items, samples)):
        color = colors[col % len(colors)]
        ax = axes[0, col]
        ax.barh(np.arange(len(names)), values.mean(0), xerr=values.std(0) if len(values)>1 else None,
                color=color, capsize=2)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.invert_yaxis()
        ax.set(title=f"{item['label']} | selected {len(values)}/{item['total']}", xlim=(-limit, limit),
               xlabel='Parameter mean +/- population SD')
        ax.axvline(0, color='gray', lw=.7)
        ax = axes[1, col]
        r = np.arange(1, len(item['counts'])+1)
        ax.bar(r, item['observed'], color=color, alpha=.5, label='Observed')
        ax.plot(r, item['predicted'], 'o-', color='#c05843', label='Model prediction')
        calibration = item['calibration']
        if calibration:
            ax.plot(calibration['run_lengths'], calibration['fitted_rates'], '--', color='black', label='Calibration curve')
        for x, y, count in zip(r, item['observed'], item['counts']):
            ax.text(x, y+.025, str(count), ha='center', fontsize=7)
        model = item['model']
        status = ('Static switch (+/-1)' if model.switch_mode == 'static' else
                  f"{'Calibrated' if calibration else 'Fixed constants'}: "
                  f"center={model.switch_center:.4f}, tau={model.switch_tau:.4f}")
        ax.set(title=status,
               ylim=(0, 1.1), xlim=(.5, rmax+.5), ylabel='Switch probability', xlabel='Same-side run length r (labels: n)')
        ax.legend(fontsize=8)
        ax = axes[2, col]
        ax.plot(r, contributions[col][:len(r)], 'o-', color=color)
        ax.axhline(0, color='gray', lw=.8)
        if model.switch_mode == 'exponential':
            ax.axvline(model.switch_center, color='gray', ls=':')
        ax.set(ylim=(ymin-pad, ymax+pad), xlim=(.5, rmax+.5), xlabel='Same-side run length r',
               ylabel='Switch logit: opposite minus same side', title=f"beta_switch={item['params'].beta_switch:.5f}")
    save(fig, output, 'parameters_switch_comparison.png',
         'Parameter SD: selected fits, not a confidence interval. Switch: best objective seed; observed lengths only. Static switch logit difference equals 2 * beta_switch.')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dirs', type=Path, nargs='+', required=True,
                        help='One leaf data/<dataset> directory per comparison column')
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/processed')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if len(args.labels) != len(args.result_dirs):
        parser.error('Provide one label per result directory.')
    items = [load_dataset(path, label, args.data_dir) for path, label in zip(args.result_dirs, args.labels)]
    plot_comparison(items, args.output_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
