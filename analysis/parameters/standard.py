"""Plot observation and choice parameters of the completed three-stage fits.

Read selected checkpoints only: no refitting, predictions, or TEST evaluation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

from uncertainty.paths import ROOT

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from analysis.visualization.conditions import COLORS
from uncertainty.models.factory import choice_observation_schema
from uncertainty.training.checkpoint import load_fitted_model

OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_choice_confirmation_standard'
VARIANTS = ('path_entropy', 'depth_weights', 'node_weights')
LABELS = ('Path mean–entropy', 'Six depth weights', 'Node weights')
GROUPS = (('xixi', 'mask'), ('xixi', 'no_mask'), ('yaya', 'mask'), ('yaya', 'no_mask'))
VALUE_COLOR, ENTROPY_COLOR, TEMPERATURE_COLOR = '#0072B2', '#D55E00', '#9467BD'


def observation_accuracy(distance, maximum, parameters, condition):
    """Correct-category probability under the retained distance kernel."""
    q_near = parameters['q_near']
    a_far = parameters['a_far']
    decay = np.maximum(1.0 - np.asarray(distance) / maximum, 0.0) ** parameters['gamma'][condition]
    weight = a_far + (1.0 - a_far) * decay
    return 1.0 / 6.0 + (q_near - 1.0 / 6.0) * weight


def save(figure, path):
    for extension in ('.png', '.pdf'):
        figure.savefig(path.with_suffix(extension), dpi=200, bbox_inches='tight')
    plt.close(figure)


def format_axes(axes):
    for ax in np.asarray(axes).flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e9e9e9', lw=0.7)
        ax.set_axisbelow(True)


def group_label(monkey, partition):
    return f'{monkey.capitalize()} · {"Mask" if partition == "mask" else "No mask"}'


def load_completed(root):
    contexts = {}
    for monkey, partition in GROUPS:
        for variant in VARIANTS:
            path = root / monkey / partition / variant / 'fit.joblib'
            model, geometry, record = load_fitted_model(path)
            if (
                record['schema_version'] != choice_observation_schema(record['config'])
                or model.stop_confirmation is None
            ):
                raise ValueError(f'Expected a complete three-stage model: {path}')
            if record['epochs'] < 500:
                raise ValueError(f'Incomplete 500-epoch fit: {path}')
            parameters = model.parameters_summary()
            conditions = record['config']['model']['joint_contrast']['contrasts']
            maximum = float(geometry.distances.max())
            # Check the displayed equation against every actual source-target kernel.
            for c in range(len(conditions)):
                kernel = model.belief.observation_kernels(c).detach().numpy()
                expected = observation_accuracy(geometry.distances[:, 1:], maximum, parameters, c)
                diagonal = np.diagonal(kernel, axis1=-2, axis2=-1)
                np.testing.assert_allclose(
                    diagonal, np.repeat(expected[..., None], 6, axis=-1), rtol=0.0, atol=2e-14
                )
                np.testing.assert_allclose(kernel.sum(-2), 1.0, rtol=0.0, atol=2e-14)
            contexts[monkey, partition, variant] = dict(
                parameters=parameters,
                conditions=conditions,
                maximum=maximum,
                path=path,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                epochs=record['epochs'],
                best_epoch=record['best_epoch'],
                normalize_values=model.normalize_values,
            )
    return contexts


def observation_figure(contexts, destination):
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), sharex=True, sharey=True, layout='constrained')
    for row, (monkey, partition) in enumerate(GROUPS):
        for col, variant in enumerate(VARIANTS):
            ax = axes[row, col]
            context = contexts[monkey, partition, variant]
            parameters = context['parameters']
            distance = np.linspace(0.0, context['maximum'], 501)
            for c, label in enumerate(context['conditions']):
                color = COLORS['reference' if label == 'reference' else 'c' + label]
                values = observation_accuracy(distance, context['maximum'], parameters, c)
                ax.plot(
                    distance,
                    values,
                    lw=1.8,
                    color=color,
                    label='No mask' if label == 'reference' else f'c={label}',
                )
            ax.plot(
                0.0, parameters['q_near'], 'o', color='#111111', ms=5, clip_on=False, label='Fixated node'
            )
            ax.axhline(1.0 / 6.0, color='#999999', ls=':', lw=0.9)
            ax.set(xlim=(-0.08, context['maximum']), ylim=(0, 1.06), yticks=np.arange(0, 1.01, 0.2))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.legend(
                loc='upper right',
                ncol=2 if partition == 'mask' else 1,
                frameon=False,
                fontsize=8,
                handlelength=1.4,
                columnspacing=0.8,
            )
            if row == 0:
                ax.set_title(LABELS[col], fontsize=13, pad=12)
            if col == 0:
                ax.set_ylabel(
                    group_label(monkey, partition) + '\nCorrect-category probability', fontsize=10
                )
            if row == 3:
                ax.set_xlabel('Distance (task units)')
    format_axes(axes)
    save(fig, destination / '2_observation_functions')


def choice_figure(contexts, destination):
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), sharey='col', layout='constrained')
    limits = []
    for variant in VARIANTS:
        values = []
        for monkey, partition in GROUPS:
            p = contexts[monkey, partition, variant]['parameters']
            values.extend(
                [-p['entropy_weight'], p['choice_temperature']]
                if variant == 'path_entropy'
                else p['value_weights'] + [-v for v in p['entropy_weights']]
            )
        limits.append((min(values) * 1.18, max(values) * 1.4))
    for row, (monkey, partition) in enumerate(GROUPS):
        for col, variant in enumerate(VARIANTS):
            ax = axes[row, col]
            p = contexts[monkey, partition, variant]['parameters']
            if variant == 'path_entropy':
                values = [-p['entropy_weight'], p['choice_temperature']]
                bars = ax.bar([0, 1], values, color=[ENTROPY_COLOR, TEMPERATURE_COLOR], width=0.55)
                ax.bar_label(bars, labels=[f'{v:.3f}' for v in values], padding=3, fontsize=9)
                ax.set_xticks([0, 1], [r'Entropy $-\lambda_H$', r'Temperature $\tau$'])
                ax.set_xlim(-0.6, 1.6)
            else:
                count = len(p['value_weights'])
                x = np.arange(1, count + 1)
                for offset, key, sign, color, label in [
                    (-0.19, 'value_weights', 1.0, VALUE_COLOR, r'Value $\alpha$'),
                    (0.19, 'entropy_weights', -1.0, ENTROPY_COLOR, r'Entropy $-\lambda$'),
                ]:
                    values = sign * np.asarray(p[key])
                    bars = ax.bar(x + offset, values, width=0.36, color=color, label=label)
                    if count == 3:
                        ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], padding=3, fontsize=8)
                ax.set_xticks(x)
                ax.set_xlim(0.35, count + 0.65)
                ax.set_xlabel('Depth' if count == 3 else 'Node')
                ax.legend(loc='upper left', ncol=2, frameon=False, fontsize=8)
                if count == 14:
                    ax.axvline(2.5, color='#bbbbbb', lw=0.8, ls=':')
                    ax.axvline(6.5, color='#bbbbbb', lw=0.8, ls=':')
            ax.axhline(0.0, color='#555555', lw=0.9)
            ax.set_ylim(*limits[col])
            if row == 0:
                ax.set_title(LABELS[col], fontsize=13, pad=12)
            if col == 0:
                ax.set_ylabel(group_label(monkey, partition) + '\nSigned parameter value', fontsize=10)
    format_axes(axes)
    save(fig, destination / '3_choice_parameters')


def export_tables(contexts, destination):
    observation, curves, choices = [], [], []
    for (monkey, partition, variant), context in contexts.items():
        p = context['parameters']
        meta = dict(
            monkey=monkey,
            partition=partition,
            model=variant,
            epochs=context['epochs'],
            best_epoch=context['best_epoch'],
            normalize_values=context['normalize_values'],
        )
        for c, contrast in enumerate(context['conditions']):
            q1 = float(observation_accuracy(1.0, context['maximum'], p, c))
            observation.append(
                dict(
                    **meta,
                    contrast=contrast,
                    q_near=p['q_near'],
                    a_far=p['a_far'],
                    gamma=p['gamma'][c],
                    memory_retention=p['memory_retention'],
                    q_at_distance_1=q1,
                )
            )
            distance = np.linspace(0, context['maximum'], 501)
            values = observation_accuracy(distance, context['maximum'], p, c)
            curves.extend(
                dict(**meta, contrast=contrast, distance=d, probability=q, kind='peripheral')
                for d, q in zip(distance, values)
            )
            curves.append(
                dict(**meta, contrast=contrast, distance=0.0, probability=p['q_near'], kind='fixated')
            )
        if variant == 'path_entropy':
            for name, value in [
                ('lambda_H', p['entropy_weight']),
                ('tau', p['choice_temperature']),
                ('effective_value', 1.0 / p['choice_temperature']),
                ('effective_entropy', p['entropy_weight'] / p['choice_temperature']),
            ]:
                choices.append(dict(**meta, unit='all_paths', index=0, parameter=name, value=value))
        else:
            for name, key in [('alpha', 'value_weights'), ('lambda', 'entropy_weights')]:
                choices.extend(
                    dict(
                        **meta,
                        unit='depth' if variant == 'depth_weights' else 'node',
                        index=i,
                        parameter=name,
                        value=value,
                    )
                    for i, value in enumerate(p[key], 1)
                )
    for row in choices:
        row['signed_value'] = (
            -row['value']
            if row['parameter'] in ('lambda_H', 'lambda', 'effective_entropy')
            else row['value']
        )
    for filename, rows in [
        ('observation_parameters', observation),
        ('observation_curves', curves),
        ('choice_parameters', choices),
    ]:
        pd.DataFrame(rows).to_csv(destination / (filename + '.csv'), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10,
            'pdf.fonttype': 42,
            'axes.linewidth': 0.8,
            'legend.labelspacing': 0.4,
        }
    )
    destination = args.output or args.root / 'summary/parameters'
    destination.mkdir(parents=True, exist_ok=True)
    contexts = load_completed(args.root)
    observation_figure(contexts, destination)
    choice_figure(contexts, destination)
    export_tables(contexts, destination)
    sources = {str(c['path'].resolve()): c['sha256'] for c in contexts.values()}
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in sources.items())
    metadata = dict(
        sources=sources,
        stop_enabled=True,
        fits=len(contexts),
        observation_mode='standard',
        normalized_values=sorted(set(c['normalize_values'] for c in contexts.values())),
        checkpoint_selection='Saved validation-selected epoch after completing 500 training epochs.',
        fit_or_evaluate=False,
        kernel_equation_checked=True,
        observation='Lines: distance-dependent correct-category probability; black dot: directly fixated node; dotted: 1/6.',
        choice='Plots show value weights as positive and entropy penalties as negative; temperature remains positive. CSV value stores the fitted parameter, signed_value includes its sign in the score. Mask choice weights are shared across four contrasts; No mask fitted independently.',
        uncertainty='Parameter point estimates only; no fitting uncertainty estimated.',
    )
    (destination / 'sources.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Saved two parameter figures and three source tables: {destination}')


if __name__ == '__main__':
    main()
