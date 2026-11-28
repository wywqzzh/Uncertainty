"""Plot observation and choice parameters of the completed three-stage fits.

Read selected checkpoints only: no refitting, predictions, or TEST evaluation.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import (
    choice_observation_schema, load_fitted_model,
)
from scripts.paper.style import COLORS

OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_choice_confirmation_standard'
JOINT_OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_choice_confirmation_joint'
VARIANTS = ('path_entropy', 'depth_weights', 'node_weights')
LABELS = ('Path mean–entropy', 'Six depth weights', 'Node weights')
GROUPS = (('xixi', 'mask'), ('xixi', 'no_mask'), ('yaya', 'mask'), ('yaya', 'no_mask'))
VALUE_COLOR, ENTROPY_COLOR, TEMPERATURE_COLOR = '#0072B2', '#D55E00', '#9467BD'


def observation_accuracy(distance, maximum, parameters, condition):
    """Correct-category probability under the retained distance kernel."""
    q_near = parameters['q_near']
    a_far = parameters['a_far']
    q_near = q_near[condition] if np.ndim(q_near) else q_near
    a_far = a_far[condition] if np.ndim(a_far) else a_far
    decay = np.maximum(1. - np.asarray(distance) / maximum, 0.) ** parameters['gamma'][condition]
    weight = a_far + (1. - a_far) * decay
    return 1. / 6. + (q_near - 1. / 6.) * weight


def save(figure, path):
    for extension in ('.png', '.pdf'):
        figure.savefig(path.with_suffix(extension), dpi=200, bbox_inches='tight')
    plt.close(figure)


def format_axes(axes):
    for ax in np.asarray(axes).flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e9e9e9', lw=.7)
        ax.set_axisbelow(True)


def group_label(monkey, partition):
    return f'{monkey.capitalize()} · {"Mask" if partition == "mask" else "No mask"}'


def load_completed(root):
    contexts = {}
    for monkey, partition in GROUPS:
        for variant in VARIANTS:
            path = root / monkey / partition / variant / 'fit.joblib'
            model, geometry, record = load_fitted_model(path)
            if (record['schema_version'] != choice_observation_schema(record['config'])
                    or model.stop_confirmation is None):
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
                np.testing.assert_allclose(diagonal, np.repeat(expected[..., None], 6, axis=-1),
                                           rtol=0., atol=2e-14)
                np.testing.assert_allclose(kernel.sum(-2), 1., rtol=0., atol=2e-14)
            contexts[monkey, partition, variant] = dict(
                parameters=parameters, conditions=conditions, maximum=maximum,
                path=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                epochs=record['epochs'], best_epoch=record['best_epoch'],
                normalize_values=model.normalize_values)
    return contexts


def observation_figure(contexts, destination):
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), sharex=True, sharey=True, layout='constrained')
    for row, (monkey, partition) in enumerate(GROUPS):
        for col, variant in enumerate(VARIANTS):
            ax = axes[row, col]
            context = contexts[monkey, partition, variant]
            parameters = context['parameters']
            distance = np.linspace(0., context['maximum'], 501)
            for c, label in enumerate(context['conditions']):
                color = COLORS['reference' if label == 'reference' else 'c' + label]
                values = observation_accuracy(distance, context['maximum'], parameters, c)
                ax.plot(distance, values, lw=1.8, color=color,
                        label='No mask' if label == 'reference' else f'c={label}')
            ax.plot(0., parameters['q_near'], 'o', color='#111111', ms=5,
                    clip_on=False, label='Fixated node')
            ax.axhline(1. / 6., color='#999999', ls=':', lw=.9)
            ax.set(xlim=(-.08, context['maximum']), ylim=(0, 1.06), yticks=np.arange(0, 1.01, .2))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.legend(loc='upper right', ncol=2 if partition == 'mask' else 1,
                      frameon=False, fontsize=8, handlelength=1.4, columnspacing=.8)
            if row == 0:
                ax.set_title(LABELS[col], fontsize=13, pad=12)
            if col == 0:
                ax.set_ylabel(group_label(monkey, partition) + '\nCorrect-category probability', fontsize=10)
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
            values.extend([-p['entropy_weight'], p['choice_temperature']] if variant == 'path_entropy'
                          else p['value_weights'] + [-v for v in p['entropy_weights']])
        limits.append((min(values) * 1.18, max(values) * 1.4))
    for row, (monkey, partition) in enumerate(GROUPS):
        for col, variant in enumerate(VARIANTS):
            ax = axes[row, col]
            p = contexts[monkey, partition, variant]['parameters']
            if variant == 'path_entropy':
                values = [-p['entropy_weight'], p['choice_temperature']]
                bars = ax.bar([0, 1], values, color=[ENTROPY_COLOR, TEMPERATURE_COLOR], width=.55)
                ax.bar_label(bars, labels=[f'{v:.3f}' for v in values], padding=3, fontsize=9)
                ax.set_xticks([0, 1], [r'Entropy $-\lambda_H$', r'Temperature $\tau$'])
                ax.set_xlim(-.6, 1.6)
            else:
                count = len(p['value_weights'])
                x = np.arange(1, count + 1)
                for offset, key, sign, color, label in [
                    (-.19, 'value_weights', 1., VALUE_COLOR, r'Value $\alpha$'),
                    (.19, 'entropy_weights', -1., ENTROPY_COLOR, r'Entropy $-\lambda$'),
                ]:
                    values = sign * np.asarray(p[key])
                    bars = ax.bar(x + offset, values, width=.36, color=color, label=label)
                    if count == 3:
                        ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], padding=3, fontsize=8)
                ax.set_xticks(x)
                ax.set_xlim(.35, count + .65)
                ax.set_xlabel('Depth' if count == 3 else 'Node')
                ax.legend(loc='upper left', ncol=2, frameon=False, fontsize=8)
                if count == 14:
                    ax.axvline(2.5, color='#bbbbbb', lw=.8, ls=':')
                    ax.axvline(6.5, color='#bbbbbb', lw=.8, ls=':')
            ax.axhline(0., color='#555555', lw=.9)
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
        meta = dict(monkey=monkey, partition=partition, model=variant,
                    epochs=context['epochs'], best_epoch=context['best_epoch'],
                    normalize_values=context['normalize_values'])
        for c, contrast in enumerate(context['conditions']):
            q1 = float(observation_accuracy(1., context['maximum'], p, c))
            observation.append(dict(**meta, contrast=contrast, q_near=p['q_near'], a_far=p['a_far'],
                                    gamma=p['gamma'][c],
                                    memory_retention=p['memory_retention'], q_at_distance_1=q1))
            distance = np.linspace(0, context['maximum'], 501)
            values = observation_accuracy(distance, context['maximum'], p, c)
            curves.extend(dict(**meta, contrast=contrast, distance=d, probability=q, kind='peripheral')
                          for d, q in zip(distance, values))
            curves.append(dict(**meta, contrast=contrast, distance=0., probability=p['q_near'], kind='fixated'))
        if variant == 'path_entropy':
            for name, value in [('lambda_H', p['entropy_weight']), ('tau', p['choice_temperature']),
                                ('effective_value', 1. / p['choice_temperature']),
                                ('effective_entropy', p['entropy_weight'] / p['choice_temperature'])]:
                choices.append(dict(**meta, unit='all_paths', index=0, parameter=name, value=value))
        else:
            for name, key in [('alpha', 'value_weights'), ('lambda', 'entropy_weights')]:
                choices.extend(dict(**meta, unit='depth' if variant == 'depth_weights' else 'node',
                                    index=i, parameter=name, value=value)
                               for i, value in enumerate(p[key], 1))
    for row in choices:
        row['signed_value'] = (-row['value'] if row['parameter'] in
                               ('lambda_H', 'lambda', 'effective_entropy') else row['value'])
    for filename, rows in [('observation_parameters', observation), ('observation_curves', curves),
                           ('choice_parameters', choices)]:
        pd.DataFrame(rows).to_csv(destination / (filename + '.csv'), index=False)


def compare_joint_observation(separate_root, joint_root, destination):
    """Compare Xixi's saved separate and five-condition joint observation kernels."""
    destination.mkdir(parents=True, exist_ok=True)
    contexts, sources, rows, curves = {}, {}, [], []
    conditions = ('reference', '1', '0.25', '0.125', '0.0625')
    for variant in VARIANTS:
        splits = {}
        for setting, root, parts in [('separate', separate_root, ('no_mask', 'mask')),
                                      ('joint', joint_root, ('all',))]:
            splits[setting] = {}
            for part in parts:
                path = root / 'xixi' / part / variant / 'fit.joblib'
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                model, geometry, record = load_fitted_model(path)
                if record['schema_version'] != choice_observation_schema(record['config']) or record['epochs'] < 500:
                    raise ValueError(f'Expected a completed normalized fit: {path}')
                sources[str(path.resolve())] = digest
                splits[setting].update(record['split'])
                parameters = model.parameters_summary()
                maximum = float(geometry.distances.max())
                for c, label in enumerate(record['config']['model']['joint_contrast']['contrasts']):
                    label = 'reference' if label == 'reference' else str(float(label)).removesuffix('.0')
                    kernel = model.belief.observation_kernels(c).detach().cpu().numpy()
                    expected = observation_accuracy(geometry.distances[:, 1:], maximum, parameters, c)
                    np.testing.assert_allclose(np.diagonal(kernel, axis1=-2, axis2=-1),
                                               np.repeat(expected[..., None], 6, axis=-1), atol=2e-14, rtol=0.)
                    np.testing.assert_allclose(kernel.sum(-2), 1., atol=2e-14, rtol=0.)
                    distance = np.linspace(0., maximum, 501)
                    probability = observation_accuracy(distance, maximum, parameters, c)
                    contexts[variant, setting, label] = (distance, probability)
                    meta = dict(model=variant, setting=setting, contrast=label,
                                best_epoch=record['best_epoch'], checkpoint=str(path.resolve()))
                    q_near = parameters['q_near'][c] if np.ndim(parameters['q_near']) else parameters['q_near']
                    a_far = parameters['a_far'][c] if np.ndim(parameters['a_far']) else parameters['a_far']
                    rows.append(dict(**meta, q_near=q_near, a_far=a_far,
                                     gamma=parameters['gamma'][c], maximum_distance=maximum,
                                     q_at_distance_1=float(observation_accuracy(1., maximum, parameters, c)),
                                     q_at_maximum=float(probability[-1])))
                    curves.extend(dict(**meta, distance=float(d), probability=float(q))
                                  for d, q in zip(distance, probability))
        assert splits['joint'] == splits['separate'], 'Expected identical trial splits.'
        for label in conditions:
            np.testing.assert_array_equal(contexts[variant, 'joint', label][0],
                                          contexts[variant, 'separate', label][0])

    def panel(ax, variant, contrast):
        for setting, color, line, label in [('separate', '#D55E00', '--', 'Separate fit'),
                                           ('joint', '#0072B2', '-', 'Joint fit')]:
            d, q = contexts[variant, setting, contrast]
            ax.plot(d, q, color=color, ls=line, lw=2., label=label)
        ax.axhline(1./6., color='#888888', ls=':', lw=1., label='Chance (1/6)')
        ax.set(xlim=(0., d[-1]), ylim=(0., 1.02), xticks=[0, 1, 2, 3, 4, 5],
               yticks=np.arange(0., 1.01, .2))
        ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))

    fig, axes = plt.subplots(3, 5, figsize=(17, 9), sharex=True, sharey=True, layout='constrained')
    for row, variant in enumerate(VARIANTS):
        for col, contrast in enumerate(conditions):
            ax = axes[row, col]
            panel(ax, variant, contrast)
            if row == 0:
                ax.set_title('No mask' if contrast == 'reference' else f'c={contrast}')
            if col == 0:
                ax.set_ylabel(LABELS[row]+'\nCorrect-category probability')
            if row == 2:
                ax.set_xlabel('Distance (task units)')
    axes[0, -1].legend(loc='upper right', frameon=False, fontsize=9)
    format_axes(axes)
    save(fig, destination / 'observation_joint_vs_separate')

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True, sharey=True, layout='constrained')
    for ax, variant, label in zip(axes, VARIANTS, LABELS):
        panel(ax, variant, 'reference')
        ax.set(title=label, xlabel='Distance (task units)')
    axes[0].set_ylabel('No mask\nCorrect-category probability')
    axes[-1].legend(loc='upper right', frameon=False, fontsize=9)
    format_axes(axes)
    save(fig, destination / 'observation_no_mask_joint_vs_separate')

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True, layout='constrained')
    line_styles = ('-', '-', '--', ':', '-.')
    for row, setting in enumerate(('separate', 'joint')):
        for col, variant in enumerate(VARIANTS):
            ax = axes[row, col]
            for contrast, line in zip(conditions, line_styles):
                d, q = contexts[variant, setting, contrast]
                color = COLORS['reference' if contrast == 'reference' else 'c' + contrast]
                ax.plot(d, q, color=color, ls=line, lw=1.9,
                        label='No mask' if contrast == 'reference' else f'c={contrast}')
            ax.axhline(1./6., color='#aaaaaa', ls=':', lw=.8)
            ax.set(xlim=(0., d[-1]), ylim=(0., 1.02), xticks=[0, 1, 2, 3, 4, 5],
                   yticks=np.arange(0., 1.01, .2))
            ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
            ax.legend(loc='upper right', frameon=False, fontsize=9, handlelength=2.5)
            if row == 0:
                ax.set_title(LABELS[col], fontsize=13)
            else:
                ax.set_xlabel('Distance (task units)')
            if col == 0:
                ax.set_ylabel(('Separate fit' if row == 0 else 'Joint fit') +
                              '\nCorrect-category probability')
    format_axes(axes)
    save(fig, destination / 'observation_functions_by_fit')
    pd.DataFrame(rows).to_csv(destination / 'observation_comparison_parameters.csv', index=False)
    pd.DataFrame(curves).to_csv(destination / 'observation_comparison_curves.csv', index=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in sources.items())
    (destination / 'observation_comparison_sources.json').write_text(json.dumps(dict(
        sources=sources, fit_or_evaluate=False, kernel_equation_checked=True,
        uncertainty='Selected checkpoint point estimates; no uncertainty intervals.'), indent=2)+'\n')
    print(f'Saved joint/separate observation comparisons: {destination}')


def compare_individual(root, individual_root, destination):
    """Compare saved Xixi mask fits with identical trial splits; never open TEST."""
    conditions = ('1', '0.25', '0.125', '0.0625')
    metrics = ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1', 'selection_score')
    rows, curves, sources = [], [], {}
    for variant in VARIANTS:
        joint_path = root / 'xixi/mask' / variant / 'fit.joblib'
        joint_model, geometry, joint = load_fitted_model(joint_path)
        joint_parameters = joint_model.parameters_summary()
        joint_conditions = joint['config']['model']['joint_contrast']['contrasts']
        distance = np.linspace(0., geometry.distances.max(), 250)
        for contrast in conditions:
            independent_path = individual_root / 'xixi' / f'c{contrast}' / variant / 'fit.joblib'
            independent_model, independent_geometry, independent = load_fitted_model(independent_path)
            assert independent['epochs'] == 500 and joint['epochs'] == 500
            dataset, = independent['validation']['conditions']
            assert independent['split'][dataset] == joint['split'][dataset]
            np.testing.assert_array_equal(geometry.distances, independent_geometry.distances)
            condition = next(i for i, c in enumerate(joint_conditions) if float(c) == float(contrast))
            for setting, record, path, parameters, index in (
                ('joint_mask', joint, joint_path, joint_parameters, condition),
                ('independent', independent, independent_path, independent_model.parameters_summary(), 0),
            ):
                assert record['schema_version'] == choice_observation_schema(record['config'])
                sources[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
                values = record['validation']['conditions'][dataset]
                rows.append(dict(model=variant, contrast=contrast, dataset=dataset, setting=setting,
                    best_epoch=record['best_epoch'], parameters=record['parameter_count'],
                    **{m: values[m] for m in metrics}))
                probability = observation_accuracy(distance, geometry.distances.max(), parameters, index)
                curves.extend(dict(model=variant, contrast=contrast, setting=setting, distance=float(d),
                                   probability=float(q)) for d, q in zip(distance, probability))
    destination.mkdir(parents=True, exist_ok=True)
    table, curve_table = pd.DataFrame(rows), pd.DataFrame(curves)
    table.to_csv(destination / 'independent_vs_joint_conditions.csv', index=False)
    table.groupby(['model', 'setting'])[list(metrics)].mean().to_csv(
        destination / 'independent_vs_joint_means.csv')
    curve_table.to_csv(destination / 'independent_vs_joint_observation.csv', index=False)
    styles = (('joint_mask', '#666666', '--', 'Four-mask joint'),
              ('independent', '#0072b2', '-', 'Independent'))
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), layout='constrained', sharex=True)
    for row, variant in enumerate(VARIANTS):
        for col, metric in enumerate(metrics[:4]):
            ax = axes[row, col]
            for setting, color, line, label in styles:
                part = table[(table.model == variant) & (table.setting == setting)].set_index('contrast')
                ax.plot(range(4), [part.loc[c, metric] for c in conditions], 'o', ls=line,
                        color=color, label=label, ms=4)
            ax.set(xticks=range(4), xticklabels=conditions)
            ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=1))
            if row == 0:
                ax.set_title(('Fixation', 'STOP overall', 'STOP terminal', 'Choice')[col])
            if col == 0:
                ax.set_ylabel(LABELS[row] + '\nValidation accuracy')
            if row == 2:
                ax.set_xlabel('Contrast')
    axes[0, 0].legend(loc='best', frameon=False, fontsize=8)
    format_axes(axes)
    save(fig, destination / '2_independent_vs_joint_accuracy')
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), layout='constrained', sharex=True, sharey=True)
    for row, variant in enumerate(VARIANTS):
        for col, contrast in enumerate(conditions):
            ax = axes[row, col]
            for setting, color, line, label in styles:
                part = curve_table[(curve_table.model == variant) & (curve_table.contrast == contrast)
                                   & (curve_table.setting == setting)]
                ax.plot(part.distance, part.probability, color=color, ls=line, label=label)
            ax.axhline(1./6., color='#aaaaaa', ls=':', lw=.8)
            ax.set(ylim=(0., 1.), xlim=(0., distance[-1]))
            ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
            if row == 0:
                ax.set_title(f'c={contrast}')
            if col == 0:
                ax.set_ylabel(LABELS[row] + '\nCorrect-category probability')
            if row == 2:
                ax.set_xlabel('Distance (task units)')
    axes[0, 0].legend(loc='upper right', frameon=False, fontsize=8)
    format_axes(axes)
    save(fig, destination / '3_independent_vs_joint_observation')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in sources.items())
    (destination / 'independent_comparison_sources.json').write_text(json.dumps(dict(
        sources=sources, same_splits=True, subset='validation', test_evaluated=False,
        aggregation='Equal weight for each of four mask conditions; no No mask.',
        parameters='Joint parameters counted once; independent model parameters apply per condition.',
        fit_or_evaluate=False), indent=2)+'\n')
    print(f'Saved independent/joint comparisons: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare-joint', action='store_true', help='Compare Xixi separate and five-condition joint fits.')
    parser.add_argument('--joint-root', type=Path, default=JOINT_OUTPUT)
    parser.add_argument('--compare-individual', action='store_true', help='Compare Xixi independent mask fits with four-mask joint fits.')
    parser.add_argument('--individual-root', type=Path,
                        default=ROOT / 'exploration/bayesian_dynamic_decision_choice_confirmation_individual')
    args = parser.parse_args()
    torch.set_num_threads(1)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
                         'axes.linewidth': .8, 'legend.labelspacing': .4})
    if args.compare_individual:
        compare_individual(args.root, args.individual_root, args.output or args.individual_root / 'summary')
        return
    if args.compare_joint:
        compare_joint_observation(args.root, args.joint_root, args.output or args.joint_root / 'summary')
        return
    destination = args.output or args.root / 'summary/parameters'
    destination.mkdir(parents=True, exist_ok=True)
    contexts = load_completed(args.root)
    observation_figure(contexts, destination)
    choice_figure(contexts, destination)
    export_tables(contexts, destination)
    sources = {str(c['path'].resolve()): c['sha256'] for c in contexts.values()}
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in sources.items())
    metadata = dict(sources=sources, stop_enabled=True, fits=len(contexts),
        observation_mode='standard',
        normalized_values=sorted(set(c['normalize_values'] for c in contexts.values())),
        checkpoint_selection='Saved validation-selected epoch after completing 500 training epochs.',
        fit_or_evaluate=False, kernel_equation_checked=True,
        observation='Lines: distance-dependent correct-category probability; black dot: directly fixated node; dotted: 1/6.',
        choice='Plots show value weights as positive and entropy penalties as negative; temperature remains positive. CSV value stores the fitted parameter, signed_value includes its sign in the score. Mask choice weights are shared across four contrasts; No mask fitted independently.',
        uncertainty='Parameter point estimates only; no fitting uncertainty estimated.')
    (destination / 'sources.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Saved two parameter figures and three source tables: {destination}')


if __name__ == '__main__':
    main()
