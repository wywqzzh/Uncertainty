"""Saved posterior validation summaries and protection of retained results."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.common import ROOT
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import GROUPS, checkpoint_path

METRICS = ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)

def protected_results(output):
    """Protect other retained results without depending on old experiment manifests."""
    folders = [ROOT/'data/bayesian_dynamic_decision', ROOT/'data/paper', ROOT/'figures',
        ROOT/'exploration/bayesian_dynamic_decision_race_joint',
        ROOT/'exploration/bayesian_dynamic_decision_choice_confirmation_standard',
        ROOT/'exploration/bayesian_dynamic_decision_posterior_confirmation']
    output = output.resolve()
    return {str(path.relative_to(ROOT)):file_hash(path) for folder in folders
            for path in folder.rglob('*') if path.is_file() and not path.resolve().is_relative_to(output)}

def summarize_results(output, groups=GROUPS):
    """Summarize saved validation results; no fitting, simulation or TEST access."""
    summaries, conditions = [], []
    labels_by_group = {}
    for group in groups:
        path = checkpoint_path(output, group, True)
        record = joblib.load(path)
        labels_by_group[group] = ['No mask' if c == 'reference' else c
                                 for c in record['config']['model']['joint_contrast']['contrasts']]
        counts = pd.read_csv(path.parent/'validation/simulation_counts.csv')
        summaries.append(dict(group=group, parameters=record['parameter_count'],
            epochs=record['epochs'], best_epoch=record['best_epoch'],
            **record['validation']['mean'],
            **{key:float(counts[key].mean()) for key in
               ('wasserstein', 'total_variation', 'truncation_fraction')}))
        for dataset, metrics in record['validation']['conditions'].items():
            conditions.append(dict(group=group, dataset=dataset,
                                   **{key:metrics[key] for key in METRICS}))
    folder = output/'summary'
    folder.mkdir(exist_ok=True)
    pd.DataFrame(summaries).to_csv(folder/'validation.csv', index=False)
    table = pd.DataFrame(conditions)
    table.to_csv(folder/'conditions.csv', index=False)
    from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot import plt, save, style
    figure, axes = plt.subplots(len(groups), 4, figsize=(13, 3.5 * len(groups)),
                                layout='constrained', squeeze=False)
    titles = ('Fixation', 'Overall STOP', 'Terminal STOP', 'Choice')
    for row, group in enumerate(groups):
        labels = labels_by_group[group]
        values = table.loc[table.group == group]
        for column, (key, title) in enumerate(zip(METRICS, titles)):
            axis = axes[row, column]
            heights = values[key].to_numpy()*100
            axis.bar(labels, heights, color='#3686a0')
            for x, height in enumerate(heights):
                axis.text(x, height+1.2, f'{height:.1f}', ha='center', fontsize=8)
            axis.set(ylim=(0, 105), title=title if row == 0 else '',
                     xlabel='Condition', ylabel=('Xixi' if group == 'xixi_bhv' else 'Yaya')+' accuracy (%)' if column == 0 else '')
    style(axes)
    save(figure, folder/'1_validation_accuracy.png')
    return summaries
