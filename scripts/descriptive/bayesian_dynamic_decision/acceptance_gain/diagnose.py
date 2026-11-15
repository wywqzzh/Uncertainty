"""Frozen TRAIN/VALIDATION probes of STOP failure; never open TEST.

These small convex readout fits are diagnostic, not new production models.
They do not change the fitted belief, fixation policy, parameters or loss.
"""

import argparse
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import torch

from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    OUTPUT, checkpoint_path, condition_snapshot, load_model, prepare_conditions,
)
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.analyze import parameter_hash


@torch.no_grad()
def extract(model, record, device, reward_threshold=None):
    prepared, tensors = prepare_conditions(record, ('train', 'validation'), device)
    frames = []
    for condition, (dataset, data) in enumerate(prepared.items()):
        snapshot = condition_snapshot(model, record['config'], data['geometry'], condition)
        if reward_threshold is not None:
            initial = snapshot.raw_reward_threshold.new_tensor((reward_threshold-3.)/15.)
            snapshot.raw_reward_threshold.copy_(initial.logit())
        for subset in ('train', 'validation'):
            values = tensors[dataset][subset]
            for start in range(0, len(values.lengths), 128):
                part = values.select(slice(start, start+128))
                beliefs = snapshot.belief(part.value_indices, part.fixations, part.lengths)
                steps = torch.arange(beliefs.shape[1], device=device)[None].expand(beliefs.shape[:2])
                active = steps <= part.lengths[:, None]
                previous = torch.cat((part.fixations.new_zeros((len(part.lengths), 1)), part.fixations), 1)
                fixation = snapshot.fixation_head(snapshot.state_features(beliefs[active], previous[active]))
                decision = snapshot.decision_values(beliefs[active], fixation)
                _, entropy = snapshot.belief.statistics(beliefs[active])
                trial = torch.arange(start, start+len(part.lengths), device=device)[:, None].expand_as(steps)
                frame = pd.DataFrame(dict(dataset=dataset, subset=subset,
                    trial=trial[active].cpu(), time=steps[active].cpu(),
                    terminal=(steps == part.lengths[:, None])[active].cpu(),
                    m=decision['path_evidence'].amax(-1).cpu(),
                    q=decision['good_probability'].amax(-1).cpu(),
                    gain=decision['exploration_gain'].cpu(),
                    best_gain=decision['node_gain'].amax(-1).cpu(),
                    node_entropy=entropy.mean(-1).cpu()))
                frame['confirmation'] = (1. - entropy.amin(-1)).cpu().numpy()
                frame['weight'] = 1./(len(prepared)*len(values.lengths))
                frames.append(frame)
            print(json.dumps(dict(stage='extract', dataset=dataset, subset=subset,
                                  trials=len(values.lengths), reward_threshold=reward_threshold)), flush=True)
    return pd.concat(frames, ignore_index=True)


def design(frame, columns):
    data = dict(m=frame.m.to_numpy(), negative_gain=-frame.gain.to_numpy(), time=frame.time.to_numpy(),
                negative_entropy=-frame.node_entropy.to_numpy(), negative_best_gain=-frame.best_gain.to_numpy())
    if 'confirmation' in columns:
        data['confirmation'] = frame.confirmation.to_numpy()
    return np.column_stack([data[key] for key in columns]) if columns else np.empty((len(frame), 0))


def fit_readout(frame, columns, *, constrained=True, balanced=False):
    x = design(frame, columns)
    mean, scale = x.mean(0), x.std(0)
    matrix = np.column_stack((np.ones(len(x)), (x-mean)/scale))
    target = frame.terminal.to_numpy().astype(float)
    weight = frame.weight.to_numpy().copy()
    if balanced:
        weight = np.empty(len(frame))
        for _, part in frame.groupby('dataset', sort=False):
            for terminal in (False, True):
                selected = part.index[part.terminal == terminal]
                weight[selected] = .5/(frame.dataset.nunique()*len(selected))
    def objective(theta):
        score = matrix@theta
        value = (weight*(np.logaddexp(0., score)-target*score)).sum()
        gradient = matrix.T@(weight*(expit(score)-target))
        return value, gradient
    bounds = [(None, None)] + [(0., None) if constrained and key != 'time' else (None, None) for key in columns]
    result = minimize(objective, np.zeros(matrix.shape[1]), jac=True, bounds=bounds,
                      method='L-BFGS-B', options=dict(ftol=1e-14, gtol=1e-10, maxiter=1000, maxls=50))
    coefficients = result.x[1:]/scale
    intercept = float(result.x[0]-coefficients@mean)
    gradient = result.jac.copy()
    for index, bound in enumerate(bounds):
        if bound[0] == 0. and result.x[index] < 1e-8:
            gradient[index] = min(gradient[index], 0.)
    return dict(columns=columns, coefficients=coefficients.tolist(), intercept=intercept,
                train_objective=float(result.fun), success=bool(result.success),
                projected_gradient_max=float(np.abs(gradient).max()), message=str(result.message))


def score_readout(frame, readout):
    return readout['intercept'] + design(frame, readout['columns'])@np.array(readout['coefficients'])


def evaluate(frame, score):
    target = frame.terminal.to_numpy()
    probability = expit(score)
    weight = frame.weight.to_numpy()
    positive, negative = target, ~target
    # Both terms use their original per-trial stopping-time likelihood weight.
    return dict(stopping_nll=float((weight*(np.logaddexp(0., score)-target*score)).sum()),
        continue_nll=float((weight[negative]*np.logaddexp(0., score[negative])).sum()),
        terminal_nll=float((weight[positive]*np.logaddexp(0., -score[positive])).sum()),
        overall_accuracy=float(np.mean((score > 0.) == target)),
        terminal_accuracy=float(np.mean(score[positive] > 0.)),
        continue_accuracy=float(np.mean(score[negative] <= 0.)),
        auc=float(roc_auc_score(target, score)),
        terminal_probability_mean=float(probability[positive].mean()),
        continue_probability_mean=float(probability[negative].mean()))


def signal_summary(frame):
    rows = []
    for (dataset, subset), part in frame.groupby(['dataset', 'subset'], sort=False):
        for minimum in (0, 3):
            selected = part[part.time >= minimum]
            target = selected.terminal.to_numpy()
            for column, direction in (('m', 1), ('gain', -1), ('node_entropy', -1), ('time', 1)):
                rows.append(dict(dataset=dataset, subset=subset, minimum_time=minimum,
                    signal=column, auc=float(roc_auc_score(target, direction*selected[column])),
                    continue_mean=float(selected.loc[~selected.terminal, column].mean()),
                    terminal_mean=float(selected.loc[selected.terminal, column].mean())))
    return pd.DataFrame(rows)


def threshold_gradients(model, record, device):
    """Separate STOP/choice derivatives of their shared reward criterion A."""
    prepared, tensors = prepare_conditions(record, ('train',), device)
    rows = []
    for condition, (dataset, data) in enumerate(prepared.items()):
        snapshot = condition_snapshot(model, record['config'], data['geometry'], condition)
        values = tensors[dataset]['train']
        gradients = dict(stop=0., choice=0.)
        for start in range(0, len(values.lengths), 128):
            part = values.select(slice(start, start+128))
            with torch.no_grad():
                beliefs = snapshot.belief(part.value_indices, part.fixations, part.lengths)
                steps = torch.arange(beliefs.shape[1], device=device)[None].expand(beliefs.shape[:2])
                active = steps <= part.lengths[:, None]
                terminal = (steps == part.lengths[:, None])[active]
                previous = torch.cat((part.fixations.new_zeros((len(part.lengths), 1)), part.fixations), 1)
                fixation = snapshot.fixation_head(snapshot.state_features(beliefs[active], previous[active]))
            stop, choice = snapshot.readout(beliefs[active], fixation, completed_fixations=steps[active])
            score = stop[:, 1]
            losses = dict(stop=(torch.nn.functional.softplus(score)-terminal*score).sum(),
                          choice=torch.nn.functional.cross_entropy(choice[terminal], part.choices, reduction='sum'))
            derivative = (snapshot.reward_threshold-3.)*(18.-snapshot.reward_threshold)/15.
            for name, loss in losses.items():
                gradient, = torch.autograd.grad(loss/len(values.lengths), snapshot.raw_reward_threshold, retain_graph=True)
                gradients[name] += float((gradient/derivative).detach())
        rows.append(dict(dataset=dataset, **gradients, total=sum(gradients.values())))
    return pd.DataFrame(rows)


def supplemental_probes(frame, output):
    """Check condition sharing and linearity without altering production fits."""
    rows = []
    for dataset, part in frame.groupby('dataset', sort=False):
        fit = fit_readout(part[part.subset == 'train'].reset_index(drop=True), ['m', 'negative_gain'])
        validation = part[part.subset == 'validation']
        metrics = evaluate(validation, score_readout(validation, fit))
        metrics['stopping_nll'] *= frame.dataset.nunique()
        rows.append(dict(dataset=dataset, **metrics, **fit))
    pd.DataFrame(rows).to_csv(output/'separate_condition_refits.csv', index=False)
    train = frame[frame.subset == 'train']
    options = dict(max_iter=200, max_leaf_nodes=7, min_samples_leaf=100,
                   l2_regularization=1., early_stopping=False, random_state=1234)
    rows = []
    for columns in (['m', 'gain'], ['m', 'gain', 'node_entropy']):
        estimator = HistGradientBoostingClassifier(**options)
        estimator.fit(train[columns], train.terminal, sample_weight=train.weight/train.weight.mean())
        for subset, part in frame.groupby('subset', sort=False):
            rows.append(dict(features='+'.join(columns), subset=subset,
                             **evaluate(part, estimator.decision_function(part[columns]))))
    pd.DataFrame(rows).to_csv(output/'nonlinear_probes.csv', index=False)
    (output/'nonlinear_probe_config.json').write_text(json.dumps(dict(options,
        fit_subset='train', production_model=False, test_opened=False), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--group', default='xixi_bhv')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threshold-controls', action='store_true', help='Also probe fixed A=10.5 and 12 on copied models.')
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = checkpoint_path(args.output, args.group, True)
    model, _, record = load_model(path, args.device)
    digest = parameter_hash(model)
    output = path.parent/'diagnosis'
    output.mkdir(exist_ok=True)
    cache = output/'features.joblib'
    if cache.exists():
        saved = joblib.load(cache)
        assert saved['parameters_sha256'] == digest
        frame = saved['frame']
    else:
        frame = extract(model, record, args.device)
        joblib.dump(dict(parameters_sha256=digest, frame=frame), cache)
    train = frame[frame.subset == 'train'].reset_index(drop=True)
    current = dict(columns=['m', 'negative_gain'], intercept=float(model.stop_bias),
                   coefficients=[float(model.acceptance_weight), float(model.gain_weight)])
    if model.raw_progress_weight is not None:
        current['columns'].append('time')
        current['coefficients'].append(float(model.progress_weight))
    if model.log_confirmation_weight is not None:
        current['columns'].append('confirmation')
        current['coefficients'].append(float(model.confirmation_weight))
    probes = dict(current=current)
    for name, columns, constrained, balanced in (
            ('constant', [], True, False), ('refit', ['m', 'negative_gain'], True, False),
            ('free_sign', ['m', 'negative_gain'], False, False),
            ('best_gain', ['m', 'negative_best_gain'], True, False),
            ('with_time', ['m', 'negative_gain', 'time'], True, False),
            ('with_entropy', ['m', 'negative_gain', 'negative_entropy'], True, False),
            ('balanced', ['m', 'negative_gain'], True, True)):
        probes[name] = fit_readout(train, columns, constrained=constrained, balanced=balanced)
    rows, gradients = [], []
    for name, probe in probes.items():
        for subset, part in frame.groupby('subset', sort=False):
            score = score_readout(part, probe)
            rows.append(dict(probe=name, subset=subset, dataset='all', **evaluate(part, score)))
            for dataset, single in part.groupby('dataset', sort=False):
                score = score_readout(single, probe)
                row = evaluate(single, score)
                row['stopping_nll'] *= part.dataset.nunique()
                row['continue_nll'] *= part.dataset.nunique()
                row['terminal_nll'] *= part.dataset.nunique()
                rows.append(dict(probe=name, subset=subset, dataset=dataset, **row))
    for subset, part in frame.groupby('subset', sort=False):
        h = expit(score_readout(part, current))
        matrix = np.column_stack((np.ones(len(part)), design(part, current['columns'])))
        names = ['bias', 'acceptance_weight', 'gain_weight']
        if model.raw_progress_weight is not None:
            names.append('progress_weight')
        if model.log_confirmation_weight is not None:
            names.append('confirmation_weight')
        for terminal in (False, True):
            mask = part.terminal.to_numpy() == terminal
            gradient = matrix[mask].T@(part.weight.to_numpy()[mask]*(h[mask]-terminal))
            gradients.append(dict(subset=subset, terminal=terminal,
                **{name: float(value) for name, value in zip(names, gradient)}))
    (output/'readout_parameters.json').write_text(json.dumps(probes, indent=2)+'\n')
    pd.DataFrame(rows).to_csv(output/'readout_metrics.csv', index=False)
    pd.DataFrame(gradients).to_csv(output/'loss_gradients.csv', index=False)
    signal_summary(frame).to_csv(output/'signals.csv', index=False)
    gradient_file = output/'threshold_gradients.csv'
    if not gradient_file.exists():
        threshold_gradients(model, record, args.device).to_csv(gradient_file, index=False)
    if args.threshold_controls:
        controls = []
        for threshold in (float(model.reward_threshold), 10.5, 12.):
            states = frame if threshold == float(model.reward_threshold) else extract(model, record, args.device, threshold)
            fit = fit_readout(states[states.subset == 'train'].reset_index(drop=True), ['m', 'negative_gain'])
            for subset, part in states.groupby('subset', sort=False):
                controls.append(dict(reward_threshold=threshold, subset=subset,
                    **evaluate(part, score_readout(part, fit)),
                    q_median_continue=float(part.loc[~part.terminal, 'q'].median()),
                    q_median_terminal=float(part.loc[part.terminal, 'q'].median()), **fit))
        (output/'threshold_controls.json').write_text(json.dumps(controls, indent=2)+'\n')
    summary = pd.DataFrame(rows).query("dataset == 'all'")
    supplemental_probes(frame, output)
    from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import plot_stop_diagnosis
    plot_stop_diagnosis(frame[frame.subset == 'validation'], probes, summary, output)
    print(summary.to_string(index=False), flush=True)
    assert parameter_hash(model) == digest
    (output/'status.json').write_text(json.dumps(dict(stage='complete', parameters_sha256=digest,
        train_only_frozen_readout_probes=True, production_parameters_unchanged=True,
        test_opened=False, validation_used_for_selection=False), indent=2)+'\n')


if __name__ == '__main__':
    main()
