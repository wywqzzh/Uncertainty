"""TRAIN-only scalar STOP probes on frozen beliefs; never load TEST trials."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import torch

from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    OUTPUT, load_model, condition_snapshot, prepare_conditions,
)


def sum_distribution(left, right):
    """Convolve independent integer distributions along the final axis."""
    result = np.zeros((*left.shape[:-1], left.shape[-1] + right.shape[-1] - 1))
    for i in range(left.shape[-1]):
        result[..., i:i + right.shape[-1]] += left[..., i, None] * right
    return result


def max_distribution(left, right):
    """Independent children on the same support; shared ancestors added later."""
    cdf = left.cumsum(-1) * right.cumsum(-1)
    return np.diff(cdf, axis=-1, prepend=0.)


def best_reward_distribution(beliefs):
    """Exact max of eight CORRELATED path rewards on the current binary tree."""
    leaf = beliefs[..., 6:14, :].reshape(*beliefs.shape[:-2], 4, 2, 6)
    best_leaf = max_distribution(leaf[..., 0, :], leaf[..., 1, :])
    branch = sum_distribution(beliefs[..., 2:6, :], best_leaf)  # 2..12
    branch = branch.reshape(*beliefs.shape[:-2], 2, 2, 11)
    best_branch = max_distribution(branch[..., 0, :], branch[..., 1, :])
    side = sum_distribution(beliefs[..., :2, :], best_branch)  # 3..18
    return max_distribution(side[..., 0, :], side[..., 1, :])


def numerical_checks():
    rng = np.random.default_rng(1234)
    levels = np.arange(3, 19)
    paths = np.array([[0, 2, 6], [0, 2, 7], [0, 3, 8], [0, 3, 9],
                      [1, 4, 10], [1, 4, 11], [1, 5, 12], [1, 5, 13]])
    # Exhaust all 2^14 configurations for independently distributed binary nodes.
    probabilities = rng.uniform(.1, .9, 14)
    belief = np.zeros((14, 6))
    belief[:, 0], belief[:, 1] = probabilities, 1. - probabilities
    assignments = (np.arange(2 ** 14)[:, None] >> np.arange(14)) & 1
    mass = np.where(assignments == 0, probabilities, 1. - probabilities).prod(-1)
    maxima = (assignments[:, paths] + 1).sum(-1).max(-1)
    exact = np.bincount(maxima - 3, weights=mass, minlength=16)
    computed = best_reward_distribution(belief)
    np.testing.assert_allclose(computed, exact, atol=2e-14)
    # Common uncertain reward affects reward entropy, but cannot alter the winner.
    belief = np.eye(6)[np.zeros(14, dtype=int)]
    belief[0] = 1. / 6
    belief[2], belief[6] = np.eye(6)[5], np.eye(6)[5]
    means = (belief @ np.arange(1, 7))[paths].sum(-1)
    regret = best_reward_distribution(belief) @ levels - means.max()
    assert abs(regret) < 2e-14
    # Same eight reward marginals, different locations of uncertainty within paths.
    first = np.full((14, 6), 1./6)
    first[0] = [1., 0., 0., 0., 0., 0.]
    first[[2, 3]] = [.25, .5, .25, 0., 0., 0.]
    second = np.full((14, 6), 1./6)
    second[[0, 2, 3]] = [.5, .5, 0., 0., 0., 0.]
    marginals = []
    certainties = []
    for state in (first, second):
        marginals.append(np.stack([np.convolve(np.convolve(state[a], state[b]), state[c])
                                   for a, b, c in paths]))
        entropy = -(state * np.log(np.maximum(state, 1e-300))).sum(-1)/np.log(6.)
        certainties.append(1.-entropy.min())
    np.testing.assert_array_equal(*marginals)
    return dict(enumeration_max_error=float(np.abs(computed - exact).max()),
                common_uncertainty_regret=float(regret),
                identical_path_marginals_node_certainty=certainties)


@torch.no_grad()
def extract(model, geometry, record):
    prepared, tensors = prepare_conditions(record, ('train', 'validation'), 'cpu')
    results = dict(train=[], validation=[])
    levels = np.arange(3, 19)
    for condition, dataset in enumerate(record['config']['model']['joint_contrast']['datasets']):
        single = condition_snapshot(model, record['config'], geometry, condition)
        prior_paths = single.path_rewards.reward_distributions(single.belief.prior.expand(14, 6)).numpy()
        for subset in results:
            trials = tensors[dataset][subset]
            parts = []
            for start in range(0, len(trials.lengths), 128):
                batch = trials.select(slice(start, start + 128))
                belief = single.belief(batch.value_indices, batch.fixations, batch.lengths)
                active = torch.arange(belief.shape[1])[None] <= batch.lengths[:, None]
                previous = torch.cat((torch.zeros((len(batch.lengths), 1), dtype=torch.long),
                                      batch.fixations), dim=1)[active]
                state = belief[active]
                fixation = single.fixation_head(single.state_features(state, previous))
                values = single.decision_values(state, fixation)
                path_pmf = values['reward_distribution'].numpy()
                entropy = single.path_entropy(values['reward_distribution']).numpy()
                policy = single.choice_scores(values).softmax(-1).numpy()
                _, node_entropy = single.belief.statistics(state)
                local_confirmation = (1. - node_entropy[:, single.path_rewards.path_nodes]).amax(-1).numpy()
                information = (path_pmf * (np.log(np.maximum(path_pmf, 1e-300))
                                           - np.log(prior_paths))).sum(-1)
                expected_best = best_reward_distribution(state.numpy()) @ levels
                means = path_pmf @ levels
                regret = expected_best - means.max(-1)
                policy_regret = expected_best - (policy * means).sum(-1)
                assert regret.min() > -2e-12
                assert policy_regret.min() > -2e-12
                time_index = torch.arange(belief.shape[1]).expand(len(batch.lengths), -1)[active].numpy()
                terminal = (torch.arange(belief.shape[1])[None] == batch.lengths[:, None])[active].numpy()
                data = dict(
                    a=values['path_evidence'].max(-1).values.numpy(),
                    minus_gain=-values['exploration_gain'].numpy(),
                    node=single.confirmation(state).numpy(),
                    path_reward_entropy=1. - (policy * entropy).sum(-1),
                    choice_entropy=1. + (policy * np.log(np.maximum(policy, 1e-300))).sum(-1) / np.log(8.),
                    minus_regret=-regret,
                    minus_policy_regret=-policy_regret,
                    max_path_kl=information.max(-1),
                    max_path_peak=path_pmf.max(axis=(-1, -2)),
                    weighted_local_confirmation=(policy * local_confirmation).sum(-1),
                    preferred_path_local_confirmation=local_confirmation[np.arange(len(policy)), policy.argmax(-1)],
                    t=time_index, stop=terminal,
                )
                parts.append(pd.DataFrame(data))
            frame = pd.concat(parts, ignore_index=True)
            frame['dataset'], frame['condition'] = dataset, condition
            frame['weight'] = 1. / (5 * len(trials.lengths))
            results[subset].append(frame)
            print(json.dumps(dict(stage='extract', dataset=dataset, subset=subset,
                                  trials=len(trials.lengths), states=len(frame))), flush=True)
    return {key: pd.concat(frames, ignore_index=True) for key, frames in results.items()}


def fit_probe(train, feature):
    names = ['a', 'minus_gain'] + ([feature] if feature != 'none' else [])
    if feature == 'local_mixture':
        names = ['a', 'minus_gain', 'node', 'weighted_local_confirmation']
    weights = train.weight.to_numpy()
    values = train[names].to_numpy()
    mean = np.average(values, axis=0, weights=weights)
    scale = np.sqrt(np.average((values-mean) ** 2, axis=0, weights=weights))
    x = np.column_stack((np.ones(len(values)), (values-mean)/scale))
    y = train.stop.to_numpy(float)
    def objective(parameters):
        z = x @ parameters
        loss = (weights * (np.logaddexp(0., z) - y*z)).sum()
        gradient = x.T @ (weights * (expit(z)-y))
        return loss, gradient
    initial = np.zeros(x.shape[1])
    frequency = np.average(y, weights=weights)
    initial[0] = np.log(frequency/(1.-frequency))
    result = minimize(objective, initial, jac=True, method='L-BFGS-B',
        bounds=[(None, None)] + [(0., None)] * len(names),
        options=dict(maxiter=500, ftol=1e-13, gtol=1e-9, maxls=40))
    assert result.success, result.message
    coefficients = result.x[1:] / scale
    intercept = result.x[0] - mean @ coefficients
    return names, intercept, coefficients, result


def measure(frame, logits, name):
    rows = []
    y = frame.stop.to_numpy(bool)
    losses = np.logaddexp(0., logits) - y*logits
    predicted = logits >= 0.
    for dataset, indices in frame.groupby('dataset', sort=False).indices.items():
        truth, prediction = y[indices], predicted[indices]
        rows.append(dict(probe=name, dataset=dataset, trials=int(truth.sum()), states=len(indices),
            stop_nll=float(losses[indices].sum()/truth.sum()),
            overall_stop=float((prediction == truth).mean()),
            terminal_stop=float(prediction[truth].mean()),
            continue_accuracy=float((~prediction[~truth]).mean()),
            terminal_probability=float(expit(logits[indices][truth]).mean())))
    return rows


def plot_summary(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    order = ['node', 'path_reward_entropy', 'choice_entropy', 'minus_regret',
             'weighted_local_confirmation', 'local_mixture']
    labels = ['Node certainty', 'Path reward entropy', 'Choice entropy',
              'Expected regret', 'Path-local confirmation', 'Local mixture']
    selected = summary[summary.subset == 'validation'].set_index('probe').loc[order]
    colors = ['#666666', '#3878a8', '#3878a8', '#3878a8', '#b47c41', '#d55e00']
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), layout='constrained')
    for axis, key, label in zip(axes, ['terminal_stop', 'stop_nll'],
                               ['Terminal STOP accuracy', 'Stopping-time NLL / trial']):
        values = selected[key].to_numpy()
        axis.barh(range(len(order)), values, color=colors, height=.64)
        axis.invert_yaxis()
        axis.set_yticks(range(len(order)), labels)
        axis.set_xlabel(label)
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_xlim(0, .72 if key == 'terminal_stop' else 2.85)
        for y, value in enumerate(values):
            text = f'{100*value:.1f}%' if key == 'terminal_stop' else f'{value:.3f}'
            axis.text(value + (.012 if key == 'terminal_stop' else .045), y, text,
                      va='center', fontsize=9)
    axes[0].xaxis.set_major_formatter(PercentFormatter(1.))
    axes[1].set_yticklabels([])
    figure.suptitle('Frozen-feature validation probes', fontsize=12)
    figure.savefig(output/'stop_feature_comparison.png', dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
        default=OUTPUT/'xixi_bhv/forgetting/joint_seed-1234.joblib')
    parser.add_argument('--output', type=Path, default=OUTPUT.parent/'path_stop_diagnosis')
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in args.checkpoint.parent.parent.parent.rglob('*') if p.is_file()}
    model, geometry, record = load_model(args.checkpoint)
    assert record['config']['model']['acceptance_gain']['choice_mode'] == 'mean_entropy'
    checks = numerical_checks()
    data = extract(model, geometry, record)
    rows, parameters = [], []
    for subset, frame in data.items():
        z = (float(model.stop_bias) + float(model.acceptance_weight)*frame.a.to_numpy()
             + float(model.gain_weight)*frame.minus_gain.to_numpy()
             + float(model.confirmation_weight)*(frame.node.to_numpy()-.5))
        for row in measure(frame, z, 'saved_node'):
            row['subset'] = subset
            rows.append(row)
    for feature in ('node', 'none', 'path_reward_entropy', 'choice_entropy',
                    'minus_regret', 'minus_policy_regret', 'max_path_kl', 'max_path_peak',
                    'weighted_local_confirmation', 'preferred_path_local_confirmation', 'local_mixture'):
        names, bias, coefficients, fit = fit_probe(data['train'], feature)
        parameters.append(dict(probe=feature, bias=bias, train_objective=fit.fun,
                               iterations=fit.nit, **dict(zip(names, coefficients))))
        for subset, frame in data.items():
            z = bias + frame[names].to_numpy() @ coefficients
            for row in measure(frame, z, feature):
                row['subset'] = subset
                rows.append(row)
        print(json.dumps(dict(stage='probe', feature=feature, train_nll=fit.fun,
                              iterations=fit.nit)), flush=True)
    table = pd.DataFrame(rows)
    summary = table.groupby(['subset', 'probe'], sort=False)[
        ['stop_nll', 'overall_stop', 'terminal_stop', 'continue_accuracy']].mean().reset_index()
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output/'by_condition.csv', index=False)
    summary.to_csv(args.output/'summary.csv', index=False)
    pd.DataFrame(parameters).to_csv(args.output/'coefficients.csv', index=False)
    plot_summary(summary, args.output)
    data['validation'].groupby(['dataset', 't', 'stop'])[
        ['node', 'path_reward_entropy', 'choice_entropy', 'minus_regret', 'minus_policy_regret',
         'max_path_kl', 'max_path_peak', 'weighted_local_confirmation', 'preferred_path_local_confirmation']
    ].agg(['mean', 'count']).to_csv(args.output/'features_by_time.csv')
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    node_nll = summary.query("subset == 'validation' and probe == 'saved_node'").stop_nll.item()
    cached = json.loads((args.checkpoint.parent/'validation/status.json').read_text())
    np.testing.assert_allclose(node_nll, cached['mean']['stopping_time_nll_mean'], rtol=0., atol=2e-13)
    mixture = parameters[-1]
    local_weight = mixture['weighted_local_confirmation']
    mixture_fraction = local_weight/(local_weight + mixture['node'])
    method = dict(checkpoint=str(args.checkpoint), best_epoch=record['best_epoch'],
        frozen='belief, fixation, choice, acceptance and exploration gain',
        fitting='TRAIN only; intercept and nonnegative coefficients of a, -G, C; local_mixture uses two C terms (one extra coefficient)',
        evaluation='Exploratory VALIDATION, equal weight over five conditions',
        test_evaluated=False, simulation_generated=False, model_code_modified=False,
        numerical_checks=checks, protected_files=len(hashes), seconds=time.perf_counter()-start,
        local_mixture_fraction=float(mixture_fraction),
        literature=['https://doi.org/10.1371/journal.pcbi.1008863',
                    'https://doi.org/10.1038/s41467-020-15581-6',
                    'https://doi.org/10.1038/s41562-022-01332-8'],
        caveat='Selected baseline used VALIDATION; this is a frozen-feature diagnostic, not a generalization test or a joint fit.')
    (args.output/'method.json').write_text(json.dumps(method, indent=2)+'\n')
    print(summary[summary.subset == 'validation'].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
