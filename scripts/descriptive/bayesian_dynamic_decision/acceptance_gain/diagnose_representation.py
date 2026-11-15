"""TRAIN-only frozen STOP probes: identify information lost by acceptance/gain.

All reported scores are on TRAIN or VALIDATION. No candidate is promoted and
no production checkpoint, split, TEST result or simulation is modified.
"""

import argparse
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import load_fitted_model
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    OUTPUT, checkpoint_path, condition_snapshot, load_model, prepare_conditions,
)
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.analyze import parameter_hash
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.diagnose import evaluate
from scripts.descriptive.bayesian_dynamic_decision.common import DATA_DIR, fit_path


@torch.no_grad()
def extract(model, record, device):
    prepared, tensors = prepare_conditions(record, ('train', 'validation'), device)
    frames, hashes, replay = [], {}, []
    for condition, (dataset, data) in enumerate(prepared.items()):
        candidate = condition_snapshot(model, record['config'], data['geometry'], condition)
        baseline, _, saved = load_fitted_model(fit_path(DATA_DIR, dataset), device)
        for subset in ('train', 'validation'):
            assert saved['split'][subset] == record['split'][dataset][subset]
        hashes[dataset] = parameter_hash(baseline)
        for source, network in (('candidate', candidate), ('baseline', baseline)):
            for subset in ('train', 'validation'):
                values = tensors[dataset][subset]
                chunks = []
                for start in range(0, len(values.lengths), 128):
                    part = values.select(slice(start, start + 128))
                    belief = network.belief(part.value_indices, part.fixations, part.lengths)
                    steps = torch.arange(belief.shape[1], device=device)[None].expand(belief.shape[:2])
                    active = steps <= part.lengths[:, None]
                    previous = torch.cat((part.fixations.new_zeros((len(part.lengths), 1)), part.fixations), 1)
                    state = network.state_features(belief[active], previous[active])
                    means, entropy = state[:, :14], state[:, 14:28]
                    # Evaluate the same acceptance/gain transformation on both belief sources.
                    fixation = network.fixation_head(state)
                    decision = candidate.decision_values(belief[active], fixation)
                    pmf = candidate.path_rewards.reward_distributions(belief[active])
                    path_mean = pmf @ candidate.reward_levels
                    path_entropy = -(pmf * pmf.clamp_min(1e-300).log()).sum(-1) / np.log(16.)
                    trial = torch.arange(start, start + len(part.lengths), device=device)[:, None].expand_as(steps)
                    row = dict(dataset=dataset, source=source, subset=subset,
                        trial=trial[active].cpu().numpy(), time=steps[active].cpu().numpy(),
                        terminal=(steps == part.lengths[:, None])[active].cpu().numpy(),
                        previous=previous[active].cpu().numpy(),
                        m=decision['path_evidence'].amax(-1).cpu().numpy(),
                        gain=decision['exploration_gain'].cpu().numpy(),
                        node_entropy=entropy.mean(-1).cpu().numpy())
                    for prefix, tensor in (('mu', means), ('h', entropy),
                                           ('pm', path_mean), ('ph', path_entropy)):
                        row.update({f'{prefix}{i+1}': tensor[:, i].cpu().numpy() for i in range(tensor.shape[1])})
                    if source == 'baseline':
                        stop = baseline.stop_logits(state)
                        row['saved_score'] = (stop[:, 1] - stop[:, 0]).cpu().numpy()
                    else:
                        row['saved_score'] = (candidate.stop_bias + candidate.acceptance_weight *
                            decision['path_evidence'].amax(-1) - candidate.gain_weight *
                            decision['exploration_gain']).cpu().numpy()
                    frame = pd.DataFrame(row)
                    frame['weight'] = 1. / (len(prepared) * len(values.lengths))
                    chunks.append(frame)
                frame = pd.concat(chunks, ignore_index=True)
                frames.append(frame)
                if source == 'baseline' and subset == 'validation':
                    metrics = evaluate(frame, frame.saved_score.to_numpy())
                    error = abs(metrics['stopping_nll'] * len(prepared) - saved['validation']['stopping_time_nll_mean'])
                    assert error < 1e-9
                    replay.append(dict(dataset=dataset, stop_nll_error=error))
                print(json.dumps(dict(stage='extract', source=source, dataset=dataset, subset=subset)), flush=True)
    return dict(frame=pd.concat(frames, ignore_index=True), baseline_hashes=hashes, replay_checks=replay)


def feature_sets(frame):
    means = frame[[f'mu{i}' for i in range(1, 15)]].to_numpy()
    entropy = frame[[f'h{i}' for i in range(1, 15)]].to_numpy()
    pm = frame[[f'pm{i}' for i in range(1, 9)]].to_numpy()
    ph = frame[[f'ph{i}' for i in range(1, 9)]].to_numpy()
    order = np.argsort(entropy, axis=1)
    path_order = np.argsort(ph, axis=1)
    roles = np.column_stack((entropy[:, :2].mean(1), entropy[:, 2:6].mean(1), entropy[:, 6:].mean(1)))
    mg = frame[['m', 'gain']].to_numpy()
    return dict(mg=mg, mg_entropy=np.column_stack((mg, entropy.mean(1))),
        mg_roles=np.column_stack((mg, roles)), roles=roles,
        means=means, entropy=entropy, nodes=np.column_stack((means, entropy)),
        sorted_entropy=np.sort(entropy, axis=1),
        sorted_nodes=np.column_stack((np.take_along_axis(means, order, 1), np.take_along_axis(entropy, order, 1))),
        paths=np.column_stack((pm, ph)),
        sorted_paths=np.column_stack((np.take_along_axis(pm, path_order, 1), np.take_along_axis(ph, path_order, 1))))


def fit_linear(x, target, weight):
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-12)
    matrix = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    def objective(theta):
        score = matrix @ theta
        return (weight * (np.logaddexp(0., score) - target * score)).sum(), matrix.T @ (weight * (expit(score) - target))
    result = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method='L-BFGS-B',
        options=dict(ftol=1e-12, gtol=1e-8, maxiter=600))
    coefficient = result.x[1:] / scale
    intercept = result.x[0] - coefficient @ mean
    return lambda a: a @ coefficient + intercept, dict(coefficient=coefficient.tolist(), intercept=float(intercept),
        iterations=int(result.nit), success=bool(result.success), train_objective=float(result.fun))


def fit_mlp(x, target, weight, device, seed=1234):
    """One fixed diagnostic fit, same 16-tanh architecture; no VALIDATION selection."""
    torch.manual_seed(seed)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-12)
    inputs = torch.as_tensor((x - mean) / scale, device=device)
    y = torch.as_tensor(target.astype(float), device=device)
    w = torch.as_tensor(weight, device=device)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 16, dtype=torch.float64), torch.nn.Tanh(),
                              torch.nn.Linear(16, 1, bias=False, dtype=torch.float64)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=.01)
    for _ in range(1500):
        optimizer.zero_grad()
        score = net(inputs).squeeze(-1)
        loss = (w * (torch.nn.functional.softplus(score) - y * score)).sum()
        loss.backward()
        optimizer.step()
    @torch.no_grad()
    def predict(a):
        return net(torch.as_tensor((a - mean) / scale, device=device)).squeeze(-1).cpu().numpy()
    return predict, dict(seed=seed, steps=1500, learning_rate=.01, train_objective=float(loss.detach()),
        mean=mean.tolist(), scale=scale.tolist(), state={k:v.detach().cpu().tolist() for k,v in net.state_dict().items()})


def run_probes(frame, output, device):
    rows, parameters = [], {}
    options = dict(max_iter=200, max_leaf_nodes=7, min_samples_leaf=100, l2_regularization=1.,
                   early_stopping=False, random_state=1234)
    def report(part, score, source, probe):
        for subset in ('train', 'validation'):
            mask = part.subset.to_numpy() == subset
            selected, predicted = part.loc[mask], score[mask]
            rows.append(dict(source=source, probe=probe, dataset='all', subset=subset, **evaluate(selected, predicted)))
            for dataset in selected.dataset.unique():
                keep = selected.dataset.to_numpy() == dataset
                metrics = evaluate(selected.loc[keep], predicted[keep])
                metrics['stopping_nll'] *= selected.dataset.nunique()
                rows.append(dict(source=source, probe=probe, dataset=dataset, subset=subset, **metrics))
        pd.DataFrame(rows).to_csv(output / 'metrics.csv', index=False)
        print(json.dumps(rows[-6]), flush=True)

    for source, part in frame.groupby('source', sort=False):
        part = part.reset_index(drop=True)
        train = part.subset.to_numpy() == 'train'
        y, weight = part.terminal.to_numpy()[train], part.weight.to_numpy()[train]
        features = feature_sets(part)
        report(part, part.saved_score.to_numpy(), source, 'saved')
        for kind, names in (
                ('linear', ('mg', 'mg_entropy', 'mg_roles', 'roles', 'means', 'entropy', 'nodes', 'paths', 'sorted_paths')),
                ('boost', ('mg', 'mg_roles', 'roles', 'means', 'entropy', 'sorted_entropy', 'nodes', 'sorted_nodes', 'paths', 'sorted_paths')),
                ('mlp', ('nodes', 'sorted_nodes', 'entropy'))):
            for name in names:
                x = features[name]
                if kind == 'linear':
                    predict, parameter = fit_linear(x[train], y, weight)
                elif kind == 'mlp':
                    predict, parameter = fit_mlp(x[train], y, weight, device)
                else:
                    estimator = HistGradientBoostingClassifier(**options).fit(x[train], y, sample_weight=weight / weight.mean())
                    predict, parameter = estimator.decision_function, options
                    joblib.dump(estimator, output / f'{source}_{kind}_{name}.joblib')
                key = f'{kind}_{name}'
                parameters[f'{source}/{key}'] = parameter
                report(part, predict(x), source, key)
                (output / 'parameters.json').write_text(json.dumps(parameters, indent=2) + '\n')
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = checkpoint_path(OUTPUT, 'xixi_bhv', True)
    model, _, record = load_model(path, args.device)
    output = path.parent / 'diagnosis' / 'representation'
    output.mkdir(parents=True, exist_ok=True)
    cache = output / 'features.joblib'
    digest = parameter_hash(model)
    if cache.exists():
        saved = joblib.load(cache)
        assert saved['candidate_hash'] == digest
    else:
        saved = extract(model, record, args.device)
        saved['candidate_hash'] = digest
        joblib.dump(saved, cache, compress=3)
    run_probes(saved['frame'], output, args.device)
    (output / 'status.json').write_text(json.dumps(dict(status='complete', test_opened=False,
        parameter_hash_before=digest, parameter_hash_after=parameter_hash(model),
        baseline_replay_checks=saved['replay_checks'], note='Frozen TRAIN-only diagnostics, not fitted production models.'), indent=2) + '\n')


if __name__ == '__main__':
    main()
