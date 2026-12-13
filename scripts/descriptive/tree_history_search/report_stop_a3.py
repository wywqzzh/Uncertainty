"""Paired validation and closed-loop fixation counts for the expected and sampled update models."""
from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from uncertainty.bayesian_dynamic_decision.checkpoint import load_fitted_model
from uncertainty.bayesian_dynamic_decision.path_entropy_choice import PathEntropyChoiceModel
from uncertainty.bayesian_dynamic_decision.sampled_gaze import _sampled_states
from scripts.descriptive.tree_history_search.fit_stop_a3 import (
    LOW_JOINT_ROOT, PATH_ENTROPY_FITS, VERSION, a3_state, evaluate, initialize_a3, load_weights, prepare_conditions,
)
from scripts.descriptive.tree_history_search.plot_stop_a3 import (
    ACCURACIES, COEFFICIENTS, CONDITIONS, plot_report,
)

FITS = LOW_JOINT_ROOT / 'seed1234'
REPEATS, CAP, SEED = 128, 30, 1234


def check_predictions(pred, trials, labels):
    """Recompute the metrics on unpadded validation events from cached log probabilities."""
    np.testing.assert_array_equal(pred['trial_ids'], trials.trial_ids)
    np.testing.assert_array_equal(pred['lengths'], trials.lengths)
    np.testing.assert_array_equal(pred['choice'], labels)
    t = np.arange(trials.max_fixations + 1)[None]
    early = t < trials.lengths[:, None]
    end = t == trials.lengths[:, None]
    valid = early | end
    stop = pred['stop_log_probabilities']
    np.testing.assert_allclose(np.exp(stop[valid]).sum(-1), 1., atol=1e-10, rtol=0.)
    correct = stop.argmax(-1) == end
    result = dict(stop_top1=correct[valid].mean(), terminal_stop_top1=correct[end].mean(),
                  continue_top1=correct[early].mean(),
                  stopping_time_nll=-(stop[..., 0][early].sum()+stop[..., 1][end].sum())/len(labels))
    mask = early[:, :-1]
    for key, target, lp in [('fixation', trials.fixations[mask]-1, pred['fixation_log_probabilities'][mask]),
                            ('choice', labels, pred['choice_log_probabilities'])]:
        np.testing.assert_allclose(np.exp(lp).sum(-1), 1., atol=1e-10, rtol=0.)
        hits = np.argsort(-lp, kind='stable')[:, :2] == target[:, None]
        result[key+'_top1'] = hits[:, 0].mean()
        result[key+'_top2'] = hits.any(-1).mean()
        result[key+'_nll'] = -lp[np.arange(len(target)), target].mean()
    result['score'] = result['fixation_nll'] + result['stopping_time_nll'] + result['choice_nll']
    return result


def count_pmf(counts, *, support_max=CAP):
    flat = np.asarray(counts).ravel()
    if flat.min() < 0 or flat.max() > support_max:
        raise ValueError(f'Unexpected fixation count outside 0–{support_max}')
    return np.bincount(flat, minlength=support_max+1) / flat.size


def conditional_stop(lengths, h=None):
    """At-risk mean hazard after t gazes, or actual fraction terminating at t."""
    steps = np.arange(lengths.max()+1)
    at_risk = lengths[:,None] >= steps
    if h is None:
        return (lengths[:,None] == steps).sum(0)/at_risk.sum(0)
    return np.where(at_risk, h, 0.).sum(0)/at_risk.sum(0)


@torch.no_grad()
def original_predictions(source, model, data, condition):
    """Check that the original path model replays the cached validation predictions."""
    original = joblib.load(source/'metrics.joblib')
    pred = dict(vars(joblib.load(source/'prediction.joblib')), trial_ids=original['trial_ids'],
                lengths=original['trial_fixation_count'], choice=data.choices.cpu().numpy())
    fix, stop, choice, _ = model(data.value_indices, data.fixations, data.lengths, condition)
    for name, logits in [('fixation',fix), ('stop',stop), ('choice',choice)]:
        np.testing.assert_allclose(logits.log_softmax(-1).cpu().numpy(),
                                   pred[name+'_log_probabilities'], atol=1e-9, rtol=1e-9)
    return pred, dict(original, stopping_time_nll=original['stopping_time_nll_mean'])


@torch.no_grad()
def simulate_counts(model, values, repeats, seed=1234, cap=30, *, condition=0):
    """Use only task values. Reuse the same independent random numbers across models."""
    device = values.device
    values = values.repeat(repeats, 1)
    n = len(values)
    rng = torch.Generator(device=device).manual_seed(seed)
    draws = torch.rand((n, cap+1, 16), device=device, generator=rng, dtype=torch.float64)
    lengths = torch.full((n,), cap, device=device, dtype=torch.long)
    active = torch.arange(n, device=device)
    seq = torch.empty(n, 0, device=device, dtype=torch.long)
    original = isinstance(model, PathEntropyChoiceModel)
    if original:
        kernels = model.belief.observation_kernels(condition)
        belief = model.belief.prior.expand(n, 14, 6)
        previous = torch.zeros_like(active)
    else:
        gaze = model.policy.gaze
    for t in range(cap+1):
        if not active.numel():
            break
        if original:
            # Original expected observation update, with the same STOP and gaze draws as A3.
            belief = model.belief.step(belief, values[active], kernels[previous])
            fix, stop, _ = model.decision_logits(belief, previous, completed_fixations=t)
            logp, logits = fix.log_softmax(-1), stop[:, 1] - stop[:, 0]
        else:
            # Reuse the prefix of each draw so each observation enters its chain exactly once.
            elapsed = lengths.new_full((len(active),), t)
            u = draws[active, :t+1, :14].unsqueeze(-1).contiguous()
            states, prev, _, _ = _sampled_states(gaze.belief, values[active], F.pad(seq, (0, 1), value=-1),
                                                 elapsed+1, condition, u, step_scores=False)
            logp = gaze(states[-1:], prev[:, -1:])[:, 0, 0]
            logits = model.stop[condition](states[-1, :, :, 0], logp)[:, 1]
            logits += model.history_offset(seq, elapsed, condition)[:, -1]
        stopped = draws[active, t, 14] < logits.sigmoid()
        lengths[active[stopped]] = t
        active = active[~stopped]
        if t == cap:
            break
        cdf = logp[~stopped].exp().cumsum(-1)
        node = (cdf <= draws[active, t, 15:16]).sum(-1).clamp_max(13) + 1
        if original:
            belief, previous = belief[~stopped], node
        else:
            seq = torch.cat((seq[~stopped], node[:, None]), 1)
    return lengths.cpu().numpy(), active.numel()/n


def stop_nll(prediction):
    lp, lengths = prediction['stop_log_probabilities'], prediction['lengths']
    t = np.arange(lp.shape[1])[None, :]
    return -(lp[..., 0]*(t < lengths[:, None])).sum(1) - lp[np.arange(len(lengths)), lengths, 1]


@torch.no_grad()
def gather_scope(group, device, output, monkey, *, fits=FITS):
    folder = fits / monkey / group
    scope = 'no_mask' if group == 'no_mask' else 'mask'
    rec = joblib.load(folder / 'fit.joblib')
    model, initial = initialize_a3(monkey, scope, rec['init_seed'],
                                   contrast='1' if group == 'c1' else None, low_joint=group == 'mask')
    assert rec['schema_version'] == VERSION
    for key in ('monkey', 'scope', 'split', 'parameter_count', 'replay_seeds'):
        assert rec[key] == initial[key], key
    for key, value in a3_state(rec['initial_state_dict']).items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0., rtol=0.)
    assert rec['epochs'] == len(rec['history']) == rec['config']['training']['max_epochs']
    assert rec['config']['training']['train_draws'] == 1
    assert all(np.isfinite(r['train_loss']) and np.isfinite(r['mean_grad_norm']) for r in rec['history'])
    best = min((r for r in rec['history'] if 'score' in r), key=lambda r: r['score'])
    assert best['epoch'] == rec['best_epoch']
    load_weights(model, rec)
    model.to(device)
    prepared, tensors = prepare_conditions(rec, ('validation',), device)
    mean, _, replay = evaluate(model, prepared, tensors, rec, final=True)
    for k, v in mean.items():
        np.testing.assert_allclose(v, rec['final_validation'][k], atol=1e-9, rtol=1e-9)
    source = PATH_ENTROPY_FITS / monkey / scope / 'path_entropy'
    original_model, _, original_fit = load_fitted_model(source / 'fit.joblib', device)
    conditions = original_fit['config']['model']['joint_contrast']
    # The expected-update model still uses a single four-condition Mask fit.
    for j, (name, parts) in enumerate(tensors.items()):
        original_j = conditions['datasets'].index(name)
        c = 'No mask' if scope == 'no_mask' else str(conditions['contrasts'][original_j])
        assert rec['config']['model']['joint_contrast']['contrasts'][j] == conditions['contrasts'][original_j]
        data = parts['validation']
        trials = prepared[name]['subsets']['validation']['trials']
        labels = data.choices.cpu().numpy()
        pred = joblib.load(folder/'validation'/name/'predictions.joblib')
        for k, v in replay[name].items():
            np.testing.assert_allclose(v, pred[k], atol=1e-9, rtol=1e-9)
        original, ref = original_predictions(source/'validation'/name, original_model, data, original_j)
        lengths = trials.lengths
        # Keep the full empirical tail even where the simulation cap is below the longest trial.
        support_max = max(CAP, int(lengths.max()))
        pmf = pd.DataFrame({'observed': count_pmf(lengths, support_max=support_max)})
        hazard = pd.DataFrame(dict(n=np.bincount(lengths)[::-1].cumsum()[::-1],
                                   observed=conditional_stop(lengths)))
        rows, counts = [], {}
        for variant, fitted, fit, p, reference in [
            ('path_entropy', original_model, original_fit, original, ref),
            ('A3', model, rec, pred, rec['final_by_condition'][name]),
        ]:
            metrics = check_predictions(p, trials, labels)
            for key in (*ACCURACIES, 'stopping_time_nll'):
                np.testing.assert_allclose(metrics[key], reference[key], atol=1e-10, rtol=0.)
            index = j if variant == 'A3' else original_j
            sim, trunc = simulate_counts(fitted, data.value_indices, REPEATS, SEED, CAP, condition=index)
            counts[variant] = sim.reshape(REPEATS, len(lengths))
            pmf[variant] = count_pmf(sim, support_max=support_max)
            h = np.exp(p['stop_log_probabilities'][..., 1])
            hazard[variant] = conditional_stop(lengths, h)
            t = np.arange(h.shape[1])[None, :]
            active = t <= lengths[:, None]
            params = fitted.settings(j) if variant == 'A3' else fitted.stop_confirmation.parameters_summary()
            observer = fitted.policy.gaze.belief if variant == 'A3' else fitted.belief
            q1 = observer.observation_kernels(index)[0, 0].diagonal().mean().item()
            upper = params['stop_bias'] + .5 * (params['policy_confirmation_weight'] +
                                               params['path_confirmation_weight'])
            upper += max(0., params.get('count_weight', 0.) * lengths.max())
            limit = 1. / (1. + np.exp(-upper))
            assert h[active].max() <= limit + 1e-10
            rows.append(dict(variant=variant, monkey=monkey, scope=scope, condition=c, dataset=name,
                             trials=len(lengths), fixations=int(lengths.sum()), best_epoch=fit['best_epoch'],
                             **metrics, **params, q1=q1, stop_probability_upper_bound=limit,
                             mean_h_continue=h[t < lengths[:, None]].mean(),
                             mean_h_terminal=h[t == lengths[:, None]].mean(),
                             min_h=h[active].min(), max_h=h[active].max(),
                             mean_count=sim.mean(), observed_mean=lengths.mean(), truncation=trunc,
                             count_tv=.5*(pmf[variant]-pmf.observed).abs().sum(),
                             stop_calibration=np.average(hazard[variant]-hazard.observed, weights=hazard.n)))
        for dest, values in [(folder/'validation'/name/'counts.npz', {'counts': counts['A3']}),
                             (output/f'{name}_counts.npz', {'path_entropy': counts['path_entropy']})]:
            arrays = dict(trial_ids=trials.trial_ids, seed=SEED, observed=lengths, **values)
            if dest.exists():
                with np.load(dest) as cached:
                    for key, value in arrays.items():
                        np.testing.assert_array_equal(cached[key], value)
            else:
                np.savez_compressed(dest, **arrays)
        delta = stop_nll(pred) - stop_nll(original)
        np.testing.assert_allclose(delta.mean(), rows[1]['stopping_time_nll']-rows[0]['stopping_time_nll'], atol=1e-10)
        print(name, 'verified', len(lengths), 'trials', flush=True)
        yield c, (pd.DataFrame(rows).set_index('variant'), hazard, pmf), delta


def paired_intervals(deltas, repeats=10_000):
    """Resample paired trials within each condition. Give the four Mask conditions equal weight."""
    rng = np.random.default_rng(SEED)
    rows, mask = [], []
    for c, delta in deltas.items():
        draws = rng.choice(delta, size=(repeats, len(delta))).mean(1)
        rows.append((c, delta.mean(), *np.quantile(draws, [.025, .975])))
        if c != 'No mask':
            mask.append(draws)
    center = np.mean([v.mean() for c, v in deltas.items() if c != 'No mask'])
    rows.append(('Mask mean', center, *np.quantile(np.mean(mask, axis=0), [.025, .975])))
    return pd.DataFrame(rows, columns=['condition', 'A3_minus_path_entropy_stop_nll', 'low95', 'high95'])


def gather(device, output, monkey, *, fits=FITS):
    output.mkdir(parents=True, exist_ok=True)
    results, deltas = {}, {}
    for group in ('no_mask', 'c1', 'mask'):
        for c, frames, delta in gather_scope(group, device, output, monkey, fits=fits):
            results[c], deltas[c] = frames, delta
    assert list(results) == CONDITIONS
    for k, (file, index) in enumerate([('validation_by_condition', 'variant'),
                                      ('conditional_stop', 'completed_fixations'), ('fixation_counts', 'count')]):
        tables = [frames[k].rename_axis(index).reset_index().assign(condition=c) for c, frames in results.items()]
        pd.concat(tables, ignore_index=True).to_csv(output / f'{file}.csv', index=False)
    paired_intervals(deltas).to_csv(output/'paired_stop.csv', index=False)
    table = pd.concat([frames[0].reset_index().assign(condition=c) for c, frames in results.items()])
    columns = ['condition', 'variant', 'dataset', 'trials', 'fixations', *ACCURACIES, *COEFFICIENTS]
    table[columns].to_csv(output/'accuracy_and_stop_parameters.csv', index=False)
    return results


def read_tables(output):
    frames = [pd.read_csv(output/f'{name}.csv', dtype={'condition':str}) for name in
              ('validation_by_condition', 'conditional_stop', 'fixation_counts')]
    return {c: tuple(df.loc[df.condition == c].set_index(key) for df,key in zip(
        frames,('variant','completed_fixations','count'))) for c in CONDITIONS}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--monkey', choices=('xixi', 'yaya'), default='xixi')
    p.add_argument('--device', default='cuda')
    p.add_argument('--fits', type=Path, default=FITS, help='Root containing both monkeys and all retained fits')
    p.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    output = args.fits / f'summary_{args.monkey}'
    results = read_tables(output) if args.plot_only else gather(args.device, output, args.monkey, fits=args.fits)
    plot_report(results, output, args.monkey)
    print(output)


if __name__ == '__main__':
    main()
