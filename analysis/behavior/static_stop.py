"""Refit all 64 certainty subsets on frozen gaze, belief, and choice readouts."""

from argparse import ArgumentParser
from itertools import combinations
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from uncertainty.belief.statistics import entropy
from uncertainty.data.datasets import prepare_conditions
from uncertainty.experiments.paired import build_model, load_weights
from uncertainty.experiments.registry import GROUPS, OUTPUT, SEED

TERMS = ('N1', 'N2', 'N3', 'P1', 'P2', 'P3')
KEYS = ('bias', 'time', *TERMS)
SETS = [s for n in range(7) for s in combinations(TERMS, n)]
NAMES = ['+'.join(s) or 'Time' for s in SETS]
ORIGINAL = 'Original'
BASE = 'N3+P2'


def features(model, b, prev, time, j):
    """One row per valid decision state and perceptual history."""
    gaze, stop, paths = model.readout(b, prev, time, j)
    node = 1 - model.belief.statistics(b)[1]
    path = 1 - entropy(model.path.reward_distributions(b))
    t = time[:, None].expand_as(gaze[:, :, 0])
    x = torch.stack(
        (
            torch.ones_like(t),
            t,
            node.mean(-1) - 0.5,
            node.amax(-1) - 0.5,
            (node * gaze.exp()).sum(-1) - 0.5,
            path.mean(-1) - 0.5,
            path.amax(-1) - 0.5,
            (path * paths.exp()).sum(-1) - 0.5,
        ),
        -1,
    )
    return x, gaze, stop


def original(model, j):
    p = model.settings()
    v = np.zeros(8)
    v[[0, 1, 4, 6]] = [
        p[key][j]
        for key in ('stop_bias', 'count_weight', 'policy_confirmation_weight', 'path_confirmation_weight')
    ]
    return v


@torch.no_grad()
def cache(model, data, j, u, width):
    t = torch.arange(width + 1, device=data.lengths.device)
    valid = t[None] <= data.lengths[:, None]
    prev = F.pad(data.fixations[:, :width], (1, 0)).masked_fill(~valid, 0)
    b, _ = model.states(data.value_indices, prev, valid, u, j)
    row, step = valid.nonzero(as_tuple=True)
    x, gaze, stop = features(model, b[row, step], prev[row, step], step, j)
    torch.testing.assert_close(x @ x.new_tensor(original(model, j)), stop[..., 1] - stop[..., 0])
    if width:
        torch.testing.assert_close(x[step > 0, :, 3], torch.full_like(x[step > 0, :, 3], 0.5))
    # Only revealed fixations enter the next state's history weights.
    target = F.pad(data.fixations[:, :width], (0, 1), value=1)[row, step].sub(1).clamp_min(0)
    obs = gaze.gather(-1, target[:, None, None].expand(-1, gaze.size(1), 1)).squeeze(-1)
    out = x.new_zeros(*valid.shape, x.size(1), x.size(2))
    fix = x.new_zeros(*valid.shape, x.size(1))
    out[row, step] = x
    fix[row, step] = obs
    return out, fix


def stop_logp(x, fix, theta):
    """Log hazard and survival conditional on all previous continue/gaze pairs."""
    z = x @ theta
    log_continue = -F.softplus(z, threshold=40)
    if x.size(2) == 1:
        return log_continue.squeeze(2), -F.softplus(-z, threshold=40).squeeze(2)
    prefix = (log_continue[:, :-1] + fix[:, :-1, :, None]).cumsum(1)
    prefix = F.pad(prefix, (0, 0, 0, 0, 1, 0))
    # log P(stop)/P(continue) after mixing the histories. No current gaze in prefix.
    joint = prefix + log_continue
    odds = (joint + z).logsumexp(2) - joint.logsumexp(2)
    return -F.softplus(odds, threshold=40), -F.softplus(-odds, threshold=40)


def objective(x, fix, lengths, theta, terminal_weight=2):
    lc, ls = stop_logp(x, fix, theta)
    t = torch.arange(x.size(1), device=x.device)[None, :]
    return -(
        (lc.squeeze(-1) * (t < lengths[:, None])).sum()
        + terminal_weight * (ls.squeeze(-1) * (t == lengths[:, None])).sum()
    ) / len(lengths)


def fit_all(x, fix, lengths, init, terminal_weight):
    # Standardization uses active training states only. Convert back before scoring.
    active = torch.arange(x.size(1), device=x.device)[None, :] <= lengths[:, None]
    points = x[active].flatten(0, 1)
    center = points.mean(0)
    scale = points.std(0, unbiased=False).clamp_min(1e-4)
    center[0], scale[0] = 0.0, 1.0
    xx = (x - center) / scale
    center, scale = center.cpu().numpy(), scale.cpu().numpy()
    beta = torch.zeros(8, 1, device=x.device, dtype=x.dtype, requires_grad=True)

    def evaluate():
        loss = objective(xx, fix, lengths, beta, terminal_weight)
        (grad,) = torch.autograd.grad(loss, beta)
        return torch.cat((loss.reshape(1), grad.flatten()))

    if x.is_cuda:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                evaluate()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = evaluate()

    def fun(v):
        with torch.no_grad():
            beta[:, 0].copy_(torch.from_numpy(v))
        if x.is_cuda:
            graph.replay()
            y = results.detach().cpu().numpy().copy()
        else:
            y = evaluate().detach().numpy()
        return y[0], y[1:]

    mean_length = max(lengths.double().mean().item(), 0.01)
    fits = {}
    for terms, name in zip(SETS, NAMES):
        bounds = [(None, None), (scale[1] * 1e-6, None)] + [
            (0, None) if k in terms else (0, 0) for k in TERMS
        ]
        # Start each nested model at its best fitted submodel. Also try the
        # original checkpoint for the nonconvex mixture objective.
        start = np.zeros(8)
        start[0] = np.log(terminal_weight / mean_length)
        if terms:
            parent = min(
                (fits['+'.join(s) or 'Time'] for s in combinations(terms, len(terms) - 1)),
                key=lambda r: r.fun,
            )
            start = parent.x.copy()
        starts = [start]
        if terms and x.size(2) > 1:
            alt = init.copy()
            alt[2:] *= [k in terms for k in TERMS]
            alt[0] += alt @ center
            starts.append(alt * scale)
        attempts = [
            minimize(
                fun,
                v,
                method='L-BFGS-B',
                jac=True,
                bounds=bounds,
                options=dict(ftol=1e-12, gtol=1e-7, maxiter=400, maxls=50),
            )
            for v in starts
        ]
        best = min(attempts, key=lambda r: r.fun)
        if not best.success or not np.isfinite(best.fun):
            raise RuntimeError((name, best.message, best.fun))
        fits[name] = best
    coefs = np.vstack([r.x for r in fits.values()]) / scale
    coefs[:, 0] -= coefs @ center
    return coefs, np.array([r.fun for r in fits.values()])


def training_cache(model, d, j, seed):
    width = d.fixations.size(1)
    rng = torch.Generator(device=d.lengths.device).manual_seed(seed)
    entries = []
    for ix in torch.arange(len(d.lengths), device=d.lengths.device).split(128):
        u = (
            torch.rand(
                len(ix), width + 1, 14, 8, device=d.lengths.device, dtype=torch.double, generator=rng
            )
            if model.method == 'sampled'
            else None
        )
        entries.append(cache(model, d.select(ix), j, u, width))
    return [torch.cat(group) for group in zip(*entries)]


@torch.no_grad()
def validate(model, d, j, seeds, draws, coeffs):
    # Match the parent fit's validation draws, including CUDA generator chunk boundaries.
    device = d.lengths.device
    sampled = model.method == 'sampled'
    rngs = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    theta = torch.as_tensor(coeffs.T.copy(), device=device)
    out = theta.new_empty(len(d.lengths), len(coeffs), 4)
    for n in d.lengths.unique().tolist():
        chunk = max(
            1,
            min(256, 300_000 // ((n + 1) * draws), 32768 // draws, 65536 // ((n + 1) * draws * len(seeds))),
        )
        if not sampled:
            chunk = 256
        indices = torch.where(d.lengths == n)[0]
        for ix in indices.split(chunk):
            u = (
                torch.cat(
                    [
                        torch.rand(
                            len(ix), n + 1, 14, draws, device=device, dtype=torch.double, generator=g
                        )
                        for g in rngs
                    ],
                    -1,
                )
                if sampled
                else None
            )
            x, fix = cache(model, d.select(ix), j, u, n)
            lc, ls = stop_logp(x, fix, theta)
            out[ix] = torch.stack(
                (-lc[:, :n].sum(1), -ls[:, n], (lc[:, :n] >= ls[:, :n]).sum(1), (ls[:, n] > lc[:, n])), -1
            )
    return out.cpu().numpy()


def run_condition(rec, model, j, name, parts, out, smoke, terminal_weight, trial_ids):
    start = perf_counter()
    train, valid = parts['train'], parts['validation']
    x, fix = training_cache(model, train, j, SEED + 50000 + rec['selection_seed'] + j)
    init = original(model, j)
    beta, loss = fit_all(x, fix, train.lengths, init, terminal_weight)
    beta = np.vstack((beta, init))
    loss = np.append(
        loss, objective(x, fix, train.lengths, x.new_tensor(init[:, None]), terminal_weight).item()
    )
    stats = validate(model, valid, j, rec['replay_seeds'][name], 8 if smoke else 1024, beta)
    cn, tn, hits, end = stats.transpose(2, 0, 1)
    if not smoke:
        ref = rec['final_by_condition'][name]
        np.testing.assert_allclose((cn + tn)[:, -1].mean(), ref['stopping_time_nll'], atol=1e-10, rtol=0)
        np.testing.assert_allclose(end[:, -1].mean(), ref['terminal_stop_top1'], atol=1e-10, rtol=0)
    c = rec['config']['model']['joint_contrast']['contrasts'][j]
    counts = valid.lengths.cpu().numpy()
    table = pd.DataFrame(beta, columns=KEYS)
    table = table.assign(
        method=model.method,
        monkey=rec['monkey'],
        contrast=c,
        dataset=name,
        model=NAMES + [ORIGINAL],
        n_terms=[len(s) for s in SETS] + [2],
        n_train=len(train.lengths),
        n_val=len(counts),
        train_weighted_nll=loss,
        stop_nll=(cn + tn).mean(0),
        continue_nll=cn.mean(0),
        terminal_nll=tn.mean(0),
        overall=(hits + end).sum(0) / (counts + 1).sum(),
        terminal=end.mean(0),
        continuing=hits.sum(0) / max(1, counts.sum()),
    )
    table['terminal_weight'] = terminal_weight
    if terminal_weight == 1:
        k = table.n_terms + 2
        table['aic'] = 2 * loss * len(train.lengths) + 2 * k
        table['bic'] = 2 * loss * len(train.lengths) + np.log(len(train.lengths)) * k
        table.loc[table.model == ORIGINAL, ['aic', 'bic']] = np.nan
    tag = model.method + '_' + name
    if not smoke:
        np.savez_compressed(
            out / f'{tag}.npz', trial_ids=trial_ids, models=table.model.to_numpy(dtype=str), nll=cn + tn
        )
        table.to_csv(out / f'{tag}.csv', index=False)
    best = table.iloc[:-1].sort_values('stop_nll').iloc[0]
    print(
        tag,
        'best',
        best.model,
        round(best.stop_nll, 5),
        'N3+P2',
        round(table.iloc[NAMES.index(BASE)].stop_nll, 5),
        'original',
        round(table.iloc[-1].stop_nll, 5),
        'seconds',
        round(perf_counter() - start, 2),
        flush=True,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--terminal-weight', type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    torch.set_num_threads(1)
    out = OUTPUT / 'static_stop' / ('conditions' if args.terminal_weight == 2 else 'unweighted')
    if not args.smoke_test:
        out.mkdir(parents=True, exist_ok=True)
    for method in ('expected', 'sampled'):
        for monkey in ('xixi', 'yaya'):
            for group in GROUPS:
                rec = joblib.load(OUTPUT / method / monkey / group / 'fit.joblib')
                model = build_model(rec['config']).to(args.device).eval().requires_grad_(False)
                load_weights(model, rec)
                prepared, data = prepare_conditions(
                    rec, ('train', 'validation'), args.device, trial_limit=48 if args.smoke_test else None
                )
                for j, (name, parts) in enumerate(data.items()):
                    if args.smoke_test and (monkey, group) != ('xixi', 'c1'):
                        continue
                    if (out / f'{method}_{name}.csv').exists() and not args.smoke_test:
                        continue
                    ids = prepared[name]['subsets']['validation']['trials'].trial_ids
                    run_condition(
                        rec, model, j, name, parts, out, args.smoke_test, args.terminal_weight, ids
                    )


if __name__ == '__main__':
    main()
