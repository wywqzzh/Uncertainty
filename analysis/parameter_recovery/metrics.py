"""Parameter and predictive recovery for the fixed-endpoint depth model."""

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from uncertainty.evaluation.prediction import evaluate
from uncertainty.evaluation.verification import verify_predictions
from uncertainty.models.belief import node_value
from uncertainty.paths import FITS, validation_path
from uncertainty.task import make_geometry
from uncertainty.training.bayesian import build_model
from uncertainty.training.checkpoint import load_weights
from uncertainty.training.integrity import check_state, state_digest

from .data import synthetic_data
from .fit import verify

GROUPS = ('no_mask', 'c1', 'low')
MONKEYS = ('xixi', 'yaya')
CONDITIONS = ('reference', '1', '0.25', '0.125', '0.0625')
STOP = ('stop_bias', 'policy_confirmation_weight', 'path_confirmation_weight', 'count_weight')
BLOCKS = {
    'value': slice(0, 14),
    'entropy': slice(14, 28),
    'position': slice(28, 43),
    'all': slice(None),
}
METRICS = (
    'fixation_top1',
    'choice_top1',
    'stop_top1',
    'terminal_stop_top1',
    'fixation_nll',
    'choice_nll',
    'stopping_time_nll',
    'score',
)


def q(gamma, distance, diameter):
    return (1.0 + 5.0 * np.maximum(1.0 - np.asarray(distance) / diameter, 0.0) ** gamma) / 6.0


def scalar_values(model, cfg):
    conf = cfg['model']['joint_contrast']
    p = model.settings()
    if p['q_near'] != 1 or p['a_far'] != 0:
        raise ValueError('Expected fixed endpoints')
    yield 'shared', 'retention', p['retention']
    for attr in ('alpha', 'penalty'):
        for i, value in enumerate(p[attr], 1):
            yield 'shared', f'{attr}_{i}', value
    task = cfg['task']
    diameter = make_geometry(**task).distances.max() / task['scale']
    for j, c in enumerate(conf['contrasts']):
        yield c, 'q1', q(p['gamma'][j], 1.0, diameter)
        for attr in ('gamma', *STOP):
            yield c, attr, p[attr][j]


def center(w):
    """Identical row shifts across the 14 candidate logits leave the policy unchanged."""
    if w.shape != (43, 14):
        raise ValueError(w.shape)
    return w - w.mean(-1, keepdims=True)


def gaze_metrics(a, b):
    if min(a.std(), b.std()) <= 0 or np.linalg.norm(a) == 0:
        raise ValueError('Degenerate gaze weights')
    return dict(
        correlation=np.corrcoef(a.ravel(), b.ravel())[0, 1],
        relative_error=np.linalg.norm(a - b) / np.linalg.norm(a),
        mae=np.abs(a - b).mean(),
        rmse=np.sqrt(np.mean((a - b) ** 2)),
    )


@torch.no_grad()
def same_state_policy(truth, model, d, j):
    """Both policies see the generator's belief and the same observed previous position."""
    t = torch.arange(d.fixations.size(1) + 1, device=d.lengths.device)
    active = t[None] <= d.lengths[:, None]
    previous = F.pad(d.fixations, (1, 0)).masked_fill(~active, 0)
    b, _ = truth.states(d.value_indices, previous, active, None, j)
    continuing = active[:, 1:]
    mu, h = truth.belief.statistics(b[:, :-1][continuing])
    x = torch.cat((node_value(mu), h), -1)
    loc = previous[:, :-1][continuing]
    lp = truth.fixation(x, loc)[:, 0]
    lq = model.fixation(x, loc)[:, 0]
    p = lp.exp()
    assert len(p) == int(d.lengths.sum()) and len(p) > 0
    return dict(
        events=len(p),
        tv=float((p - lq.exp()).abs().sum(-1).mean() / 2),
        agreement=float((lp.argmax(-1) == lq.argmax(-1)).double().mean()),
        kl=float((p * (lp - lq)).sum(-1).mean()),
    )


def generator(root, template, digest):
    truth = joblib.load(root / 'truth' / f'{template}.joblib')
    official = joblib.load(FITS / 'belief_search' / template / 'fit.joblib')
    if not (
        digest
        == truth['state_sha256']
        == official['state_sha256']
        == state_digest(official['state_dict'])
    ):
        raise ValueError('Generating weights changed')
    for key in ('input_sha256', 'config', 'best_epoch'):
        if truth[key] != official[key]:
            raise ValueError(f'Generating {key} changed')
    model = build_model(truth['config'])
    check_state(model, truth['state_dict'], digest)
    load_weights(model, truth)
    return model.eval()


@torch.no_grad()
def compare(root, row, truth, device):
    rec, model = verify(root, row)
    load_weights(model, rec)
    model = model.to(device).eval()
    truth = truth.to(device)
    if np.array_equal(rec['initial_state_dict']['gaze.weight'], truth.gaze.weight.cpu().numpy()):
        raise ValueError('Initialization cannot use true weights')
    cfg = rec['config']
    info = {k: row[k] for k in ('job', 'monkey', 'group', 'repeat')}
    scalars = []
    for ref, est in zip(scalar_values(truth, cfg), scalar_values(model, cfg), strict=True):
        assert ref[:2] == est[:2]
        scalars.append(
            dict(
                **info,
                condition=ref[0],
                parameter=ref[1],
                truth=ref[2],
                estimate=est[2],
                error=est[2] - ref[2],
            )
        )
    a, b = [center(m.gaze.weight.cpu().numpy().T) for m in (truth, model)]
    blocks = [dict(**info, block=k, **gaze_metrics(a[sl], b[sl])) for k, sl in BLOCKS.items()]
    parts, td = synthetic_data(root, row, rec, ('validation',), device)
    _, oracle, oracle_pred = evaluate(truth, parts, td, rec, final=True)
    _, _, replayed = evaluate(model, parts, td, rec, final=True)
    scores = []
    policy = []
    folder = root / 'fits' / row['job']
    for j, (name, subsets) in enumerate(td.items()):
        d = subsets['validation']
        fitted = rec['final_by_condition'][name]
        pred = joblib.load(validation_path(folder, name))
        verify_predictions(pred, parts[name]['subsets']['validation']['trials'], d.choices.cpu().numpy(), fitted)
        for k, values in replayed[name].items():
            np.testing.assert_allclose(
                values, pred[k], atol=1e-9, rtol=1e-10, err_msg=f'{name} {k}'
            )
        c = cfg['model']['joint_contrast']['contrasts'][j]
        # Keep the same simulated histories and let each model construct its own beliefs.
        ref_pred = oracle_pred[name]
        lengths = pred['lengths']
        active = np.arange(pred['fixation_log_probabilities'].shape[1])[None] < lengths[:, None]
        states = np.arange(pred['stop_log_probabilities'].shape[1])[None] <= lengths[:, None]

        def tv(key):
            field = key + '_log_probabilities'
            return 0.5 * np.abs(np.exp(pred[field]) - np.exp(ref_pred[field])).sum(-1)

        stop_tv = tv('stop')
        policy.append(
            dict(
                **info,
                condition=c,
                **same_state_policy(truth, model, d, j),
                fixation_tv=tv('fixation')[active].mean(),
                choice_tv=tv('choice').mean(),
                stop_tv=stop_tv[states].mean(),
                terminal_tv=stop_tv[np.arange(len(lengths)), lengths].mean(),
            )
        )
        for key in METRICS:
            ref = oracle[name][key]
            scores.append(
                dict(
                    **info,
                    condition=c,
                    metric=key,
                    trials=len(d.lengths),
                    truth=ref,
                    estimate=fitted[key],
                    error=fitted[key] - ref,
                )
            )
    run = dict(
        **info,
        seed=rec['init_seed'],
        epochs=rec['epochs'],
        best=rec['best_epoch'],
        params=rec['parameter_count'],
        seconds=rec['fit_seconds'],
        score=rec['final_validation']['score'],
        sha256=rec['state_sha256'],
    )
    return run, scalars, blocks, policy, scores, a, b


def summarize(df, key='parameter'):
    groups = ['monkey', 'group', 'condition', key]
    return (
        df.assign(abs_error=df.error.abs(), sq=df.error**2)
        .groupby(groups, sort=False)
        .agg(
            n=('estimate', 'size'),
            truth_mean=('truth', 'mean'),
            mean=('estimate', 'mean'),
            sd=('estimate', 'std'),
            bias=('error', 'mean'),
            error_sd=('error', 'std'),
            mae=('abs_error', 'mean'),
            rmse=('sq', lambda x: np.sqrt(x.mean())),
        )
        .reset_index()
    )


def compensation(df):
    out = []
    for (animal, group), g in df.groupby(['monkey', 'group'], sort=False):
        retention = g[g.parameter == 'retention'].set_index('job').error
        for c, sub in g[g.condition != 'shared'].groupby('condition', sort=False):
            wide = sub.pivot(index='job', columns='parameter', values='error')
            wide['retention'] = retention
            cols = ['retention', 'gamma', *STOP]
            corr = wide[cols].corr(min_periods=3)
            for i, key in enumerate(cols):
                for other in cols[:i]:
                    out.append(
                        dict(
                            monkey=animal,
                            group=group,
                            condition=c,
                            n=len(wide),
                            first=key,
                            second=other,
                            correlation=corr.at[key, other],
                        )
                    )
    return pd.DataFrame(out)
