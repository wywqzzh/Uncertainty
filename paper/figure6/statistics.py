"""Paired uncertainty and errors on common observed TEST support."""

import numpy as np
import pandas as pd

from paper.figure2.analyze import MOTIFS, cross_side_test, trial_t_result
from paper.figures2_6.common import NON_DDM, clusters, interval

MODELS = ("transition", "forgetting", NON_DDM)


def bootstrap_design(frame, draws=2000, seed=1234):
    codes, names = pd.factorize(clusters(frame), sort=True)
    repeats = np.random.default_rng(seed).multinomial(
        len(names), np.full(len(names), 1 / len(names)), draws
    )
    return codes, np.vstack((np.ones(len(names)), repeats))


def resampled_sum(values, codes, weights):
    values = np.asarray(values)
    sums = np.zeros((weights.shape[1], *values.shape[1:]))
    np.add.at(sums, codes, values)
    return (weights @ sums.reshape(len(sums), -1)).reshape(len(weights), *values.shape[1:])


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def summaries(samples, metric, n, **details):
    rows = []
    for j, model in enumerate(MODELS):
        low, high = interval(samples[1:, j])
        rows.append(
            dict(
                metric=metric,
                model=model,
                mean=samples[0, j],
                lower=low,
                upper=high,
                n=n,
                bootstrap_valid=int(np.isfinite(samples[1:, j]).sum()),
                **details
            )
        )
    return rows


def paired_gains(samples, metric, n, **details):
    rows = []
    for j, model in enumerate(MODELS[1:], start=1):
        change = samples[:, 0] - samples[:, j]
        low, high = interval(change[1:])
        rows.append(
            dict(
                metric=metric,
                model=model,
                mean=change[0],
                lower=low,
                upper=high,
                n=n,
                bootstrap_valid=int(np.isfinite(change[1:]).sum()),
                **details
            )
        )
    return rows


def prediction_samples(losses, hits, events, codes, weights):
    denominator = resampled_sum(events, codes, weights)[:, None]
    return (
        divide(resampled_sum(losses, codes, weights), denominator),
        divide(resampled_sum(hits, codes, weights), denominator),
    )


def coverage_samples(actual, predicted, codes, weights, *, min_tasks=20, max_step=15):
    count = np.isfinite(actual).sum(0)
    keep = (np.arange(actual.shape[1]) > 0) & (np.arange(actual.shape[1]) < max_step) & (count >= min_tasks)
    steps = np.flatnonzero(keep) + 1
    actual, predicted = actual[:, keep], predicted[:, keep]
    valid = np.isfinite(actual)
    values = np.concatenate((actual[..., None], predicted), axis=-1)
    denominator = resampled_sum(valid.astype(float), codes, weights)[..., None]
    curves = divide(resampled_sum(np.nan_to_num(values), codes, weights), denominator)
    # Absolute error of the population coverage curve, not per-trial MAE.
    error = np.abs(curves[..., 1:] - curves[..., :1]).mean(1)
    return error, curves, steps, count[keep]


def motif_samples(actual, predicted, codes, weights):
    keep = np.isfinite(actual).all(1)
    values = np.concatenate((actual[keep, :, None], predicted[keep]), axis=-1)
    denominator = resampled_sum(keep.astype(float), codes, weights)[:, None, None]
    curves = divide(resampled_sum(values, codes[keep], weights), denominator)
    error = np.sqrt(np.square(curves[..., 1:] - curves[..., :1]).mean(1))
    return error, curves, int(keep.sum())


def pattern_deviation(curves):
    """Each model's absolute occurrence-probability deviation from the monkey.

    Source axis is observed followed by MODELS. Subtract
    and take the absolute value within every paired bootstrap draw, retaining
    motifs and conditions. Absolute values of interval endpoints are invalid
    when signed bootstrap differences cross zero.
    """
    return np.abs(curves[..., 1:] - curves[..., :1])


def motif_residuals(actual, predicted):
    """Figure 2d: one paired presence-minus-model-mean residual per task.

    Length <3 tasks are NaN in the saved statistics and do not contribute.
    Model repeats are already averaged within task; they do not increase N.
    """
    keep = np.isfinite(actual).all(1)
    n = int(keep.sum())
    rows = []
    for source in MODELS:
        difference = actual[keep] - predicted[source][keep]
        sd = difference.std(axis=0, ddof=1)
        for j, metric in enumerate(MOTIFS):
            rows.append(
                dict(
                    source=source,
                    metric=metric,
                    sd=sd[j],
                    **trial_t_result(difference[:, j].mean(), sd[j] / np.sqrt(n), n)
                )
            )
    return pd.DataFrame(rows)


def switch_samples(rows, codes, weights, min_tasks=20):
    """Cross-side probabilities at the same real continuing states.

    Current-side coverage includes the current node. Counts describe real
    tasks; repeated states remain in their task/session bootstrap cluster.
    """
    columns = ["cross", *["p_cross" if model == "transition" else model + "_cross" for model in MODELS]]
    points, values, counts, events = [], [], [], []
    for coverage in range(1, 8):
        keep = rows.side_coverage.eq(coverage).to_numpy()
        part = rows.loc[keep]
        n = part.trial_uid.nunique()
        if n < min_tasks:
            continue
        total = resampled_sum(np.ones(len(part)), codes[keep], weights)[:, None]
        values.append(divide(resampled_sum(part[columns].to_numpy(), codes[keep], weights), total))
        points.append(coverage)
        counts.append(n)
        events.append(len(part))
    curves = np.stack(values, axis=1) if values else np.empty((len(weights), 0, len(columns)))
    return curves, points, counts, events


def search_residuals(actual, predicted, states, *, min_tasks=20, max_step=15):
    """Figure 2b definitions and trial-based intervals for every fitted policy.

    Coverage is a paired per-task fraction difference at matched lengths.
    Switching uses the same real states and their trial-clustered CR1 SE.
    Stored values are fractions, converted to percentage points by the plot.
    """
    output = []
    for source in MODELS:
        for step in range(min(actual.shape[1], max_step)):
            keep = np.isfinite(actual[:, step])
            n = int(keep.sum())
            if n < min_tasks:
                continue
            difference = (actual[keep, step] - predicted[source][keep, step]) / (step + 1)
            se = difference.std(ddof=1) / np.sqrt(n)
            output.append(
                dict(
                    source=source,
                    metric="unique",
                    x=step + 1,
                    weighting="trial",
                    **trial_t_result(difference.mean(), se, n)
                )
            )
        column = "p_cross" if source == "transition" else source + "_cross"
        for coverage, part in states.groupby("side_coverage"):
            if part.trial_uid.nunique() < min_tasks:
                continue
            output.append(
                dict(
                    source=source,
                    metric="cross_coverage",
                    x=int(coverage),
                    **cross_side_test(part.assign(p_cross=part[column]))
                )
            )
    return pd.DataFrame(output)


def reward_samples(rows, codes, weights, *, min_tasks=20):
    """Identical real states, six rewards and real-only standardization weights.

    Unsupported strata are removed jointly across all six rewards, including
    within bootstrap draws. Model probabilities exist for every retained state.
    """
    strata = ["step", "node", "revisit", "side_coverage"]
    cells, names = pd.factorize(pd.MultiIndex.from_frame(rows[strata]), sort=True)
    reward = rows.reward.to_numpy(int) - 1
    counts = np.zeros((len(names), 6))
    np.add.at(counts, (cells, reward), 1)
    common = (counts > 0).all(1)
    keep = common[cells]
    part = rows.loc[keep]
    n_by_reward = part.groupby("reward").trial_uid.nunique().reindex(range(1, 7), fill_value=0).to_numpy()
    detail = dict(
        n=part.trial_uid.nunique(),
        events=len(part),
        strata=int(common.sum()),
        real_coverage=float(keep.mean()),
        included=bool((n_by_reward >= min_tasks).all()),
    )
    columns = ["outcome", *MODELS]
    if not common.any():
        return (
            np.full((len(weights), len(MODELS)), np.nan),
            np.full((len(weights), 6, len(columns)), np.nan),
            n_by_reward,
            detail,
        )
    cells, names = pd.factorize(pd.MultiIndex.from_frame(part[strata]), sort=True)
    reward, codes = reward[keep], np.asarray(codes)[keep]
    shape = (weights.shape[1], len(names), 6)
    counts, sums = np.zeros(shape), np.zeros((*shape, len(columns)))
    np.add.at(counts, (codes, cells, reward), 1.0)
    np.add.at(sums, (codes, cells, reward), part[columns].to_numpy())
    sampled_counts = (weights @ counts.reshape(len(counts), -1)).reshape(len(weights), len(names), 6)
    sampled_sums = (weights @ sums.reshape(len(sums), -1)).reshape(
        len(weights), len(names), 6, len(columns)
    )
    means = np.divide(
        sampled_sums,
        sampled_counts[..., None],
        out=np.zeros_like(sampled_sums),
        where=sampled_counts[..., None] > 0,
    )
    target = sampled_counts.sum(-1) * (sampled_counts > 0).all(-1)
    total = target.sum(-1, keepdims=True)
    target = np.divide(target, total, out=np.zeros_like(target), where=total > 0)
    curves = np.einsum("bk,bkrm->brm", target, means)
    curves[total[:, 0] == 0] = np.nan
    error = np.sqrt(np.square(curves[..., 1:] - curves[..., :1]).mean(1))
    if not detail["included"]:
        error[:] = np.nan
    return error, curves, n_by_reward, detail
