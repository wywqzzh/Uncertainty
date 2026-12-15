"""Compare saved validation simulations with the same seven behavioural measures."""

from argparse import ArgumentParser
from itertools import chain, combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .metrics import STANDARD, OUTPUT, GEOMETRY, MODELS, GROUPS, simulations, statistics

# One primary probability-scale error per plate. Regret is in reward units.
PRIMARY = ["optimal", "count_tv", "better_leaf", "unseen_choice", "sibling", "descent", "matched_stop"]
COLUMNS = PRIMARY + ["regret", "immediate", "delayed", "descend_root", "descend_middle"]
FAMILIES = [f"{group[0]}-{group[-1]}" for group in GROUPS]
INDIVIDUALS = [str(m) for m in MODELS[1:]]
COMPARISONS = list(combinations(FAMILIES, 2))
for group in GROUPS:
    COMPARISONS.extend(combinations(map(str, group), 2))
COMPARISONS += [("5", "12"), ("5", "15")]
COMPARISONS.extend((str(a), str(b)) for a, b in zip(GROUPS[2], GROUPS[3], strict=True))
BLOCKS = 128 // 3


def counts(values, fix, lengths, choice, horizon, times):
    """Pack the original sufficient statistics for linear resampling."""
    rep, n = choice.shape
    raw = statistics(
        np.tile(values, (rep, 1)), fix.reshape(rep * n, -1), lengths.ravel(), choice.ravel(), horizon
    )
    summary = np.stack([raw["optimal"], raw["regret"][:2]], axis=1)
    timing = np.vstack([raw["sibling"][:2], np.repeat(raw["sibling"][2], 2)])
    dist = np.stack([raw["hist"], np.full(horizon + 1, n * rep)])
    risk = raw["stop"][:, times, :]
    strata = np.stack([risk[..., a:b].sum(-1) for a, b in ((0, 1), (3, 10), (10, 13), (13, 19))], axis=-1)
    return np.hstack(
        [
            summary,
            raw["better_leaf"],
            raw["unseen_choice"],
            timing,
            raw["descent"],
            dist,
            strata.reshape(2, -1),
        ]
    )


def score(samples, horizon, cutoff=20, equal_bins=False):
    """Shape (resamples, real + models, numerator/denominator, cells). Row 0 is the original sample."""
    num, den = samples[:, :, 0], samples[:, :, 1]
    rates = np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)
    err = np.abs(rates[:, 1:] - rates[:, :1]) * 100

    def combine(gaps, support, defined):
        # Keep the same bins in each resample and every model. At n=0 the measure is undefined.
        valid = (support[:1] >= cutoff) & defined
        w = valid * (1.0 if equal_bins else support)
        total = w.sum(-1)
        return np.divide(
            (gaps * w[:, None]).sum(-1),
            total[:, None],
            out=np.full(gaps.shape[:2], np.nan),
            where=total[:, None] > 0,
        )

    def average(lo, hi):
        return combine(err[..., lo:hi], den[:, 0, lo:hi], (den[:, :, lo:hi] > 0).all(axis=1))

    end = 25 + horizon + 1
    distance = err[..., 25:end].sum(-1) * 0.5
    # Same support and step distribution for all four bands within each resample.
    risk = den[..., end:].reshape(*den.shape[:2], -1, 4)
    common = (risk > 0).all(axis=(1, 3))
    w = risk[:, 0].sum(-1) * common
    w = w / w.sum(-1, keepdims=True)
    matched = (rates[..., end:].reshape(risk.shape) * w[:, None, :, None]).sum(axis=2)
    support = (risk[:, 0] * common[:, :, None]).sum(1)
    stop = combine(abs(matched[:, 1:] - matched[:, :1]) * 100, support, np.ones_like(support, dtype=bool))
    immediate, delayed = average(11, 12), average(12, 13)
    root, middle = average(13, 19), average(19, 25)
    return np.stack(
        [
            err[..., 0],
            distance,
            average(2, 5),
            average(5, 11),
            (immediate + delayed) / 2,
            (root + middle) / 2,
            stop,
            err[..., 1] / 100,
            immediate,
            delayed,
            root,
            middle,
        ],
        axis=-1,
    )


def evaluate(monkey, condition, dataset, times, weights, rng):
    from scripts.descriptive.bayesian_dynamic_decision.common import (
        default_config,
        load_dataset,
        path_targets,
    )

    part = "no_mask" if condition == "No mask" else "mask"
    src = STANDARD / monkey.lower() / part / "depth_weights" / "validation" / dataset
    ids = joblib.load(src / "metrics.joblib")["trial_ids"]
    subset = load_dataset(dataset, default_config(), split={"validation": ids})["subsets"]["validation"]
    trials = subset["trials"]
    np.testing.assert_array_equal(ids, trials.trial_ids)
    horizon = max(30, int(trials.lengths.max()))
    dates = subset["sessions"]
    # Share session multipliers across contrasts and across every model of this monkey.
    dates_unique = np.unique(dates) if part == "mask" else [None]
    if part == "mask":
        for date in dates_unique:
            if (monkey, date) not in weights:
                weights[monkey, date] = np.r_[1.0, rng.exponential(size=weights["B"])]
        multipliers = np.stack([weights[monkey, date] for date in dates_unique], axis=1)
    else:
        multipliers = np.ones((1, 1))
    observed = (0, trials.fixations[None], trials.lengths[None], path_targets(trials, GEOMETRY)[None])
    seqs = simulations(monkey.lower(), condition, dataset, trials)
    order = rng.permutation(128)[: 3 * BLOCKS].reshape(BLOCKS, 3)
    ses, replicates = [], []
    for model, fix, lens, choices in chain([observed], seqs):
        assert model == MODELS[len(ses)]

        def count(idx, block=slice(None)):
            return counts(
                trials.node_values[idx],
                fix[block][:, idx],
                lens[block][:, idx],
                choices[block][:, idx],
                horizon,
                times,
            )

        cells = np.stack(
            [count(dates == date if date is not None else slice(None)) for date in dates_unique]
        )
        if model >= 8:
            blocks = np.stack([count(slice(None), group) for group in order])
        else:
            blocks = np.broadcast_to(cells.sum(0), (BLOCKS, *cells.shape[1:]))
        replicates.append(blocks)
        ses.append(cells)
    ses = np.stack(ses, axis=1)
    total = (multipliers @ ses.reshape(len(ses), -1)).reshape(len(multipliers), *ses.shape[1:])
    equal = np.stack(replicates, axis=1)
    point = total[:1]
    result = score(total, horizon)
    sensitivity = {"n1": score(point, horizon, 1)[0], "equal_bins": score(point, horizon, 20, True)[0]}
    # Row zero supplies the original inclusion threshold; subsequent rows use 3 simulated repeats.
    matched = score(np.concatenate([point, equal]), horizon)[1:]
    assert np.array_equal(np.isnan(matched), np.broadcast_to(np.isnan(result[0]), matched.shape))
    return result, matched, sensitivity


def summarize(errors):
    # Average the errors of each family's three readouts, keeping predictions separate.
    per_family = errors.reshape(len(errors), len(GROUPS), len(GROUPS[0]), len(COLUMNS)).mean(axis=2)
    extended = np.concatenate([errors, per_family], axis=1)
    out = {}
    for name, v in zip(INDIVIDUALS + FAMILIES, extended.transpose(1, 0, 2), strict=True):
        frame = pd.DataFrame(v, columns=COLUMNS)
        for label, keys in [
            ("choice_mean", ["optimal", "better_leaf", "unseen_choice"]),
            ("exploration_mean", ["count_tv", "sibling", "descent", "matched_stop"]),
            ("seven_mean", PRIMARY),
            ("without_optimal", PRIMARY[1:]),
        ]:
            frame[label] = frame[keys].mean(axis=1, skipna=False)
        out[name] = frame
    return out


def compare(folder, B, seed):
    results = folder / "comparison"
    results.mkdir(exist_ok=True, parents=True)
    support = pd.read_csv(folder / "data/stop_by_step.csv", dtype={"condition": str})
    metrics = pd.read_csv(folder / "data/metrics.csv", dtype={"condition": str})
    rng = np.random.default_rng(seed)
    weights = {"B": B}
    point, same, boot, alt, group_rows, tables = [], [], [], {"n1": [], "equal_bins": []}, [], []
    for (monkey, condition, dataset), records in metrics.groupby(
        ["monkey", "condition", "dataset"], sort=False
    ):
        times = np.sort(support[(support.dataset == dataset) & (support.weight > 0)].step.unique())
        print("Reading validation", dataset, flush=True)
        reps, matched, sensitivity = evaluate(monkey, condition, dataset, times, weights, rng)
        point.append(reps[0])
        same.append(matched)
        if condition != "No mask":
            boot.append(reps)
        for name, vec in sensitivity.items():
            alt[name].append(vec)
        for model, frame in summarize(reps[:1]).items():
            group_rows.append(
                dict(monkey=monkey, condition=condition, model=model, **frame.iloc[0].to_dict())
            )
    pd.DataFrame(group_rows).to_csv(results / "by_condition.csv", index=False)
    point = np.stack(point)
    real = metrics[(metrics.metric == "optimal") & (metrics.model == 0)]
    assert list(real.dataset) == list(metrics.dataset.drop_duplicates())
    mask = (real.condition != "No mask").to_numpy()
    bounds = []
    for scope, arr in [
        ("all", point),
        ("mask", point[mask]),
        ("no_mask", point[~mask]),
        ("Xixi", point[(real.monkey == "Xixi").to_numpy()]),
        ("Yaya", point[(real.monkey == "Yaya").to_numpy()]),
        *[(k, np.array(v)) for k, v in alt.items()],
    ]:
        count = np.isfinite(arr).sum(0)
        avg = np.divide(np.nansum(arr, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)
        for name, frame in summarize(avg[None]).items():
            tables.append(dict(scope=scope, model=name, **frame.iloc[0].to_dict()))
    matched_scores = summarize(np.nanmean(np.stack(same), axis=0))
    matched_rows = []
    for name, frame in matched_scores.items():
        tables.append(dict(scope="three_repeats", model=name, **frame.mean().to_dict()))
        matched_rows.append(frame.assign(model=name, block=np.arange(BLOCKS)))
    pd.concat(matched_rows).to_csv(results / "three_repeat_blocks.csv", index=False)
    table = pd.DataFrame(tables)
    table.to_csv(results / "errors.csv", index=False)
    # Xixi No mask carries only one session label. Uncertainty intervals use the four masks.
    draws = summarize(np.mean(boot, axis=0))
    for first, second in COMPARISONS:
        gaps = draws[first] - draws[second]
        for name in gaps:
            v = gaps[name].to_numpy()
            low, high = np.quantile(v[1:], [0.025, 0.975])
            bounds.append(
                dict(
                    first=first,
                    second=second,
                    metric=name,
                    difference=v[0],
                    lower=low,
                    upper=high,
                    n_draws=B,
                    seed=seed,
                )
            )
    pd.DataFrame(bounds).to_csv(results / "mask_session_differences.csv", index=False)
    # Endpoints of the masked contrast series. Signed differences in percentage points.
    prob = metrics.loc[(metrics.level == 0) & metrics.metric.isin(["better_leaf", "optimal"])]
    wide = prob.pivot(index=["monkey", "metric", "model"], columns="condition", values="estimate")
    wide = wide.loc[:, ["1", "0.25", "0.125", "0.0625"]] * 100
    wide["difference_c1_minus_c00625"] = wide["1"] - wide["0.0625"]
    wide.to_csv(results / "contrast_effect.csv")
    print(
        table[table.scope.isin(["all", "three_repeats"]) & table.model.isin(FAMILIES)]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--replicates", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    with threadpool_limits(1):
        compare(args.output, args.replicates, args.seed)
