"""Paired two-sided tests and pointwise intervals for the frozen Figure 3a/b predictions.

The null is exchangeability of model predictions within each independent unit.
"""

import numpy as np
import pandas as pd

from scripts.analysis.shared.accuracy import event_counts, intervals
from scripts.analysis.shared.stop_auc import auc_rows, pair_counts

METRICS = ("top1", "top2", "roc_auc", "id_auc")


def signed_sums(values):
    """All possible signed sums for one half of the units."""
    sums = np.array([0], dtype=np.int64)
    for v in values:
        sums = np.concatenate((sums - v, sums + v))
    return sums


def swap_pvalues(effects, seed=1234, draws=100_000):
    """Enumerate sign flips for up to 24 units, then use Monte Carlo."""
    n, k = effects.shape
    observed = np.abs(effects.sum(axis=0))
    if n <= 24:
        p = []
        for row, threshold in zip(effects.T, observed):
            left = signed_sums(row[: n // 2])
            right = np.sort(signed_sums(row[n // 2 :]))
            # The two tails are symmetric. Include ties at the observed magnitude.
            larger = len(right) - np.searchsorted(right, threshold - left)
            p.append(min(1.0, 2 * larger.sum() / (2**n)))
        return np.array(p), 2**n, "exact"
    rng = np.random.default_rng(seed)
    extreme = np.zeros(k, dtype=int)
    for start in range(0, draws, 1000):
        signs = 2 * rng.integers(2, size=(min(1000, draws - start), n)) - 1
        extreme += (np.abs(signs @ effects) >= observed).sum(axis=0)
    return (1 + extreme) / (1 + draws), draws, "monte_carlo"


def auc_blocks(full, history, lengths, groups):
    """Evaluate all four pairings of the STOP and Continue prediction sources."""
    n = groups.max() + 1
    width = lengths.max() + 1
    logp = np.concatenate([lp[:, :width] for lp in (full, history)])
    counts = pair_counts(logp, np.tile(lengths, 2), np.r_[groups, groups + n])
    wins = counts[:, 0]
    totals = counts[:, 1, :n, :n]
    # With signs s_i and s_j the difference for each pair is odd under joint
    # negation. Thus constant and s_i*s_j terms cancel. Add row and column
    # contributions to each unit. Four times the win difference is integral
    # including half-credit ties, so the permutation test has no rounding error.
    contrib = wins.sum(axis=1) + wins.sum(axis=2)
    effects = (2 * (contrib[:, :n] - contrib[:, n:])).T.astype(np.int64)
    own_wins = np.stack([wins[:, :n, :n], wins[:, n:, n:]])
    np.testing.assert_array_equal(effects.sum(0), 4 * (own_wins[0] - own_wins[1]).sum((1, 2)))
    return own_wins, totals, effects


def paired_intervals(sizes, hit_diff, win_diff, totals, repeats=10_000, seed=1234):
    """Paired bootstrap of metric differences with the same units as the panels."""
    n = len(sizes)
    rng = np.random.default_rng(seed)
    delta = np.full((repeats, 4), np.nan)
    for start in range(0, repeats, 250):
        batch = delta[start : start + 250]
        w = np.zeros((len(batch), n))
        draw = rng.integers(n, size=w.shape)
        np.add.at(w, (np.arange(len(batch))[:, None], draw), 1)
        batch[:, :2] = (w @ hit_diff) / (w @ sizes)[:, None]
        for j, (num, den) in enumerate(zip(win_diff, totals), 2):
            a = ((w @ num) * w).sum(1)
            b = ((w @ den) * w).sum(1)
            np.divide(a, b, out=batch[:, j], where=b > 0)
    return np.nanquantile(delta, [0.025, 0.975], axis=0)


def compare(val, main, choice, stop):
    trials = val["trials"]
    for pred in (main, choice, stop):
        np.testing.assert_array_equal(pred["trial_ids"], trials.trial_ids)
    for pred in (main, stop):
        np.testing.assert_array_equal(pred["lengths"], trials.lengths)
    np.testing.assert_array_equal(main["choice"], choice["choice"])
    sessions, groups = np.unique(val["sessions"], return_inverse=True)
    if len(sessions) == 1:
        groups = np.arange(len(trials.lengths))
    sizes = np.bincount(groups)
    hits = np.zeros((2, len(sizes), 2), dtype=int)
    for i, pred in enumerate((main, choice)):
        rank = np.argsort(-pred["choice_log_probabilities"], axis=1, kind="stable")
        match = rank[:, :2] == pred["choice"][:, None]
        np.add.at(hits[i], groups, match.cumsum(1))
    wins, totals, effects = auc_blocks(
        main["stop_log_probabilities"], stop["stop_log_probabilities"], trials.lengths, groups
    )
    scores = np.column_stack([hits.sum(1) / sizes.sum(), wins.sum((2, 3)) / totals.sum((1, 2))])
    hit_diff = hits[0] - hits[1]
    p, draws, method = swap_pvalues(np.column_stack([hit_diff, effects]))
    lo, hi = paired_intervals(sizes, hit_diff, wins[0] - wins[1], totals)
    for j, metric in enumerate(METRICS):
        yield dict(
            metric=metric,
            belief=scores[0, j],
            history=scores[1, j],
            difference=scores[0, j] - scores[1, j],
            low=lo[j],
            high=hi[j],
            p=p[j],
            unit="session" if len(sessions) > 1 else "trial",
            units=len(sizes),
            trials=sizes.sum(),
            method=method,
            permutations=draws,
        )


def holm(p):
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted[np.argsort(order)], 1.0)


def condition_rows(val, belief, hybrid):
    """Hold observed histories fixed. Both alternative readouts belong to the same Hybrid fit."""
    trials = val["trials"]
    indices = ("transition_top1", "transition_top2", "choice_top1", "choice_top2")
    totals = None
    hits = []
    auc = {}
    for model, pred in (("belief_search", belief), ("hybrid", hybrid)):
        events = event_counts(trials, pred, policy=model)
        counts = [events[f"{model}_{k}"] for k in indices]
        h, n = (np.column_stack(arr) for arr in zip(*counts))
        if hits:
            np.testing.assert_array_equal(totals, n)
        totals = n
        hits.append(h)
        auc[model] = {r["metric"]: r for r in auc_rows(val, pred)}
    # Joint resampling preserves the pairing and recomputes the transition denominator.
    delta = hits[0] - hits[1]
    unit, (low, high) = intervals(
        np.column_stack([*hits, delta]), np.tile(totals, (1, 3)), val["sessions"]
    )
    labels, groups = np.unique(val["sessions"], return_inverse=True)
    if len(labels) == 1:
        groups = np.arange(trials.trial_count)
    effects = np.zeros((groups.max() + 1, 2), dtype=int)
    np.add.at(effects, groups, delta[:, :2])
    p, draws, method = swap_pvalues(effects)
    tests = {r["metric"]: r for r in compare(val, belief, hybrid, hybrid)}
    for j, key in enumerate(indices):
        stage, metric = key.split("_")
        n = totals[:, j].sum()
        rates = [h[:, j].sum() / n for h in hits]
        if stage == "choice":
            test = tests[metric]
            np.testing.assert_allclose(rates, [test["belief"], test["history"]], atol=1e-12)
            np.testing.assert_allclose(
                [low[j + 8], high[j + 8]], [test["low"], test["high"]], atol=1e-12
            )
        yield dict(
            stage=stage,
            metric=metric,
            belief=rates[0],
            hybrid=rates[1],
            belief_low=low[j],
            belief_high=high[j],
            hybrid_low=low[j + 4],
            hybrid_high=high[j + 4],
            difference=rates[0] - rates[1],
            low=low[j + 8],
            high=high[j + 8],
            p=p[j] if stage == "transition" else tests[metric]["p"],
            unit=unit,
            units=len(effects),
            method=method,
            permutations=draws,
            events=n,
            chance=int(metric[-1])
            / (trials.node_values.shape[1] - 1 if stage == "transition" else 8),
        )
    for metric in ("roc_auc", "id_auc"):
        test = tests[metric]
        a, b = auc["belief_search"][metric], auc["hybrid"][metric]
        np.testing.assert_allclose(
            [test["belief"], test["history"]], [a["rate"], b["rate"]], atol=1e-12
        )
        assert a["pairs"] == b["pairs"]
        yield dict(
            stage="stop",
            metric=metric,
            belief=a["rate"],
            hybrid=b["rate"],
            belief_low=a["low"],
            belief_high=a["high"],
            hybrid_low=b["low"],
            hybrid_high=b["high"],
            difference=test["difference"],
            low=test["low"],
            high=test["high"],
            p=test["p"],
            unit=unit,
            units=len(effects),
            method=method,
            permutations=draws,
            pairs=a["pairs"],
            chance=0.5,
        )


def check_frozen_tables():
    """常规流程只核对各比较表是否来自同一批任务、同一轮主模型。"""
    from scripts.paper import PAPER_DATA, prediction_table

    keys = ["dataset", "input_sha256", "belief_epoch", "trials"]
    reference = prediction_table(PAPER_DATA / "figure3/ab_paired_comparison.csv")
    expected = reference[keys].drop_duplicates().sort_values("dataset", ignore_index=True)
    for stem in ("a_choice_accuracy", "b_stop_auc", "c_belief_vs_hybrid"):
        table = prediction_table(PAPER_DATA / "figure3" / f"{stem}.csv")
        actual = table[keys].drop_duplicates().sort_values("dataset", ignore_index=True)
        pd.testing.assert_frame_equal(actual, expected)


if __name__ == "__main__":
    check_frozen_tables()
