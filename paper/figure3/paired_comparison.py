"""Paired two-sided tests and pointwise intervals for the frozen Figure 3a/b predictions.

Run with PYTHONPATH=src:. python -m paper.figure3.paired_comparison.
The null is exchangeability of model predictions within each independent unit.
"""

import joblib
import numpy as np
import pandas as pd

from paper.figure2.measurements import CONDITIONS
from paper.stop_auc import pair_counts
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import group_dir, validation_path
from uncertainty.paths import FITS, ROOT
from uncertainty.training.history_choice import ROOT as HISTORY
from uncertainty.training.history_stop import load_condition

TABLES = ROOT / "data/paper/figure3"
COMPARISON = TABLES / "ab_paired_comparison.csv"
METRICS = ("top1", "top2", "roc_auc", "id_auc")


def signed_sums(values):
    """All possible signed sums for one half of the units."""
    sums = np.array([0], dtype=np.int64)
    for v in values:
        sums = np.concatenate((sums - v, sums + v))
    return sums


def swap_pvalues(effects, seed=1234, draws=100_000):
    """Exact sign enumeration for sessions, Monte Carlo for the single-session condition."""
    n, k = effects.shape
    observed = np.abs(effects.sum(axis=0))
    if n <= 24:
        p = []
        for row, threshold in zip(effects.T, observed):
            left = signed_sums(row[:n // 2])
            right = np.sort(signed_sums(row[n // 2:]))
            # The two tails are symmetric. Include ties at the observed magnitude.
            larger = len(right) - np.searchsorted(right, threshold - left)
            p.append(min(1., 2 * larger.sum() / (2 ** n)))
        return np.array(p), 2 ** n, "exact"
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


def intervals(sizes, hit_diff, win_diff, totals, repeats=10_000, seed=1234):
    """Paired bootstrap of metric differences with the same units as the panels."""
    n = len(sizes)
    rng = np.random.default_rng(seed)
    delta = np.full((repeats, 4), np.nan)
    for start in range(0, repeats, 250):
        batch = delta[start:start + 250]
        w = np.zeros((len(batch), n))
        draw = rng.integers(n, size=w.shape)
        np.add.at(w, (np.arange(len(batch))[:, None], draw), 1)
        batch[:, :2] = (w @ hit_diff) / (w @ sizes)[:, None]
        for j, (num, den) in enumerate(zip(win_diff, totals), 2):
            a = ((w @ num) * w).sum(1)
            b = ((w @ den) * w).sum(1)
            np.divide(a, b, out=batch[:, j], where=b > 0)
    return np.nanquantile(delta, [.025, .975], axis=0)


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
        match = (rank[:, :2] == pred["choice"][:, None])
        np.add.at(hits[i], groups, match.cumsum(1))
    wins, totals, effects = auc_blocks(main["stop_log_probabilities"],
                                      stop["stop_log_probabilities"], trials.lengths, groups)
    scores = np.column_stack([hits.sum(1) / sizes.sum(), wins.sum((2, 3)) / totals.sum((1, 2))])
    hit_diff = hits[0] - hits[1]
    p, draws, method = swap_pvalues(np.column_stack([hit_diff, effects]))
    lo, hi = intervals(sizes, hit_diff, wins[0] - wins[1], totals)
    for j, metric in enumerate(METRICS):
        yield dict(metric=metric, belief=scores[0, j], history=scores[1, j],
                   difference=scores[0, j] - scores[1, j], low=lo[j], high=hi[j],
                   p=p[j], unit="session" if len(sessions) > 1 else "trial",
                   units=len(sizes), trials=sizes.sum(), method=method, permutations=draws)


def holm(p):
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted[np.argsort(order)], 1.)


def collect():
    rows = []
    for job in jobs(15):
        path = job.path(FITS)
        main = joblib.load(path)
        choice = joblib.load(group_dir(HISTORY, job.monkey, job.group) / "fit.joblib")
        prepared, _ = validation_inputs(main, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in prepared.items():
            stop = load_condition(name)
            for key in ("split", "input_sha256"):
                if main[key] != choice[key] or main[key][name] != stop[key]:
                    raise ValueError(f"Unmatched {key} for {name}")
            cache = joblib.load(validation_path(path.parent, name))
            for row in compare(part["subsets"]["validation"], cache,
                               choice["predictions"][name], stop["predictions"]):
                rows.append(dict(monkey=job.monkey.capitalize(), condition=CONDITIONS[names.index(name)],
                                 dataset=name, **row))
    result = pd.DataFrame(rows).sort_values(["monkey", "condition", "metric"])
    assert len(result) == 40 and not result.duplicated(["monkey", "condition", "metric"]).any()
    result["p_holm"] = holm(result.p.to_numpy())
    result["significant"] = result.p_holm < .05
    return result


def save_comparison():
    table = collect()
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPARISON, index=False, float_format="%.12g")
    return table


if __name__ == "__main__":
    table = save_comparison()
    print(table[["monkey", "condition", "metric", "difference", "low", "high", "p", "p_holm"]]
          .to_string(index=False))
    print(table.groupby("metric").significant.sum())
