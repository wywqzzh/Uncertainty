"""Validation reduction in Bernoulli deviance by feature group for the Figure 5 supplement."""

import numpy as np
import pandas as pd

from ..step1_extract_stop_events import CERTAINTY
from ..step1_extract_stop_events import DATA as TABLES
from ..step1_extract_stop_events import SUBJECTS, check_predictions
from ..stop_mechanisms import VALUE, deviance_reduction, history, logistic

STEM = "c_stop_cpd"
CSV = TABLES / "supp" / f"{STEM}.csv"
LABELS = {
    "time": "Contrast × step",
    "node": "Current node",
    "complete": "Completed paths",
    "both": "Completed path on each side",
    "revisit": "Revisit",
    "unique": "Distinct nodes visited",
    "max_visits": "Maximum visits",
    "root_revisit": "Level 1 revisit",
    "best": "Highest expected reward",
    "gap": "Top-two reward gap",
    "global_node": "Mean node certainty",
    "policy_node": "Policy-weighted node certainty",
    "max_path": "Most certain path",
    "best_path": "Highest-value path certainty",
    "decision": "Choice certainty",
}


def design(d):
    """Standardize value and certainty features using training events only."""
    z = d[list(VALUE + CERTAINTY)]
    train = z.loc[d.split.eq("train")]
    z = (z - train.mean()) / train.std(ddof=0)
    return pd.concat([history(d), z], axis=1)


def reduced(x, term):
    """Drop a block together. The saturated time block also supplies the intercept."""
    if term in ("time", "node", "complete"):
        cols = x.columns[x.columns.str.startswith(term + "_")]
        out = x.drop(columns=cols)
        if term == "time":
            out.insert(0, "intercept", 1.0)
        return out
    return x.drop(columns=term)


def estimates(d, repeats=5000, seed=1234):
    if set(d.split) != {"train", "validation"}:
        raise ValueError("Expected train and validation events only")
    val = d.split.eq("validation").to_numpy()
    sessions, names = pd.factorize(d.session[val])
    n = len(names)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=repeats)
    y = d.stop.to_numpy()
    trials = int(y[val].sum())
    x = design(d)

    def session_losses(frame):
        a = frame.to_numpy()
        beta = logistic(a[~val], y[~val])
        logits = a[val] @ beta
        loss = np.logaddexp(0, logits) - y[val] * logits
        return np.bincount(sessions, weights=loss)

    full = session_losses(x)
    for term, label in LABELS.items():
        smaller = reduced(x, term)
        without = session_losses(smaller)
        samples = deviance_reduction(weights @ full, weights @ without)
        low, high = np.quantile(samples, [0.025, 0.975])
        yield dict(
            term=term,
            label=label,
            cpd_pct=deviance_reduction(full.sum(), without.sum()),
            low_pct=low,
            high_pct=high,
            nll_full=full.sum() / trials,
            nll_without=without.sum() / trials,
            full_columns=x.shape[1],
            reduced_columns=smaller.shape[1],
            trials=trials,
            decisions=int(val.sum()),
            sessions=n,
            bootstraps=repeats,
            seed=seed,
        )


def analyze():
    frame = pd.read_pickle(TABLES / "risk_sets.pkl.gz")
    check_predictions(frame)
    blocks = []
    for monkey in SUBJECTS:
        tab = pd.DataFrame(estimates(frame[frame.monkey == monkey]))
        tab.insert(0, "monkey", monkey)
        print(monkey, flush=True)
        print(
            tab[["term", "cpd_pct", "low_pct", "high_pct"]].round(4).to_string(index=False),
            flush=True,
        )
        blocks.append(tab)
    table = pd.concat(blocks, ignore_index=True)
    CSV.parent.mkdir(exist_ok=True, parents=True)
    table.to_csv(CSV, index=False)
    return table


if __name__ == "__main__":
    analyze()
