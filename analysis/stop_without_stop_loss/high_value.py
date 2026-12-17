"""Post-fixation stop rates after a high-value, low-entropy path is available."""

import numpy as np
import pandas as pd

from .validation import REPEATS, interval


VALUE_MIN = 11.5
VALUE_SPLIT = 12.5
MAX_ENTROPY = 0.5
CUTS = (0.4, 0.6)


def standardized_rates(counts):
    """Average within-stratum rates with the first source's decision weights."""
    n = counts[..., 0, :, 1].sum(axis=-1)
    weights = n / n.sum(axis=-1, keepdims=True)
    rates = counts[..., 0] / counts[..., 1]
    return (rates * weights[..., None, None]).sum(axis=-3), weights


def eligible(d):
    return (d.best >= VALUE_MIN) & (d.best_path >= 1 - MAX_ENTROPY)


def estimates(frames, scope):
    """For shared support stratify by the pair of fitted value bands."""
    ref = next(iter(frames.values()))
    ok = np.logical_and.reduce([eligible(d).to_numpy() for d in frames.values()])
    sub = ref.loc[ok]
    strata = pd.DataFrame(
        {k: (d.loc[ok, "best"] >= VALUE_SPLIT).to_numpy() for k, d in frames.items()}
    )
    strata["condition"] = sub.condition.to_numpy()
    strata["step"] = sub.step.to_numpy()
    strata_ids, labels = pd.factorize(pd.MultiIndex.from_frame(strata))
    days, sessions = pd.factorize(sub.session)
    clusters = np.zeros((len(sessions), len(labels), len(frames), 3, 2))
    bins = {}
    for i, (key, d) in enumerate(frames.items()):
        bins[key] = np.digitize(d.loc[ok, "uncertainty"], CUTS)
        np.add.at(
            clusters,
            (days, strata_ids, i, bins[key]),
            np.column_stack([sub.stop, np.ones(len(sub))]),
        )
    keep = (clusters.sum(0)[..., 1] > 0).all(axis=(1, 2))
    used = keep[strata_ids]
    info = dict(
        scope=scope,
        eligible=len(sub),
        retained=int(used.sum()),
        strata=int(sum(keep)),
        total_strata=len(keep),
        fraction=used.mean() if len(used) else 0,
    )
    if not used.any():
        return [dict(source=k, **info) for k in frames]
    c = clusters[:, keep]
    point, _ = standardized_rates(c.sum(0))
    rng = np.random.default_rng(1234)
    rates = np.empty((REPEATS, len(frames), 3))
    for start in range(0, REPEATS, 250):
        a = rates[start : start + 250]
        w = rng.exponential(size=(len(a), len(sessions)))
        a[:] = standardized_rates((w @ c.reshape(len(sessions), -1)).reshape(len(a), *c.shape[1:]))[
            0
        ]
    out = []
    for i, key in enumerate(frames):
        diff = rates[:, i, 0] - rates[:, i, 2]
        for b in range(3):
            sample = sub[used & (bins[key] == b)]
            out.append(
                dict(
                    source=key,
                    bin=b,
                    **info,
                    trials=len(sample[["dataset", "trial"]].drop_duplicates()),
                    sessions=sample.session.nunique(),
                    decisions=len(sample),
                    stops=int(sample.stop.sum()),
                    rate=point[i, b],
                    **interval("rate", rates[:, i, b]),
                    low_minus_high=point[i, 0] - point[i, 2],
                    **interval("diff", diff)
                )
            )
    return out


def compare(current, original):
    return (
        estimates({"no_stop": current}, "own")
        + estimates({"joint": original}, "own")
        + estimates({"no_stop": current, "joint": original}, "shared")
    )
