"""Validation-only discrimination and paired improvements in stopping-time NLL."""

import numpy as np
import pandas as pd

from scripts.analysis.figure5.stop_mechanisms import deviance_reduction, history, logistic
from uncertainty.evaluation.metrics import stop_auc_pairs

REPEATS = 10000
CONTROLS = ["best", "gap", "global_node", "max_path", "best_path", "decision"]


def interval(name, samples, adjusted=False):
    a, b, c, d = np.nanquantile(samples, [0.0125, 0.025, 0.975, 0.9875])
    result = {name + "_low": b, name + "_high": c}
    if adjusted:
        result.update({name + "_low975": a, name + "_high975": d})
    return result


def units(d):
    by = "session" if d.session.nunique() > 1 else "trial"
    ids, labels = pd.factorize(d[by])
    assert ids.min() >= 0
    n = len(labels)
    weights = (
        np.random.default_rng(1234).multinomial(n, np.full(n, 1 / n), size=REPEATS).astype(float)
    )
    return ids, weights, dict(unit=by, units=n, trials=int(d.stop.sum()), decisions=len(d))


def ranking(d, scores, ids, weights, same_step):
    """Compare cases only with controls from the same condition, optionally same step."""
    n = weights.shape[1]
    pairs = np.zeros((n, n))
    wins = {s: np.zeros_like(pairs) for s in scores}
    y = d.stop.to_numpy(bool)
    for ix in d.groupby(["condition", "step"] if same_step else ["condition"]).indices.values():
        event = y[ix]
        if not event.any() or event.all():
            continue
        group = ids[ix]
        pairs += np.outer(
            np.bincount(group[event], minlength=n), np.bincount(group[~event], minlength=n)
        )
        for key, score in scores.items():
            wins[key] += stop_auc_pairs(score[ix], event, group, n)

    def resample(matrix):
        return ((weights @ matrix) * weights).sum(1)

    den = resample(pairs)
    den[den == 0] = np.nan
    return {
        k: (v.sum() / pairs.sum(), resample(v) / den, int(pairs.sum())) for k, v in wins.items()
    }


def direct(d):
    ids, w, info = units(d)
    scores = {
        "negative_u": -d.uncertainty.to_numpy(),
        "negative_static": -d.static_u.to_numpy(),
        **{k: d[k].to_numpy() for k in ["global_node", "max_path", "best"]},
    }
    if "original" in d:
        scores["original"] = d.original.to_numpy()
    out = {s: dict(score=s, **info) for s in scores}
    for metric in ("roc", "id"):
        auc = ranking(d, scores, ids, w, metric == "id")
        for s, (point, samples, pairs) in auc.items():
            out[s].update({metric: point, metric + "_pairs": pairs}, **interval(metric, samples))
    return list(out.values())


def design(d):
    train = d.split.eq("train")
    z = d[CONTROLS + ["uncertainty"] + (["static_u"] if "static_u" in d else [])]
    scale = z[train].std(ddof=0)
    z = (z - z[train].mean()) / scale.where(scale > 1e-12, 1)
    return pd.concat([history(d), z], axis=1)


def regression(d, source):
    """Train separate logistic probes after freezing all gaze/choice estimates."""
    assert set(d.split) == {"validation", "train"}
    x = design(d)
    y = d.stop.to_numpy(float)
    valid = d.split.eq("validation").to_numpy()
    val = d[valid]
    ids, w, info = units(val)
    specs = {"controls": ["uncertainty"], "dynamic": []}
    comparisons = [("controls", "dynamic")]
    if "static_u" in d:
        specs = {
            "controls": ["uncertainty", "static_u"],
            "dynamic": ["static_u"],
            "static": ["uncertainty"],
            "both": [],
        }
        comparisons.extend([("static", "both"), ("static", "dynamic"), ("controls", "static")])
    logits, losses, betas = {}, {}, {}
    detail = val[["dataset", "session", "trial", "step", "stop"]].copy()
    for name, drop in specs.items():
        design_matrix = x.drop(columns=drop)
        a = design_matrix.to_numpy(float)
        beta = logistic(a[~valid], y[~valid])
        betas[name] = dict(zip(design_matrix, beta))
        pred = logits[name] = a[valid] @ beta
        loss = np.logaddexp(0, pred) - y[valid] * pred
        detail[name] = loss
        losses[name] = np.bincount(ids, weights=loss)
    auc = {m: ranking(val, logits, ids, w, m == "id") for m in ("roc", "id")}
    counts = w @ np.bincount(ids, weights=y[valid])
    result = []
    for base, alt in comparisons:
        l0, l1 = losses[base], losses[alt]
        b0, b1 = w @ l0, w @ l1
        row = dict(
            source=source,
            base=base,
            alternative=alt,
            **info,
            beta_u=betas[alt].get("uncertainty", np.nan),
            beta_static=betas[alt].get("static_u", np.nan),
            nll_base=l0.sum() / info["trials"],
            nll_alt=l1.sum() / info["trials"],
            delta=(l0 - l1).sum() / info["trials"],
            cpd=deviance_reduction(l1.sum(), l0.sum()),
            **interval("delta", (b0 - b1) / counts, True),
            **interval("cpd", deviance_reduction(b1, b0))
        )
        for m, vals in auc.items():
            v0, s0, _ = vals[base]
            v1, s1, _ = vals[alt]
            row.update(
                {m + "_base": v0, m + "_alt": v1, m + "_delta": v1 - v0},
                **interval(m + "_delta", s1 - s0)
            )
        result.append(row)
    trials = detail.groupby(["dataset", "session", "trial"], as_index=False)[list(specs)].sum()
    return (
        result,
        trials.assign(source=source),
        pd.DataFrame(betas).rename_axis("term").reset_index().assign(source=source),
    )
