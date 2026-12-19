"""Does fixation count by current node account for the predictive signal of U?"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from scripts.analysis.figure5.stop_mechanisms import logistic

from . import TABLES
from .validation import design, interval, ranking, units


def matched(v):
    """Compare stop/continue pairs at identical contrast, step and node, with no time cap."""
    ids, w, meta = units(v)
    key = pd.MultiIndex.from_frame(v[["condition", "node"]])
    strata = v.assign(condition=pd.factorize(key)[0])
    same = strata.groupby(["condition", "step"]).stop.transform("nunique").eq(2)
    scores = {
        "negative_u": -v.uncertainty.to_numpy(),
        "negative_static": -v.static_u.to_numpy(),
        "constant": np.zeros(len(v)),
    }
    ranks = ranking(strata, scores, ids, w, True)
    assert ranks["constant"][0] == 0.5
    point, samples, pairs = ranks["negative_u"]
    other, boot, _ = ranks["negative_static"]
    return dict(
        **meta,
        mixed_stops=int(v.stop[same].sum()),
        mixed_events=int(same.sum()),
        pairs=pairs,
        auc=point,
        **interval("auc", samples),
        static_auc=other,
        dynamic_gain=point - other,
        **interval("gain", samples - boot),
    )


def indicator(d, cols):
    codes, keys = pd.factorize(pd.MultiIndex.from_frame(d[cols]))
    return csr_matrix((np.ones(len(d)), (np.arange(len(d)), codes)), shape=(len(d), len(keys)))


def compare(d):
    valid = d.split.eq("validation").to_numpy()
    v = d[valid]
    ids, w, info = units(v)
    y = d.stop.to_numpy(float)
    # Original Figure 5 saturated contrast-by-step intercept (15+ pooled).
    x = design(d).drop(columns="static_u")
    additive = csr_matrix(x.filter(regex="^(time_|node_)").to_numpy(float))
    controls = csr_matrix(x.drop(columns="uncertainty").to_numpy(float))
    u = csr_matrix(x[["uncertainty"]].to_numpy(float))
    # Retain the lower-order terms so unseen cells fall back on those terms.
    by_node = indicator(d, ["step", "node"])
    by_condition = indicator(d, ["condition", "step", "node"])
    matrices = {
        "additive": additive,
        "step_node": hstack([additive, by_node], format="csr"),
        "contrast_step_node": hstack([additive, by_node, by_condition], format="csr"),
        "all_additive": controls,
        "all_step_node": hstack([controls, by_node], format="csr"),
        "all_contrast_step_node": hstack([controls, by_node, by_condition], format="csr"),
    }
    scores, losses, coef = {}, {}, {}
    for name, mat in matrices.items():
        for add_u in [False, True]:
            if add_u:
                mat = hstack([mat, u], format="csr")
            key = name + ("_u" if add_u else "")
            beta = logistic(mat[~valid], y[~valid])
            coef[key] = beta[-1] if add_u else np.nan
            z = scores[key] = mat[valid] @ beta
            losses[key] = np.bincount(ids, weights=np.logaddexp(0, z) - y[valid] * z)
    ranks = ranking(v, scores, ids, w, True)
    counts = w @ np.bincount(ids, weights=y[valid])
    out = []
    pairs = [(k, k + "_u") for k in matrices] + [
        ("additive", "step_node"),
        ("step_node", "contrast_step_node"),
        ("step_node", "all_step_node_u"),
        ("all_additive_u", "all_step_node_u"),
    ]
    for before, after in pairs:
        a, b = losses[before], losses[after]
        out.append(
            dict(
                **info,
                base=before,
                alternative=after,
                nll_base=a.sum() / info["trials"],
                nll_alt=b.sum() / info["trials"],
                id_base=ranks[before][0],
                id_alt=ranks[after][0],
                delta=(a - b).sum() / info["trials"],
                **interval("delta", w @ (a - b) / counts, True),
                cpd_pct=100 * (1 - b.sum() / a.sum()),
                beta_u=coef[after],
            )
        )
    return pd.DataFrame(out)


def main():
    direct, results = [], []
    for seed in (1234, 1235, 1236):
        p = TABLES / f"seed_{seed}"
        frame = pd.read_pickle(p / "events.pkl.gz").query("group!='no_mask'")
        for monkey, d in frame.groupby("monkey"):
            row = matched(d[d.split.eq("validation")])
            direct.append(dict(monkey=monkey, seed=seed, **row))
            print(monkey, seed, row["auc"], row["auc_low"], row["auc_high"], flush=True)
            if seed == 1234:
                r = compare(d).assign(monkey=monkey, seed=seed)
                ref = (
                    pd.read_csv(p / "regression.csv")
                    .query(
                        "scope=='mask' & source=='no_stop' & base=='controls' & alternative=='dynamic'"
                    )
                    .set_index("monkey")
                )
                np.testing.assert_allclose(
                    r.loc[r.base.eq("all_additive"), "delta"], ref.at[monkey, "delta"], atol=1e-9
                )
                print(
                    r[
                        [
                            "base",
                            "alternative",
                            "nll_base",
                            "nll_alt",
                            "delta",
                            "delta_low975",
                            "delta_high975",
                            "cpd_pct",
                        ]
                    ]
                    .round(4)
                    .to_string(index=False),
                    flush=True,
                )
                results.append(r)
    pd.DataFrame(direct).to_csv(TABLES / "matched_time_node.csv", index=False)
    pd.concat(results, ignore_index=True).to_csv(TABLES / "time_node_regression.csv", index=False)


if __name__ == "__main__":
    main()
