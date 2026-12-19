"""Separate a level-1 indicator, depth and node identity in the Mask position CPD."""

import numpy as np
import pandas as pd

from scripts.analysis.figure5.stop_mechanisms import logistic
from scripts.analysis.figure5.supp.stop_cpd import design, reduced

from . import TABLES


def decompose(d, monkey):
    full = design(d)
    base = reduced(full, "node")
    first = base.assign(level1=d.layer.eq(1).astype(float))
    depth = first.assign(level2=d.layer.eq(2).astype(float))
    split_first = depth.assign(node2=d.node.eq(2).astype(float))
    x = {
        "baseline": base,
        "level1": first,
        "depth": depth,
        "depth_and_node2": split_first,
        "node": full,
    }
    valid = d.split.eq("validation").to_numpy()
    y = d.stop.to_numpy(float)
    v = d.loc[valid].copy()
    session, names = pd.factorize(v.session)
    n = len(names)
    w = np.random.default_rng(1234).multinomial(n, np.full(n, 1 / n), size=5000)
    losses = {}
    for name, model in x.items():
        a = model.to_numpy(float)
        beta = logistic(a[~valid], y[~valid])
        z = a[valid] @ beta
        losses[name] = np.bincount(session, weights=np.logaddexp(0, z) - y[valid] * z)
    ref = (
        pd.read_csv(TABLES / "cpd_15.csv")
        .query("source=='no_stop' & term=='node' & fit_seed==1234")
        .set_index("monkey")
        .loc[monkey]
    )
    np.testing.assert_allclose(
        [losses[k].sum() / v.stop.sum() for k in ("baseline", "node")],
        [ref.nll_without, ref.nll_full],
        atol=1e-9,
        rtol=0,
    )
    total = losses["baseline"] - losses["node"]
    rows = []
    for name, loss in losses.items():
        gain = losses["baseline"] - loss
        lo, hi = np.quantile(100 * (w @ gain) / (w @ total), [0.025, 0.975])
        rows.append(
            dict(
                monkey=monkey,
                model=name,
                nll=loss.sum() / v.stop.sum(),
                cpd_pct=100 * gain.sum() / losses["baseline"].sum(),
                pct_of_node_gain=100 * gain.sum() / total.sum(),
                low=lo,
                high=hi,
            )
        )
    v = v.sort_values(["dataset", "trial", "step"])
    v["prev"] = v.groupby(["dataset", "trial"]).layer.shift()
    stats = []
    for key, mask in {
        **{f"L{k}": v.layer.eq(k) for k in (1, 2, 3)},
        "L1_revisit": v.layer.eq(1) & v.revisit,
        "L1_first": v.layer.eq(1) & ~v.revisit,
        "from_deeper_to_L1": v.layer.eq(1) & v.prev.gt(1),
        **{f"node_{k}": v.node.eq(k) for k in range(1, 15)},
    }.items():
        stops = v.loc[mask, "stop"].sum()
        stats.append(
            dict(
                monkey=monkey,
                subset=key,
                decisions=mask.sum(),
                stops=stops,
                fraction_of_stops=stops / v.stop.sum(),
                stop_rate=stops / mask.sum(),
            )
        )
    return rows, stats


def compute():
    frame = pd.read_pickle(TABLES / "seed_1234/events.pkl.gz").query("group!='no_mask'")
    gains, stats = [], []
    for monkey, d in frame.groupby("monkey"):
        rows, descriptive = decompose(d, monkey)
        gains.extend(rows)
        stats.extend(descriptive)
    for name, rows in (("position_gain", gains), ("position_rates", stats)):
        table = pd.DataFrame(rows)
        table.to_csv(TABLES / f"{name}.csv", index=False)
        if name == "position_gain":
            print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    compute()
