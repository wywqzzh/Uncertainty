"""Evaluate frozen gaze and choice features against observed stopping on validation."""

import argparse

import numpy as np
import pandas as pd

from scripts.analysis.figure5.step1_extract_stop_events import DATA, check_predictions

from . import TABLES
from .high_value import compare
from .replay import KEY
from .validation import direct, regression


def aligned(d, ref):
    orig = (
        ref.set_index(KEY, verify_integrity=True)
        .loc[pd.MultiIndex.from_frame(d[KEY])]
        .reset_index()
    )
    assert len(orig) == len(d)
    for key in [
        "monkey",
        "condition",
        "split",
        "session",
        "step",
        "stop",
        "node",
        "revisit",
        "unique",
        "max_visits",
        "n",
        "both",
    ]:
        np.testing.assert_array_equal(orig[key], d[key])
    return orig


def analyze(seed):
    target = TABLES / f"seed_{seed}"
    df = pd.read_pickle(target / "events.pkl.gz")
    assert set(df.split) == {"train", "validation"}
    old = pd.read_pickle(DATA / "risk_sets.pkl.gz")
    check_predictions(old)
    old["uncertainty"] = 1 - old.policy_node
    assert len(old) == df.group.ne("no_mask").sum()
    primary = pd.read_pickle(TABLES / "seed_1234/events.pkl.gz") if seed != 1234 else df
    results = {
        k: []
        for k in (
            "ranking",
            "regression",
            "high_value",
            "diagnostics",
            "coefficients",
            "trial_loss",
        )
    }
    for (monkey, nomask), d in df.groupby(["monkey", df.group.eq("no_mask")]):
        d = d.reset_index(drop=True)
        group = "no_mask" if nomask else "mask"
        meta = dict(seed=seed, monkey=monkey, scope=group)
        print(meta, flush=True)
        if not nomask:
            orig = aligned(d, old)
            d["original"] = orig.policy_node
        d["first_seed"] = aligned(d, primary).uncertainty
        val = d[d.split == "validation"]
        slices = list(val.groupby("condition"))
        if not nomask:
            slices.append(("mask", val))
        for cond, v in slices:
            out = direct(v)
            results["ranking"].append(pd.DataFrame(out).assign(**meta, condition=cond))
            u = v.uncertainty
            results["diagnostics"].append(
                pd.DataFrame(
                    [
                        dict(
                            **meta,
                            condition=cond,
                            decisions=len(v),
                            trials=v.stop.sum(),
                            sessions=v.session.nunique(),
                            mean=u.mean(),
                            std=u.std(),
                            p05=u.quantile(0.05),
                            median=u.median(),
                            p95=u.quantile(0.95),
                            near_zero=(u < 0.01).mean(),
                            rho_static=u.corr(v.static_u, method="spearman"),
                            rho_primary=u.corr(v.first_seed, method="spearman"),
                            rho_joint=(
                                u.corr(1 - v.original, method="spearman") if not nomask else np.nan
                            ),
                        )
                    ]
                )
            )
        sources = {"no_stop": d}
        if not nomask:
            orig_val = orig[orig.split == "validation"]
            assert (len(val), val.stop.sum()) == (
                (18806, 2882) if monkey == "Xixi" else (22813, 2230)
            )
            high = compare(val, orig_val)
            results["high_value"].append(pd.DataFrame(high).assign(monkey=monkey, seed=seed))
            if seed == 1234:
                sources["joint"] = orig
        for source, frame in sources.items():
            rows, trials, coef = regression(frame, source)
            results["regression"].append(pd.DataFrame(rows).assign(**meta))
            results["coefficients"].append(coef.assign(**meta))
            results["trial_loss"].append(trials.assign(**meta))
            print(source, rows[0]["beta_u"], rows[0]["delta"], rows[0]["cpd"], flush=True)
    for name, tables in results.items():
        pd.concat(tables, ignore_index=True).to_csv(target / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1234)
    analyze(parser.parse_args().seed)
