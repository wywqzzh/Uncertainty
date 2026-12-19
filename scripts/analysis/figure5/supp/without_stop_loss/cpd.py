"""Fifteen drop-one-group CPDs for frozen gaze-choice and original joint features."""

import numpy as np
import pandas as pd

from scripts.analysis.figure5.step1_extract_stop_events import DATA, check_predictions
from scripts.analysis.figure5.supp.stop_cpd import CSV, LABELS, estimates

from . import TABLES
from .analyze import aligned

OUT = TABLES / "cpd_15.csv"


def compute():
    joint = pd.read_pickle(DATA / "risk_sets.pkl.gz")
    check_predictions(joint)
    saved = pd.read_csv(CSV).set_index(["monkey", "term"])
    blocks = []
    for seed in (1234, 1235, 1236):
        path = TABLES / f"seed_{seed}"
        events = pd.read_pickle(path / "events.pkl.gz")
        mask = events.loc[events.group.ne("no_mask")]
        assert len(mask) == len(joint)
        d = aligned(joint, mask)
        np.testing.assert_allclose(d.policy_node, 1 - d.uncertainty)
        reg = (
            pd.read_csv(path / "regression.csv")
            .query("scope=='mask' & base=='controls' & alternative=='dynamic' & source=='no_stop'")
            .set_index("monkey")
        )
        for monkey in ("Xixi", "Yaya"):
            for source, frame in [("no_stop", d), ("joint", joint)]:
                if source == "joint" and seed != 1234:
                    continue
                table = pd.DataFrame(
                    estimates(frame.loc[frame.monkey.eq(monkey)], repeats=5000, seed=1234)
                )
                assert len(table) == len(LABELS) == 15
                table = table.rename(columns={"seed": "bootstrap_seed"})
                table["rank"] = table.cpd_pct.rank(method="min", ascending=False).astype(int)
                if source == "joint":
                    fields = ["cpd_pct", "low_pct", "high_pct", "nll_full", "nll_without"]
                    np.testing.assert_allclose(
                        table[fields], saved.loc[monkey].loc[table.term, fields], atol=1e-9
                    )
                else:
                    policy = table.set_index("term").loc["policy_node"]
                    np.testing.assert_allclose(
                        [policy.cpd_pct, policy.nll_full, policy.nll_without],
                        reg.loc[monkey, ["cpd", "nll_alt", "nll_base"]].to_numpy(float),
                        atol=1e-9,
                    )
                blocks.append(table.assign(monkey=monkey, source=source, fit_seed=seed))
                print(
                    seed,
                    monkey,
                    source,
                    table.nlargest(4, "cpd_pct")[["term", "cpd_pct"]].round(3).values.tolist(),
                    flush=True,
                )
    result = pd.concat(blocks, ignore_index=True)
    result.to_csv(OUT, index=False)
    return result


if __name__ == "__main__":
    compute()
