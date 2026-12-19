"""Figure 5 supplements for stopping predicted from frozen gaze and choice features."""

import numpy as np
import pandas as pd

from scripts.paper import STOP_DATA as EXP
from scripts.paper import SUBJECTS as MONKEYS

from ..step1_extract_stop_events import DATA as TABLES
from .stop_cpd import LABELS

DATA = TABLES / "supp"
TRANSFER = "c_stop_without_stop_loss"
POSITION = "c_stop_position"
HIGH = "d_high_value_without_stop_loss"
AUC = ["Contrast", "Contrast and count", "Contrast, count and node"]
GAIN = ["14 controls", "14 controls + count × node", "14 controls + static policy"]
FILES = [TRANSFER, TRANSFER + "_cpd", TRANSFER + "_seeds", POSITION, HIGH]


def one(frame):
    if len(frame) != 1:
        raise ValueError(f"Expected a single estimate, found {len(frame)}")
    return frame.iloc[0]


def collect():
    """Read cached estimates only. Never fit a model or open the test split."""
    main = EXP / "seed_1234"
    cpd = pd.read_csv(EXP / "cpd_15.csv")
    ranks = pd.read_csv(main / "ranking.csv").query("score=='negative_u' & condition=='mask'")
    matched = pd.read_csv(EXP / "matched_time_node.csv").query("seed==1234")
    reg = pd.read_csv(main / "regression.csv").query("scope=='mask' & source=='no_stop'")
    interaction = pd.read_csv(EXP / "time_node_regression.csv").query(
        "base=='all_step_node' & alternative=='all_step_node_u'"
    )
    rates = pd.read_csv(EXP / "position_rates.csv")
    high = pd.read_csv(main / "high_value.csv")
    seeds = pd.read_csv(EXP / "robustness.csv").merge(
        pd.read_csv(EXP / "matched_time_node.csv")[
            ["monkey", "seed", "auc", "auc_low", "auc_high", "pairs"]
        ],
        on=["monkey", "seed"],
        validate="one_to_one",
    )
    records = []
    for monkey in MONKEYS:
        r = one(ranks[ranks.monkey == monkey])
        m = one(matched[matched.monkey == monkey])
        f = reg[reg.monkey == monkey]
        full = one(f.query("base=='controls' & alternative=='dynamic'"))
        extra = one(interaction[interaction.monkey == monkey])
        static = one(f.query("base=='static' & alternative=='both'"))
        c = cpd[cpd.monkey == monkey]
        for _, part in c.groupby(["source", "fit_seed"]):
            if set(part.term) != set(LABELS) or len(part) != 15:
                raise ValueError("Missing CPD group")
        p = one(c.query("term=='policy_node' & source=='no_stop' & fit_seed==1234"))
        np.testing.assert_allclose(p.cpd_pct, full.cpd, atol=1e-9)
        nodes = rates[(rates.monkey == monkey) & rates.subset.str.startswith("node_")]
        np.testing.assert_equal([nodes.decisions.sum(), nodes.stops.sum()], [m.decisions, m.trials])
        np.testing.assert_allclose(nodes.fraction_of_stops.sum(), 1)
        common = high[(high.monkey == monkey) & high.scope.eq("shared")]
        if (
            len(common) != 6
            or common.retained.nunique() != 1
            or not common.groupby("source").decisions.sum().eq(common.retained.iloc[0]).all()
        ):
            raise ValueError("Expected two fits on the same eligible decisions")
        for label, row, key in zip(AUC, [r, r, m], ["roc", "id", "auc"]):
            records.append(
                dict(
                    monkey=monkey,
                    metric="AUC",
                    control=label,
                    estimate=row[key],
                    low=row[key + "_low"],
                    high=row[key + "_high"],
                    pairs=row["pairs" if key == "auc" else key + "_pairs"],
                    trials=m.trials,
                    decisions=m.decisions,
                )
            )
        for label, row in zip(GAIN, [full, extra, static]):
            records.append(
                dict(
                    monkey=monkey,
                    metric="NLL",
                    control=label,
                    estimate=row.delta,
                    low=row.delta_low,
                    high=row.delta_high,
                    trials=row.trials,
                    decisions=row.decisions,
                    nll_without=row.nll_base,
                    nll_with=row.nll_alt,
                    beta_u=row.beta_u,
                )
            )
    DATA.mkdir(parents=True, exist_ok=True)
    for name, table in zip(FILES, [pd.DataFrame(records), cpd, seeds, rates, high], strict=True):
        table.to_csv(DATA / f"{name}.csv", index=False)


if __name__ == "__main__":
    collect()
