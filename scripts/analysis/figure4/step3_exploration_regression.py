"""Figure 4b. Exploration coefficients from contrast-specific fits of Figure 4e."""

import pandas as pd

from scripts.analysis.figure4 import GROUPS
from scripts.analysis.figure4 import TABLES as DATA
from scripts.analysis.figure4.regression import fit_stages, interval, observed_scale

OUTPUT = DATA / "regression"
TERMS = ("gap", "less_visited", "downstream")


def grouped_coefficients(observed):
    records = []
    for monkey, data in observed.groupby("monkey"):
        if set(data.fit) != set(GROUPS) or not data.source.eq("Monkey").all():
            raise ValueError("Expected only observed c=1 and low-contrast data")
        mean, sd = observed_scale(data)
        for group, frame in data.groupby("fit"):
            params, influence = fit_stages(frame, mean, sd)
            for term in TERMS:
                records.append(
                    dict(
                        monkey=monkey,
                        fit=group,
                        term=term,
                        events=frame.phase.eq("Exploration").sum(),
                        unit_sd=sd[term],
                        **interval(params[term], influence[term]),
                    )
                )
    return pd.DataFrame(records)


def compute():
    observed = pd.read_pickle(DATA / "softmax/events.pkl.gz").query("source == 'Monkey'")
    counts = observed.groupby(["monkey", "dataset", "phase"]).picked_left.agg(n="size", hits="sum")
    reference = pd.read_csv(DATA / "softmax/counts.csv").query("source == 'Monkey'")
    pd.testing.assert_frame_equal(
        counts.reset_index(), reference.drop(columns="source").reset_index(drop=True)
    )
    result = grouped_coefficients(observed)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT / "coefficients.csv", index=False)


if __name__ == "__main__":
    compute()
