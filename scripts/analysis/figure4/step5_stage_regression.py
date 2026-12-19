"""Figure 4e–f. Fit the same binary softmax to observed and simulated behavior."""

import pandas as pd
from statsmodels.stats.multitest import multipletests

from scripts.analysis.figure4 import TABLES

from . import PHASES
from .regression import contrast, fit_stages, observed_scale


def coefficients(data):
    rows = []
    for monkey, both in data.groupby("monkey"):
        mean, sd = observed_scale(both)
        for source, frame in both.groupby("source"):
            params, influence = fit_stages(frame, mean, sd)
            for term in ("gap", "less_visited"):
                for phase in (*PHASES, "Difference"):
                    rows.append(
                        dict(
                            monkey=monkey,
                            panel=source,
                            term=term,
                            phase=phase,
                            unit_sd=sd[term],
                            **contrast(params, influence, term, phase),
                        )
                    )
    table = pd.DataFrame(rows)
    mask = table.phase.eq("Difference")
    table.loc[mask, "p_holm"] = multipletests(table.loc[mask, "p"], method="holm")[1]
    return table


def compute():
    folder = TABLES / "softmax"
    data = pd.read_pickle(folder / "events.pkl.gz")
    coefficients(data).to_csv(folder / "coefficients.csv", index=False)


if __name__ == "__main__":
    compute()
