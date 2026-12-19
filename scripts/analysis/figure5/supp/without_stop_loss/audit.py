"""Cross-check all fitted seeds against the declared protocol and assemble their results."""

import joblib
import numpy as np
import pandas as pd

from scripts.analysis.figure5.step1_extract_stop_events import DATA
from uncertainty.paths import FITS
from uncertainty.training.belief_without_stop import folder_for
from uncertainty.training.integrity import state_digest

from . import TABLES


def check_fits(frame):
    for (seed, monkey, group), d in frame.groupby(["seed", "monkey", "group"]):
        rec = joblib.load(folder_for(monkey.lower(), group, seed) / "fit.joblib")
        assert rec["epochs"] == rec["selected_epoch"] == 1000
        assert rec["config"]["training"]["objective"] == "normalized_gaze_plus_choice"
        assert len(d) == (3 if group == "low" else 1)
        assert set(d.state_sha256) == {state_digest(rec["state_dict"])} == {rec["state_sha256"]}
        for row in d.itertuples():
            assert rec["input_sha256"][row.dataset]["validation"] == row.input_sha256
        assert not any(
            "stop" in key or "count_weight" in key or "certainty" in key
            for key in rec["state_dict"]
        )
    assert (frame.groupby("dataset").input_sha256.nunique() == 1).all()


def summarize(seeds):
    def load(name):
        return pd.concat(
            [pd.read_csv(TABLES / f"seed_{s}/{name}.csv", dtype={"condition": str}) for s in seeds],
            ignore_index=True,
        )

    val = load("validation")
    check_fits(val)
    assert len(val) == 10 + 8 * (len(seeds) - 1)
    formal = pd.read_csv(FITS / "validation.csv").set_index("dataset")
    counts = val[val.seed == 1234].set_index("dataset").validation_trials
    pd.testing.assert_series_equal(counts.sort_index(), formal.validation_trials.sort_index())
    reg = load("regression")
    cpd = pd.read_csv(DATA / "supp/c_stop_cpd.csv").query("term=='policy_node'").set_index("monkey")
    joint = reg.query("source=='joint'").set_index("monkey")
    for a, b in (("cpd", "cpd_pct"), ("nll_base", "nll_without"), ("nll_alt", "nll_full")):
        np.testing.assert_allclose(joint[a].sort_index(), cpd[b].sort_index(), rtol=1e-9)
    losses = load("trial_loss")
    for row in reg.itertuples():
        d = losses[
            (losses.monkey == row.monkey)
            & (losses.scope == row.scope)
            & (losses.source == row.source)
            & (losses.seed == row.seed)
        ]
        assert len(d) == row.trials
        np.testing.assert_allclose((d[row.base] - d[row.alternative]).mean(), row.delta, atol=1e-12)
    keys = ["seed", "monkey"]
    primary = reg.query(
        "source=='no_stop' & scope=='mask' & base=='controls' & alternative=='dynamic'"
    )
    extra = reg.query("scope=='mask' & base=='static' & alternative=='both'")
    ranks = load("ranking").query("condition=='mask' & score=='negative_u'")
    diag = load("diagnostics").query("condition=='mask'")
    rates = load("high_value").query("scope=='own' & source=='no_stop'")
    result = primary[keys + ["beta_u", "delta", "delta_low975", "delta_high975", "cpd"]].copy()
    for part in [
        extra[keys + ["delta", "delta_low", "delta_high"]].rename(
            columns=lambda k: "static_control_" + k if k not in keys else k
        ),
        ranks[keys + ["roc", "id"]],
        diag[keys + ["rho_primary", "rho_joint"]],
        rates.drop_duplicates(keys)[
            keys + ["eligible", "retained", "low_minus_high", "diff_low", "diff_high"]
        ],
    ]:
        result = result.merge(part, on=keys, validate="one_to_one", how="left")
    assert len(result) == 2 * len(seeds)
    print(result.round(4).to_string(index=False))
    return result


if __name__ == "__main__":
    summarize([1234, 1235, 1236]).to_csv(TABLES / "robustness.csv", index=False)
