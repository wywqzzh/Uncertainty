"""图 4a、d。计算真实与模拟数据的分箱比例、区间和 probit 曲线。"""

import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t

from scripts.analysis.figure4 import TABLES as DATA

from . import PANELS, PHASES, VISITS
from .terminal_choice import collect as collect_choices


def proportion(frame, outcome, rng):
    """Resample intact recording sessions. Do not imply certainty for all-zero/all-one cells."""
    counts = frame.groupby("session")[outcome].agg(["sum", "size"]).to_numpy()
    hits, n = counts.sum(axis=0)
    lo = hi = np.nan
    if len(counts) > 1 and 0 < hits < n:
        resampled = rng.integers(len(counts), size=(10000, len(counts)))
        k, total = counts[resampled].sum(axis=1).T
        lo, hi = np.quantile(k / total, [0.025, 0.975])
    return dict(hits=int(hits), n=int(n), sessions=len(counts), rate=hits / n, lo=lo, hi=hi)


def probit(frame, design):
    fit = sm.GLM(
        frame.picked_left,
        design.astype(float),
        family=sm.families.Binomial(link=sm.families.links.Probit()),
    ).fit(cov_type="cluster", cov_kwds={"groups": frame.session})
    if not fit.converged:
        raise RuntimeError("Probit did not converge")
    margin = t.ppf(0.975, frame.session.nunique() - 1) * fit.bse
    return (
        pd.DataFrame(
            dict(
                estimate=fit.params,
                lo=fit.params - margin,
                hi=fit.params + margin,
                n=len(frame),
                sessions=frame.session.nunique(),
            )
        )
        .rename_axis("term")
        .reset_index()
    )


def curves(mask):
    rng = np.random.default_rng(1234)
    points, fits = [], []
    for monkey, f in mask.groupby("monkey"):
        key = dict(monkey=monkey)
        for group, part in f.groupby("group"):
            fit = probit(part, sm.add_constant(part[["gap"]]))
            fits.append(fit.assign(**key, specification=group))
            for bucket, cell in part.groupby(part.gap.round().clip(-2, 2)):
                points.append(
                    dict(
                        **key,
                        group=group,
                        bucket=bucket,
                        x=cell.gap.mean(),
                        **proportion(cell, "picked_left", rng),
                    )
                )

    return pd.DataFrame(points), pd.concat(fits, ignore_index=True)


def checks_and_controls(mask, *, controls=True):
    rng = np.random.default_rng(1234)
    checks, fits = [], []
    for monkey, f in mask.groupby("monkey"):
        key = dict(monkey=monkey)
        if controls:
            # Secondary check for side bias within a parent and contrast.
            strata = pd.get_dummies(f.parent.astype(str) + "_" + f.condition, dtype=float)
            design = strata.assign(
                gap=f.gap,
                left_new=f.group == "left_new",
                right_new=f.group == "right_new",
                both_seen=f.status == "both_seen",
            )
            adjusted = probit(f, design)
            fits.append(
                adjusted[~adjusted.term.isin(strata)].assign(**key, specification="adjusted")
            )
        one = f[f.group != "same"].copy()
        one["hit"] = one.picked_left == (one.group == "left_new")
        relative = np.where(one.group == "left_new", one.gap, -one.gap)
        for subset, selected in {
            "all": one,
            "lower": one[relative < 0],
            "equal": one[relative == 0],
            "higher": one[relative > 0],
            "from_child": one[one.immediate],
            "other_origin": one[~one.immediate],
        }.items():
            checks.append(
                dict(**key, target="unvisited", subset=subset, **proportion(selected, "hit", rng))
            )
        fresh = f[(f.status == "both_new") & (f.gap != 0)].copy()
        fresh["hit"] = fresh.picked_left == (fresh.gap > 0)
        for subset, selected in [("all", fresh), *fresh.groupby("condition")]:
            checks.append(
                dict(
                    **key,
                    target="higher_both_new",
                    subset=subset,
                    **proportion(selected, "hit", rng),
                )
            )
    return pd.DataFrame(checks), pd.concat(fits, ignore_index=True) if fits else pd.DataFrame()


def entropy_groups(mask, threshold):
    return mask.assign(
        gap=mask.delta_mu,
        group=np.select(
            [mask.delta_h > threshold, mask.delta_h < -threshold],
            ["left_high", "right_high"],
            default="similar",
        ),
    )


def observed_gaze():
    events = pd.read_pickle(DATA / "gaze_events.pkl.gz")
    mask = events[events.condition != "No mask"]
    points, fits = curves(mask)
    checks, adjusted = checks_and_controls(mask)
    belief_points, belief_fits = curves(entropy_groups(mask, 0.02))
    thresholds = []
    for epsilon in (0.01, 0.02, 0.05):
        grouped = entropy_groups(mask, epsilon)
        stats = grouped.groupby(["monkey", "group"]).agg(
            n=("picked_left", "size"),
            p_left=("picked_left", "mean"),
            mean_mu_gap=("delta_mu", "mean"),
            mean_entropy_gap=("delta_h", "mean"),
        )
        thresholds.append(stats.reset_index().assign(epsilon=epsilon))

    DATA.mkdir(exist_ok=True, parents=True)
    support = (
        events.groupby(["monkey", "level", "condition", "status", "gap"])
        .picked_left.agg(["sum", "size"])
        .reset_index()
    )
    for name, table in {
        "support": support,
        "points": points,
        "probit": pd.concat([fits, adjusted]),
        "checks": checks,
        "belief_points": belief_points,
        "belief_probit": belief_fits,
        "thresholds": pd.concat(thresholds),
    }.items():
        table.to_csv(DATA / f"{name}.csv", index=False)
    print(checks.round(4).to_string(index=False))
    print(adjusted.round(4).to_string(index=False))


SIM_DATA = DATA / "simulation"


def simulated_gaze():
    events = pd.read_pickle(SIM_DATA / "gaze_events.pkl.gz")
    sources = pd.read_csv(SIM_DATA / "sources.csv", dtype={"condition": str})
    if len(sources) != 8 or (sources.condition == "No mask").any():
        raise ValueError("Expected four Mask conditions per monkey")
    observed = pd.read_csv(DATA / "sources.csv").set_index("dataset")
    fields = ["monkey", "condition", "split", "trials", "fingerprint", "state_sha256"]
    expected = observed.loc[observed.condition != "No mask", fields]
    pd.testing.assert_frame_equal(
        expected.sort_index(), sources.set_index("dataset")[fields].sort_index()
    )
    print(f"Analyzing {len(events):,} downward transitions", flush=True)
    SIM_DATA.mkdir(exist_ok=True, parents=True)
    for prefix, frame in [("", events), ("belief_", entropy_groups(events, 0.02))]:
        points, fits = curves(frame)
        if (
            len(points) != 30
            or points.n.sum() != len(events)
            or points.hits.sum() != events.picked_left.sum()
        ):
            raise ValueError("Incomplete bins")
        points.to_csv(SIM_DATA / f"{prefix}points.csv", index=False)
        fits.to_csv(SIM_DATA / f"{prefix}probit.csv", index=False)
    checks, _ = checks_and_controls(events, controls=False)
    checks.to_csv(SIM_DATA / "checks.csv", index=False)
    print(checks.round(4).to_string(index=False))


EPSILON = 0.02


def grouped(events, belief):
    if belief:
        return entropy_groups(events, EPSILON)
    diff = events.visits_left - events.visits_right
    return events.assign(
        group=np.select([diff < 0, diff > 0], [VISITS[0], VISITS[2]], default=VISITS[1])
    )


def summarize(events):
    points, models = [], []
    for phase in PHASES:
        data = events[events.phase == phase]
        for belief, panel in enumerate(PANELS):
            p, m = curves(grouped(data, belief))
            if p.n.sum() != len(data) or p.hits.sum() != data.picked_left.sum():
                raise ValueError("Bin counts must reproduce all observed decisions")
            points.append(p.assign(phase=phase, panel=panel))
            models.append(m.assign(phase=phase, panel=panel))
    return pd.concat(points, ignore_index=True), pd.concat(models, ignore_index=True)


def middle_bin(points):
    """Pool directions for unequal visits or entropy, using the central bin only."""
    part = points[(points.bucket == 0) & ~points.group.isin(["equal", "similar"])].copy()
    part["target_hits"] = np.where(part.group.str.startswith("left"), part.hits, part.n - part.hits)
    rates = part.groupby(["panel", "monkey", "phase"], as_index=False)[["target_hits", "n"]].sum()
    return rates.assign(rate=rates.target_hits / rates.n)


def phases():
    folder = DATA / "phases"
    frame = pd.read_csv(folder / "events.csv", float_precision="round_trip", dtype={"session": str})
    points, models = summarize(frame)
    for name, table in (("points", points), ("middle_bin", middle_bin(points)), ("probit", models)):
        table.to_csv(folder / f"{name}.csv", index=False)


def terminal_choice(device):
    events, sources = collect_choices(device)
    if len(events) != 2 * (sources.trials * sources.draws).sum():
        raise ValueError("Expected two forks per simulation")
    points, fits = [], []
    for belief, panel in enumerate(PANELS):
        print(f"{panel}: {len(events):,} forks", flush=True)
        p, f = curves(grouped(events, belief))
        if len(p) != 30 or p.n.sum() != len(events) or p.hits.sum() != events.picked_left.sum():
            raise ValueError("Incomplete choice bins")
        points.append(p.assign(panel=panel))
        fits.append(f.assign(panel=panel))
    folder = DATA / "choice"
    folder.mkdir(exist_ok=True, parents=True)
    sources.to_csv(folder / "sources.csv", index=False)
    for name, simulated in (("points", points), ("probit", fits)):
        observed = pd.read_csv(DATA / "phases" / f"{name}.csv", float_precision="round_trip")
        observed = observed.loc[observed.phase == "Choice"].drop(columns="phase")
        table = pd.concat(
            [observed.assign(source="monkey"), pd.concat(simulated).assign(source="simulation")],
            ignore_index=True,
        )
        table.to_csv(folder / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    observed_gaze()
    simulated_gaze()
    phases()
    terminal_choice(args.device)


if __name__ == "__main__":
    main()
