"""Figure 4e–f. Fit the same binary softmax to observed and simulated behavior."""

import joblib
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from scripts.figure3.behavior import simulation
from scripts.figure4.clustered import fit_clustered
from scripts.figure4.phase_comparison import PHASES, trial_events
from scripts.figure4.phase_regression import contrast, draw, leaf_gap
from scripts.figure4.search import TABLES
from scripts.shared.samples import all_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FITS

FEATURES = ["gap", "less_visited", "downstream"]
NAMES = {"Monkey": "e_behavior", "Simulation": "f_simulation"}


def events(gaze, lengths, paths, rewards, sessions):
    """Count sibling visits up to each decision using only this trajectory."""
    for i, length in enumerate(lengths):
        prefix = gaze[i, :length].tolist()
        for ev in trial_events(prefix, paths[i], rewards[i]):
            yield dict(
                session=sessions[i],
                phase=ev["phase"],
                parent=ev["parent"],
                picked_left=ev["picked_left"],
                gap=ev["gap"],
                less_visited=ev["visits_right"] - ev["visits_left"],
                downstream=leaf_gap(rewards[i], ev["left"], ev["right"]),
            )


def collect(*, observed_only=False):
    blocks = []
    for job in jobs(15):
        if job.group == "no_mask":
            continue
        fit = joblib.load(job.path(FITS))
        for name, part in all_inputs(fit).items():
            sample = part["subsets"]["all"]
            tr, paths = sample["trials"], part["geometry"].paths
            trajectories = [("Monkey", tr.fixations, tr.lengths, tr.chosen_paths)]
            if not observed_only:
                gaze, lengths, choices = simulation(
                    "belief_search", fit, name, tr, paths
                )
                trajectories.append(
                    ("Simulation", gaze[0], lengths[0], paths[choices[0]])
                )
            for source, fix, n, chosen in trajectories:
                frame = pd.DataFrame(
                    events(fix, n, chosen, tr.node_values, sample["sessions"])
                )
                if frame.phase.eq("Choice").sum() != 2 * tr.trial_count:
                    raise ValueError(f"Missing choice forks for {source} in {name}")
                blocks.append(
                    frame.assign(
                        source=source,
                        dataset=name,
                        monkey=job.monkey.capitalize(),
                        fit=job.group,
                    )
                )
    return pd.concat(blocks, ignore_index=True)


def observed_scale(data):
    """Use the same monkey's pooled Mask behavior, across both phases and all contrasts."""
    observed = data.loc[data.source == "Monkey", FEATURES]
    return observed.mean(), observed.std(ddof=0)


def design_matrix(frame, mean, sd):
    """Allow every slope and fork-by-condition intercept to change at choice."""
    z = (frame[FEATURES] - mean) / sd
    intercepts = pd.get_dummies(
        frame.dataset + "_" + frame.parent.astype(str), dtype=float
    )
    base = pd.concat([z, intercepts], axis=1)
    change = base.mul(frame.phase.eq("Choice"), axis=0).add_prefix("change_")
    design = pd.concat([base, change], axis=1)
    return design


def fit_stages(frame, mean, sd):
    design = design_matrix(frame, mean, sd)
    return fit_clustered(sm.Logit(frame.picked_left, design), design, frame.session)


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
    data = collect()
    counts = data.groupby(["source", "monkey", "dataset", "phase"]).picked_left.agg(
        n="size", hits="sum"
    )
    table = coefficients(data)
    folder = TABLES / "softmax"
    folder.mkdir(parents=True, exist_ok=True)
    counts.to_csv(folder / "counts.csv")
    table.to_csv(folder / "coefficients.csv", index=False)


def render(tables, output):
    table = pd.read_csv(tables / "softmax/coefficients.csv")
    for panels in (tuple(NAMES), *((name,) for name in NAMES)):
        draw(table, panels, output=output, names=NAMES)


if __name__ == "__main__":
    compute()
