"""Paired exploration and choice events for Figure 4 and the middle-bin summary."""

import numpy as np
import pandas as pd
import torch

from scripts.figure4.sibling_choice import FORKS, curves, decisions, entropy_groups
from scripts.figure4.uncertainty import TOL
from scripts.shared.samples import all_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.paths import FITS, ROOT

DATA = ROOT / "data/paper/figure4/phases"
PHASES = ("Exploration", "Choice")
SUBJECTS = ("Xixi", "Yaya")
EPSILON = 0.02
PANELS = ("a_visit_history", "b_belief_entropy")
VISITS = ("left_less", "equal", "right_less")


def trial_events(gaze, choice, rewards):
    """Include the parent observation for gaze and all fixations for final choice."""

    def event(phase, parent, step, dest):
        left, right = FORKS[parent]
        if dest not in (left, right):
            raise ValueError("Choice must follow the task tree")
        prefix = gaze[:step]
        return dict(
            phase=phase,
            parent=parent,
            step=step,
            level=2 if parent <= 2 else 3,
            left=left,
            right=right,
            picked_left=int(dest == left),
            gap=int(rewards[left - 1]) - int(rewards[right - 1]),
            visits_left=prefix.count(left),
            visits_right=prefix.count(right),
        )

    for move in decisions(gaze, rewards):
        t = move["step"]
        yield event("Exploration", move["parent"], t, gaze[t])
    for parent, dest in zip(choice, choice[1:]):
        yield event("Choice", int(parent), len(gaze), dest)


@torch.no_grad()
def belief_differences(model, k, trials, events):
    """Select both sibling beliefs after the observed prefix, in local left/right order."""
    states = model.belief(
        torch.tensor(trials.node_values, dtype=torch.long) - 1,
        torch.tensor(trials.fixations, dtype=torch.long),
        torch.tensor(trials.lengths, dtype=torch.long),
        k,
    )
    trial = events.trial.to_numpy()[:, None]
    step = events.step.to_numpy()[:, None]
    nodes = events[["left", "right"]].to_numpy() - 1
    means, entropy = model.belief.statistics(states[trial, step, nodes])
    delta_h = (entropy[:, 0] - entropy[:, 1]).numpy()
    return events.assign(
        delta_mu=(means[:, 0] - means[:, 1]).numpy(),
        delta_h=np.where(abs(delta_h) < TOL, 0.0, delta_h),
    )


def collect():
    observations, sources = [], []
    for job in jobs(15):
        if job.group == "no_mask":
            continue
        model, fit = load_job(job, root=FITS)
        inputs = all_inputs(fit)
        for k, dataset in enumerate(fit["config"]["model"]["joint_contrast"]["datasets"]):
            val = inputs[dataset]["subsets"]["all"]
            tr = val["trials"]
            records = []
            for i, length in enumerate(tr.lengths):
                gaze = tr.fixations[i, :length].tolist()
                for ev in trial_events(gaze, tr.chosen_paths[i], tr.node_values[i]):
                    records.append(
                        dict(**ev, trial=i, trial_id=tr.trial_ids[i], session=val["sessions"][i])
                    )
            frame = belief_differences(model, k, tr, pd.DataFrame(records))
            frame["monkey"] = job.monkey.capitalize()
            frame["dataset"] = dataset
            observations.append(frame)
            sources.append(
                dict(
                    monkey=job.monkey.capitalize(),
                    dataset=dataset,
                    split="all",
                    trials=len(tr.lengths),
                    state_sha256=fit["state_sha256"],
                    fingerprint=inputs[dataset]["fingerprint"],
                )
            )
    if len(sources) != 8:
        raise ValueError("Expected four masked conditions per monkey")
    return pd.concat(observations, ignore_index=True), pd.DataFrame(sources)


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


def compute():
    data, sources = collect()
    points, models = summarize(data)
    DATA.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("sources", sources),
        ("events", data),
        ("points", points),
        ("middle_bin", middle_bin(points)),
        ("probit", models),
    ]:
        table.to_csv(DATA / f"{name}.csv", index=False)


if __name__ == "__main__":
    compute()
