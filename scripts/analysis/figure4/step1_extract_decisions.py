"""图 4 提取真实与模拟的分叉事件，按相同的方向和时间定义计算回归特征。"""

import joblib
import numpy as np
import pandas as pd
import torch

from scripts.analysis.figure4 import TABLES as DATA
from scripts.analysis.shared.samples import all_inputs, simulation
from scripts.paper import CONDITIONS
from uncertainty.data.datasets import SUBJECTS, group_datasets
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.models.belief import node_value
from uncertainty.paths import FITS
from uncertainty.task import make_geometry

from .regression import leaf_gap


GEOMETRY = make_geometry(1, layout="bhv")
TOL = 1e-10


def fork_orientation():
    """Local left is counterclockwise from the incoming tree edge, independent of gaze."""
    xy = GEOMETRY.coordinates
    directions = {}
    for parent in range(1, 7):
        incoming = xy[parent] - xy[(parent - 1) // 2]
        low = 2 * parent + 1
        cross = (xy[[low, low + 1]] - xy[parent]) @ [-incoming[1], incoming[0]]
        if cross[0] * cross[1] >= 0:
            raise ValueError("Children must straddle the incoming tree edge")
        directions[parent] = (low, low + 1) if cross[0] > 0 else (low + 1, low)
    return directions


FORKS = fork_orientation()


def decisions(sequence, values):
    """Index local left/right consistently for reward, history, and observed next gaze."""
    seen = set()
    previous = 0
    for step, (parent, dest) in enumerate(zip(sequence, sequence[1:]), 1):
        if step > 1 and sequence[step - 2] != parent:
            previous = sequence[step - 2]
        seen.add(parent)
        if parent not in FORKS or dest not in FORKS[parent]:
            continue
        left, right = FORKS[parent]
        if (left in seen) == (right in seen):
            status = "both_seen" if left in seen else "both_new"
        else:
            status = "left_new" if left not in seen else "right_new"
        yield dict(
            step=step,
            parent=parent,
            level=2 if parent <= 2 else 3,
            gap=int(values[left - 1]) - int(values[right - 1]),
            status=status,
            group=status if status in ("left_new", "right_new") else "same",
            picked_left=int(dest == left),
            previous=previous,
            immediate=previous in (left, right),
        )


def trajectory_events(gaze, lengths, values):
    """Keep each trajectory's visit history separate, ignoring all padded entries."""
    return pd.DataFrame.from_records(
        dict(draw=draw, trial=i, **event)
        for draw, row in enumerate(lengths)
        for i, n in enumerate(row)
        for event in decisions(gaze[draw, i, :n], values[i])
    )


@torch.no_grad()
def replay_siblings(model, condition, gaze, values, events, batch=4096):
    """仅回放到父节点，按子节点编号从小到大计算均值差和熵差。"""
    events = events.copy()
    # 同一轨迹只回放到最后一个合格分叉，各事件再取对应时刻的信念。
    width = gaze.shape[1]
    ids = events.draw.to_numpy() * width + events.trial.to_numpy()
    keys, inverse = np.unique(ids, return_inverse=True)
    end = np.zeros(len(keys), dtype=int)
    t = events.step.to_numpy()
    np.maximum.at(end, inverse, t)
    order = np.argsort(end)
    sequence = np.argsort(order)[inverse]
    rows = np.argsort(sequence)
    cuts = np.searchsorted(sequence[rows], np.arange(batch, len(keys), batch))
    mu = np.zeros(len(events))
    dh = np.zeros(len(events))
    a = 2 * events.parent.to_numpy()  # 较小编号子节点的零基索引
    for k, row in enumerate(np.split(rows, cuts)):
        if not len(row):
            continue
        sel = order[k * batch : (k + 1) * batch]
        draw, task = np.divmod(keys[sel], width)
        length = end[sel]
        x = torch.as_tensor(gaze[draw, task, : length.max()], dtype=torch.long)
        previous = torch.nn.functional.pad(x, (1, 0))
        active = torch.arange(previous.shape[1])[None, :] <= torch.as_tensor(length)[:, None]
        previous[~active] = 0
        truth = torch.as_tensor(values[task], dtype=torch.long) - 1
        b = model.states(truth, previous, active, None, condition)[0]
        # 状态 0 对应中心，状态 t 已包含当前父节点的观测。
        pair = a[row, None] + [0, 1]
        probs = b[(sequence[row] - k * batch)[:, None], t[row, None], 0, pair]
        mean, h = model.belief.statistics(probs)
        mu[row] = node_value(mean[:, 0]).numpy() - node_value(mean[:, 1]).numpy()
        dh[row] = (h[:, 0] - h[:, 1]).numpy()
    events["delta_mu"] = mu
    events["delta_h"] = np.where(abs(dh) < TOL, 0.0, dh)
    # 保留事件表中的来向距离差，不作为正文回归的预测变量。
    distances = GEOMETRY.distances
    events["delta_dist"] = distances[events.previous, a + 1] - distances[events.previous, a + 2]
    return events


def gaze_events(*, simulated=False):
    rows, sources = [], []
    for subject in ("xixi", "yaya"):
        names = group_datasets(SUBJECTS[subject])
        for job in jobs(15, subject):
            if simulated and job.group == "no_mask":
                continue
            model, fit = load_job(job, root=FITS)
            data = all_inputs(fit)
            for k, name in enumerate(fit["config"]["model"]["joint_contrast"]["datasets"]):
                dataset = data[name]
                val = dataset["subsets"]["all"]
                tr = val["trials"]
                info = dict(monkey=subject.capitalize(), condition=CONDITIONS[names.index(name)])
                if simulated:
                    print(f"Reading closed-loop trajectories for {name}", flush=True)
                    gaze, lengths, _ = simulation(
                        "belief_search", fit, name, tr, dataset["geometry"].paths
                    )
                    if len(gaze) != 1:
                        raise ValueError("Expected one simulation draw per task")
                    info["draws"] = len(gaze)
                else:
                    gaze, lengths = tr.fixations[None], tr.lengths[None]
                sources.append(
                    dict(
                        **info,
                        dataset=name,
                        split="all",
                        trials=len(tr.lengths),
                        state_sha256=fit["state_sha256"],
                        fingerprint=dataset["fingerprint"],
                    )
                )
                frame = trajectory_events(gaze, lengths, tr.node_values)
                frame["session"] = np.asarray(val["sessions"])[frame.trial]
                frame["trial_id"] = tr.trial_ids[frame.trial]
                for key, value in info.items():
                    frame[key] = value
                if info["condition"] != "No mask":
                    frame = replay_siblings(model, k, gaze, tr.node_values, frame)
                    # Replay returns lower-ID minus higher-ID, with means normalized by 2.5.
                    sign = frame.parent.map({p: 1 if l < r else -1 for p, (l, r) in FORKS.items()})
                    frame["delta_mu"] *= 2.5 * sign
                    frame["delta_h"] *= sign
                rows.append(frame)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(sources)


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


def phase_events():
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


def regression_events():
    blocks = []
    for job in jobs(15):
        if job.group == "no_mask":
            continue
        fit = joblib.load(job.path(FITS))
        for name, part in all_inputs(fit).items():
            sample = part["subsets"]["all"]
            tr, paths = sample["trials"], part["geometry"].paths
            trajectories = [("Monkey", tr.fixations, tr.lengths, tr.chosen_paths)]
            gaze, lengths, choices = simulation("belief_search", fit, name, tr, paths)
            trajectories.append(("Simulation", gaze[0], lengths[0], paths[choices[0]]))
            for source, fix, n, chosen in trajectories:
                frame = pd.DataFrame(events(fix, n, chosen, tr.node_values, sample["sessions"]))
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


def main():
    torch.set_num_threads(1)
    for folder in ("phases", "simulation", "softmax"):
        (DATA / folder).mkdir(parents=True, exist_ok=True)
    phases, sources = phase_events()
    phases.to_csv(DATA / "phases/events.csv", index=False)
    sources.to_csv(DATA / "phases/sources.csv", index=False)
    for simulated, folder in ((False, DATA), (True, DATA / "simulation")):
        frame, sources = gaze_events(simulated=simulated)
        frame.to_pickle(folder / "gaze_events.pkl.gz")
        sources.to_csv(folder / "sources.csv", index=False)
    data = regression_events()
    data.to_pickle(DATA / "softmax/events.pkl.gz")
    counts = data.groupby(["source", "monkey", "dataset", "phase"]).picked_left.agg(
        n="size", hits="sum"
    )
    counts.to_csv(DATA / "softmax/counts.csv")


if __name__ == "__main__":
    main()
