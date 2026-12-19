"""Summarize final path choices in the archived closed-loop Mask simulations."""

import argparse

import numpy as np
import pandas as pd
import torch

from scripts.figure4.phase_comparison import DATA as PHASE_DATA
from scripts.figure4.phase_comparison import PANELS, grouped
from scripts.figure4.sibling_choice import DATA, FORKS, curves
from scripts.figure4.uncertainty import TOL
from scripts.shared.samples import SIMULATIONS, load_single_draw
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.paths import FITS

PAIRS = np.array([(0, 0)] + [FORKS[p] for p in range(1, 7)])


def fork_events(gaze, lengths, chosen, values, means, entropy):
    """Two local decisions per chosen path, both at the terminal belief state."""
    left, right = np.moveaxis(PAIRS[chosen[:, :2]], -1, 0)
    dest = chosen[:, 1:]
    if not np.all((dest == left) | (dest == right)):
        raise ValueError("Invalid child in chosen path")
    valid = np.arange(gaze.shape[1]) < lengths[:, None]
    row = np.arange(len(gaze))[:, None]

    def visits(nodes):
        return ((gaze[:, None, :] == nodes[:, :, None]) & valid[:, None, :]).sum(-1).ravel()

    def gap(a):
        return (a[row, left - 1] - a[row, right - 1]).ravel()

    dh = gap(entropy)
    return pd.DataFrame(
        dict(
            picked_left=(dest == left).ravel().astype(int),
            gap=gap(values).astype(int),
            visits_left=visits(left),
            visits_right=visits(right),
            delta_mu=gap(means),
            delta_h=np.where(abs(dh) < TOL, 0.0, dh),
        )
    )


@torch.inference_mode()
def replay(model, k, sim, sessions, device, batch_size=8192):
    """Replay only the simulation's own fixations, including the initial center update."""
    lengths = sim["lengths"].ravel()
    gaze = sim["fixations"].reshape(len(lengths), -1)
    values, paths, choice = sim["node_values"], sim["paths"], sim["choice"].ravel()
    if sim["truncated"].any() or not np.all((0 <= choice) & (choice < len(paths))):
        raise ValueError("Expected complete simulated choices")
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(order), batch_size):
        ix = order[start : start + batch_size]
        trial = ix % len(values)
        n = lengths[ix]
        history = gaze[ix, : n.max()]
        t = torch.as_tensor(n, device=device)
        states = model.belief(
            torch.as_tensor(values[trial], dtype=torch.long, device=device) - 1,
            torch.as_tensor(history, dtype=torch.long, device=device),
            t,
            k,
        )
        means, entropy = model.belief.statistics(states[torch.arange(len(ix), device=device), t])
        events = fork_events(
            history, n, paths[choice[ix]], values[trial], means.cpu().numpy(), entropy.cpu().numpy()
        )
        events["session"] = sessions[trial].repeat(2)
        yield events


def collect(device):
    sources = pd.read_csv(PHASE_DATA / "sources.csv").set_index("dataset")
    keys = pd.read_csv(
        PHASE_DATA / "events.csv", usecols=["dataset", "trial", "trial_id", "session", "phase"]
    )
    keys = keys[keys.phase == "Choice"].drop_duplicates().sort_values("trial")
    frames, used = [], []
    for job in jobs(15):
        if job.group == "no_mask":
            continue
        model, fit = load_job(job, device=device, root=FITS)
        for k, name in enumerate(fit["config"]["model"]["joint_contrast"]["datasets"]):
            src = sources.loc[name]
            trials = keys[keys.dataset == name]
            print(f"Replaying {name}", flush=True)
            sim = load_single_draw(SIMULATIONS / f"{name}.npz")
            if not (
                sim["model"] == "belief_search"
                and sim["split"] == src.split == "all"
                and sim["dataset"] == name
                and src.monkey == job.monkey.capitalize()
                and sim["state_sha256"] == fit["state_sha256"] == src.state_sha256
                and sim["input_sha256"] == src.fingerprint
                and sim["repeats"] == 1
                and sim["lengths"].shape == (1, src.trials)
                and np.array_equal(trials.trial, np.arange(src.trials))
                and np.array_equal(trials.trial_id, sim["trial_ids"])
            ):
                raise ValueError(f"Unmatched simulation for {name}")
            frame = pd.concat(
                replay(model, k, sim, trials.session.to_numpy(), device), ignore_index=True
            )
            frame["monkey"] = src.monkey
            frames.append(frame)
            used.append(name)
    if len(used) != 8 or sorted(used) != sorted(sources.index):
        raise ValueError("Expected four Mask datasets per monkey")
    return pd.concat(frames, ignore_index=True), sources.reset_index().assign(draws=1)


def compute(device):
    events, sources = collect(device)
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
        observed = pd.read_csv(PHASE_DATA / f"{name}.csv", float_precision="round_trip")
        observed = observed.loc[observed.phase == "Choice"].drop(columns="phase")
        table = pd.concat(
            [observed.assign(source="monkey"), pd.concat(simulated).assign(source="simulation")],
            ignore_index=True,
        )
        table.to_csv(folder / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    compute(parser.parse_args().device)
