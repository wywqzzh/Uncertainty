"""Rank competing paths by the fitted Choice probabilities at discovery."""

import numpy as np
import pandas as pd
import torch

from uncertainty.data.datasets import validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.models.belief import entropy, path_distribution
from uncertainty.paths import FITS
from uncertainty.task import make_geometry

from .replay import belief_batches

PATHS = make_geometry(1, layout="bhv").paths
NODES = np.arange(1, 15)


def top_two(pi, incumbent):
    """Return the two highest-ranked non-reference paths for the supplied scores."""
    others = np.flatnonzero(np.arange(len(PATHS)) != incumbent)
    ordered = others[np.argsort(-pi[others])]
    if np.isclose(pi[ordered[1]], pi[ordered[2]], rtol=1e-10, atol=0):
        raise ValueError("A tie at rank two leaves the competitor set ambiguous")
    return ordered[:2]


LABELS = ("Confirmation", "Alternative", "Shared", "Other")
PATH_LABELS = {tuple(path): f"P{i}" for i, path in enumerate(PATHS, 1)}


def node_masks(reference, alternatives):
    """Partition the 14 nodes identically for recorded and random gaze."""
    if len(set(alternatives)) != 2 or reference in alternatives:
        raise ValueError("Expected two distinct non-reference paths")
    current = np.isin(NODES, PATHS[reference])
    other = np.isin(NODES, PATHS[list(alternatives)])
    return np.array([current & ~other, other & ~current, current & other, ~(current | other)])


def random_gaze(reference, alternatives, *, stop_after_next, chose_target):
    """Exact category probabilities given the observed horizon and terminal choice."""
    c, a, shared, _ = node_masks(reference, alternatives).mean(axis=1)
    # A shared draw is resolved by choice at STOP, otherwise by one independent draw.
    if stop_after_next:
        return c + shared * chose_target, a
    return c + shared * c, a + shared * a


def classify(reference, alternatives, gaze, step):
    """Step is the one-based position of the threshold event before deduplication."""
    masks = node_masks(reference, alternatives)
    categories = np.array(LABELS)[masks.argmax(axis=0)]
    first = categories[gaze[step] - 1]
    further = None
    outcome = first
    if first == "Shared":
        further = categories[gaze[step + 1] - 1] if step + 1 < len(gaze) else "Stop"
        if further in ("Confirmation", "Alternative"):
            outcome = further
    return first, further, outcome


def with_choice(further, outcome, target, chosen):
    """Only consult the full path choice if exploration ended on the shared node."""
    if further == "Stop" and chosen == target:
        return "Confirmation"
    return outcome


VALUE_MIN = 12.5  # Fixed discovery threshold, independent of the plotting bins.


def completion_steps(gaze, lengths, paths):
    """First step by which all three path nodes have been fixated, in any order."""
    limit = gaze.shape[1] + 1
    first = np.full((len(gaze), 15), limit, dtype=int)
    i, t = np.nonzero(np.arange(gaze.shape[1]) < lengths[:, None])
    np.minimum.at(first, (i, gaze[i, t]), t + 1)
    return first[:, paths].max(axis=-1)


def first_high(task, step, complete, means):
    """Select the earliest qualifying step using only coverage and expected reward."""
    eligible = (complete[task] <= step[:, None]) & (means >= VALUE_MIN)
    candidates = np.flatnonzero(eligible.any(axis=1))
    # belief_batches returns the full history of each trial in chronological order.
    _, first = np.unique(task[candidates], return_index=True)
    rows = candidates[first]
    best = np.where(eligible[rows], means[rows], -np.inf).max(axis=1)
    tied = eligible[rows] & (np.abs(means[rows] - best[:, None]) <= 1e-10)
    if not (tied.sum(axis=1) == 1).all():
        raise ValueError("The first qualifying step must have a unique highest-value target")
    return rows, tied.argmax(axis=1)


def next_recorded(sequence, step, current, following):
    """Locate the start of the current run, keeping an immediately repeated response."""
    nodes = np.asarray(sequence)
    starts = np.flatnonzero(np.r_[True, np.diff(nodes) != 0])
    index = starts[step - 1]
    dedup_next = nodes[starts[step]] if step < len(starts) else np.nan
    if nodes[index] != current or not np.isclose(dedup_next, following, equal_nan=True):
        raise ValueError("Recorded sequence disagrees with the aligned validation event")
    return index + 1, nodes[index + 1] if index + 1 < len(nodes) else np.nan


@torch.inference_mode()
def collect():
    """Find targets before looking at the recorded response or the final choice."""
    blocks = []
    for job in jobs(15):
        if job.group == "no_mask":
            continue
        model, fit = load_job(job, root=FITS)
        data, _ = validation_inputs(fit, "cpu", subsets=("validation",))
        joint = fit["config"]["model"]["joint_contrast"]
        paths = model.path.path_nodes.numpy() + 1
        for k, name in enumerate(joint["datasets"]):
            part = data[name]["subsets"]["validation"]
            tr = part["trials"]
            complete = completion_steps(tr.fixations, tr.lengths, paths)
            for task, step, end, current, belief in belief_batches(
                tr.fixations[None], tr.lengths[None], tr.node_values, model, k
            ):
                pmf = path_distribution(belief, model.path)
                means = (pmf @ model.rewards).numpy()
                rows, targets = first_high(task, step, complete, means)
                if not len(rows):
                    continue
                i, t = task[rows], step[rows]
                keep = ~end[rows]
                following = np.full(len(rows), np.nan)
                following[keep] = tr.fixations[i[keep], t[keep]]
                # Entropy is reported only after selection. It never filters an event.
                path_h = entropy(pmf[rows, targets]).numpy()
                # Evaluate Choice at discovery, before any subsequent fixations.
                _, _, log_choice = model.readout(
                    belief[rows, None], current[rows], torch.as_tensor(t), k
                )
                blocks.append(
                    pd.DataFrame(
                        dict(
                            monkey=job.monkey.capitalize(),
                            condition=joint["contrasts"][k],
                            dataset=name,
                            session=np.asarray(part["sessions"])[i],
                            trial=tr.trial_ids[i],
                            step=t,
                            target=targets,
                            value=means[rows, targets],
                            entropy=path_h,
                            current=current.numpy()[rows],
                            following=following,
                            choice_probs=list(log_choice[:, 0].exp().numpy()),
                            node_belief=list(belief[rows].numpy()),
                        )
                    )
                )
    events = pd.concat(blocks, ignore_index=True)
    if events.duplicated(["dataset", "trial"]).any():
        raise ValueError("Only one event is allowed per trial")
    return events
