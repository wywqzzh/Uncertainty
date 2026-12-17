"""Select one fully viewed high-value path per Mask validation trial for Figure 5e,f."""

import numpy as np
import pandas as pd
import torch

from uncertainty.belief.statistics import entropy
from uncertainty.data.datasets import validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FITS

from .panel_a import belief_batches
from .stop_mechanisms import BINS

VALUE_MIN = BINS["best"][-1]  # Lower bound of the highest expected-reward bin in 5b.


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
                pmf = model.path.reward_distributions(belief)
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
