"""Figure 5a,b. Empirical stopping rates by viewed reward or current belief."""

import numpy as np
import torch

from paper.samples import load_single_draw
from uncertainty.data.datasets import validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FITS, ROOT

from .plot_mechanisms import LABELS
from .stop_mechanisms import BINS

SOURCES = ("Monkey", "Belief-guided")
REWARDS = LABELS["seen"]


def count_stops(gaze, lengths, values, paths, *, by_step=False):
    """Count stops and eligible post-fixation decisions per task and reward bin, across draws."""
    if gaze.shape[:2] != lengths.shape or np.any((lengths < 0) | (lengths > gaze.shape[2])):
        raise ValueError("Inconsistent sequence lengths")
    # Paths and gaze use one-based IDs. A zero reward is impossible for a completed path.
    scores = values[:, paths - 1].sum(axis=-1)
    seen = np.zeros((*lengths.shape, 15), dtype=bool)
    totals = np.zeros((lengths.shape[1], lengths.max(initial=0), len(REWARDS), 2), dtype=np.int64)
    for step in range(totals.shape[1]):
        draw, task = np.nonzero(lengths > step)
        node = gaze[draw, task, step]
        if np.any((node < 1) | (node > 14)):
            raise ValueError("Invalid fixation ID")
        seen[draw, task, node] = True
        full = seen[draw, task][:, paths].all(axis=-1)
        best = np.where(full, scores[task], 0).max(axis=-1)
        valid = best > 0
        key = (task[valid], step, np.digitize(best[valid], BINS["seen"]))
        ended = lengths[draw[valid], task[valid]] == step + 1
        np.add.at(totals[..., 0], key, ended)
        np.add.at(totals[..., 1], key, 1)
    return totals if by_step else totals.sum(axis=1)


def belief_batches(gaze, lengths, values, model, condition, batch_size=1024):
    """Yield valid post-fixation states with task index, one-based step, stop and current node."""
    if model.method != "expected":
        raise ValueError("Replay requires the deterministic expected update")
    if gaze.shape[:2] != lengths.shape or np.any((lengths < 0) | (lengths > gaze.shape[2])):
        raise ValueError("Inconsistent sequence lengths")
    # Group by length to reduce padding. The center updates belief but is not a decision here.
    flat = lengths.ravel()
    order = np.flatnonzero(flat)
    order = order[np.argsort(flat[order])]
    for start in range(0, len(order), batch_size):
        draw, task = np.divmod(order[start : start + batch_size], lengths.shape[1])
        end = lengths[draw, task]
        x = torch.as_tensor(gaze[draw, task, : end.max()], dtype=torch.long)
        prev = torch.nn.functional.pad(x, (1, 0))
        active = torch.arange(prev.shape[1])[None] <= torch.as_tensor(end)[:, None]
        prev.masked_fill_(~active, 0)
        if torch.any((x[active[:, 1:]] < 1) | (x[active[:, 1:]] > 14)):
            raise ValueError("Invalid fixation ID")
        truth = torch.as_tensor(values[task], dtype=torch.long) - 1
        states, _ = model.states(truth, prev, active, None, condition)
        row, step = np.nonzero(active[:, 1:].numpy())
        t = step + 1
        yield task[row], t, t == end[row], prev[row, t], states[row, t, 0]


@torch.inference_mode()
def count_belief_stops(gaze, lengths, values, model, condition, batch_size=1024, *, by_step=False):
    """Replay each sequence independently and use the best of all eight current path means."""
    shape = (lengths.shape[1], lengths.max(initial=0), len(LABELS["best"]), 2)
    totals = np.zeros(shape, dtype=np.int64)
    for task, t, ended, _, belief in belief_batches(
        gaze, lengths, values, model, condition, batch_size
    ):
        mu = (belief * model.belief.value_levels).sum(-1)
        best = mu[:, model.path.path_nodes].sum(-1).amax(-1).numpy()
        key = (task, t - 1, np.digitize(best, BINS["best"]))
        np.add.at(totals[..., 0], key, ended)
        np.add.at(totals[..., 1], key, 1)
    np.testing.assert_array_equal(totals[..., 1].sum((1, 2)), lengths.sum(0))
    np.testing.assert_array_equal(totals[..., 0].sum((1, 2)), (lengths > 0).sum(0))
    return totals if by_step else totals.sum(axis=1)


def rates(counts):
    hits, total = counts[..., 0], counts[..., 1]
    return np.divide(hits, total, out=np.full(hits.shape, np.nan), where=total > 0)


def paired_sequences(*, mask_only=False):
    """Open one validated, paired simulation at a time."""
    for job in jobs(15):
        if mask_only and job.group == "no_mask":
            continue
        model, fit = load_job(job, root=FITS)
        data, _ = validation_inputs(fit, "cpu")
        joint = fit["config"]["model"]["joint_contrast"]
        for k, (name, contrast) in enumerate(
            zip(joint["datasets"], joint["contrasts"], strict=True)
        ):
            val = data[name]["subsets"]["validation"]
            tr = val["trials"]
            paths = data[name]["geometry"].paths

            sim = load_single_draw(ROOT / "data/simulation/belief_search" / f"{name}.npz")
            if (
                sim["split"] != "validation"
                or sim["dataset"] != name
                or sim["model"] != "belief_search"
                or sim["truncated"].any()
                or sim["state_sha256"] != fit["state_sha256"]
                or sim["input_sha256"] != fit["input_sha256"][name]["validation"]
            ):
                raise ValueError(f"Unmatched or censored simulation for {name}")
            np.testing.assert_array_equal(sim["trial_ids"], tr.trial_ids)
            np.testing.assert_array_equal(sim["node_values"], tr.node_values)
            np.testing.assert_array_equal(sim["paths"], paths)
            yield job.monkey.capitalize(), contrast, name, val, paths, model, k, sim


def paired_counts(*, belief=False, mask_only=False, by_step=False):
    """Yield per-task counts before any pooling, keeping paired sessions and model draws together."""
    for monkey, contrast, name, val, paths, model, k, sim in paired_sequences(mask_only=mask_only):
        tr = val["trials"]

        def count(gaze, lengths):
            if belief:
                return count_belief_stops(gaze, lengths, tr.node_values, model, k, by_step=by_step)
            return count_stops(gaze, lengths, tr.node_values, paths, by_step=by_step)

        actual = count(tr.fixations[None], tr.lengths[None])
        draws, sim_seed = int(sim["repeats"]), int(sim["seed"])
        simulated = count(sim["fixations"], sim["lengths"])
        print(name, "checked", flush=True)
        if by_step:
            # Align exact fixation numbers. A missing step contributes no decisions or stops.
            steps = max(actual.shape[1], simulated.shape[1])
            counts = np.zeros((len(actual), 2, steps, *actual.shape[2:]), dtype=np.int64)
            counts[:, 0, : actual.shape[1]] = actual
            counts[:, 1, : simulated.shape[1]] = simulated
        else:
            counts = np.stack([actual, simulated], axis=1)
        yield (
            monkey,
            contrast,
            name,
            val["sessions"],
            counts,
            draws,
            sim_seed,
        )
