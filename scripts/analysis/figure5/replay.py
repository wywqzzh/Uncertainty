"""Figure 5. Replay observed and simulated fixation prefixes with the frozen model."""

import numpy as np
import torch

from scripts.analysis.shared.samples import load_single_draw
from uncertainty.data.datasets import validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.paths import FITS, ROOT

SOURCES = ("Monkey", "Belief-guided")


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


def paired_sequences():
    """Open one validated, paired simulation at a time."""
    for job in jobs(15):
        if job.group == "no_mask":
            continue
        model, fit = load_job(job, root=FITS)
        data, _ = validation_inputs(fit, "cpu", subsets=("validation",))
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
