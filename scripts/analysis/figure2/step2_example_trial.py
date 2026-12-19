"""Replay the validation example for Figure 2a,c."""

import joblib
import numpy as np
import pandas as pd
import torch

from scripts.paper import PAPER_DATA
from uncertainty.data.datasets import validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.paths import FITS, validation_path

TABLES = PAPER_DATA / "figure2"
EXAMPLE = "Xixi_mask_bhv-c0.25_dedup"
TRIAL = 2680


@torch.no_grad()
def replay(model, condition, trials, cache, uid):
    """Read out both conditional policies at each state of one observed sequence."""
    (index,) = np.flatnonzero(trials.trial_ids == uid)
    n = int(trials.lengths[index])
    gaze = torch.tensor([0, *trials.fixations[index, :n]], dtype=torch.long)
    values = torch.tensor(trials.node_values[index], dtype=torch.long) - 1
    t = torch.arange(n + 1)
    states, _ = model.states(
        values[None], gaze[None], torch.ones_like(gaze[None], dtype=torch.bool), None, condition
    )
    fx, stop, choice = model.readout(states[0], gaze, t, condition)
    belief = states[0, :, 0]
    mean, h = model.belief.statistics(belief)
    fixation, stop, choice = [x[:, 0].exp().numpy() for x in (fx, stop, choice)]
    np.testing.assert_allclose(
        fixation[:-1], np.exp(cache["fixation_log_probabilities"][index, :n]), atol=1e-10
    )
    np.testing.assert_allclose(
        stop, np.exp(cache["stop_log_probabilities"][index, : n + 1]), atol=1e-10
    )
    np.testing.assert_allclose(
        choice[-1], np.exp(cache["choice_log_probabilities"][index]), atol=1e-10
    )
    np.testing.assert_allclose(belief.sum(-1).numpy(), 1, atol=1e-12)

    # All node IDs are one-based. Centre 0 is not a reward-bearing node.
    nodes = pd.DataFrame(
        {
            "dataset": EXAMPLE,
            "trial_uid": uid,
            "step": np.repeat(t.numpy(), 14),
            "gaze": np.repeat(gaze.numpy(), 14),
            "node": np.tile(np.arange(1, 15), n + 1),
            "reward": np.tile(values.numpy() + 1, n + 1),
            "mean": mean.numpy().ravel(),
            "certainty": (1 - h.numpy()).ravel(),
            **{
                f"p_reward_{j+1}": p.ravel()
                for j, p in enumerate(belief.numpy().transpose(2, 0, 1))
            },
        }
    )
    decisions = pd.DataFrame(
        {
            "dataset": EXAMPLE,
            "trial_uid": uid,
            "chosen_path": "-".join(map(str, trials.chosen_paths[index])),
            "step": t.numpy(),
            "gaze": gaze.numpy(),
            "p_stop": stop[:, 1],
            **{f"p_node_{j+1}_if_continue": p for j, p in enumerate(fixation.T)},
            **{f"p_path_{j+1}_if_stop": p for j, p in enumerate(choice.T)},
        }
    )
    return nodes, decisions


def main():
    torch.set_num_threads(1)
    from uncertainty.data.datasets import contrast_group

    (job,) = (j for j in jobs(15) if EXAMPLE in contrast_group(j.monkey, j.group))
    model, record = load_job(job, root=FITS)
    data, _ = validation_inputs(record, "cpu")
    k = record["config"]["model"]["joint_contrast"]["datasets"].index(EXAMPLE)
    cache = joblib.load(validation_path(job.path(FITS).parent, EXAMPLE))
    trials = data[EXAMPLE]["subsets"]["validation"]["trials"]
    nodes, decisions = replay(model, k, trials, cache, TRIAL)
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, table in (("c_node_beliefs", nodes), ("c_trial_decisions", decisions)):
        table.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
