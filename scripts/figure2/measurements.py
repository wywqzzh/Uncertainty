"""Model illustration and previously evaluated test scores for Figure 2."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from scripts.shared.samples import CONDITIONS, prediction_table
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import validation_path
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FITS, ROOT

TABLES = ROOT / "data" / "paper" / "figure2"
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
    return dict(
        nodes=nodes,
        decisions=decisions,
        gaze=gaze.numpy(),
        belief=belief.numpy(),
        chosen=trials.chosen_paths[index],
        certainty=1 - h.numpy(),
        fixation=fixation,
        stop=stop[:, 1],
        choice=choice,
    )


def collect():
    """Use frozen test scores for panel d and keep the illustration trial unchanged."""
    performance = prediction_table(TABLES / "d_test.csv")
    curves = []
    example = None
    for job in jobs(15):
        model, record = load_job(job, root=FITS)
        data, _ = validation_inputs(record, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        condition_names = record["config"]["model"]["joint_contrast"]["datasets"]
        for i, name in enumerate(condition_names):
            rows = performance.loc[performance.dataset == name]
            if (len(rows) != 6 or not rows.state_sha256.eq(record["state_sha256"]).all()
                    or not rows.belief_epoch.eq(record["best_epoch"]).all()):
                raise ValueError(f"Stale test scores for {name}")
            meta = dict(
                monkey=job.monkey.capitalize(),
                condition=CONDITIONS[names.index(name)],
                dataset=name,
                belief_epoch=record["best_epoch"],
            )
            gamma = model.belief.gamma[i].item()
            # Correct-category probability is the diagonal of Q, not its mixing weight.
            r = np.linspace(0, 1, 301)
            curves.append(
                pd.DataFrame(
                    dict(
                        **meta,
                        gamma=gamma,
                        relative_distance=r,
                        p_correct=(1 + 5 * (1 - r) ** gamma) / 6,
                    )
                )
            )
            geometry = data[name]["geometry"]
            dist = geometry.distances[:, 1:] / geometry.distances.max()
            kernel = model.belief.observation_kernels(i)
            np.testing.assert_allclose(
                kernel[..., 0, 0].detach().numpy(), (1 + 5 * (1 - dist) ** gamma) / 6, atol=1e-12
            )
            if name == EXAMPLE:
                cache = joblib.load(validation_path(job.path(FITS).parent, name))
                example = replay(model, i, data[name]["subsets"]["validation"]["trials"], cache, TRIAL)
                example["geometry"] = geometry
    if example is None or len(curves) != performance.dataset.nunique():
        raise ValueError("Incomplete data for Figure 2")
    return example, pd.concat(curves, ignore_index=True), performance


def save_tables(example, curves, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("b_observation", curves),
        ("c_node_beliefs", example["nodes"]),
        ("c_trial_decisions", example["decisions"]),
    ):
        table.to_csv(folder / f"{name}.csv", index=False, float_format="%.12g")
