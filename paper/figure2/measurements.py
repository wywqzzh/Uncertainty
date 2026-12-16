"""Read-only reconstruction of the Figure 2 example and validation metrics."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from paper.stop_auc import auc_rows
from uncertainty.data.datasets import CONTRASTS, SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import validation_path
from uncertainty.experiments.replay import load_job
from uncertainty.models.tree_search import N_ALTERNATIVES, build_choices, history_logp
from uncertainty.paths import FITS, ROOT
from uncertainty.training.tree import sequences

TABLES = ROOT / "data" / "paper" / "figure2"
EXAMPLE = "Xixi_mask_bhv-c0.25_dedup"
TRIAL = 2680
CONDITIONS = ("No mask", *CONTRASTS)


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


def event_counts(trials, cache, state=None, *, policy="belief_search", include_stop=True):
    """Rank the observed next node among 13 legal targets and the actual choice among 8 paths."""
    np.testing.assert_array_equal(trials.trial_ids, cache["trial_ids"])
    np.testing.assert_array_equal(trials.lengths, cache["lengths"])
    n = trials.trial_count
    events = build_choices(sequences(trials))
    rows = cache["fixation_log_probabilities"][events.trial, events.step - 1]
    main = np.take_along_axis(rows, events.targets - 1, axis=1)
    policies = {policy: main}
    if state is not None:
        policies["tree"] = history_logp(events, state["baseline"], state["history"])
    transitions = np.maximum(trials.lengths - 1, 0)
    counts = {}
    for model, scores in policies.items():
        ranked = np.argsort(-scores, axis=1, kind="stable")
        for k in (1, 2):
            hit = (ranked[:, :k] == events.choice[:, None]).any(1)
            counts[f"{model}_transition_top{k}"] = (
                np.bincount(events.trial[hit], minlength=n),
                transitions,
            )

    ones = np.ones(n, dtype=int)
    if include_stop:
        stop = cache["stop_log_probabilities"].argmax(-1)
        before = np.arange(stop.shape[1]) < trials.lengths[:, None]
        continued = ((stop == 0) & before).sum(1)
        stopped = stop[np.arange(n), trials.lengths] == 1
        counts[f"{policy}_continue_top1"] = continued, trials.lengths
        counts[f"{policy}_terminal_stop_top1"] = stopped, ones
        counts[f"{policy}_stop_top1"] = continued + stopped, trials.lengths + 1
    ranked = np.argsort(-cache["choice_log_probabilities"], axis=1, kind="stable")
    for k in (1, 2):
        hit = (ranked[:, :k] == cache["choice"][:, None]).any(1)
        counts[f"{policy}_choice_top{k}"] = hit, ones
    return counts


def intervals(hits, totals, sessions, seed=1234, repeats=10_000):
    """Resample days in pairs across metrics, or trials for the single-day Xixi reference."""
    labels, ids = np.unique(sessions, return_inverse=True)
    unit = "session"
    if len(labels) == 1:
        unit = "trial"
        ids = np.arange(len(hits))
    weights = np.zeros((ids.max() + 1, 2, hits.shape[1]), dtype=np.int64)
    np.add.at(weights, ids, np.stack([hits, totals], axis=1))
    rng = np.random.default_rng(seed)
    rates = np.empty((repeats, hits.shape[1]))
    for start in range(0, repeats, 250):
        batch = rates[start : start + 250]
        draw = rng.integers(len(weights), size=(len(batch), len(weights)))
        sums = weights[draw].sum(1)
        batch[:] = sums[:, 0] / sums[:, 1]
    return unit, np.quantile(rates, (0.025, 0.975), axis=0)


def collect():
    """Use the six frozen model-15 fits. Validate every plotted accuracy against the formal CSV."""
    reference = pd.read_csv(FITS / "validation.csv").set_index("dataset")
    performance, curves = [], []
    example = None
    for job in jobs(15):
        model, record = load_job(job, root=FITS)
        data, _ = validation_inputs(record, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        condition_names = record["config"]["model"]["joint_contrast"]["datasets"]
        for i, name in enumerate(condition_names):
            val = data[name]["subsets"]["validation"]
            cache = joblib.load(validation_path(job.path(FITS).parent, name))
            counts = event_counts(val["trials"], cache, include_stop=False)
            # A uniform ranking puts the observed target in the first k with probability k/n.
            alternatives = {
                "transition": N_ALTERNATIVES,
                "choice": cache["choice_log_probabilities"].shape[-1],
            }
            hits, totals = (np.column_stack(c) for c in zip(*counts.values()))
            unit, (lower, upper) = intervals(hits, totals, val["sessions"])
            rates = hits.sum(0) / totals.sum(0)
            np.testing.assert_allclose(
                rates, reference.loc[name, list(counts)].to_numpy(float), rtol=0, atol=1e-10
            )
            meta = dict(
                monkey=job.monkey.capitalize(),
                condition=CONDITIONS[names.index(name)],
                dataset=name,
                belief_epoch=record["best_epoch"],
            )
            for j, metric in enumerate(counts):
                decision, rank = metric.removeprefix("belief_search_").rsplit("_top", 1)
                performance.append(
                    dict(
                        **meta,
                        metric=metric,
                        correct=hits[:, j].sum(),
                        events=totals[:, j].sum(),
                        rate=rates[j],
                        chance=int(rank) / alternatives[decision],
                        low=lower[j],
                        high=upper[j],
                        unit=unit,
                    )
                )
            for row in auc_rows(val, cache):
                row["metric"] = "belief_search_stop_" + row["metric"]
                performance.append({**meta, **row})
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
                example = replay(model, i, val["trials"], cache, TRIAL)
                example["geometry"] = geometry
    if example is None or len(curves) != len(reference):
        raise ValueError("Incomplete formal validation inputs")
    return example, pd.concat(curves, ignore_index=True), pd.DataFrame(performance)


def save_tables(example, curves, performance, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("b_observation", curves),
        ("c_node_beliefs", example["nodes"]),
        ("c_trial_decisions", example["decisions"]),
        ("d_validation", performance),
    ):
        table.to_csv(folder / f"{name}.csv", index=False, float_format="%.12g")
