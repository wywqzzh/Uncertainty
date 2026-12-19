"""Generate post-fixation predictors from frozen weights before attaching outcomes."""

import argparse

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import one_hot

from scripts.figure5.stop_events import certainty_signals, coverage
from uncertainty.evaluation.metrics import matched_transitions
from uncertainty.models.belief import entropy, path_distribution
from uncertainty.paths import FITS
from uncertainty.training.belief_without_stop import evaluate, frozen
from uncertainty.training.integrity import state_digest

from . import TABLES

KEY = ["dataset", "trial", "step"]


def static_policy(pi, node):
    """Average TRAIN fixation distributions conditional on current node."""
    avg = np.tile(pi.mean(axis=0), (15, 1))
    for j in np.unique(node):
        avg[j] = pi[node == j].mean(0)
    return avg


def features(model, k, d, part, static=None):
    tr = part["trials"]
    paths = model.path.path_nodes.numpy()
    frames, policies, entropies = [], [], []
    for start in range(0, len(d.lengths), 256):
        b = d.select(slice(start, start + 256))
        hist, prev, active = model.states(b, k)
        i, t = torch.where(active[:, 1:])
        t = t + 1
        if not len(t):
            continue
        belief = hist[i, t]
        node = prev[i, t]
        g, p = model.readout(belief, node)
        pi = g.exp()
        mu, h = model.belief.statistics(belief)
        hp = entropy(path_distribution(belief, model.path))
        signals = certainty_signals(mu[:, model.path.path_nodes].sum(-1), 1 - hp, p.exp())
        counts = one_hot(prev, 15).cumsum(1)[i, t, 1:].numpy()
        idx = i.numpy() + start
        n, both, _ = coverage(counts, paths, tr.node_values[idx])
        policies.append(pi.numpy())
        entropies.append(h.numpy())
        frames.append(
            pd.DataFrame(
                dict(
                    trial=tr.trial_ids[idx],
                    session=part["sessions"][idx],
                    step=t.numpy(),
                    node=node.numpy(),
                    layer=1 + (node.numpy() > 2).astype(int) + (node.numpy() > 6).astype(int),
                    revisit=counts[np.arange(len(i)), node.numpy() - 1] > 1,
                    unique=(counts > 0).sum(1),
                    max_visits=counts.max(1),
                    n=n,
                    both=both,
                    global_node=1 - h.mean(1).numpy(),
                    max_path=1 - hp.amin(1).numpy(),
                    gaze_entropy=entropy(pi).numpy(),
                    uncertainty=(pi * h).sum(1).numpy(),
                    **{name: x.numpy() for name, x in signals.items()},
                )
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    pi = np.concatenate(policies)
    np.testing.assert_allclose(pi.sum(1), 1.0, atol=1e-12)
    if static is None:
        static = static_policy(pi, frame.node.to_numpy())
    frame["static_u"] = (static[frame.node.to_numpy()] * np.concatenate(entropies)).sum(1)
    frame["policy_node"] = 1 - frame.uncertainty
    assert len(frame) == tr.lengths.sum()
    return frame, static


def attach_outcome(frame, trials):
    lengths = pd.Series(trials.lengths, index=trials.trial_ids)
    frame["stop"] = frame.step.eq(frame.trial.map(lengths)).astype(int)
    assert frame.groupby("trial").stop.sum().eq(1).all()
    assert frame.stop.sum() == (trials.lengths > 0).sum()


@torch.no_grad()
def collect(monkey, group, seed):
    model, rec, data, batches = frozen(monkey, group, seed)
    _, metrics = evaluate(model, data, batches)
    joint = rec["config"]["model"]["joint_contrast"]
    summaries, frames = [], []
    for k, name in enumerate(joint["datasets"]):
        meta = dict(
            monkey=monkey.capitalize(),
            dataset=name,
            condition=str(joint["contrasts"][k]),
            group=group,
            seed=seed,
        )
        for key, val in metrics[name].items():
            np.testing.assert_allclose(
                val, rec["condition_validation"][name][key], atol=1e-9, rtol=0
            )
        static = None
        for split in ("train", "validation"):
            part = data[name]["subsets"][split]
            d = batches[name][split]
            df, static = features(model, k, d, part, static)
            attach_outcome(df, part["trials"])
            frames.append(df.assign(split=split, **meta))
        gaze = torch.cat(
            [
                model(d.select(slice(i, i + 256)), k)[0]
                for i in range(0, len(d.lengths), 256)
            ]
        )
        transitions = matched_transitions(part["trials"], gaze.numpy())
        old = joblib.load(FITS / "belief_search" / f"{monkey}_{group}" / "fit.joblib")
        assert old["input_sha256"] == rec["input_sha256"] and old["split"] == rec["split"]
        gamma = rec["parameters"]["gamma"][k]
        old_gamma = old["parameters"]["gamma"][k]
        base = model.belief.log_base[0, 0].exp().item()
        best = min((r for r in rec["history"] if "score" in r), key=lambda r: r["score"])
        summaries.append(
            dict(
                **meta,
                train_trials=len(batches[name]["train"].lengths),
                validation_trials=len(d.lengths),
                state_sha256=rec["state_sha256"],
                input_sha256=rec["input_sha256"][name]["validation"],
                gamma=gamma,
                retention=rec["parameters"]["retention"],
                q1=(1 + 5 * base**gamma) / 6,
                original_final_group_gaze_nll=old["history"][-1]["fixation_nll"],
                original_final_group_choice_nll=old["history"][-1]["choice_nll"],
                final_group_gaze_nll=rec["history"][-1]["fixation_nll"],
                final_group_choice_nll=rec["history"][-1]["choice_nll"],
                original_retention=old["parameters"]["retention"],
                original_q1=(1 + 5 * base**old_gamma) / 6,
                diagnostic_epoch=best["epoch"],
                group_score_gap=rec["validation"]["score"] - best["score"],
                selected_epoch=rec["selected_epoch"],
                original_epoch=old["best_epoch"],
                mean_gaze_entropy=df.gaze_entropy.mean(),
                mean_node_entropy=1 - df.global_node.mean(),
                mean_u=df.uncertainty.mean(),
                std_u=df.uncertainty.std(),
                **metrics[name],
                **{"transition_" + key: v for key, v in transitions.items()},
            )
        )
    assert state_digest(model.state_dict()) == rec["state_sha256"]
    return frames, summaries


def replay(seed):
    torch.set_num_threads(1)
    result = TABLES / f"seed_{seed}"
    result.mkdir(parents=True, exist_ok=True)
    frames, summaries = [], []
    for monkey in ("xixi", "yaya"):
        for group in ("c1", "low", "no_mask") if seed == 1234 else ("c1", "low"):
            parts, summary = collect(monkey, group, seed)
            frames.extend(parts)
            summaries.extend(summary)
            print("Verified", seed, monkey, group, flush=True)
    d = pd.concat(frames, ignore_index=True)
    assert not d.duplicated(KEY).any()
    assert d.uncertainty.between(-1e-10, 1 + 1e-10).all()
    d.to_pickle(result / "events.pkl.gz")
    ref = pd.read_csv(FITS / "validation.csv")
    ref = ref[["dataset"] + [c for c in ref if c.startswith("belief_search_")]]
    rows = pd.DataFrame(summaries).merge(ref, on="dataset", validate="one_to_one")
    rows.to_csv(result / "validation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=1234, type=int)
    replay(parser.parse_args().seed)
