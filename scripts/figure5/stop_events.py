"""Observed post-fixation risk sets and causal readouts of frozen Belief Search."""

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.belief.statistics import entropy
from uncertainty.data.datasets import validation_inputs
from uncertainty.decision.stop import confirmations
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import validation_path
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FITS, ROOT

DATA = ROOT / "data/paper/figure5"
SUBJECTS = ("Xixi", "Yaya")
CERTAINTY = ("global_node", "policy_node", "max_path", "best_path", "decision")


def coverage(counts, paths, rewards):
    """Counts and rewards are aligned to the current prefix. Paths use zero-based indices."""
    full = (counts[:, paths] > 0).all(-1)
    left = paths[:, 0] == 0
    both = full[:, left].any(-1) & full[:, ~left].any(-1)
    best = np.where(full, rewards[:, paths].sum(-1), -np.inf).max(-1)
    return full.sum(-1), both, np.where(np.isfinite(best), best, np.nan)


def certainty_signals(path_mu, path_c, choice):
    vals = path_mu.topk(2, dim=-1).values
    tied = (path_mu - vals[:, 0, None]).abs() <= 1e-10
    return dict(
        best=vals[:, 0],
        gap=vals[:, 0] - vals[:, 1],
        best_path=(path_c * tied).sum(-1) / tied.sum(-1),
        decision=1 - entropy(choice),
    )


@torch.no_grad()
def events(model, k, batch, trials, sessions, cache):
    paths = model.path.path_nodes.numpy()
    for start in range(0, len(batch.lengths), 256):
        b = batch.select(slice(start, start + 256))
        times = torch.arange(int(b.lengths.max()) + 1)
        active = times[None] <= b.lengths[:, None]
        prev = torch.nn.functional.pad(b.fixations[:, : len(times) - 1], (1, 0)).masked_fill(
            ~active, 0
        )
        history, _ = model.states(b.value_indices, prev, active, None, k)
        i, t = torch.where(active & (times[None] > 0))
        if not len(i):
            continue
        belief = history[i, t]
        gaze, stop, choice = model.readout(belief, prev[i, t], t, k)
        idx = i.numpy() + start
        if cache is not None:
            np.testing.assert_allclose(
                stop[:, 0].numpy(),
                cache["stop_log_probabilities"][idx, t.numpy()],
                atol=1e-9,
                rtol=0,
            )
        means, h = model.belief.statistics(belief[:, 0])
        pmf = model.path.reward_distributions(belief[:, 0])
        path_mu = means[:, model.path.path_nodes].sum(-1)
        torch.testing.assert_close(path_mu, pmf @ model.rewards, atol=1e-10, rtol=0)
        hp = entropy(pmf)
        cn, cp = confirmations(gaze[:, 0].exp(), h, hp)
        signals = certainty_signals(path_mu, 1 - hp, choice[:, 0].exp())
        counts = torch.nn.functional.one_hot(prev, 15).cumsum(1)[i, t, 1:].numpy()
        node = prev[i, t].numpy()
        n, both, seen = coverage(counts, paths, trials.node_values[idx])
        yield pd.DataFrame(
            dict(
                trial=trials.trial_ids[idx],
                session=np.asarray(sessions)[idx],
                step=t.numpy(),
                node=node,
                layer=1 + (node > 2).astype(int) + (node > 6).astype(int),
                revisit=counts[np.arange(len(node)), node - 1] > 1,
                unique=(counts > 0).sum(-1),
                max_visits=counts.max(-1),
                n=n,
                both=both,
                seen=seen,
                stop=(t == b.lengths[i]).double().numpy(),
                pred=stop[:, 0, 1].exp().numpy(),
                global_node=1 - h.mean(-1).numpy(),
                policy_node=cn.numpy(),
                max_path=cp.numpy(),
                **{a: x.numpy() for a, x in signals.items()},
            )
        )


def check_predictions(frame):
    """Check condition-specific coefficients against all observed-prefix predictions."""
    sources = pd.read_csv(DATA / "sources.csv", dtype={"condition": str}).set_index("dataset")
    for job in jobs(15):
        if job.group == "no_mask":
            continue
        fit = joblib.load(job.path(FITS))
        joint = fit["config"]["model"]["joint_contrast"]
        p = fit["parameters"]
        for k, name in enumerate(joint["datasets"]):
            c = joint["contrasts"][k]
            monkey = job.monkey.capitalize()
            meta = sources.loc[[name]]
            if not (
                meta.state_sha256.eq(fit["state_sha256"])
                & meta.condition.eq(c)
                & meta.monkey.eq(monkey)
            ).all():
                raise ValueError(f"Wrong fit for {name}")
            d = frame[frame.dataset == name]
            if len(d) != meta.events.sum() or not (d.condition.eq(c) & d.monkey.eq(monkey)).all():
                raise ValueError(f"Inconsistent event cache for {name}")
            bias = p["stop_bias"][k]
            node = p["policy_confirmation_weight"][k]
            path = p["path_confirmation_weight"][k]
            time = p["count_weight"][k]
            logit = bias + node * (d.policy_node - 0.5) + path * (d.max_path - 0.5) + time * d.step
            np.testing.assert_allclose(1 / (1 + np.exp(-logit)), d.pred, atol=1e-9, rtol=0)


def collect():
    torch.set_num_threads(2)
    parts, sources = [], []
    for job in jobs(15):
        if job.group == "no_mask":
            continue
        model, fit = load_job(job, root=FITS)
        data, batches = validation_inputs(fit, "cpu", subsets=("train", "validation"))
        joint = fit["config"]["model"]["joint_contrast"]
        for k, name in enumerate(joint["datasets"]):
            for split in ("train", "validation"):
                part = data[name]["subsets"][split]
                tr = part["trials"]
                cache = None
                if split == "validation":
                    cache = joblib.load(validation_path(job.path(FITS).parent, name))
                    np.testing.assert_array_equal(cache["trial_ids"], tr.trial_ids)
                    np.testing.assert_array_equal(cache["lengths"], tr.lengths)
                tab = pd.concat(
                    events(model, k, batches[name][split], tr, part["sessions"], cache),
                    ignore_index=True,
                )
                assert len(tab) == tr.lengths.sum()
                assert tab.groupby("trial").stop.sum().eq(1).all()
                assert tab.stop.sum() == (tr.lengths > 0).sum()
                assert tab.seen.isna().equals(tab.n.eq(0))
                meta = dict(
                    monkey=job.monkey.capitalize(),
                    condition=joint["contrasts"][k],
                    dataset=name,
                    split=split,
                )
                parts.append(tab.assign(**meta))
                sources.append(
                    dict(
                        **meta,
                        trials=len(tr.lengths),
                        zero=int((tr.lengths == 0).sum()),
                        events=len(tab),
                        epoch=fit["best_epoch"],
                        state_sha256=fit["state_sha256"],
                        fingerprint=fit["input_sha256"][name][split],
                    )
                )
            print(name, "checked", flush=True)
    frame = pd.concat(parts, ignore_index=True)
    assert len(sources) == 16 and not frame.duplicated(["dataset", "trial", "step"]).any()
    DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sources).to_csv(DATA / "sources.csv", index=False)
    frame.to_pickle(DATA / "risk_sets.pkl.gz")
    return frame


if __name__ == "__main__":
    df = collect()
    d = df[df.split == "validation"]
    print(d.groupby("monkey").stop.agg(["sum", "size", "mean"]))
    print(
        d[d.n > 0]
        .groupby("monkey")[["seen", "best", "gap"]]
        .quantile([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    )
