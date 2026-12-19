"""Post-comparison STOP checks on observed histories and matched closed-loop tasks."""

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.data.datasets import validation_inputs
from uncertainty.paths import ROOT as PROJECT
from uncertainty.paths import validation_path
from uncertainty.simulation.formal import simulate_belief, validate_draws
from uncertainty.training.bayesian import build_model
from uncertainty.training.checkpoint import load_weights

from .compare import MODELS, OUT, pairs
from .plot import margins, stop_parameters, value_effect


def replay(model, batch, k, pred):
    # Each row has a valid centre decision at step 0 and one state per fixation.
    chunks = []
    for start in range(0, len(batch.lengths), 256):
        b = batch.select(slice(start, start + 256))
        steps = torch.arange(int(b.lengths.max()) + 1)
        active = steps[None] <= b.lengths[:, None]
        prev = torch.nn.functional.pad(b.fixations[:, : len(steps) - 1], (1, 0)).masked_fill(~active, 0)
        states, _ = model.states(b.value_indices, prev, active, None, k)
        ix, t = torch.where(active)
        _, stop, _ = model.readout(states[ix, t], prev[ix, t], t, k)
        if pred is not None:
            np.testing.assert_allclose(
                stop[:, 0].numpy(), pred[start + ix.numpy(), t.numpy()], atol=1e-9, rtol=0
            )
        margin = (stop[:, 0, 1] - stop[:, 0, 0]).numpy()
        crossed = np.full(len(b.lengths), np.inf)
        np.minimum.at(crossed, ix.numpy(), np.where(margin >= 0, t.numpy(), np.inf))
        end = margin[t.numpy() == b.lengths[ix].numpy()]
        lengths = b.lengths.numpy()
        chunks.append(
            pd.DataFrame(
                dict(
                    T=lengths,
                    margin=end,
                    early=crossed < lengths,
                    below=end < 0,
                    never=np.isinf(crossed),
                    at_stop=crossed == lengths,
                )
            )
        )
    return pd.concat(chunks, ignore_index=True)


def closed_loop(model, name, k, old, validation, tr):
    with np.load(PROJECT / "data/simulation/belief_search" / f"{name}.npz") as ref:
        np.testing.assert_array_equal(ref["trial_ids"], tr.trial_ids)
        assert ref["state_sha256"].item() == old["state_sha256"]
        assert not ref["truncated"].any()
        repeats, seed, cap = (int(ref[a]) for a in ("repeats", "seed", "cap"))
        result = simulate_belief(
            model.to("cuda"), validation.value_indices.cuda(), k, repeats, seed, cap
        )
        model.cpu()
        validate_draws(result)
        assert not result["truncated"].any()
        obs = np.bincount(tr.lengths, minlength=cap + 1) / len(tr.lengths)
        for kind, lengths in zip(MODELS, (ref["lengths"], result["lengths"])):
            pmf = np.bincount(lengths.ravel(), minlength=cap + 1) / lengths.size
            yield dict(
                model=kind,
                observed_mean=tr.lengths.mean(),
                simulated_mean=lengths.mean(),
                tv=np.abs(obs - pmf).sum() / 2,
                draws=lengths.size,
                seed=seed,
            )


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    if not (OUT / "summary.csv").exists():
        raise RuntimeError("Run validation comparison first")
    trials, sims, weights = [], [], []
    for folders, (old, new), model, _, _ in pairs():
        original = build_model(old["config"])
        load_weights(original, old)
        data, tensors = validation_inputs(new, "cpu", subsets=("train", "validation"))
        for k, (name, parts) in enumerate(data.items()):
            label = new["config"]["model"]["joint_contrast"]["contrasts"][k]
            info = dict(
                monkey=new["monkey"].capitalize(),
                condition="No mask" if label == "reference" else label,
                dataset=name,
            )
            for kind, folder, net in zip(MODELS, folders, (original, model)):
                wn, wp = net.log_certainty[k].exp().tolist()
                weights.append(
                    dict(
                        **info,
                        model=kind,
                        bias=float(net.stop_bias[k]),
                        eta_N=wn,
                        eta_P=wp,
                        beta=float(net.count_weight[k]),
                        eta_V=float(net.value_weight[k]) if net is model else 0.0,
                    )
                )
                for split in ("train", "validation"):
                    tr = parts["subsets"][split]["trials"]
                    cache = None
                    if split == "validation":
                        cache = joblib.load(validation_path(folder, name))["stop_log_probabilities"]
                    table = replay(net, tensors[name][split], k, cache)
                    np.testing.assert_array_equal(table["T"], tr.lengths)
                    trials.append(table.assign(**info, model=kind, split=split, trial_id=tr.trial_ids))
            for row in closed_loop(
                model,
                name,
                k,
                old,
                tensors[name]["validation"],
                parts["subsets"]["validation"]["trials"],
            ):
                sims.append(dict(**info, **row))
            print(name, "replayed and simulated", flush=True)
    df = pd.concat(trials, ignore_index=True)
    sim = pd.DataFrame(sims)
    sim.to_csv(OUT / "closed_loop.csv", index=False)
    pd.DataFrame(weights).to_csv(OUT / "weights.csv", index=False)
    df.to_csv(OUT / "trial_crossings.csv", index=False)
    keys = ["monkey", "condition", "model"]
    exact = df.groupby(keys + ["T"], as_index=False, sort=False).agg(
        n=("margin", "size"), margin=("margin", "mean")
    )
    exact.to_csv(OUT / "terminal_by_length.csv", index=False)
    margins(exact)
    value_effect()
    stop_parameters()
    slopes = []
    for key, d in exact[(exact.n >= 50) & (exact["T"] >= 1)].groupby(keys):
        mean = np.average(d.margin, weights=d.n)
        sd = np.sqrt(np.average((d.margin - mean) ** 2, weights=d.n))
        slope = np.polyfit(d["T"], d.margin, 1, w=np.sqrt(d.n))[0]
        slopes.append(dict(zip(keys, key), sd=sd, slope=slope, n=d.n.sum()))
    slopes = pd.DataFrame(slopes)
    slopes.to_csv(OUT / "length_effect.csv", index=False)
    print(slopes.groupby("model")[["sd", "slope"]].mean())
    print(sim.groupby("model")[["observed_mean", "simulated_mean", "tv"]].mean())
    out = []
    for split in ("validation", "train", "combined"):
        sub = df if split == "combined" else df[df.split == split]
        for by in (keys, ["monkey", "model"], ["model"]):
            table = sub.groupby(by, as_index=False, sort=False).agg(
                n=("margin", "size"),
                early=("early", "mean"),
                below=("below", "mean"),
                never=("never", "mean"),
                at_stop=("at_stop", "mean"),
                margin=("margin", "mean"),
            )
            out.append(table.assign(split=split))
    summary = pd.concat(out, ignore_index=True).fillna("All")
    summary.to_csv(OUT / "crossings.csv", index=False)
    print(summary.query("monkey=='All'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
