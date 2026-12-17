"""Fixed-epoch expected-update training. No hazard parameters or continuation likelihood."""

import argparse
import json
import math
from time import monotonic

import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from uncertainty.belief.recursion import belief_sequence
from uncertainty.belief.statistics import node_value
from uncertainty.data.datasets import validation_inputs
from uncertainty.data.splits import input_hashes
from uncertainty.decision.choice import packed_node_scores
from uncertainty.decision.fixation import packed_log_probs
from uncertainty.evaluation.validation import choice_metrics, validation_metrics
from uncertainty.experiments.artifacts import state_copy, save_result
from uncertainty.experiments.integrity import check_state, state_digest
from uncertainty.experiments.paired import initialize, load_weights
from uncertainty.training.batching import balanced_indices
from uncertainty.training.checkpoint import restore_optimizer
from uncertainty.training.cuda_graph import make_update, save_progress
from . import WEIGHTS

SCHEMA = "belief-search-gaze-choice-v1"


class GazeChoice(nn.Module):
    method = "expected"
    fast_cuda = False

    def __init__(self, template):
        super().__init__()
        self.belief = template.belief
        self.gaze = template.gaze
        self.log_choice = template.log_choice
        self.path = template.path
        self.register_buffer("depths", template.depths)
        self.register_buffer("membership", template.membership)

    def states(self, d, k):
        time = torch.arange(d.fixations.size(1) + 1, device=d.lengths.device)
        active = time <= d.lengths[:, None]
        prev = F.pad(d.fixations, (1, 0)).masked_fill(~active, 0)
        history, _ = belief_sequence(
            self.belief, "expected", d.value_indices, prev, active, None, k, None, self.fast_cuda
        )
        return history[:, :, 0], prev, active

    def readout(self, belief, prev):
        mu, h = self.belief.statistics(belief)
        x = torch.cat((node_value(mu), h), -1)
        gaze = packed_log_probs(self.gaze.weight, x[:, None], prev)[:, 0]
        path = packed_node_scores(
            x, h, self.membership, *self.log_choice.exp().unbind(), self.depths
        )
        return gaze, path.log_softmax(-1)

    def predict(self, d, k):
        b, prev, active = self.states(d, k)
        gaze, paths = self.readout(b.flatten(0, 1), prev.flatten())
        rows = torch.arange(len(d.lengths), device=d.lengths.device)
        return (
            gaze.view(*active.shape, 14)[:, :-1],
            paths.view(*active.shape, 8)[rows, d.lengths],
            active[:, 1:],
        )

    def forward(self, d, uniforms, k, mean_length, capacity):
        gaze, paths, valid = self.predict(d, k)
        labels = (d.fixations - 1).masked_fill(~valid, 0)
        obs = gaze.gather(2, labels.unsqueeze(-1)).squeeze(-1)
        return -obs.masked_fill(~valid, 0).sum(1).mean() / mean_length + F.nll_loss(
            paths, d.choices
        )

    @torch.no_grad()
    def project(self):
        self.belief.memory_retention.clamp_(0.0, 1.0)
        self.belief.log_gamma.clamp_(*self.belief.bounds[2].unbind())

    def settings(self):
        alpha, penalty = self.log_choice.detach().exp().tolist()
        return dict(
            gamma=self.belief.gamma.tolist(),
            retention=self.belief.memory_retention.item(),
            alpha=alpha,
            penalty=penalty,
        )


def setup(monkey, group, seed, device):
    # Use the same deterministic initialization stream, never trained parameters.
    template, rec = initialize(monkey, group, "expected", seed, "depth", True)
    model = GazeChoice(template).to(device)
    model.fast_cuda = device == "cuda"
    rec.update(
        schema_version=SCHEMA,
        initial=model.settings(),
        initial_state_dict=state_copy(model),
        parameter_count=sum(p.numel() for p in model.parameters()),
        device=device,
    )
    cfg = rec["config"]
    for name in ("stop_bias", "path_confirmation_weight", "policy_confirmation_weight"):
        del cfg["model"]["initial"][name]
    opt = cfg["training"]
    del opt["terminal_weight"]
    opt.update(objective="normalized_gaze_plus_choice", selection="fixed_epoch_1000")
    data, batches = validation_inputs(rec, device, ("train", "validation"))
    rec["input_sha256"] = input_hashes(data)
    for name, parts in data.items():
        for split, part in parts["subsets"].items():
            np.testing.assert_array_equal(
                np.sort(part["trials"].trial_ids), np.sort(rec["split"][name][split])
            )
    opt["train_mean_fixations"] = [
        v["train"].lengths.double().mean().item() for v in batches.values()
    ]
    # The generic CUDA graph runner expects one capacity per condition. No state packing here.
    opt["capacities"] = [None] * len(batches)
    return model, rec, data, batches


@torch.no_grad()
def evaluate(model, data, batches):
    rows = {}
    for k, (name, parts) in enumerate(batches.items()):
        d = parts["validation"]
        out = [model.predict(d.select(slice(i, i + 256)), k) for i in range(0, len(d.lengths), 256)]
        gaze, paths, _ = [torch.cat(xs) for xs in zip(*out)]
        row = validation_metrics(gaze.cpu().numpy(), data[name]["subsets"]["validation"]["trials"])
        row.update({"choice_" + key: v for key, v in choice_metrics(paths, d.choices).items()})
        row["score"] = row["fixation_nll"] + row["choice_nll"]
        rows[name] = row
    mean = {key: float(np.mean([r[key] for r in rows.values()])) for key in row}
    if not all(map(math.isfinite, mean.values())):
        raise FloatingPointError(mean)
    return mean, rows


def verify(record, fresh, complete):
    # The CUDA mean may differ from a CPU replay by one rounding unit.
    cfg = record["config"]
    train = cfg["training"]
    means = fresh["config"]["training"]["train_mean_fixations"]
    np.testing.assert_array_max_ulp(train["train_mean_fixations"], means, maxulp=1)
    if {**cfg, "training": {**train, "train_mean_fixations": means}} != fresh["config"]:
        raise ValueError("Mismatched config")
    for key in ("schema_version", "monkey", "group", "init_seed", "input_sha256", "split"):
        if record[key] != fresh[key]:
            raise ValueError("Mismatched " + key)
    epoch = record["epochs"]
    if [r["epoch"] for r in record["history"]] != list(range(1, epoch + 1)):
        raise ValueError("Incomplete training history")
    if complete and (epoch != 1000 or record["selected_epoch"] != epoch):
        raise ValueError("Expected the fixed final epoch")


def frozen(monkey, group, seed):
    model, fresh, data, batches = setup(monkey, group, seed, "cpu")
    rec = joblib.load(folder_for(monkey, group, seed) / "fit.joblib")
    verify(rec, fresh, True)
    check_state(model, rec["state_dict"], rec["state_sha256"])
    load_weights(model, rec)
    model.eval().requires_grad_(False)
    return model, rec, data, batches


def folder_for(monkey, group, seed):
    return WEIGHTS / f"{monkey}_{group}" / f"seed_{seed}"


def train(monkey, group, seed, device="cuda"):
    torch.set_num_threads(1)
    folder = folder_for(monkey, group, seed)
    folder.mkdir(exist_ok=True, parents=True)
    progress, fit = folder / "progress.pt", folder / "fit.joblib"
    if fit.exists():
        frozen(monkey, group, seed)
        print("Verified completed fit", folder)
        return
    if (folder / "last.pt").exists():
        raise FileExistsError(folder)
    model, rec, data, batches = setup(monkey, group, seed, device)
    opt = rec["config"]["training"]
    assert opt["max_epochs"] == 1000
    trains = [v["train"] for v in batches.values()]
    sizes = [len(d.lengths) for d in trains]
    rng = np.random.default_rng(seed)
    sampler = torch.Generator(device=device).manual_seed(seed + 1000)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt["learning_rate"], fused=model.fast_cuda)
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=False)
        verify(saved["record"], rec, False)
        if saved["record"]["device"] != device:
            raise ValueError("Device mismatch")
        restore_optimizer(saved, model, optimizer)
        rec = saved["record"]
        rng.bit_generator.state = saved["rng"]
        sampler.set_state(saved["sampler"])
    if (folder / "STOP").exists():
        raise RuntimeError("Paused")
    update = make_update(model, trains, optimizer, sampler, opt, model.fast_cuda)
    start = monotonic() - rec["fit_seconds"]
    for epoch in range(rec["epochs"] + 1, 1001):
        stats = torch.stack([update(ix) for ix in balanced_indices(sizes, opt["batch_size"], rng)])
        loss, norm = stats.mean(0).tolist()
        if not math.isfinite(loss + norm):
            raise FloatingPointError(epoch)
        row = dict(epoch=epoch, train_loss=loss, grad_norm=norm)
        if epoch == 1 or epoch % opt["validation_interval"] == 0:
            metrics, _ = evaluate(model, data, batches)
            row.update(metrics, **model.settings())
            print(json.dumps(row), flush=True)
        rec["history"].append(row)
        rec.update(epochs=epoch, fit_seconds=monotonic() - start)
        paused = (folder / "STOP").exists() and epoch < 1000
        if paused or epoch == 1 or epoch % 25 == 0:
            save_progress(progress, rec, model, optimizer, rng, sampler)
        if paused:
            raise SystemExit(2)
    model.fast_cuda = False
    final, rows = evaluate(model, data, batches)
    np.testing.assert_allclose(final["score"], rec["history"][-1]["score"], atol=1e-9, rtol=0)
    rec.update(
        selected_epoch=1000,
        state_dict=state_copy(model),
        parameters=model.settings(),
        validation=final,
        condition_validation=rows,
    )
    rec["state_sha256"] = state_digest(rec["state_dict"])
    save_result(fit, rec)
    progress.replace(folder / "last.pt")
    print("Completed", folder, rec["fit_seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("monkey", choices=["xixi", "yaya"])
    parser.add_argument("group", choices=["c1", "low", "no_mask"])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    train(**vars(parser.parse_args()))
