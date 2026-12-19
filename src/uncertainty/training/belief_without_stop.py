"""只拟合注视和选择，固定使用第 1000 轮的权重。"""

import json
import math
from time import monotonic

import joblib
import numpy as np
import torch

from uncertainty.data.datasets import balanced_indices, validation_inputs
from uncertainty.data.splits import input_hashes
from uncertainty.evaluation.metrics import choice_metrics, fixation_metrics
from uncertainty.models.bayesian import GazeChoice
from uncertainty.paths import FITS
from uncertainty.training.bayesian import initialize
from uncertainty.training.checkpoint import (
    load_weights,
    restore_optimizer,
    save_progress,
    save_result,
    state_copy,
)
from uncertainty.training.cuda_graph import make_update
from uncertainty.training.integrity import state_digest

SCHEMA = "belief-search-gaze-choice-v1"


def setup(monkey, group, seed, device):
    # 沿用主模型的随机初始化顺序，不加载拟合权重。
    template, rec = initialize(monkey, group, "expected", seed)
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
    # 此模型不压缩状态，每个条件的容量都设为 None。
    opt["capacities"] = [None] * len(batches)
    return model, rec, data, batches


@torch.no_grad()
def evaluate(model, data, batches):
    rows = {}
    for k, (name, parts) in enumerate(batches.items()):
        d = parts["validation"]
        out = [model(d.select(slice(i, i + 256)), k) for i in range(0, len(d.lengths), 256)]
        gaze, paths, _ = [torch.cat(xs) for xs in zip(*out)]
        row = fixation_metrics(gaze.cpu().numpy(), data[name]["subsets"]["validation"]["trials"])
        row.update({"choice_" + key: v for key, v in choice_metrics(paths, d.choices).items()})
        row["score"] = row["fixation_nll"] + row["choice_nll"]
        rows[name] = row
    mean = {key: float(np.mean([r[key] for r in rows.values()])) for key in row}
    if not all(map(math.isfinite, mean.values())):
        raise FloatingPointError(mean)
    return mean, rows


def verify(record, fresh, complete):
    # GPU 与 CPU 计算平均值时允许相差一个浮点舍入单位。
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
    load_weights(model, rec)
    model.eval().requires_grad_(False)
    return model, rec, data, batches


def folder_for(monkey, group, seed):
    return FITS / "belief_search_no_stop" / f"{monkey}_{group}" / f"seed_{seed}"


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
