"""Fit the full-task GRU on TRAIN, selecting checkpoints only on VALIDATION."""

import argparse
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch

from uncertainty.gru_decision import GRUDecisionModel, TrialTensors
from scripts.descriptive.gru_decision.common import (
    GROUPS, OUTPUT, evaluate, initial_record, metric_summary, model_state,
    prepare, save_checkpoint, save_json,
)


class ConditionSampler:
    """Recycle each condition independently; every update has equal condition sizes."""
    def __init__(self, size, batch_size, rng):
        self.size, self.batch_size, self.rng = size, batch_size, rng
        self.order = rng.permutation(size)
        self.position = 0

    def draw(self):
        pieces, remaining = [], self.batch_size
        while remaining:
            take = min(remaining, self.size - self.position)
            pieces.append(self.order[self.position:self.position + take])
            self.position += take
            remaining -= take
            if self.position == self.size:
                self.order = self.rng.permutation(self.size)
                self.position = 0
        return np.concatenate(pieces)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(model, batches, mean_lengths, optimizer, rng, batch_size, clip):
    model.train()
    samplers = [ConditionSampler(len(b.lengths), batch_size, rng) for b in batches]
    steps = math.ceil(max(len(b.lengths) for b in batches) / batch_size)
    total = 0.
    for _ in range(steps):
        selected = []
        for batch, sampler in zip(batches, samplers):
            index = torch.as_tensor(sampler.draw(), device=batch.lengths.device)
            selected.append(batch.select(index))
        batch = TrialTensors.concatenate(selected)
        # Trim only the unused suffix; sequence lengths never enter the GRU input.
        batch.fixations = batch.fixations[:, :int(batch.lengths.max())]
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.value_indices, batch.fixations, batch.lengths, batch.conditions)
        loss = model.loss(logits, batch, mean_lengths)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite GRU training loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total += float(loss.detach())
    return total / steps


def fit(args):
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    destination = args.output / args.group / f"seed-{args.seed}"
    state_path = destination / "training_state.pt"
    best_path = destination / "checkpoint.pt"
    if args.resume:
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        record = saved["record"]
        if record["fit_seed"] != args.seed or record["group"] != args.group:
            raise ValueError("Resume seed/group does not match the saved run.")
    else:
        if not args.smoke_test and (state_path.exists() or best_path.exists()):
            raise FileExistsError(f"Existing run: {destination}; use --resume to continue.")
        record = initial_record(args.group, args.seed)
    config = record["config"]
    training = config["training"]
    training["max_epochs"] = args.max_epochs
    prepared, tensors = prepare(record, ("train", "validation"), args.device,
                                trial_limit=8 if args.smoke_test else None)
    batches = [tensors[name]["train"] for name in record["datasets"]]
    if any(len(batch.lengths) == 0 for batch in batches):
        raise ValueError("Every training condition must contain at least one trial.")
    means = [float(batch.lengths.float().mean()) for batch in batches]
    record["train_mean_lengths"] = means
    model = GRUDecisionModel(**config["model"]).to(args.device)
    record["parameter_count"] = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    interval = training["validation_interval"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=.5, patience=training["lr_patience"] // interval - 1,
        threshold=1e-6, min_lr=training["min_lr"])
    rng = np.random.default_rng(args.seed)
    start_epoch, best_epoch, best_score = 1, 0, float("inf")
    best_state, best_validation = None, None
    if args.resume:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = saved["epoch"] + 1
        best_epoch, best_score = saved["best_epoch"], saved["best_score"]
        best_state, best_validation = saved["best_state"], saved["best_validation"]
        rng.bit_generator.state = saved["sampler_rng"]
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        if str(args.device).startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"], args.device)
    max_epochs = 2 if args.smoke_test else args.max_epochs
    if start_epoch > max_epochs:
        raise ValueError("max_epochs must exceed the number of completed epochs.")
    print(f"group={args.group} seed={args.seed} parameters={record['parameter_count']} "
          f"device={args.device} TEST=closed", flush=True)
    for epoch in range(start_epoch, max_epochs + 1):
        started = time.perf_counter()
        loss = train_epoch(model, batches, means, optimizer, rng,
                           8 if args.smoke_test else training["batch_size"], training["gradient_clip"])
        row = dict(epoch=epoch, train_loss=loss, seconds=time.perf_counter() - started,
                   learning_rate=optimizer.param_groups[0]["lr"])
        validation_due = epoch % interval == 0 or epoch == max_epochs or args.smoke_test
        if validation_due:
            metrics = metric_summary(evaluate(model, prepared, tensors, "validation"))
            score = metrics["mean"]["selection_score"]
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite GRU validation score.")
            row["validation"] = metrics
            if score < best_score * (1. - 1e-6):
                best_score, best_epoch = score, epoch
                best_state, best_validation = model_state(model), metrics
            scheduler.step(score)
            mean = metrics["mean"]
            print(f"epoch={epoch} loss={loss:.6f} val={score:.6f} "
                  f"fix={mean['fixation_top1']:.2%} stop={mean['stop_top1']:.2%} "
                  f"terminal={mean['terminal_stop_top1']:.2%} choice={mean['choice_top1']:.2%} "
                  f"best={best_epoch}", flush=True)
        record["history"].append(row)
        finished = epoch == max_epochs or epoch - best_epoch >= training["patience"]
        if not args.smoke_test:
            # Persist current Adam/RNG AND validation-best weights every epoch.
            state = dict(record=record, epoch=epoch, model=model_state(model),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         best_epoch=best_epoch, best_score=best_score,
                         best_state=best_state, best_validation=best_validation,
                         sampler_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                         cuda_rng=torch.cuda.get_rng_state(args.device)
                         if str(args.device).startswith("cuda") else None)
            save_checkpoint(state_path, state)
            if best_state is not None and (validation_due or finished):
                checkpoint = dict(record, state_dict=best_state, best_epoch=best_epoch,
                                  validation=best_validation,
                                  training_complete=finished, last_epoch=epoch)
                save_checkpoint(best_path, checkpoint)
            save_json(destination / "status.json", dict(
                stage="complete" if finished else "training", epoch=epoch,
                best_epoch=best_epoch, best_score=best_score if best_state is not None else None,
                evaluation_stage="validation_only"))
        if finished:
            break
    model.load_state_dict(best_state)
    return model, dict(record, state_dict=best_state, best_epoch=best_epoch,
                       validation=best_validation, training_complete=True, last_epoch=epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="xixi_bhv")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.resume and args.smoke_test:
        parser.error("Smoke testing always starts fresh.")
    fit(args)


if __name__ == "__main__":
    main()
