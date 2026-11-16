"""Dataset splits, evaluation and files for the standalone recurrent baseline."""

from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import joblib
import numpy as np
import torch

from uncertainty.gru_decision import GRUDecisionModel, TrialTensors
from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATA_DIR, DATASET_PATHS, ROOT, evaluate_prediction, fit_path, load_dataset,
)

SCHEMA = "gru-decision-full-task-v1"
OUTPUT = ROOT / "exploration" / "gru_decision"
GROUPS = {"xixi_bhv": ("Xixi5_dedup", "Xixi_mask_bhv"),
          "yaya_mvb": ("Yaya20_dedup", "Yaya_mask_mvb")}
CONDITIONS = ("reference", "c1", "c0.25", "c0.125", "c0.0625")
METRICS = ("selection_score", "fixation_top1", "fixation_top2", "stop_top1",
           "continue_top1", "terminal_stop_top1", "choice_top1", "choice_top2",
           "fixation_nll_mean", "stopping_time_nll_mean", "choice_nll_mean")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def initial_record(group, seed):
    reference, prefix = GROUPS[group]
    datasets = [reference, *[f"{prefix}-{c}_dedup" for c in CONDITIONS[1:]]]
    splits, sources = {}, {}
    for dataset in datasets:
        path = fit_path(DATA_DIR, dataset, 1234)
        baseline = joblib.load(path)
        splits[dataset] = baseline["split"]
        source_config = baseline["config"]
        sources[dataset] = dict(path=str(DATASET_PATHS[dataset]),
                                sha256=file_hash(DATASET_PATHS[dataset]),
                                split_source=str(path), split_sha256=file_hash(path))
        if source_config["data"]["split_method"] != "trial":
            raise ValueError("The GRU comparison requires the frozen trial splits.")
    config = dict(
        task=dict(scale=1., layout="bhv"),
        data=dict(split_method="trial", yaya_reveal_radius=2.4),
        model=dict(condition_count=5, hidden_size=256, num_layers=2, head_size=128, dropout=.1),
        training=dict(batch_size=128, learning_rate=.001, weight_decay=.0001,
                      max_epochs=1000, patience=100, validation_interval=5,
                      lr_patience=30, min_lr=1e-5, gradient_clip=5.),
        seed=1234,
    )
    return dict(schema_version=SCHEMA, group=group, fit_seed=seed, config=config,
                datasets=datasets, conditions=list(CONDITIONS), split=splits, sources=sources,
                information="Full actual reward configuration; causal fixation history; no belief.",
                evaluation_stage="validation_only", history=[])


def prepare(record, subsets, device="cpu", trial_limit=None):
    prepared, tensors = {}, {}
    for condition, dataset in enumerate(record["datasets"]):
        split = {name: record["split"][dataset][name] for name in subsets}
        data = load_dataset(dataset, record["config"], split=split, trial_limit=trial_limit)
        prepared[dataset] = data
        tensors[dataset] = {}
        for subset in subsets:
            trials = data["subsets"][subset]["trials"]
            tensors[dataset][subset] = TrialTensors.from_trials(
                trials, data["geometry"], condition).to(device)
    return prepared, tensors


def model_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    record = torch.load(path, map_location="cpu", weights_only=False)
    if record["schema_version"] != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}: {path}")
    model = GRUDecisionModel(**record["config"]["model"]).to(device)
    model.load_state_dict(record["state_dict"])
    return model.eval(), record


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


@torch.no_grad()
def predict(model, batch, batch_size=256):
    model.eval()
    n, steps = batch.fixations.shape
    arrays = [np.empty((n, steps, 14)), np.empty((n, steps + 1, 2)), np.empty((n, 8))]
    for start in range(0, n, batch_size):
        selected = batch.select(slice(start, start + batch_size))
        logits = model(selected.value_indices, selected.fixations, selected.lengths, selected.conditions)
        for array, scores in zip(arrays, logits):
            array[start:start + batch_size] = scores.double().log_softmax(-1).cpu().numpy()
    fixation, stop, choice = arrays
    return SimpleNamespace(fixation_log_probabilities=fixation, stop_log_probabilities=stop,
                           choice_log_probabilities=choice, fixation_probabilities=np.exp(fixation),
                           stop_probabilities=np.exp(stop), choice_probabilities=np.exp(choice))


def evaluate(model, prepared, tensors, subset):
    conditions = {}
    for dataset, data in prepared.items():
        part = data["subsets"][subset]
        prediction = predict(model, tensors[dataset][subset])
        conditions[dataset] = evaluate_prediction(prediction, part["trials"],
                                                  data["geometry"], part["sessions"])
    mean = {key: float(np.mean([row[key] for row in conditions.values()])) for key in METRICS}
    return dict(mean=mean, conditions=conditions)


def metric_summary(metrics):
    conditions = {name: {key: float(row[key]) for key in METRICS}
                  for name, row in metrics["conditions"].items()}
    return dict(mean=metrics["mean"], conditions=conditions)
