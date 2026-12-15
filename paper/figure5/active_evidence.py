#!/usr/bin/env python
"""Figure5a: onset-aligned evidence among trials that have not yet stopped."""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from analysis.evidence.evidence import aligned_terms, posterior_paths, simulation_paths, summarize
from paper.figure1.analyze import CONDITIONS, GROUPS
from paper.figures2_6.common import DATA, JOINT, SEEDS, VARIANTS
from uncertainty.data.datasets import DATASET_PATHS, load_dataset, make_tensors
from uncertainty.data.splits import select_trials
from uncertainty.experiments.diffusion import condition_snapshot, load_model

OUT = DATA / "figure5"
GRID = np.arange(181) / 10.0
DRAWS = 64
SEED = 2026


def active_terms(paths, boundary, grid):
    """No terminal padding: each draw/run contributes only through its own STOP."""
    return aligned_terms(paths, boundary, grid, "onset")


def calculate(task):
    monkey, group, condition, dataset, variant = task
    torch.set_num_threads(1)
    started = time.monotonic()
    checkpoint = JOINT / group / variant / "joint_seed-1234.joblib"
    folder = checkpoint.parent / "data" / dataset
    inputs = [
        checkpoint,
        DATASET_PATHS[dataset],
        Path(__file__),
        Path(sys.modules[aligned_terms.__module__].__file__),
    ]
    inputs += [folder / "simulation" / f"adaptive_state_seed-{seed}.joblib" for seed in SEEDS]
    sources = {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in inputs}
    metadata = dict(
        method="active-onset-evidence-v1", draws=DRAWS, seed=SEED, grid=GRID.tolist(), sources=sources
    )
    cache = OUT / "active_evidence" / f"{dataset}_{variant}.joblib"
    if cache.exists():
        saved = joblib.load(cache)
        if saved["metadata"] == metadata:
            print(f"Reused {dataset} {variant}", flush=True)
            return saved
    model, geometry, record = load_model(checkpoint, "cpu")
    index = record["config"]["model"]["joint_contrast"]["datasets"].index(dataset)
    model = condition_snapshot(model, record["config"], geometry, index)
    boundary = float(model.boundary.detach())
    frame = select_trials(
        joblib.load(DATASET_PATHS[dataset]), dataset, record["config"]["data"]["yaya_reveal_radius"]
    )
    prepared = load_dataset(dataset, record["config"], split={"analysis": frame.trial_uid.to_list()})
    batch = make_tensors(prepared, record["config"], "cpu")["analysis"]
    numerator = np.zeros((len(frame), len(GRID), 2))
    weight = np.zeros((len(frame), len(GRID)))
    for start in range(0, len(frame), 16):
        stop = start + 16
        part = batch.select(slice(start, stop))
        part.fixations = part.fixations[:, : int(part.lengths.max())]
        paths = posterior_paths(model, part, DRAWS, SEED + start)
        numerator[start:stop], weight[start:stop] = active_terms(paths, boundary, GRID)
        if start % 1600 == 0:
            print(f"{dataset} {variant}: posterior {min(stop, len(frame))}/{len(frame)}", flush=True)
    tables = [summarize(numerator, weight, GRID, "active", "Inferred")]
    numerator.fill(0.0)
    weight.fill(0.0)
    truncated = {}
    for seed in SEEDS:
        simulation = joblib.load(folder / "simulation" / f"adaptive_state_seed-{seed}.joblib")
        np.testing.assert_array_equal(simulation.lengths.shape, (len(frame),))
        paths = simulation_paths(simulation, boundary)
        truncated[seed] = int(paths["truncated"].sum())
        for start in range(0, len(frame), 128):
            section = slice(start, start + 128)
            part = {key: value[section] for key, value in paths.items()}
            values, valid = active_terms(part, boundary, GRID)
            numerator[section] += values / len(SEEDS)
            weight[section] += valid / len(SEEDS)
    tables.append(summarize(numerator, weight, GRID, "active", "Simulated"))
    table = pd.concat(tables, ignore_index=True).assign(
        model=variant,
        variant=variant,
        monkey=monkey,
        condition=condition,
        dataset=dataset,
        boundary=boundary,
    )
    for name, digest in sources.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    saved = dict(
        metadata=metadata,
        table=table,
        trials=len(frame),
        trial_uid=frame.trial_uid.to_numpy(),
        truncated_simulations=truncated,
        seconds=time.monotonic() - started,
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(saved, cache, compress=3)
    print(f"Completed {dataset} {variant}: {saved['seconds']:.1f}s", flush=True)
    return saved


def run(max_workers=12):
    tasks = [
        (
            monkey,
            group,
            condition,
            reference if condition == "reference" else f"{prefix}-{condition}_dedup",
            variant,
        )
        for monkey, (group, prefix, reference) in GROUPS.items()
        for condition in CONDITIONS
        for variant in VARIANTS
    ]
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(calculate, tasks))
    table = pd.concat([saved["table"] for saved in results], ignore_index=True)
    table.to_csv(OUT / "evidence_population_active.csv", index=False)
    sources = {name: digest for saved in results for name, digest in saved["metadata"]["sources"].items()}
    settings = dict(
        method="active-onset-evidence-v1",
        sources=sources,
        sources_verified_unchanged=True,
        numerator="Per-task posterior mean of E/B times indicator(t<=STOP), zero after STOP.",
        denominator="Per-task posterior survival probability at t; simulations average three valid-run indicators.",
        mean="Sum task numerators / sum task survival weights; stopped runs never carry terminal values forward.",
        uncertainty="Task-cluster influence SEM for the ratio; simulation seeds stay nested within task.",
        support="tasks counts distinct tasks with positive weight; expected_tasks sums survival weights.",
        display="At least20 contributing tasks and20 effective task equivalents; all support counts saved.",
        timing="GRID0..18 in steps0.1; real STOP inside terminal interval integrated over64 posterior draws.",
        inference="Retrospective: real histories condition on final T and choice. Changing survivor composition, not a fixed cohort.",
        trials=sum(saved["trials"] for task, saved in zip(tasks, results) if task[-1] == "forgetting"),
        draws=DRAWS,
        seed=SEED,
        refitting=False,
        new_simulation=False,
        counts=[
            dict(
                dataset=task[3],
                model=task[4],
                trials=saved["trials"],
                truncated=saved["truncated_simulations"],
            )
            for task, saved in zip(tasks, results)
        ],
    )
    (OUT / "evidence_population_active_sources.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(
        f"Active population analysis complete: {len(results)} conditions/models, {len(table)} rows.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-workers", type=int, default=12)
    args = parser.parse_args()
    run(args.max_workers)
