"""Task selection for descriptive analyses and frozen prediction tables."""

import numpy as np

from uncertainty.data.datasets import frozen_split, load_dataset
from uncertainty.data.splits import trial_digest
from uncertainty.paths import FITS

SIMULATIONS = FITS.parent / "simulation/all/belief_search"


def all_inputs(fit):
    """Read the complete set of eligible tasks paired with the closed-loop cache."""
    sets = {}
    for name in fit["config"]["model"]["joint_contrast"]["datasets"]:
        split = frozen_split(name)
        for key in ("train", "validation"):
            np.testing.assert_array_equal(split[key], fit["split"][name][key])
        ids = split["train"] + split["validation"] + split["test"]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Overlapping splits for {name}")
        dataset = load_dataset(name, fit["config"], split={"all": ids}, subsets_to_load=("all",))
        trials = dataset["subsets"]["all"]["trials"]
        np.testing.assert_array_equal(np.sort(ids), np.sort(trials.trial_ids))
        dataset["fingerprint"] = trial_digest(trials)
        sets[name] = dataset
    return sets


def load_single_draw(path):
    """Pair every task with its first complete rollout, keeping the draw axis."""
    fields = ("fixations", "lengths", "choice", "truncated")
    with np.load(path) as cache:
        sample = {k: cache[k] for k in cache.files if k not in fields}
        ids = sample["trial_ids"]
        shape = (int(sample["repeats"]), len(ids))
        if shape[0] != 128 or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Unexpected repeats or duplicate trial IDs in {path}")
        for key in fields:
            values = cache[key]
            if values.shape[:2] != shape or values.ndim != (3 if key == "fixations" else 2):
                raise ValueError(f"Unpaired {key} in {path}")
            if key == "truncated" and values.any():
                raise ValueError(f"Censored simulation in {path}")
            sample[key] = values[:1].copy()
    sample["repeats"] = 1
    return sample


def simulation(source, fit, dataset, trials, paths):
    cache = load_single_draw(SIMULATIONS / f"{dataset}.npz")
    if (
        cache["split"] != "all"
        or cache["truncated"].any()
        or cache["dataset"] != dataset
        or cache["model"] != source
        or cache["lengths"].shape != (1, trials.trial_count)
        or cache["state_sha256"] != fit["state_sha256"]
        or cache["input_sha256"] != trial_digest(trials)
    ):
        raise ValueError(f"Outdated, unpaired or censored simulation: {source}/{dataset}")
    for field, expected in (
        ("paths", paths),
        ("node_values", trials.node_values),
        ("trial_ids", trials.trial_ids),
    ):
        np.testing.assert_array_equal(cache[field], expected)
    return cache["fixations"], cache["lengths"], cache["choice"]
