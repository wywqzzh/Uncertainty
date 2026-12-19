"""Named experiment defaults. Each caller receives an independent configuration."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


@lru_cache(maxsize=None)
def _read(name):
    path = CONFIGS / f"{name}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return config


def settings(name):
    return deepcopy(_read(name))


SEED = settings("training/defaults")["seed"]
MONKEYS = tuple(settings("datasets")["subjects"])
FIT_GROUPS = ("no_mask", "c1", "low")
METHODS = ("sampled", "expected")


def default_config():
    training = settings('training/defaults')
    seed = training.pop('seed')
    training.pop('validation_interval')
    return dict(
        task=settings("task"),
        data=settings("datasets")["data"],
        model=dict(belief=settings("models/observation")),
        training=training,
        seed=seed,
    )


def paired_training(sampled, *, smoke=False):
    protocol = settings("training/paired")
    training = settings("training/defaults")
    return dict(
        max_epochs=2 if smoke else protocol["max_epochs"],
        train_draws=protocol["train_draws"] if sampled else 0,
        batch_size=8 if smoke else training["batch_size"],
        selection_draws=(8 if smoke else protocol["selection_draws"]) if sampled else 0,
        final_draws=(16 if smoke else protocol["final_draws"]) if sampled else 0,
    )
