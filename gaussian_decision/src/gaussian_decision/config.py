"""Explicit fresh initialization and training protocol; no legacy records."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def configuration(monkey, partition, variant, *, data_root=None, epochs=500,
                  integration_points=256, seed=1234):
    return dict(schema='gaussian-decision-v1', monkey=monkey, partition=partition,
        variant=variant, seed=seed, integration_points=integration_points,
        data_root=str(Path(data_root or ROOT.parent/'data/processed').resolve()),
        epochs=epochs, learning_rate=.001, batch_size=128, gradient_clip=5.,
        validation_interval=5, train_precision='float64', gamma_penalty=0.,
        observation='average_posterior', initialization='fresh', test_enabled=False)
