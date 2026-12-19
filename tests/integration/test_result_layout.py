"""Result producers and consumers share the formal per-dataset layout."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.config import default_config
from uncertainty.models.baseline import SCHEMA
from uncertainty.models.baseline import build_model_from_config as build_model
from uncertainty.paths import fit_path, fitted_datasets, simulation_path
from uncertainty.simulation import baseline as simulate
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import save_result


class ResultLayoutTests(unittest.TestCase):
    def test_simulation_roundtrip_preserves_legal_task_pairing(self):
        torch.set_num_threads(1)
        dataset = "fixture"
        config = default_config()
        geometry = make_geometry(**config["task"])
        model = build_model(config, geometry)
        values = tuple(np.resize(np.arange(1, 7), 14))
        frame = pd.DataFrame(
            [
                dict(
                    trial_uid=index,
                    session_id="session",
                    node_values=values,
                    fixation_seq=(1,),
                    chosen_path=tuple(geometry.paths[0]),
                    optimal_path=tuple(geometry.paths[0]),
                    choice_valid=valid,
                    is_optimal=True,
                )
                for index, valid in ((101, True), (102, False), (103, True))
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.joblib"
            joblib.dump(frame, source)
            save_result(
                fit_path(root, dataset, 11),
                dict(
                    schema_version=SCHEMA,
                    config=config,
                    state_dict={key: value.detach().numpy() for key, value in model.state_dict().items()},
                ),
            )
            (root / "summary").mkdir()
            (root / "logs").mkdir()
            self.assertEqual(fitted_datasets(root, 11), [dataset])
            with patch.dict(simulate.DATASET_PATHS, {dataset: source}):
                saved = simulate.simulate_dataset(
                    dataset,
                    root,
                    root,
                    fit_seed=11,
                    seed=7,
                    device="cpu",
                    policy="stochastic",
                    max_fixations=2,
                    overwrite=False,
                )
                generated = joblib.load(saved["path"])
                skipped = simulate.simulate_dataset(
                    dataset,
                    root,
                    root,
                    fit_seed=11,
                    seed=7,
                    device="cpu",
                    policy="stochastic",
                    max_fixations=2,
                    overwrite=False,
                )
            self.assertEqual(saved["path"], str(simulation_path(root, dataset, "stochastic", 2, 7)))
            self.assertEqual(skipped["status"], "skipped")
            self.assertEqual(generated.trial_uid.tolist(), [101, 103])
            self.assertTrue(generated.fixation_seq.map(len).le(2).all())
            self.assertFalse((root / "data").exists())
            self.assertFalse((root / "figs").exists())


if __name__ == "__main__":
    unittest.main()
