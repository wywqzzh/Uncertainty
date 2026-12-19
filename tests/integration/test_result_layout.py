"""Result producers and consumers share the formal per-dataset layout."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch

from analysis.behavior import baseline_pipeline as run
from analysis.behavior import observable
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
                real, generated = observable.paired_frames(dataset, root, max_fixations=2, seed=7)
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
            self.assertEqual(real.trial_uid.tolist(), [101, 103])
            self.assertEqual(generated.trial_uid.tolist(), [101, 103])
            self.assertTrue(generated.fixation_seq.map(len).le(2).all())
            self.assertFalse((root / "data").exists())
            self.assertFalse((root / "figs").exists())

    def test_pipeline_routes_data_and_figures_to_separate_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            figures = Path(directory) / "figures"
            for dataset in run.DATASETS:
                if "_mask_" in dataset:
                    path = simulation_path(data, dataset, "stochastic", 9, 17)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            with patch.object(run, "run") as execute:
                result = run.main(
                    [
                        "--finalize-test",
                        "--datasets",
                        "fixture",
                        "--data-dir",
                        str(data),
                        "--figure-dir",
                        str(figures),
                        "--seed",
                        "17",
                        "--max-fixations",
                        "9",
                        "--split-method",
                        "trial",
                        "--yaya-reveal-radius",
                        "2.4",
                    ]
                )
            self.assertEqual(result, 0)
            calls = {call.args[0]: call.args[1] for call in execute.call_args_list}
            self.assertEqual(len(calls), 9)
            for script, flag, destination in (
                ("fit.py", "--output-dir", data),
                ("plot.py", "--figure-dir", figures),
                ("summary.py", "--output-dir", figures / "summary"),
                ("mechanism/compute.py", "--output-dir", data),
                ("mechanism/plot.py", "--output-dir", figures),
                ("mechanism/observable.py", "--output-dir", data),
                ("mechanism/plot_observable.py", "--output-dir", figures),
                ("mechanism/contrast_summary.py", "--output-dir", figures / "summary"),
            ):
                arguments = calls[script]
                self.assertEqual(arguments[arguments.index(flag) + 1], str(destination))
            arguments = calls["mechanism/compute.py"]
            self.assertEqual(arguments[arguments.index("--simulation-seed") + 1], "17")
            self.assertEqual(arguments[arguments.index("--max-fixations") + 1], "9")
            arguments = calls["fit.py"]
            self.assertEqual(arguments[arguments.index("--split-method") + 1], "trial")
            self.assertEqual(arguments[arguments.index("--yaya-reveal-radius") + 1], "2.4")


if __name__ == "__main__":
    unittest.main()
