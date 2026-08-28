from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib

from scripts.descriptive.maintenance import prune_predict_single_fits as script


class PrunePredictSingleFitsTests(unittest.TestCase):
    def test_registry_covers_all_current_models_and_counts(self) -> None:
        entries = script.model_entries()
        self.assertEqual(len(entries), 17)
        self.assertEqual(sum(sum(entry.total_counts) for entry in entries), 10_500)
        self.assertEqual(sum(sum(entry.selected_counts) for entry in entries), 4_072)
        self.assertEqual(len({entry.key for entry in entries}), len(entries))

    def test_fixed_beta_forgetting_registry_matches_completed_experiment(self) -> None:
        entries = script.fixed_beta_forgetting_entries()
        self.assertEqual(len(entries), 4)
        self.assertEqual(sum(sum(entry.total_counts) for entry in entries), 2_200)
        self.assertEqual(sum(sum(entry.selected_counts) for entry in entries), 1_024)
        self.assertEqual(len({entry.key for entry in entries}), len(entries))

    def test_rejected_paths_never_include_selected_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            selected = root / "selected.joblib"
            rejected = root / "rejected.joblib"
            selected.touch()
            rejected.touch()
            records = {
                ("demo:model", "dataset"): [
                    {"path": str(selected)},
                    {"path": str(rejected)},
                ]
            }
            selected_records = {
                ("demo:model", "dataset"): [{"path": str(selected)}]
            }
            actual = script.rejected_paths(records, selected_records)
        self.assertEqual(actual, [rejected.resolve()])

    def test_delete_rolls_back_when_remaining_validation_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment_root = Path(tmpdir)
            rejected = experiment_root / "group" / "rejected.joblib"
            rejected.parent.mkdir(parents=True)
            rejected.touch()
            with (
                patch.object(script, "EXPERIMENT_ROOT", experiment_root),
                patch.object(
                    script,
                    "validate_remaining",
                    side_effect=RuntimeError("validation failed"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "validation failed"):
                    script.delete_rejected_safely([rejected], (), {})
            self.assertTrue(rejected.is_file())
            self.assertFalse((experiment_root / ".prune_quarantine").exists())

    def test_catalog_loader_rejects_changed_file_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "group" / "data"
            fit_dir = data_root / "model" / script.DATASETS[0]
            fit_dir.mkdir(parents=True)
            fit_path = fit_dir / "fit.joblib"
            fit_path.write_bytes(b"changed")
            catalog = {
                "schema_version": script.CATALOG_SCHEMA_VERSION,
                "group_id": "group",
                "models": {
                    "model": {
                        "datasets": {
                            script.DATASETS[0]: {
                                "records": [
                                    {
                                        "relative_path": str(
                                            fit_path.relative_to(root)
                                        ),
                                        "file_size_bytes": 1,
                                        "selected": True,
                                    }
                                ]
                            }
                        }
                    }
                },
            }
            joblib.dump(catalog, data_root / script.CATALOG_FILENAME)
            entry = script.ModelEntry(
                "group",
                "model",
                data_root,
                (1, 0, 0, 0),
                (1, 0, 0, 0),
            )
            with patch.object(script, "EXPERIMENT_ROOT", root):
                with self.assertRaisesRegex(RuntimeError, "size changed"):
                    script.load_cataloged_records((entry,))


if __name__ == "__main__":
    unittest.main()
