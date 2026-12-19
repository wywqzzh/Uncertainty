"""Boundaries, result identity and safe validation. No archived trial is required."""

import ast
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from scripts.fit.fit_batch import run_batch
from uncertainty.config import settings
from uncertainty.data.datasets import DATASETS, validation_inputs
from uncertainty.data.splits import check_inputs, input_hashes
from uncertainty.evaluation.metrics import ACCURACIES, condition_scores, macro_average
from uncertainty.experiments.jobs import EXPERIMENTS, fit_one, jobs
from uncertainty.experiments.records import validate_record
from uncertainty.paths import FITS, ROOT
from uncertainty.training.bayesian import initialize
from uncertainty.training.checkpoint import deterministic_fit, state_copy


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield f"{node.module or ''}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name


class LayoutTests(TestCase):
    def test_paper_analysis_does_not_draw(self):
        for file in (ROOT / "scripts/analysis").rglob("*.py"):
            for name in imports(ast.parse(file.read_text())):
                self.assertFalse(name.startswith(("matplotlib", "scripts.plot")), file)

    def test_paper_plots_use_tables_without_running_analysis(self):
        forbidden = (
            "scripts.analysis", "scripts.fit", "scripts.simulation", "torch", "joblib",
            "uncertainty.data", "uncertainty.models", "uncertainty.training",
            "uncertainty.experiments", "uncertainty.simulation",
        )
        for file in (ROOT / "scripts/plot").rglob("*.py"):
            tree = ast.parse(file.read_text())
            for name in imports(tree):
                self.assertFalse(name.startswith(forbidden), file)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, {"to_csv", "to_pickle", "read_pickle"}, file)

    def test_implementation_never_imports_cli_presentation_or_legacy(self):
        for file in (ROOT / "src/uncertainty").rglob("*.py"):
            for name in imports(ast.parse(file.read_text())):
                self.assertNotIn(
                    name.split(".")[0], {"scripts", "analysis", "paper", "argparse"}, file
                )
                self.assertNotIn("bayesian_dynamic_decision", name.split("."), file)

    def test_training_does_not_import_experiment_management(self):
        for file in (ROOT / "src/uncertainty/training").rglob("*.py"):
            for name in imports(ast.parse(file.read_text())):
                self.assertNotIn("experiments", name.split("."), file)

    def test_retired_models_not_imported(self):
        for folder in ('src', 'scripts'):
            for file in (ROOT / folder).rglob('*.py'):
                for name in imports(ast.parse(file.read_text())):
                    retired = (
                        "uncertainty.models.transition",
                        "uncertainty.models.tree_search",
                        "uncertainty.training.tree",
                        "uncertainty.decision",
                        "uncertainty.belief",
                    )
                    self.assertFalse(
                        any(name == old or name.startswith(old + ".") for old in retired), file
                    )

    def test_command_parsers_stay_outside_the_core(self):
        for file in (ROOT / "src/uncertainty").rglob("*.py"):
            tree = ast.parse(file.read_text())
            self.assertNotIn(
                "main", {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}, file
            )

    def test_research_scripts_do_not_import_archived_paths(self):
        for file in (ROOT / "scripts").rglob("*.py"):
            for name in imports(ast.parse(file.read_text())):
                self.assertNotIn("bayesian_dynamic_decision", name.split("."), file)
                if "additional" not in file.parts:
                    self.assertFalse(name.startswith("scripts.additional"), file)

    def test_registered_jobs_are_unique_and_outputs_are_separate(self):
        tasks = [j for n in EXPERIMENTS for j in jobs(n)]
        self.assertEqual(34, len({(j.number, j.monkey, j.group) for j in tasks}))
        self.assertEqual(34, len({j.path() for j in tasks}))
        for j in tasks:
            self.assertTrue(j.path().is_relative_to(FITS))
            self.assertEqual([j], list(jobs(j.number, j.monkey, j.group)))
            if j.number in (15, 17):
                self.assertEqual(
                    j.archive, FITS / j.spec['name'] / f'{j.monkey}_{j.group}' / 'fit.joblib'
                )
                self.assertEqual(j.path(), j.archive)
                main = next(jobs(15 if j.number == 17 else 17, j.monkey, j.group))
                self.assertNotEqual(j.path(Path('/tmp')), main.path(Path('/tmp')))
                continue
            self.assertFalse(j.archive.is_relative_to(FITS))
            with self.assertRaisesRegex(ValueError, "archive"):
                fit_one(j, 'cpu', output=j.spec['root'])

    def test_dry_run_does_not_create_files_or_start_workers(self):
        tasks = list(jobs(12))
        with (
            patch("subprocess.run") as launch,
            patch.object(Path, "mkdir") as mkdir,
            redirect_stdout(StringIO()) as log,
        ):
            run_batch(tasks, 3, 'cpu', dry_run=True)
        mkdir.assert_not_called()
        launch.assert_not_called()
        entry = ROOT / "scripts/fit/fit_single_model.py"
        self.assertTrue(entry.is_file())
        self.assertEqual(6, log.getvalue().count(str(entry)))
        self.assertEqual(6, len(log.getvalue().splitlines()))
        self.assertIn('--monkey xixi --group low', log.getvalue())

    def test_settings_are_isolated(self):
        a = settings('models/paired')
        a['fixed_observation']['q_near'] = 0
        self.assertEqual(1, settings('models/paired')['fixed_observation']['q_near'])

    def test_determinism_restored_after_exception(self):
        old = torch.are_deterministic_algorithms_enabled()

        @deterministic_fit
        def failing():
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            raise RuntimeError("deliberate")

        with self.assertRaises(RuntimeError):
            failing()
        self.assertEqual(old, torch.are_deterministic_algorithms_enabled())

    def test_held_out_input_is_rejected_before_loading_data(self):
        with self.assertRaises(ValueError):
            validation_inputs({}, 'cpu', subsets=('test',))

    def test_content_change_even_with_identical_ids(self):
        trial = SimpleNamespace(
            trial_ids=np.array([12]),
            node_values=np.ones((1, 14)),
            lengths=np.array([1]),
            fixations=np.array([[3]]),
            chosen_paths=np.array([[1, 3, 7]]),
            optimal_paths=np.array([[1, 3, 7]]),
        )
        data = {'fixture': dict(subsets={'validation': dict(trials=trial)})}
        record = {'input_sha256': input_hashes(data)}
        check_inputs(record, data)
        trial.fixations[0, 0] = 4
        with self.assertRaisesRegex(ValueError, 'fixture validation'):
            check_inputs(record, data)

    @patch(
        "uncertainty.training.bayesian.frozen_split", return_value=dict(train=[2], validation=[3])
    )
    def test_model_number_is_not_enough_to_validate_a_checkpoint(self, split):
        job = next(jobs(12, 'xixi', 'low'))
        model, record = initialize('xixi', 'low', 'sampled')
        record['config']['training']['max_epochs'] = 2
        record.update(
            state_dict=state_copy(model),
            epochs=2,
            best_epoch=1,
            validation={'score': 2.0},
            history=[dict(epoch=1, score=2.0), dict(epoch=2, score=3.0)],
        )
        validate_record(job, record, epochs=2)
        for field, value in [('monkey', 'yaya'), ('group', 'no_mask'), ('best_epoch', 2)]:
            with self.assertRaises(ValueError):
                validate_record(job, dict(record, **{field: value}), epochs=2)
        for field in ['train_draws', 'choice_weight', 'terminal_weight']:
            broken = deepcopy(record)
            broken['config']['training'][field] = 9
            with self.assertRaisesRegex(ValueError, field):
                validate_record(job, broken, epochs=2)

    def test_macro_score_uses_per_event_and_per_trial_means(self):
        base = dict.fromkeys(ACCURACIES, 0.5)
        old = dict(
            base,
            fixation_nll=180,
            fixation_nll_mean=1.0,
            choice_nll_mean=2.0,
            stopping_time_nll_mean=3.0,
            selection_score=6.0,
        )
        new = dict(base, fixation_nll=1.0, choice_nll=2.0, stopping_time_nll=3.0, score=6.0)
        self.assertEqual(condition_scores(old), condition_scores(new))
        rows = {name: condition_scores(new) for name in DATASETS}
        rows[DATASETS[0]]['score'] = 7.0
        self.assertAlmostEqual(macro_average(rows)['score'], 6.1)
        rows.pop(DATASETS[0])
        with self.assertRaises(ValueError):
            macro_average(rows)
