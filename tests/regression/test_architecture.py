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

from uncertainty.config import settings
from uncertainty.data.datasets import DATASETS, validation_inputs
from uncertainty.data.splits import check_inputs, input_hashes
from uncertainty.evaluation.summary import ACCURACIES, condition_scores, macro_average
from uncertainty.experiments.artifacts import state_copy
from uncertainty.experiments.jobs import fit_one, jobs, run_batch, validate_record
from uncertainty.experiments.paired import initialize
from uncertainty.experiments.registry import EXPERIMENTS
from uncertainty.paths import FITS, ROOT
from uncertainty.training.runtime import deterministic_fit


class LayoutTests(TestCase):
    def test_implementation_never_imports_cli_presentation_or_legacy(self):
        base = ROOT / 'src/uncertainty'
        for file in base.rglob('*.py'):
            if 'bayesian_dynamic_decision' in file.parts:
                continue
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    imports = [node.module or '']
                else:
                    continue
                for name in imports:
                    self.assertNotIn(name.split('.')[0], {'scripts', 'analysis', 'paper'}, file)
                    self.assertNotIn('bayesian_dynamic_decision', name.split('.'), file)

    def test_pickle_import_paths_resolve_the_same_classes(self):
        from uncertainty.bayesian_dynamic_decision import CategoricalModel
        from uncertainty.bayesian_dynamic_decision.joint_race import JointContrastRace
        from uncertainty.bayesian_dynamic_decision.paired_updates import PairedUpdateModel
        from uncertainty.bayesian_dynamic_decision.race_simulation import RaceSimulation
        from uncertainty.models import baseline, bayesian, joint_race
        from uncertainty.simulation import diffusion

        self.assertIs(CategoricalModel, baseline.CategoricalModel)
        self.assertIs(RaceSimulation, diffusion.RaceSimulation)
        self.assertIs(JointContrastRace, joint_race.JointContrastRace)
        self.assertIs(PairedUpdateModel, bayesian.PairedUpdateModel)

    def test_registered_jobs_are_unique_and_outputs_are_separate(self):
        tasks = [j for n in EXPERIMENTS for j in jobs(n)]
        self.assertEqual(34, len({(j.number, j.monkey, j.group) for j in tasks}))
        self.assertEqual(34, len({j.path() for j in tasks}))
        for j in tasks:
            self.assertTrue(j.path().is_relative_to(FITS))
            self.assertEqual([j], list(jobs(j.number, j.monkey, j.group)))
            if j.number in (15, 17):
                self.assertEqual(j.archive, FITS / j.spec.name / f'{j.monkey}_{j.group}' / 'fit.joblib')
                self.assertEqual(j.path(), j.archive)
                main = next(jobs(15 if j.number == 17 else 17, j.monkey, j.group))
                self.assertNotEqual(j.path(Path('/tmp')), main.path(Path('/tmp')))
                continue
            self.assertFalse(j.archive.is_relative_to(FITS))
            with self.assertRaisesRegex(ValueError, "archive"):
                fit_one(j, 'cpu', output=j.spec.root)

    def test_dry_run_does_not_create_files_or_start_workers(self):
        tasks = list(jobs(12))
        with patch("subprocess.run") as launch, patch.object(Path, "mkdir") as mkdir, redirect_stdout(
            StringIO()
        ) as log:
            run_batch(tasks, 3, 'cpu', dry_run=True)
        mkdir.assert_not_called()
        launch.assert_not_called()
        entry = ROOT / "scripts/fit/one.py"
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

    @patch("uncertainty.experiments.paired.frozen_split", return_value=dict(train=[2], validation=[3]))
    def test_model_number_is_not_enough_to_validate_a_checkpoint(self, split):
        job = next(jobs(12, 'xixi', 'low'))
        model, record = initialize('xixi', 'low', 'sampled', choice='depth', unit_weights=True)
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
