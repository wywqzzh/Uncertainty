"""Independent acceptance-plus-gain audit, TEST gate and paired cached analysis."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.task import make_geometry, prepare_trials
from uncertainty.bayesian_dynamic_decision import TrialTensors
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, default_config, save_result
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import METRICS, SCHEMA, build_model, checkpoint_path
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.analyze import (
    analyze, audit_validation, diagnose_validation, numpy_values, parameter_hash,
)

MODULE = 'scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.analyze'


class AcceptanceGainAnalysisTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        self.names = ['Xixi5_dedup', 'Xixi_mask_bhv-c0.0625_dedup']
        config = default_config()
        config['model'].update(kind='acceptance_gain', acceptance_gain={},
            joint_contrast=dict(datasets=self.names, contrasts=['reference', '.0625']))
        config['model']['belief']['memory_retention'] = .99
        self.model = build_model(config, self.geometry)
        rows = [dict(trial_id=i, node_values=np.resize(np.arange(1, 7), 14), fixation_seq=sequence,
                     chosen_path=self.geometry.paths[i], optimal_path=self.geometry.paths[0])
                for i, sequence in enumerate(([], [1], [2, 5]))]
        self.trials = prepare_trials(rows, self.geometry)
        self.batch = TrialTensors.from_trials(self.trials, self.geometry, range(1, 7))
        self.frame = pd.DataFrame([dict(trial_uid=row['trial_id'], session_id='synthetic',
            node_values=tuple(row['node_values']), fixation_seq=tuple(row['fixation_seq']),
            chosen_path=tuple(row['chosen_path']), choice_valid=True, trial_error=6) for row in rows])
        self.record = dict(schema_version=SCHEMA, config=config, stop_reason='max_epochs',
            best_epoch=1, epochs=1, evaluation_stage='validation_only', fit_seed=1234,
            state_dict={name: value.detach().numpy().copy() for name, value in self.model.state_dict().items()})

    def prepare(self, record, subsets, device, trial_limit=None):
        data, tensors = {}, {}
        for name in self.names:
            data[name] = dict(geometry=self.geometry,
                subsets={s: dict(trials=self.trials, sessions=np.array(['synthetic']*3)) for s in subsets})
            tensors[name] = {s: self.batch.to(device) for s in subsets}
        return data, tensors

    def args(self, root):
        return SimpleNamespace(output=root, group='xixi_bhv', forgetting=True,
                               device='cpu', seeds=[1234], batch_size=2, max_fixations=3, compare_with=None)

    def test_numpy_enumeration_matches_torch_gain_stop_and_choice(self):
        states = torch.randn(4, 14, 6, dtype=torch.float64).softmax(-1)
        previous = torch.tensor([0, 1, 7, 14])
        values = numpy_values(self.model, states.numpy(), previous.numpy())
        fixation, stop, choice = self.model.decision_logits(states, previous)
        np.testing.assert_allclose(values['node_gain'], self.model.node_gains(states).detach().numpy(), atol=3e-15, rtol=2e-13)
        np.testing.assert_allclose(values['stop_probability'], stop.softmax(-1)[:, 1].detach().numpy(), atol=3e-13, rtol=2e-13)
        np.testing.assert_allclose(values['conditional_choice'], choice.softmax(-1).detach().numpy(), atol=3e-14, rtol=2e-13)

    def test_progress_numpy_and_batched_validation_audit(self):
        self.record['config']['model']['acceptance_gain']['progress_weight'] = .3
        self.model = build_model(self.record['config'], self.geometry)
        states = torch.randn(4, 14, 6, dtype=torch.float64).softmax(-1)
        previous = torch.tensor([0, 1, 7, 14])
        completed = torch.tensor([0, 1, 5, 8])
        values = numpy_values(self.model, states.numpy(), previous.numpy(), completed_fixations=completed.numpy())
        _, stop, _ = self.model.decision_logits(states, previous, completed_fixations=completed)
        np.testing.assert_allclose(values['progress_term'], completed.numpy()*.3)
        np.testing.assert_allclose(values['stop_probability'], stop.softmax(-1)[:, 1].detach().numpy(), atol=3e-13)
        with TemporaryDirectory() as directory, patch(MODULE+'.prepare_conditions', side_effect=self.prepare):
            audits = audit_validation(self.model, self.record, 'cpu', Path(directory))
        self.assertTrue(all(row['passed'] for row in audits.values()))

    def test_validation_audit_never_loads_test(self):
        with TemporaryDirectory() as directory, patch(MODULE+'.prepare_conditions', side_effect=self.prepare) as prepare:
            audits = audit_validation(self.model, self.record, 'cpu', Path(directory))
        self.assertEqual(prepare.call_args.args[1], ('validation',))
        self.assertTrue(all(row['passed'] for row in audits.values()))

    def test_confirmation_numpy_and_validation_audit(self):
        self.record['config']['model']['acceptance_gain']['confirmation_weight'] = 2.
        self.model = build_model(self.record['config'], self.geometry)
        states = torch.randn(4, 14, 6, dtype=torch.float64).softmax(-1)
        previous = torch.tensor([0, 1, 7, 14])
        values = numpy_values(self.model, states.numpy(), previous.numpy())
        _, stop, _ = self.model.decision_logits(states, previous)
        expected = self.model.confirmation(states).detach().numpy()
        np.testing.assert_allclose(values['confirmation'], expected, atol=1e-15)
        np.testing.assert_allclose(values['confirmation_term'], 2.*expected, atol=2e-15)
        np.testing.assert_allclose(values['stop_probability'], stop.softmax(-1)[:, 1].detach().numpy(), atol=3e-13)
        with TemporaryDirectory() as directory, patch(MODULE+'.prepare_conditions', side_effect=self.prepare):
            audits = audit_validation(self.model, self.record, 'cpu', Path(directory))
        self.assertTrue(all(row['passed'] for row in audits.values()))

    def test_failed_audit_keeps_test_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_result(checkpoint_path(root, 'xixi_bhv', True), self.record)
            with patch(MODULE+'.audit_validation', side_effect=RuntimeError('TEST remains closed')), \
                    patch(MODULE+'.evaluate_test') as evaluate:
                with self.assertRaisesRegex(RuntimeError, 'TEST remains closed'):
                    analyze(self.args(root))
                evaluate.assert_not_called()

    def test_early_validation_report_does_not_open_test_or_simulate(self):
        metrics = dict.fromkeys(METRICS, 0.)
        metrics['stop_confusion'] = np.array([[3, 0], [3, 0]])
        self.record['validation'] = dict(mean=dict.fromkeys(METRICS, 0.),
            conditions={name: metrics for name in self.names})
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            destination = checkpoint_path(root, 'xixi_bhv', True)
            save_result(destination, self.record)
            prepare = stack.enter_context(patch(MODULE+'.prepare_conditions', side_effect=self.prepare))
            evaluate = stack.enter_context(patch(MODULE+'.evaluate_test'))
            simulate = stack.enter_context(patch(MODULE+'.simulate_frame'))
            for name in ('plot_history', 'plot_component_summary', 'plot_component_trials', 'plot_stop_probabilities',
                         'plot_predictions', 'plot_accuracy_summary'):
                stack.enter_context(patch(MODULE+'.'+name))
            diagnose_validation(self.args(root))
            self.assertTrue(all(call.args[1] == ('validation',) for call in prepare.call_args_list))
            evaluate.assert_not_called()
            simulate.assert_not_called()
            self.assertEqual(joblib.load(destination)['evaluation_stage'], 'validation_only')
            self.assertTrue((destination.parent/'validation'/'metrics.csv').exists())

    def test_cached_analysis_preserves_paired_tasks_and_parameters(self):
        original_load = joblib.load
        raw = {str(path) for path in DATASET_PATHS.values()}

        def load(path, *args, **kwargs):
            return self.frame.copy(deep=True) if str(path) in raw else original_load(path, *args, **kwargs)

        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            destination = checkpoint_path(root, 'xixi_bhv', True)
            save_result(destination, self.record)
            stack.enter_context(patch(MODULE+'.prepare_conditions', side_effect=self.prepare))
            stack.enter_context(patch(MODULE+'.joblib.load', side_effect=load))
            for name in ('plot_history', 'plot_observation_summary', 'plot_predictions', 'plot_stop_probabilities',
                         'plot_component_trials', 'plot_accuracy_summary', 'plot_count_summary', 'plot_component_summary'):
                stack.enter_context(patch(MODULE+'.'+name))
            before = parameter_hash(self.model)
            analyze(self.args(root))
            final = original_load(destination)
            self.assertEqual(final['evaluation_stage'], 'test_finalized')
            with patch(MODULE+'.evaluate_test') as evaluate, patch(MODULE+'.simulate_frame') as simulation:
                analyze(self.args(root))
                evaluate.assert_not_called()
                simulation.assert_not_called()
            self.assertEqual(before, parameter_hash(self.model))
            for name in self.names:
                generated = original_load(destination.parent/'data'/name/'simulation'/'stochastic_maxfix-3_seed-1234.joblib')
                np.testing.assert_array_equal(generated.trial_uid, self.frame.trial_uid)
                self.assertEqual(generated.node_values.tolist(), self.frame.node_values.tolist())
                self.assertTrue(generated.choice_valid.all())
                details = original_load(destination.parent/'data'/name/'test_decision_details.joblib')
                self.assertEqual(details['node_gain'].shape, (3, 3, 14))
                self.assertEqual(details['exploration_gain'].shape, (3, 3))
                np.testing.assert_allclose(details['stop_score'],
                    details['bias_term']+details['acceptance_term']+details['gain_term'], equal_nan=True)
                active = np.arange(3)[None] <= self.trials.lengths[:, None]
                np.testing.assert_allclose(details['commitment_probability'][active].sum(-1),
                                           details['stop_probability'][active], atol=1e-14, rtol=1e-14)


if __name__ == '__main__':
    unittest.main()
