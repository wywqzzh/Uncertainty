"""Synthetic-only audit/TEST gating, paired simulations and analysis reuse."""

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

from uncertainty.bayesian_dynamic_decision import TrialTensors
from uncertainty.task import make_geometry, prepare_trials
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, default_config, save_result
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    SCHEMA, build_model, checkpoint_path,
)
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.analyze import (
    analyze, audit_validation, parameter_hash, simulate_frame,
)

MODULE = 'scripts.descriptive.bayesian_dynamic_decision.path_confidence.analyze'


class ConfidenceAnalysisTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        config = default_config()
        self.names = ['Xixi5_dedup', 'Xixi_mask_bhv-c0.0625_dedup']
        config['model'].update(kind='path_confidence', path_confidence=dict(
            threshold=.8, stop_temperature=.1, choice_temperature=.1),
            joint_contrast=dict(datasets=self.names, contrasts=['reference', '0.0625']))
        config['model']['belief']['memory_retention'] = .99
        self.model = build_model(config, self.geometry)
        rows = [dict(trial_id=101+i, node_values=np.resize(np.arange(1, 7), 14), fixation_seq=sequence,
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
                subsets={s: dict(trials=self.trials, sessions=np.array(['synthetic'] * 3)) for s in subsets})
            tensors[name] = {s: self.batch.to(device) for s in subsets}
        return data, tensors

    def args(self, root):
        return SimpleNamespace(output=root, group='xixi_bhv', forgetting=True,
                               device='cpu', seeds=[1234], batch_size=2, max_fixations=3)

    def test_audit_reads_only_validation_and_passes_exact_readout(self):
        with TemporaryDirectory() as directory, patch(MODULE + '.prepare_conditions', side_effect=self.prepare) as prepare:
            audit = audit_validation(self.model, self.record, 'cpu', Path(directory))
        self.assertEqual(prepare.call_args.args[1], ('validation',))
        self.assertTrue(all(row['passed'] for row in audit.values()))

    def test_failed_audit_never_opens_test(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_result(checkpoint_path(root, 'xixi_bhv', True), self.record)
            with patch(MODULE + '.audit_validation', side_effect=RuntimeError('TEST remains closed')), \
                    patch(MODULE + '.evaluate_test') as test:
                with self.assertRaisesRegex(RuntimeError, 'TEST remains closed'):
                    analyze(self.args(root))
                test.assert_not_called()

    def test_paired_simulation_and_cached_analysis_keep_parameters(self):
        original_load = joblib.load
        raw = {str(path) for path in DATASET_PATHS.values()}

        def load(path, *args, **kwargs):
            return self.frame.copy(deep=True) if str(path) in raw else original_load(path, *args, **kwargs)

        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            destination = checkpoint_path(root, 'xixi_bhv', True)
            save_result(destination, self.record)
            stack.enter_context(patch(MODULE + '.prepare_conditions', side_effect=self.prepare))
            stack.enter_context(patch(MODULE + '.joblib.load', side_effect=load))
            stack.enter_context(patch(MODULE + '.DDM_OUTPUT', root / 'absent_ddm'))
            for name in ('plot_history', 'plot_observation_summary', 'plot_predictions',
                         'plot_stop_probabilities', 'plot_confidence', 'plot_accuracy_summary', 'plot_count_summary'):
                stack.enter_context(patch(MODULE + '.' + name))
            before = parameter_hash(self.model)
            analyze(self.args(root))
            final = original_load(destination)
            self.assertEqual(final['evaluation_stage'], 'test_finalized')
            with patch(MODULE + '.evaluate_test') as test, patch(MODULE + '.simulate_frame') as simulation:
                analyze(self.args(root))
                test.assert_not_called()
                simulation.assert_not_called()
            self.assertEqual(before, parameter_hash(self.model))
            for name in self.names:
                generated = original_load(destination.parent / 'data' / name / 'simulation' /
                                          'stochastic_maxfix-3_seed-1234.joblib')
                np.testing.assert_array_equal(generated.trial_uid, self.frame.trial_uid)
                self.assertEqual(generated.node_values.tolist(), self.frame.node_values.tolist())
                self.assertTrue(generated.choice_valid.all())


if __name__ == '__main__':
    unittest.main()
