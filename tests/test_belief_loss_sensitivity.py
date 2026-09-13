"""Synthetic sensitivity checks; no formal fitting or real D access."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult

import test_belief_observation_pipeline as observation_tests
from scripts.descriptive.belief_prediction.observation import fit as obs
from scripts.descriptive.belief_prediction.sensitivity import fit, evaluate
from uncertainty.benchmarks import belief_readout as br


class LossSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.fixture = observation_tests.ObservationPipelineTests()
        self.fixture.setUp()

    def check_objective(self, kind):
        f = self.fixture
        spec = f.spec(kind)
        values = obs.initial_values(spec, 'Oc', 0, 1234)
        values[3] = .6
        zero = obs.make_objective(f.state, spec, 'Oc', accuracy_lambda=0.)
        original = obs.make_objective(f.state, spec, 'Oc')
        explicit = obs.make_objective(f.state, spec, 'Oc', accuracy_lambda=2.)
        np.testing.assert_array_equal(original(values)[1], explicit(values)[1])
        self.assertEqual(original(values)[0], explicit(values)[0])
        loss, gradient = zero(values)
        logits = obs.predict(f.payload(spec, 'Oc', values), f.state)
        expected = br.logit_loss_gradient(logits, f.state['targets'], accuracy_lambda=0.)[0] + .01 * values[2]
        if kind == 'R5':
            expected += spec['regularization'] * np.square(values[4:-12]).mean()
        self.assertAlmostEqual(loss, expected, places=12)
        self.assertGreater(original(values)[0], loss)
        indices = range(len(values)) if kind == 'R0' else [0, 1, 2, 3, 4, 451, 466, 701, len(values)-1]
        for index in indices:
            step = 2e-6 * max(1., abs(values[index]))
            plus, minus = values.copy(), values.copy()
            plus[index] += step
            minus[index] -= step
            numerical = (zero(plus)[0] - zero(minus)[0]) / (2 * step)
            self.assertAlmostEqual(gradient[index], numerical, delta=3e-5)

    def test_r0_zero_accuracy_joint_gradient_and_unchanged_default(self):
        self.check_objective('R0')

    @unittest.skipIf(observation_tests.torch is None, 'optional CPU torch')
    def test_r5_zero_accuracy_joint_gradient_l2_and_unchanged_default(self):
        self.check_objective('R5')

    def sources(self, kind='R0', winner=None):
        f = self.fixture
        refs = dict(f.references, source_stage='00_baseline_confirm' if kind == 'R0' else '01_readout_confirm',
                    source_readout_stage='01_readout_confirm', source_baseline_stage='00_baseline_confirm',
                    anchor_stage='00_baseline', source_observation_stage=None, observation_selection=None)
        return f.anchor, f.source(kind), f.baseline, refs, winner

    def run_fit(self, smoke, kind='R0', real_optimizer=False):
        f = self.fixture
        def optimizer(objective, initial, **kwargs):
            self.assertTrue(kwargs['jac'])
            self.assertEqual(kwargs['options']['maxiter'], 3 if smoke else 1000)
            self.assertEqual(len(kwargs['bounds']), len(initial))
            return OptimizeResult(x=initial.copy(), success=False, message='synthetic', nit=0, nfev=1)
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'load_sources', return_value=self.sources(kind)) as sources, \
                patch.object(obs, 'load_state', return_value=f.state) as loader, \
                patch.object(obs, 'make_objective', wraps=obs.make_objective) as objective, \
                patch.object(fit, 'minimize', side_effect=fit.minimize if real_optimizer else optimizer), \
                patch.object(fit.common, 'code_commit', return_value='synthetic'), \
                patch.object(fit.common, 'atomic_save') as save:
            summary = fit.fit_one(('unused.yaml', 'F1', kind, 'O0', 0, smoke))
        self.assertEqual([c.args[2] for c in loader.call_args_list], ['train', 'validation'])
        self.assertTrue(all(c.args[-1] == (3 if smoke else None) for c in loader.call_args_list))
        self.assertEqual(objective.call_args.kwargs, {'accuracy_lambda': 0.})
        self.assertEqual(sources.call_args.args[-3:], ('01_readout_confirm', '00_baseline_confirm', None))
        self.assertTrue(np.isfinite(summary['objective']))
        return save

    def test_real_synthetic_smoke_loads_only_av_and_never_saves(self):
        self.run_fit(True, real_optimizer=True).assert_not_called()

    def test_compact_persistence_replays_retains_penalties_and_status(self):
        f = self.fixture
        save = self.run_fit(False)
        save.assert_called_once()
        result, path = save.call_args.args
        self.assertIn(fit.STAGE, str(path))
        self.assertEqual(result['loss_settings'], fit.LOSS_SETTINGS)
        self.assertEqual(result['regularization'], 0.)
        self.assertFalse(result['converged'])
        self.assertFalse(set(result) & {'development', 'beliefs', 'features', 'logits'})
        self.assertAlmostEqual(result['objective'], result['objective_mean'] * 7)
        np.testing.assert_array_equal(result['initial_values'], obs.initial_values(f.spec('R0'), 'O0', 0, 1234))
        replay = obs.metrics(obs.predict(result, f.state), f.state)
        self.assertEqual(replay['eye_nll_mean'], result['train']['eye_nll_mean'])
        fit.validate_result(result, f.study, 'F1', 'R0', 'O0', self.sources()[3], f.baseline, 1234)
        for update in ({'stage': obs.STAGE}, {'loss_settings': dict(fit.LOSS_SETTINGS, accuracy_lambda=2.)},
                       {'source_selection': {'sha256': 'changed'}}, {'fit_seed': 99}):
            with self.assertRaises(ValueError):
                fit.validate_result(dict(result, **update), f.study, 'F1', 'R0', 'O0',
                                    self.sources()[3], f.baseline, 1234)

    @unittest.skipIf(observation_tests.torch is None, 'optional CPU torch')
    def test_r5_runner_reuses_source_regularization(self):
        result = self.run_fit(False, 'R5').call_args.args[0]
        self.assertEqual(result['regularization'], .001)
        self.assertAlmostEqual(result['objective_mean'], result['train']['eye_nll_mean']
                               + .01 * result['params']['gamma'] + .001 * np.square(result['theta'][:-12]).mean())

    def test_initialization_reuses_lhs_and_optional_observation_winner(self):
        f = self.fixture
        for kind in fit.READOUTS:
            for index in (0, 1, 19):
                spec, initial = fit.specification_and_initial(kind, 'O0', self.sources(kind), f.state, index, 1234)
                np.testing.assert_array_equal(initial, obs.initial_values(f.spec(kind), 'O0', index, 1234))
            winner = dict(f.payload(spec, 'Oc', obs.initial_values(spec, 'Oc', 0, 1234)), strength=.4)
            winner['params']['gamma'] = 1.2
            winner['theta'] = winner['theta'] + .0001
            updated, initial = fit.specification_and_initial(kind, 'Oc', self.sources(kind, winner), f.state, 0, 1234)
            self.assertEqual(initial[2], 1.2)
            self.assertEqual(initial[3], .4)
            np.testing.assert_array_equal(initial[4:], winner['theta'])
            _, lhs = fit.specification_and_initial(kind, 'Oc', self.sources(kind, winner), f.state, 19, 1234)
            np.testing.assert_array_equal(lhs, obs.initial_values(spec, 'Oc', 19, 1234))

    def test_source_confirmation_forwarding_and_observation_provenance(self):
        f = self.fixture
        sources = self.sources()
        spec = f.spec('R0')
        winner = dict(f.payload(spec, 'Oc', obs.initial_values(spec, 'Oc', 0, 1234)),
            schema='belief-observation-v1', model='R0-Oc', study=f.study, fold='F1', config=f.anchor['config'],
            anchor_selection=sources[3]['anchor_selection'], source_selection=sources[3]['source_selection'],
            loss_settings=dict(fit.LOSS_SETTINGS, accuracy_lambda=2.))
        with patch.object(obs, 'load_sources', return_value=sources[:4]) as loader, \
                patch.object(fit.common, 'load_selected', return_value=winner), \
                patch.object(fit.joblib, 'load', return_value={'sha256': 'winner'}):
            loaded = fit.load_sources(f.study, 'F1', 'R0', 'Oc', source_observation_stage='03_observation_confirm')
            self.assertEqual(loader.call_args.args[-2:], ('01_readout_confirm', '00_baseline_confirm'))
            self.assertEqual(loaded[3]['observation_selection'], {'sha256': 'winner'})
            winner['source_selection'] = {'sha256': 'wrong-source'}
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                fit.load_sources(f.study, 'F1', 'R0', 'Oc', source_observation_stage='03_observation_confirm')

    def test_default_paired_twenty_starts_and_resume_guard(self):
        f = self.fixture
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'load_sources', return_value=self.sources()), \
                patch.object(fit.common, 'result_path', wraps=fit.common.result_path) as paths, \
                patch.object(fit, 'fit_one') as worker, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(fit.main(['--folds', 'F1', '--dry-run']), 0)
        self.assertEqual(paths.call_count, 40)
        self.assertIn('pending=40', output.getvalue())
        worker.assert_not_called()
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'load_sources', side_effect=FileNotFoundError('source not frozen')), \
                patch.object(obs, 'load_state') as loader:
            with self.assertRaises(FileNotFoundError):
                fit.main(['--folds', 'F1', '--dry-run'])
        loader.assert_not_called()

    def test_select_uses_existing_validation_rule_not_pure_nll(self):
        low = dict(validation=dict(eye_nll_mean=1., eye_top1=.4), parameter_count=14, fit_seed=1234)
        high = dict(validation=dict(eye_nll_mean=1.009, eye_top1=.5), parameter_count=14, fit_seed=1235)
        self.assertIs(fit.common.select_result([low, high], .01), high)
        f = self.fixture
        result = self.run_fit(False).call_args.args[0]
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'load_sources', return_value=self.sources()), \
                patch.object(Path, 'exists', return_value=True), \
                patch.object(fit.joblib, 'load', return_value=result), \
                patch.object(fit.common, 'freeze_selection', return_value=result) as freeze, \
                patch.object(fit, 'fit_one') as worker, redirect_stdout(io.StringIO()):
            fit.main(['--folds', 'F1', '--readouts', 'R0', '--count', '1', '--select'])
        freeze.assert_called_once_with(f.study, fit.STAGE, 'R0-O0', 'F1', 1)
        worker.assert_not_called()

    def test_evaluation_barrier_and_saved_observation_replay(self):
        f = self.fixture
        result = self.run_fit(False).call_args.args[0]
        sources = {('F1', 'R0', 'O0'): self.sources(), ('F1', 'R5', 'O0'): self.sources('R5')}
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'requested_sources', return_value=sources), \
                patch.object(fit.common, 'load_selected', side_effect=[result, FileNotFoundError('R5 not frozen')]), \
                patch.object(evaluate.joblib, 'load', return_value={'sha256': 'selection', 'count': 20}), \
                patch.object(obs, 'load_state') as loader:
            with self.assertRaises(FileNotFoundError):
                evaluate.main(['--folds', 'F1'])
        loader.assert_not_called()
        events = []
        def selected(study, stage, name, fold):
            events.append(name)
            readout = name.split('-')[0]
            return dict(result, model=name, readout=readout, **sources[fold, readout, 'O0'][3])
        def load_state(*args):
            self.assertEqual(events[:2], ['R0-O0', 'R5-O0'])
            self.assertEqual(args[2], 'development')
            events.append('D')
            return f.state
        logits = obs.predict(result, f.state)
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'requested_sources', return_value=sources), \
                patch.object(fit.common, 'load_selected', side_effect=selected), \
                patch.object(evaluate.joblib, 'load', return_value={'sha256': 'selection', 'count': 20}), \
                patch.object(obs, 'load_state', side_effect=load_state), \
                patch.object(obs, 'predict', return_value=logits) as predict, \
                patch.object(fit.common, 'atomic_save') as save, redirect_stdout(io.StringIO()):
            evaluate.main(['--folds', 'F1'])
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(save.call_count, 2)
        self.assertEqual(save.call_args.args[0]['loss_settings'], fit.LOSS_SETTINGS)

    def test_evaluation_rejects_stale_outputs_and_unpaired_budgets_before_d(self):
        f = self.fixture
        result = self.run_fit(False).call_args.args[0]
        sources = {('F1', 'R0', 'O0'): self.sources()}
        def stale(path):
            return ({'sha256': 'current', 'count': 20} if path.name == 'selection.joblib'
                    else {'selection': {'sha256': 'old', 'count': 20}})
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'requested_sources', return_value=sources), \
                patch.object(fit.common, 'load_selected', return_value=result), \
                patch.object(Path, 'exists', return_value=True), \
                patch.object(evaluate.joblib, 'load', side_effect=stale), \
                patch.object(obs, 'load_state') as loader:
            with self.assertRaisesRegex(ValueError, 'evaluation mismatch'):
                evaluate.main(['--folds', 'F1', '--readouts', 'R0'])
        loader.assert_not_called()
        sources['F1', 'R0', 'Oc'] = self.sources()
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'requested_sources', return_value=sources), \
                patch.object(fit.common, 'load_selected', side_effect=[result, dict(result, variant='Oc', model='R0-Oc')]), \
                patch.object(evaluate.joblib, 'load', side_effect=[{'count': 20}, {'count': 50}]), \
                patch.object(obs, 'load_state') as loader:
            with self.assertRaisesRegex(ValueError, 'same start budget'):
                evaluate.main(['--folds', 'F1', '--readouts', 'R0', '--variants', 'O0', 'Oc'])
        loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
