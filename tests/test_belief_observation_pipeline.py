"""Synthetic joint-fit and A/V/D boundary checks; never launch formal fitting."""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult
from scipy.special import softmax
import yaml

from scripts.descriptive.belief_prediction.observation import evaluate, fit
from uncertainty.benchmarks import belief_readout as br
from uncertainty.categorical import generative as cg, parse_model_config
from uncertainty.categorical.observation_variants import replay_beliefs
from uncertainty.task import make_geometry

try:
    import torch
except ImportError:
    torch = None


class ObservationPipelineTests(unittest.TestCase):
    def setUp(self):
        self.baseline = yaml.safe_load((fit.ROOT / 'scripts/descriptive/sequence/configs/baseline.yaml').read_text())
        self.model = parse_model_config(self.baseline['model'])
        self.geometry = make_geometry(1.)
        self.params = cg.CategoricalParams(.76, .18, 1.4, .006, -.007, .002, .001, -.001,
                                           (.001, -.002, .002), .001, beta_descendant=.001,
                                           beta_ancestor=-.001, beta_same_level=.001,
                                           beta_vertical_left=.002, beta_vertical_right=-.001)
        self.data = cg.CategoricalData(value_indices=np.stack((np.arange(14) % 6, np.arange(14)[::-1] % 6)),
            fixations=np.array([[1, 3, 1, 14], [2, 5, 2, -1]]), lengths=np.array([4, 3]),
            trial_ids=np.array([382, 489]))
        active = np.arange(4)[None, :] < self.data.lengths[:, None]
        current = np.zeros_like(self.data.fixations)
        current[:, 1:] = self.data.fixations[:, :-1]
        self.state = dict(data=self.data, geometry=self.geometry, config=self.model,
            sessions=np.array(['a', 'a']), active=active, targets=self.data.fixations[active], current=current[active])
        self.anchor = dict(config=deepcopy(self.baseline), params=asdict(self.params))
        self.replay = replay_beliefs(self.data, self.geometry, self.model, self.params)
        self.table, self.bias_names = br.categorical_bias_features(self.geometry, self.model)
        self.study = dict(seed=1234, initial_total=100, nll_tolerance=.01, dataset='synthetic',
                         output='/nonexistent/belief-observation-tests', base_config='scripts/descriptive/sequence/configs/baseline.yaml',
                         folds={'F1': {'train': ['a'], 'validation': ['b'], 'development': ['c']}})
        self.references = dict(anchor_selection={'sha256': 'anchor'}, source_selection={'sha256': 'readout'})

    def source(self, kind):
        if kind == 'R0':
            source = deepcopy(self.anchor)
            for name in fit.OBSERVATION_NAMES:
                source['config']['fit']['parameters'][name] = {'fixed': source['params'][name]}
            return source
        source = dict(model=kind, config=self.anchor['config'], anchor_params=asdict(self.params),
                      anchor_selection=self.references['anchor_selection'], regularization=.001,
                      interaction_center=None, columns=None, bias_names=self.bias_names)
        rng = np.random.default_rng(24)
        if kind == 'R5':
            inputs, hidden = br.NETWORK_SIZES[kind]
            shapes = ((hidden, inputs), (hidden,), (14, hidden), (14,))
            source['weights'] = {key: rng.normal(scale=.003, size=shape) for key, shape in zip(fit.NETWORK_KEYS, shapes)}
            source['bias_weights'] = np.zeros(12)
        else:
            if kind == 'R3':
                source['interaction_center'] = br.fit_interaction_center(self.replay.means, self.replay.entropy, self.geometry.paths)
            prepared = br.prepare_readout(kind, self.replay.means, self.replay.entropy, bias_features=self.table,
                                          current=self.replay.current, paths=self.geometry.paths,
                                          interaction_center=source['interaction_center'])
            source['columns'] = br.independent_feature_columns(prepared.features)
            source['theta'] = np.r_[rng.normal(scale=.003, size=len(source['columns'])), np.zeros(12)]
        return source

    def spec(self, kind):
        return fit.make_specification(kind, self.anchor, self.source(kind), self.baseline, self.state)

    def payload(self, specification, variant, values):
        size = 3 + (variant != 'O0')
        return dict(specification, params=dict(specification['base_params'], **dict(zip(fit.OBSERVATION_NAMES, values[:3]))),
                    variant=variant, strength=float(values[3]) if size == 4 else 1., theta=values[size:])

    def test_all_nested_endpoints_reproduce_frozen_sources(self):
        for kind in fit.READOUTS:
            spec = self.spec(kind)
            if kind == 'R0':
                run = cg.run_model(self.data, self.geometry, self.model, self.params)
                expected = run.fixation_probabilities[self.state['active']]
            else:
                state = dict(self.state, means=self.replay.means, entropy=self.replay.entropy, belief=self.replay.beliefs)
                expected = softmax(fit.readout_predict(self.source(kind), state), axis=1)
            for variant in fit.VARIANTS:
                with self.subTest(kind=kind, variant=variant):
                    values = fit.initial_values(spec, variant, 0, 1234)
                    result = self.payload(spec, variant, values)
                    np.testing.assert_allclose(softmax(fit.predict(result, self.state), axis=1), expected, atol=2e-14)

    def test_baseline_bounds_fixed_statistics_and_lhs_prefix(self):
        for kind in ('R0', 'R1', 'R2', 'R3'):
            spec = self.spec(kind)
            self.assertEqual(spec['observation_bounds'], [tuple(self.baseline['fit']['parameters'][name]['bounds'])
                                                          for name in fit.OBSERVATION_NAMES])
            self.assertEqual(spec['regularization'], 0. if kind == 'R0' else .001)
            if kind == 'R3':
                np.testing.assert_array_equal(spec['interaction_center'], self.source(kind)['interaction_center'])
                np.testing.assert_array_equal(spec['columns'], self.source(kind)['columns'])
            for index in (1, 19, 99):
                original = fit.initial_values(spec, 'O0', index, 1234)
                for variant in ('Oc', 'Op', 'Oconf', 'Orep'):
                    values = fit.initial_values(spec, variant, index, 1234)
                    np.testing.assert_array_equal(np.r_[values[:3], values[4:]], original)
                    np.testing.assert_array_equal(values, fit.initial_values(spec, variant, index, 1234))
                    for value, (low, high) in zip(values, fit.parameter_layout(spec, variant)[1]):
                        self.assertGreaterEqual(value, -1 if low is None else low)
                        self.assertLessEqual(value, 1 if high is None else high)
        with self.assertRaises(ValueError):
            fit.initial_values(self.spec('R0'), 'O0', 100, 1234)

    def check_gradient(self, kind, variant, indices=None):
        spec = self.spec(kind)
        values = fit.initial_values(spec, variant, 0, 1234)
        if variant != 'O0':
            values[3] = 1.1 if variant == 'Orep' else .6
        objective = fit.make_objective(self.state, spec, variant)
        loss, gradient = objective(values)
        self.assertTrue(np.isfinite(loss))
        if indices is None:
            indices = range(len(values))
        for index in indices:
            step = 2e-6 * max(1., abs(values[index]))
            plus, minus = values.copy(), values.copy()
            plus[index] += step
            minus[index] -= step
            numerical = (objective(plus)[0] - objective(minus)[0]) / (2 * step)
            self.assertAlmostEqual(gradient[index], numerical, delta=3e-5)

    def test_joint_structured_gradients_include_observations_and_gamma(self):
        for kind in ('R0', 'R1', 'R2', 'R3'):
            with self.subTest(kind=kind):
                self.check_gradient(kind, 'Op')
        for variant in ('O0', 'Oc', 'Oconf', 'Orep'):
            with self.subTest(variant=variant):
                self.check_gradient('R0', variant, range(3 + (variant != 'O0')))

    def test_cached_base_is_not_overwritten_by_probes_or_refit_statistics(self):
        spec = self.spec('R3')
        values = fit.initial_values(spec, 'Op', 0, 1234)
        values[3] = .6
        with patch.object(fit, 'replay_beliefs', wraps=replay_beliefs) as replay, \
                patch.object(br, 'fit_interaction_center', side_effect=AssertionError('must not refit center')):
            objective = fit.make_objective(self.state, spec, 'Op')
            original = objective(values)
            changed = values.copy()
            changed[4:] += .0001
            objective(changed)
            repeated = objective(values)
        base_calls = [call for call in replay.call_args_list
                      if tuple(getattr(call.args[3], name) for name in fit.OBSERVATION_NAMES) == tuple(values[:3])
                      and call.args[5] == values[3]]
        self.assertEqual(len(base_calls), 1)
        self.assertEqual(replay.call_count, 1 + 3 * 8)
        self.assertEqual(original[0], repeated[0])
        np.testing.assert_array_equal(original[1], repeated[1])

    def test_nested_loss_scale_and_boundary_probes(self):
        for kind in ('R0', 'R3'):
            spec = self.spec(kind)
            for variant in fit.VARIANTS:
                values = fit.initial_values(spec, variant, 0, 1234)
                loss, gradient = fit.make_objective(self.state, spec, variant)(values)
                result = self.payload(spec, variant, values)
                expected = br.logit_loss_gradient(fit.predict(result, self.state), self.state['targets'])[0]
                width = len(spec['initial_theta']) - 12
                if kind != 'R0':
                    expected += spec['regularization'] * np.square(spec['initial_theta'][:width]).mean()
                self.assertAlmostEqual(loss, expected + .01 * values[2])
                self.assertTrue(np.isfinite(gradient).all())

    @unittest.skipIf(torch is None, 'R5 fitting requires optional CPU torch')
    def test_r5_torch_joint_gradients_and_numpy_replay(self):
        spec = self.spec('R5')
        values = fit.initial_values(spec, 'Oc', 0, 1234)
        values[3] = .6
        self.check_gradient('R5', 'Oc', [0, 1, 2, 3, 4, 451, 466, 701, len(values)-1])
        loss, _ = fit.make_objective(self.state, spec, 'Oc')(values)
        result = self.payload(spec, 'Oc', values)
        expected = br.logit_loss_gradient(fit.predict(result, self.state), self.state['targets'])[0]
        expected += .001 * np.square(values[4:-12]).mean() + .01 * values[2]
        self.assertAlmostEqual(loss, expected, places=12)

    def run_fit(self, smoke, variant='Oc', kind='R0'):
        source = self.source(kind)
        loaded = []

        def state_loader(study, fold, subset, config, limit):
            loaded.append((subset, limit))
            self.assertIn(subset, ('train', 'validation'))
            return self.state

        def optimizer(objective, initial, **kwargs):
            self.assertTrue(kwargs['jac'])
            self.assertEqual(kwargs['options']['maxiter'], 3 if smoke else 1000)
            # Persistence tests never optimize or launch formal fits.
            return OptimizeResult(x=initial.copy(), success=False, message='synthetic limit', nit=0, nfev=1)

        with patch.object(fit.common, 'load_study', return_value=self.study), \
                patch.object(fit, 'load_sources', return_value=(self.anchor, source, self.baseline, self.references)), \
                patch.object(fit, 'load_state', side_effect=state_loader), \
                patch.object(fit, 'minimize', side_effect=optimizer), \
                patch.object(fit.common, 'code_commit', return_value='synthetic'), \
                patch.object(fit.common, 'atomic_save') as save:
            summary = fit.fit_one(('unused.yaml', 'F1', kind, variant, 0, smoke))
        self.assertEqual(loaded, [('train', 3 if smoke else None), ('validation', 3 if smoke else None)])
        self.assertFalse(summary['converged'])
        return save

    def test_smoke_never_writes_or_loads_development(self):
        for kind in ('R0', 'R1', 'R2', 'R3'):
            self.run_fit(True, kind=kind).assert_not_called()

    def test_compact_saved_payload_replays_and_retains_nonconvergence(self):
        for kind in ('R0', 'R3'):
            save = self.run_fit(False, kind=kind)
            save.assert_called_once()
            payload, path = save.call_args.args
            self.assertEqual(payload['schema'], 'belief-observation-v1')
            self.assertEqual(payload['model'], f'{kind}-Oc')
            self.assertIn('03_observation', str(path))
            self.assertEqual(path.suffix, '.joblib')
            self.assertNotIn('development', payload)
            self.assertFalse(set(payload) & {'beliefs', 'features', 'logits'})
            self.assertEqual(payload['basis_statistics'], 'fixed from frozen source A')
            self.assertAlmostEqual(payload['objective'], payload['objective_mean'] * 7)
            actual = fit.metrics(fit.predict(payload, self.state), self.state)
            self.assertEqual(actual['eye_nll_mean'], payload['train']['eye_nll_mean'])

    def test_real_synthetic_optimizer_smoke(self):
        with patch.object(fit.common, 'load_study', return_value=self.study), \
                patch.object(fit, 'load_sources', return_value=(self.anchor, self.source('R0'), self.baseline, self.references)), \
                patch.object(fit, 'load_state', return_value=self.state) as loader, \
                patch.object(fit.common, 'code_commit', return_value='synthetic'), \
                patch.object(fit.common, 'atomic_save') as save:
            summary = fit.fit_one(('unused.yaml', 'F1', 'R0', 'Orep', 0, True))
        self.assertTrue(np.isfinite(summary['objective']))
        self.assertEqual([call.args[2] for call in loader.call_args_list], ['train', 'validation'])
        save.assert_not_called()

    def test_cli_defaults_lhs_budget_and_missing_frozen_source(self):
        with patch.object(fit.common, 'load_study', return_value=self.study), \
                patch.object(fit, 'load_sources', return_value=(self.anchor, self.source('R0'), self.baseline, self.references)), \
                patch.object(fit.common, 'result_path', wraps=fit.common.result_path) as paths, \
                patch.object(fit, 'fit_one') as worker, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(fit.main(['--folds', 'F1', '--variants', 'O0', '--dry-run']), 0)
        self.assertEqual(paths.call_count, 20)
        self.assertIn('pending=20', output.getvalue())
        worker.assert_not_called()
        with patch.object(fit.common, 'load_study', return_value=self.study), \
                patch.object(fit, 'load_sources', side_effect=FileNotFoundError('selection')), \
                patch.object(fit, 'load_state') as loader:
            with self.assertRaises(FileNotFoundError):
                fit.main(['--folds', 'F1', '--dry-run'])
        loader.assert_not_called()

    def test_confirmation_source_stages_preserve_original_anchor(self):
        anchor = dict(self.anchor, model='anchor', fold='F1', study=self.study)
        for kind, stage in (('R0', '00_baseline_confirm'), ('R5', '01_readout_confirm')):
            source = dict(self.source(kind), model=kind, fold='F1', study=self.study)
            with patch.object(fit.common, 'load_selected', side_effect=[anchor, source]) as selected, \
                    patch.object(fit.joblib, 'load', side_effect=[self.references['anchor_selection'], self.references['source_selection']]) as files:
                _, _, _, refs = fit.load_sources(self.study, 'F1', kind, '01_readout_confirm', '00_baseline_confirm')
            self.assertEqual(selected.call_args_list[0].args[1:3], ('00_baseline', 'anchor'))
            self.assertEqual(selected.call_args_list[1].args[1:3], (stage, kind))
            self.assertIn(stage, str(files.call_args_list[1].args[0]))
            self.assertEqual(refs['source_stage'], stage)
            self.assertEqual(refs['source_selection'], self.references['source_selection'])
        with patch.object(fit.common, 'load_study', return_value=self.study), \
                patch.object(fit, 'load_sources', return_value=(self.anchor, self.source('R0'), self.baseline, self.references)) as sources, \
                patch.object(fit, 'fit_one') as worker, redirect_stdout(io.StringIO()):
            fit.main(['--folds', 'F1', '--variants', 'O0', '--smoke-test', '--max-workers', '1',
                      '--source-readout-stage', '01_readout_confirm', '--source-baseline-stage', '00_baseline_confirm'])
        self.assertEqual(sources.call_args.args[-2:], ('01_readout_confirm', '00_baseline_confirm'))
        self.assertEqual(worker.call_args.args[-2:], ('01_readout_confirm', '00_baseline_confirm'))

    def test_evaluation_barrier_before_any_development_access(self):
        spec = self.spec('R0')
        result = dict(self.payload(spec, 'O0', fit.initial_values(spec, 'O0', 0, 1234)),
                      study=self.study, fold='F1')
        with patch.object(evaluate.common, 'load_study', return_value=self.study), \
                patch.object(evaluate.common, 'load_selected', side_effect=[result, FileNotFoundError('Oc not frozen')]), \
                patch.object(evaluate.joblib, 'load', return_value={'sha256': 'selected'}), \
                patch.object(evaluate, 'load_state') as loader, \
                patch.object(evaluate.common, 'atomic_save') as save:
            with self.assertRaises(FileNotFoundError):
                evaluate.main(['--folds', 'F1', '--readouts', 'R0', '--variants', 'O0', 'Oc'])
        loader.assert_not_called()
        save.assert_not_called()

    def test_resume_rejects_wrong_model_identity(self):
        saved = self.run_fit(False).call_args.args[0]
        saved['model'] = 'R1-Oc'
        with patch.object(fit.common, 'load_study', return_value=self.study), \
                patch.object(fit, 'load_sources', return_value=(self.anchor, self.source('R0'), self.baseline, self.references)), \
                patch.object(Path, 'exists', return_value=True), \
                patch.object(fit.joblib, 'load', return_value=saved), \
                patch.object(fit, 'fit_one') as worker:
            with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
                fit.main(['--folds', 'F1', '--readouts', 'R0', '--variants', 'Oc', '--count', '1', '--dry-run'])
        worker.assert_not_called()

    def test_evaluation_rejects_changed_saved_selection(self):
        saved = self.run_fit(False).call_args.args[0]
        def load(path):
            return {'sha256': 'current'} if path.name == 'selection.joblib' else {'selection': {'sha256': 'old'}}
        with patch.object(evaluate.common, 'load_study', return_value=self.study), \
                patch.object(evaluate.common, 'load_selected', return_value=saved), \
                patch.object(evaluate.joblib, 'load', side_effect=load), \
                patch.object(Path, 'exists', return_value=True), \
                patch.object(evaluate, 'load_state') as loader:
            with self.assertRaisesRegex(ValueError, 'Frozen evaluation mismatch'):
                evaluate.main(['--folds', 'F1', '--readouts', 'R0', '--variants', 'Oc'])
        loader.assert_not_called()

    def test_evaluation_after_barrier_uses_saved_observation_replay(self):
        saved = self.run_fit(False).call_args.args[0]
        events = []

        def selected(study, stage, name, fold):
            events.append(name)
            variant = name.split('-')[1]
            return dict(saved, model=name, variant=variant, strength=fit.VARIANTS[variant][1])

        def load(study, fold, subset, config):
            self.assertEqual(events[:2], ['R0-O0', 'R0-Oc'])
            self.assertEqual(subset, 'development')
            events.append('D')
            return self.state

        with patch.object(evaluate.common, 'load_study', return_value=self.study), \
                patch.object(evaluate.common, 'load_selected', side_effect=selected), \
                patch.object(evaluate.joblib, 'load', return_value={'sha256': 'selected'}), \
                patch.object(evaluate, 'load_state', side_effect=load), \
                patch.object(evaluate.common, 'atomic_save') as save, redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main(['--folds', 'F1', '--variants', 'O0', 'Oc']), 0)
        self.assertEqual(save.call_count, 2)
        self.assertTrue(all('development' in call.args[0] for call in save.call_args_list))


if __name__ == '__main__':
    unittest.main()
