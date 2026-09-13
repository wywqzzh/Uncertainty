"""Frozen terminal choice heads and pipeline boundaries; synthetic/mocked fits only."""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from dataclasses import asdict, replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from scipy.special import logsumexp
import yaml

from scripts.descriptive.belief_prediction.choice import fit, evaluate
from uncertainty.benchmarks import choice_readout as cr
from uncertainty.categorical import generative as cg, parse_model_config
from uncertainty.categorical.decision import choice_score_gradient, path_features
from uncertainty.categorical.observation_variants import replay_beliefs
from uncertainty.task import make_geometry

try:
    import torch
except ImportError:
    torch = None


class ChoicePipelineTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((fit.ROOT / 'scripts/descriptive/sequence/configs/baseline.yaml').read_text())
        self.model = parse_model_config(self.config['model'])
        self.geometry = make_geometry(1.)
        self.params = cg.CategoricalParams(.76, .18, 1.4, .1, -.2, 0., 0., 0., (0., 0., 0.), 0.,
                                           beta_descendant=0., beta_ancestor=0., beta_same_level=0.,
                                           beta_vertical_left=0., beta_vertical_right=0.)
        self.data = cg.CategoricalData(
            value_indices=np.stack((np.arange(14) % 6, np.arange(14)[::-1] % 6, (np.arange(14)+2) % 6)),
            fixations=np.array([[-1, -1, -1], [1, 3, -1], [2, 5, 2]]), lengths=np.array([0, 2, 3]),
            trial_ids=np.array([31, 54, 68]), chosen_paths=self.geometry.paths[[2, 0, 7]])
        self.frame = SimpleNamespace(session_id=np.array(['a', 'a', 'b']))
        self.study = dict(seed=1234, initial_total=100, dataset='synthetic', output='exploration/choice-test',
                         folds={'F1': {'train': ['a'], 'validation': ['b'], 'development': ['c']}})
        self.source = dict(schema='belief-prediction-v1', model='R0', fold='F1', study=self.study,
                           config=self.config, params=asdict(self.params))
        self.recipe = fit.exploration_recipe(self.source)
        self.reference = {'sha256': 'frozen-exploration'}
        self.state = self.prepare()
        self.source_stage, self.source_model = '00_baseline_confirm', 'R0'

    def prepare(self, recipe=None, data=None):
        with patch.object(fit.common, 'load_data', return_value=(self.data if data is None else data,
                                                                self.geometry, self.model, self.frame)):
            return fit.load_state(self.study, 'F1', 'train', self.recipe if recipe is None else recipe)

    def result(self, kind='linear', seed=1234):
        result = dict(schema='belief-choice-v1', model=fit.model_name(self.source_stage, self.source_model, kind),
                      kind=kind, fold='F1', study=self.study, source_stage=self.source_stage,
                      source_model=self.source_model, source_selection=self.reference, exploration=self.recipe,
                      exploration_confirmed=True, regularization=0., regularization_grid=(0., .0001, .001),
                      fit_seed=seed, parameter_count=2 if kind == 'linear' else 600, converged=False,
                      message='synthetic', iterations=1, objective_mean=2.)
        if kind == 'linear':
            result.update(coefficients=np.array([.05, -.1]), initial_values=np.zeros(2))
        else:
            rng = np.random.default_rng(321)
            shapes = {'0.weight': (16, 28), '0.bias': (16,), '2.weight': (8, 16), '2.bias': (8,)}
            result.update(weights={key: rng.normal(scale=.03, size=shape) for key, shape in shapes.items()},
                          initial_weights={}, selected_epoch=1, history=np.array([[1, 2.]]))
        result['train'] = fit.metrics(fit.predict(result, self.state), self.state)
        result['validation'] = deepcopy(result['train'])
        return result

    def test_terminal_features_reuse_core_and_include_empty_trials(self):
        replay = replay_beliefs(self.data, self.geometry, self.model, self.params)
        self.assertEqual(self.state['inputs'].shape, (3, 28))
        self.assertEqual(self.state['features'].shape, (3, 8, 2))
        np.testing.assert_array_equal(self.state['targets'], [2, 0, 7])
        for row, belief in enumerate(replay.terminal_beliefs):
            means, entropy = cg.belief_statistics(belief, self.model.value_levels)
            np.testing.assert_array_equal(self.state['features'][row], path_features(means, entropy, self.geometry.paths))
            np.testing.assert_array_equal(self.state['inputs'][row], np.r_[means/6, entropy])
        empty = replace(self.data, fixations=np.full((3, 0), -1, dtype=int), lengths=np.zeros(3, dtype=int))
        self.assertEqual(self.prepare(data=empty)['inputs'].shape, (3, 28))

    def test_choice_labels_never_enter_replay_or_features(self):
        changed = replace(self.data, chosen_paths=self.geometry.paths[[4, 5, 6]])
        before = deepcopy(self.source)
        with patch.object(fit, 'replay_beliefs', wraps=replay_beliefs) as replay:
            other = self.prepare(data=changed)
        self.assertIsNone(replay.call_args.args[0].chosen_paths)
        np.testing.assert_array_equal(other['inputs'], self.state['inputs'])
        np.testing.assert_array_equal(other['features'], self.state['features'])
        self.assertFalse(np.array_equal(other['targets'], self.state['targets']))
        self.assertEqual(self.source, before)

    def test_frozen_r0_r5_same_belief_and_observation_variant_source(self):
        neural = dict(self.source, schema='belief-readout-v1', model='R5', anchor_params=self.source['params'])
        other = self.prepare(fit.exploration_recipe(neural))
        np.testing.assert_array_equal(other['inputs'], self.state['inputs'])
        observation = dict(self.source, schema='belief-observation-v1', model='R5-Oc', variant='Oc', strength=0.)
        observed = self.prepare(fit.exploration_recipe(observation))
        self.assertFalse(np.allclose(observed['inputs'][0], self.state['inputs'][0]))
        with self.assertRaisesRegex(ValueError, 'particle'):
            fit.exploration_recipe(dict(self.source, schema='belief-particle-v1'))

    def test_linear_gradient_is_mean_existing_choice_gradient(self):
        theta = np.array([.04, -.05])
        loss, gradient = cr.linear_loss_gradient(theta, self.state['features'], self.state['targets'])
        total, total_gradient = choice_score_gradient(self.state['features'], self.state['targets'], theta)
        self.assertAlmostEqual(loss, total / 3)
        np.testing.assert_array_equal(gradient, total_gradient / 3)
        for index in range(2):
            plus, minus = theta.copy(), theta.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numeric = (cr.linear_loss_gradient(plus, self.state['features'], self.state['targets'])[0]
                       - cr.linear_loss_gradient(minus, self.state['features'], self.state['targets'])[0]) / 2e-6
            self.assertAlmostEqual(gradient[index], numeric, places=8)

    def test_selection_is_pure_validation_choice_nll(self):
        first, second = self.result(), self.result(seed=1235)
        first['validation'].update(choice_nll_mean=2., choice_top1=1., eye_top1=1.)
        second['validation'].update(choice_nll_mean=1.999, choice_top1=0., eye_top1=0.)
        self.assertIs(fit.select_result([first, second]), second)
        second['validation']['choice_nll_mean'] = 2.
        self.assertIs(fit.select_result([first, second]), first)

    def test_choice_metrics_are_trial_weighted_and_ties_are_stable(self):
        metrics = fit.metrics(np.zeros((3, 8)), self.state)
        self.assertEqual(metrics['trial_count'], 3)
        self.assertAlmostEqual(metrics['choice_nll_mean'], np.log(8))
        self.assertAlmostEqual(metrics['choice_nll'], 3*np.log(8))
        self.assertEqual(metrics['choice_top1'], 1/3)
        self.assertEqual(metrics['choice_top2'], 1/3)
        self.assertNotIn('eye_top1', metrics)
        self.assertEqual(metrics['trial_prediction_count'][0], 0)

    def test_formal_choice_requires_explicit_confirmation(self):
        task = ('unused', self.source_stage, self.source_model, 'F1', 'linear', 0, (0.,), False, False)
        with patch.object(fit.common, 'load_study') as load:
            with self.assertRaisesRegex(ValueError, 'confirmed'):
                fit.fit_one(task)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                fit.main(['--source-stage', self.source_stage, '--source-model', 'R0'])
        load.assert_not_called()

    def test_linear_smoke_uses_real_optimizer_but_no_files_or_d(self):
        task = ('unused', self.source_stage, self.source_model, 'F1', 'linear', 0, (0.,), True, False)
        with patch.object(fit.common, 'load_study', return_value=self.study), \
                patch.object(fit, 'load_source', return_value=(self.recipe, self.reference)), \
                patch.object(fit, 'load_state', return_value=self.state) as loader, \
                patch.object(fit.common, 'code_commit', return_value='synthetic'), \
                patch.object(fit.common, 'atomic_save') as save:
            summary = fit.fit_one(task)
        self.assertTrue(np.isfinite(summary['validation_nll']))
        self.assertEqual([call.args[2] for call in loader.call_args_list], ['train', 'validation'])
        save.assert_not_called()

    def test_lambda_search_saves_only_one_checkpoint_per_seed(self):
        task = ('unused', self.source_stage, self.source_model, 'F1', 'mlp', 0, (0., .0001, .001), False, True)
        def train(train, validation, seed, regularization, **kwargs):
            result = self.result('mlp', seed)
            result['regularization'] = regularization
            result['validation']['choice_nll_mean'] = {0.: 1.9, .0001: 1.8, .001: 2.}[regularization]
            return {key: result[key] for key in ('kind', 'weights', 'initial_weights', 'fit_seed',
                'regularization', 'parameter_count', 'selected_epoch', 'iterations', 'history',
                'converged', 'message', 'train', 'validation', 'objective_mean')}
        with patch.object(fit.common, 'load_study', return_value=self.study), \
                patch.object(fit, 'load_source', return_value=(self.recipe, self.reference)), \
                patch.object(fit, 'load_state', return_value=self.state), \
                patch.object(fit, 'fit_network', side_effect=train) as network, \
                patch.object(fit.common, 'code_commit', return_value='synthetic'), \
                patch.object(fit.common, 'atomic_save') as save:
            fit.fit_one(task)
        save.assert_called_once()
        self.assertEqual(network.call_count, 3)
        self.assertTrue(all(call.args[2] == 1234 for call in network.call_args_list))
        payload, path = save.call_args.args
        self.assertEqual(payload['regularization'], .0001)
        self.assertEqual(len(payload['candidate_history']), 3)
        self.assertEqual(path.suffix, '.joblib')
        self.assertFalse(set(payload) & {'beliefs', 'features', 'inputs', 'development'})

    def test_freeze_uses_choice_nll_and_is_immutable(self):
        first, second = self.result(), self.result(seed=1235)
        first['validation'].update(choice_nll_mean=2., choice_top1=1.)
        second['validation'].update(choice_nll_mean=1.999, choice_top1=0.)
        with TemporaryDirectory() as directory, \
                patch.object(fit, 'ROOT', Path(directory)), patch.object(fit.common, 'ROOT', Path(directory)), \
                patch.object(fit, 'load_source', return_value=(self.recipe, self.reference)):
            name = fit.model_name(self.source_stage, self.source_model, 'linear')
            paths = [fit.common.result_path(self.study, fit.STAGE, name, 'F1', r['fit_seed']) for r in (first, second)]
            for result, path in zip((first, second), paths):
                fit.common.atomic_save(result, path)
            selected = fit.freeze(self.study, self.source_stage, self.source_model, 'linear', 'F1', 2)
            self.assertEqual(selected['fit_seed'], 1235)
            first['validation']['choice_nll_mean'] = 1.5
            fit.common.atomic_save(first, paths[0])
            with self.assertRaisesRegex(ValueError, 'already frozen'):
                fit.freeze(self.study, self.source_stage, self.source_model, 'linear', 'F1', 2)

    def test_development_barrier_and_changed_exploration_source(self):
        arguments = ['--source-stage', self.source_stage, '--source-model', 'R0', '--folds', 'F1']
        with patch.object(evaluate.common, 'load_study', return_value=self.study), \
                patch.object(evaluate, 'load_source', return_value=(self.recipe, self.reference)), \
                patch.object(evaluate.common, 'load_selected', side_effect=[self.result(), FileNotFoundError('mlp missing')]), \
                patch.object(evaluate.joblib, 'load', return_value={'sha256': 'choice'}), \
                patch.object(evaluate, 'load_state') as loader:
            with self.assertRaises(FileNotFoundError):
                evaluate.main(arguments)
        loader.assert_not_called()
        with patch.object(evaluate.common, 'load_study', return_value=self.study), \
                patch.object(evaluate, 'load_source', return_value=(self.recipe, {'sha256': 'changed'})), \
                patch.object(evaluate.common, 'load_selected', return_value=self.result()), \
                patch.object(evaluate, 'load_state') as loader:
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                evaluate.main(arguments)
        loader.assert_not_called()

    def test_evaluation_reads_d_only_after_all_requested_freezes(self):
        events = []
        def selected(study, stage, name, fold):
            kind = name.rsplit('--', 1)[1]
            events.append(kind)
            return self.result(kind)
        def state(study, fold, subset, recipe):
            self.assertEqual(events[:2], ['linear', 'mlp'])
            self.assertEqual(subset, 'development')
            events.append('D')
            return self.state
        with TemporaryDirectory() as directory, patch.object(fit.common, 'ROOT', Path(directory)), \
                patch.object(evaluate.common, 'load_study', return_value=self.study), \
                patch.object(evaluate, 'load_source', return_value=(self.recipe, self.reference)), \
                patch.object(evaluate.common, 'load_selected', side_effect=selected), \
                patch.object(evaluate.joblib, 'load', return_value={'sha256': 'choice'}), \
                patch.object(evaluate, 'load_state', side_effect=state), \
                patch.object(evaluate.common, 'atomic_save') as save, redirect_stdout(io.StringIO()):
            evaluate.main(['--source-stage', self.source_stage, '--source-model', 'R0', '--folds', 'F1'])
        self.assertEqual(save.call_count, 2)
        self.assertTrue(all(call.args[0]['development']['trial_count'] == 3 for call in save.call_args_list))

    @unittest.skipIf(torch is None, 'optional CPU torch')
    def test_neural_dimensions_ce_gradient_regularization_and_numpy_replay(self):
        torch.manual_seed(928)
        network = cr.make_network()
        self.assertEqual(sum(p.numel() for p in network.parameters()), 600)
        self.assertTrue(all(p.dtype == torch.float64 for p in network.parameters()))
        inputs = torch.from_numpy(self.state['inputs'])
        target = torch.from_numpy(self.state['targets'])
        logits = network(inputs)
        base = cr.network_loss(logits, target)
        torch.testing.assert_close(base, torch.nn.functional.cross_entropy(logits, target))
        parameters = tuple(network.parameters())
        regularized = cr.network_loss(logits, target, new_parameters=parameters, regularization=.03)
        gradients = torch.autograd.grad(regularized-base, parameters)
        for parameter, gradient in zip(parameters, gradients):
            torch.testing.assert_close(gradient, .06 * parameter / 600)
        weights = {key: value.detach().numpy() for key, value in network.state_dict().items()}
        np.testing.assert_allclose(cr.network_logits(weights, self.state['inputs']), logits.detach().numpy(), atol=2e-15)

    @unittest.skipIf(torch is None, 'optional CPU torch')
    def test_neural_training_selects_minimum_unregularized_v_nll_and_replays_seed(self):
        first = fit.fit_network(self.state, self.state, 712, .001, max_epochs=3)
        second = fit.fit_network(self.state, self.state, 712, .001, max_epochs=3)
        self.assertEqual(first['selected_epoch'], int(first['history'][np.argmin(first['history'][:, 1]), 0]))
        self.assertAlmostEqual(first['validation']['choice_nll_mean'], first['history'][:, 1].min())
        self.assertEqual(first['training_history'].shape, (3,))
        self.assertEqual(first['minimum_training_objective_mean'], first['training_history'].min())
        for key in first['weights']:
            np.testing.assert_array_equal(first['weights'][key], second['weights'][key])
        logits = fit.predict(first, self.state)
        expected = (logsumexp(logits, axis=1) - logits[np.arange(3), self.state['targets']]).mean()
        self.assertAlmostEqual(first['validation']['choice_nll_mean'], expected)


class ChoiceSelectionStageTests(unittest.TestCase):
    def setUp(self):
        from scripts.descriptive.belief_prediction.choice import plot
        self.plot = plot
        self.fixture = ChoicePipelineTests()
        self.fixture.setUp()
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.study = self.fixture.study
        for module in (fit, fit.common, plot):
            mocked = patch.object(module, 'ROOT', self.root)
            mocked.start(); self.addCleanup(mocked.stop)
        for module in (fit, evaluate):
            mocked = patch.object(module, 'load_source', return_value=(self.fixture.recipe, self.fixture.reference))
            mocked.start(); self.addCleanup(mocked.stop)
        mocked = patch.object(fit.common, 'load_study', return_value=self.study)
        mocked.start(); self.addCleanup(mocked.stop)
        self.args = ['--source-stage', self.fixture.source_stage, '--source-model', self.fixture.source_model,
                     '--models', 'linear', '--folds', 'F1']
        self.name = fit.model_name(self.fixture.source_stage, self.fixture.source_model, 'linear')

    def save_fits(self, count):
        for index in range(count):
            result = self.fixture.result(seed=self.study['seed']+index)
            result['validation']['choice_nll_mean'] = 3. - index / 1000
            fit.common.atomic_save(result, fit.common.result_path(self.study, fit.STAGE, self.name, 'F1', result['fit_seed']))

    def freeze(self, count, stage=None):
        return fit.freeze(self.study, self.fixture.source_stage, self.fixture.source_model,
                          'linear', 'F1', count, selection_stage=stage)

    def test_selection_stage_confirmation_keeps_fits_and_old_outputs_unchanged(self):
        self.save_fits(100)
        self.freeze(20)
        def plots(evaluations, models, folds, output, seed):
            output.mkdir(parents=True, exist_ok=True)
            (output / 'choice_comparison.png').write_bytes(b'synthetic plot sentinel')
            return {'linear': {}}
        with patch.object(evaluate, 'load_state', return_value=self.fixture.state), \
                patch.object(evaluate, 'predict', return_value=np.zeros((3, 8))), \
                patch.object(evaluate, 'metrics', return_value=self.fixture.result()['train']) as score, \
                patch.object(self.plot, 'plot_evaluations', side_effect=plots) as draw, \
                patch.object(fit, 'fit_one', side_effect=AssertionError('No fitting')), redirect_stdout(io.StringIO()):
            evaluate.main(self.args)
            self.plot.main(self.args)
            base = self.root / self.study['output'] / fit.STAGE
            before = {path: path.read_bytes() for path in base.rglob('*') if path.is_file()}
            fit.main(self.args + ['--count', '100', '--select', '--exploration-confirmed',
                                 '--selection-stage', '05_choice_confirm'])
            override = self.args + ['--selection-stage', '05_choice_confirm']
            evaluate.main(override)
            self.plot.main(override)
            # Resuming an already evaluated confirmation must not score again.
            evaluate.main(override)
        self.assertEqual(score.call_count, 2)
        self.assertEqual(draw.call_count, 2)
        self.assertEqual(before, {path: path.read_bytes() for path in base.rglob('*') if path.is_file()})
        selection_path = fit.common.selection_path(self.study, '05_choice_confirm', self.name, 'F1')
        selection = joblib.load(selection_path)
        self.assertEqual(selection['count'], 100)
        self.assertEqual(selection['fit_seed'], self.study['seed']+99)
        self.assertIn('/05_choice/', selection['source'])
        self.assertEqual(joblib.load(selection_path.with_name('evaluation.joblib'))['stage'], '05_choice_confirm')
        confirm = self.root / self.study['output'] / '05_choice_confirm'
        self.assertEqual(draw.call_args.args[3], confirm / f'{self.fixture.source_stage}--R0' / 'figs')
        self.assertFalse(list(confirm.rglob('data')))
        self.assertEqual(len(list(base.rglob('*_seed-*.joblib'))), 100)

    def test_selection_stage_freeze_50_remains_immutable_when_budget_expands(self):
        self.save_fits(100)
        self.freeze(20)
        self.freeze(50, '05_choice_confirm')
        path = fit.common.selection_path(self.study, '05_choice_confirm', self.name, 'F1')
        before = path.read_bytes()
        self.freeze(50, '05_choice_confirm')
        with self.assertRaisesRegex(ValueError, 'already frozen'):
            self.freeze(100, '05_choice_confirm')
        with self.assertRaisesRegex(ValueError, 'already frozen'):
            self.freeze(50)
        self.assertEqual(path.read_bytes(), before)

    def test_selection_stage_missing_confirmation_never_falls_back_to_default(self):
        self.save_fits(1)
        self.freeze(1)
        override = self.args + ['--selection-stage', '05_choice_confirm']
        with patch.object(evaluate, 'load_state') as data, patch.object(self.plot, 'plot_evaluations') as draw:
            with self.assertRaises(FileNotFoundError):
                evaluate.main(override)
            with self.assertRaises(FileNotFoundError):
                self.plot.main(override)
        data.assert_not_called(); draw.assert_not_called()

    def test_selection_stage_plot_rejects_evaluation_from_default_stage(self):
        self.save_fits(1)
        self.freeze(1, '05_choice_confirm')
        path = fit.common.selection_path(self.study, '05_choice_confirm', self.name, 'F1')
        result = self.fixture.result()
        record = dict(result, schema='belief-choice-evaluation-v1', stage=fit.STAGE,
                      selection=joblib.load(path), development=result['train'])
        fit.common.atomic_save(record, path.with_name('evaluation.joblib'))
        with patch.object(self.plot, 'plot_evaluations') as draw, self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.plot.main(self.args + ['--selection-stage', '05_choice_confirm'])
        draw.assert_not_called()


class ChoicePlotTests(unittest.TestCase):
    def setUp(self):
        import matplotlib
        matplotlib.use('Agg')
        from scripts.descriptive.belief_prediction.choice import plot
        self.plot = plot
        self.fixture = ChoicePipelineTests()
        self.fixture.setUp()
        self.evaluations = {}
        for kind in fit.MODELS:
            result = self.fixture.result(kind)
            result['development'] = deepcopy(result['train'])
            self.evaluations[kind, 'F1'] = result

    def test_paired_bootstrap_is_trial_weighted_seeded_and_order_invariant(self):
        for key in self.plot.METRICS:
            self.evaluations['mlp', 'F1']['development']['per_session']['a'][key] = (
                self.evaluations['linear', 'F1']['development']['per_session']['a'][key] + .1)
            self.evaluations['mlp', 'F1']['development']['per_session']['b'][key] = (
                self.evaluations['linear', 'F1']['development']['per_session']['b'][key] - .2)
        first = self.plot.paired_statistics(self.evaluations, fit.MODELS, ['F1'])
        result = self.evaluations['mlp', 'F1']['development']
        result['trial_ids'] = result['trial_ids'][::-1]
        result['sessions'] = result['sessions'][::-1]
        repeated = self.plot.paired_statistics(self.evaluations, fit.MODELS, ['F1'])
        for key in self.plot.METRICS:
            self.assertAlmostEqual(first['mlp'][key]['difference'], 0.)
            np.testing.assert_allclose(first['mlp'][key]['interval'], [-.2, .1])
            np.testing.assert_array_equal(first['mlp'][key]['interval'], repeated['mlp'][key]['interval'])
            np.testing.assert_array_equal(first['linear'][key]['interval'], [0., 0.])
            self.assertEqual(set(first['mlp'][key]['per_session']), {'a', 'b'})

    def test_pairing_rejects_wrong_trials_and_overlapping_development_sessions(self):
        bad = deepcopy(self.evaluations)
        bad['mlp', 'F1']['development']['trial_ids'][0] += 100
        with self.assertRaisesRegex(ValueError, 'identical D trials'):
            self.plot.paired_statistics(bad, fit.MODELS, ['F1'])
        bad = deepcopy(self.evaluations)
        for kind in fit.MODELS:
            bad[kind, 'F2'] = deepcopy(bad[kind, 'F1'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.plot.paired_statistics(bad, fit.MODELS, ['F1', 'F2'])

    def test_synthetic_choice_figures_render_nonblank(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            paired = self.plot.plot_evaluations(self.evaluations, fit.MODELS, ['F1'], output)
            self.assertEqual(set(paired), set(fit.MODELS))
            paths = sorted(output.iterdir())
            self.assertEqual([p.name for p in paths], ['choice_comparison.png', 'choice_paired_sessions.png'])
            for path in paths:
                pixels = self.plot.plt.imread(path)
                self.assertGreater(pixels.shape[0], 500)
                self.assertGreater(pixels[:, :, :3].std(), .05)

    def test_plot_cli_uses_only_frozen_evaluations_and_rejects_stale_selection(self):
        f = self.fixture
        result = f.result()
        selection = {'sha256': 'choice-checkpoint'}
        evaluation = dict(result, schema='belief-choice-evaluation-v1', stage=fit.STAGE,
                          selection=selection, development=deepcopy(result['train']))
        argv = ['--source-stage', f.source_stage, '--source-model', f.source_model,
                '--models', 'linear', '--folds', 'F1']
        def load(path):
            return selection if path.name == 'selection.joblib' else evaluation
        with patch.object(fit.common, 'load_study', return_value=f.study), \
                patch.object(fit, 'load_source', return_value=(f.recipe, f.reference)), \
                patch.object(fit.common, 'load_selected', return_value=result), \
                patch.object(self.plot.joblib, 'load', side_effect=load), \
                patch.object(self.plot, 'plot_evaluations', return_value={'linear': {}}) as plots, \
                patch.object(fit.common, 'load_data') as data, redirect_stdout(io.StringIO()):
            self.assertEqual(self.plot.main(argv), 0)
            evaluation['selection'] = {'sha256': 'stale'}
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                self.plot.main(argv)
        plots.assert_called_once()
        data.assert_not_called()


if __name__ == '__main__':
    unittest.main()
