"""Script integration of the three readouts, using temporary synthetic data."""

import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import yaml
from PIL import Image

from scripts.descriptive.categorical import fit_multiseed as fit
from scripts.descriptive.categorical import fit_experiment_pool as pool
from scripts.descriptive.categorical import plot_diagnostics as plot
from scripts.descriptive.categorical import plot_dataset_comparison as comparison
from scripts.descriptive.categorical import analyze_prediction_errors as errors
from uncertainty.categorical import parse_model_config, parse_fit_config, run_model
from uncertainty.task import make_geometry
import test_categorical_fit_script as fixture


class ReadoutScriptTests(unittest.TestCase):
    setUp = fixture.CategoricalFitScriptTests.setUp
    run_script = fixture.CategoricalFitScriptTests.run_script
    result_path = fixture.CategoricalFitScriptTests.result_path

    def configure(self, kind):
        config = copy.deepcopy(self.configuration)
        config['model'].update(readout=kind, readout_hidden_size=16)
        config['fit']['optimizer'] = 'lbfgsb'
        config['fit']['optimizer_options'] = {'lbfgsb_maxiter': 1}
        if kind != 'local':
            for name in ('beta_value', 'beta_uncertainty'):
                config['fit']['parameters'].pop(name)
            config['fit']['parameters']['readout'] = {'bounds': [-1., 1.]}
        self.config_path.write_text(yaml.safe_dump(config))
        return config

    def test_new_yaml_and_output_gate(self):
        original = yaml.safe_load(fit.DEFAULT_CONFIG.read_text())
        for kind, count in [('linear', 406), ('mlp', 702)]:
            path = fit.PROJECT_ROOT / 'scripts/descriptive' / f'categorical_{kind}.yaml'
            config = yaml.safe_load(path.read_text())
            model = parse_model_config(config['model'])
            parsed = parse_fit_config(config['fit'], model)
            self.assertEqual(sum(p.name.startswith('readout_') for p in parsed.free_parameters), count)
            expected = copy.deepcopy(original)
            expected['model'].update(readout=kind, readout_hidden_size=16)
            for name in ('beta_value', 'beta_uncertainty'):
                expected['fit']['parameters'].pop(name)
            expected['fit']['parameters']['readout'] = {'bounds': [-1., 1.]}
            self.assertEqual(config, expected)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                fit.main(['--config', str(path), '--datasets', 'Example', '--dry-run'])

    def test_real_short_fit_save_replay_resume_and_weight_plots(self):
        for kind, shapes in [('linear', [(28, 14), (1, 14)]),
                             ('mlp', [(28, 16), (1, 16), (16, 14), (1, 14)])]:
            self.configure(kind)
            log = self.run_script('--datasets', self.names[0], '--no-skip-existing')
            self.assertIn(f'categorical-direct readout={kind}', log)
            payload = joblib.load(self.result_path(self.names[0]))
            params = plot._params(payload)
            self.assertIsNone(params.beta_value)
            self.assertIsNone(params.beta_uncertainty)
            self.assertEqual(params.readout_parameters.ndim, 1)
            self.assertEqual(params.readout_parameters.dtype, np.float64)
            matrices = plot.readout_matrices(payload)
            self.assertEqual([m.shape for m in matrices.values()], shapes)
            np.testing.assert_array_equal(np.concatenate([m.ravel() for m in matrices.values()]),
                                          params.readout_parameters)
            flat = plot._flat_params(payload)
            self.assertEqual(sum(n.startswith('readout_') for n in flat), params.readout_parameters.size)
            model = parse_model_config(payload['config']['model'])
            geometry = make_geometry(1.)
            data = fit.load_data(self.directory / 'Example.joblib', geometry, model)
            replay = run_model(data, geometry, model, params)
            self.assertAlmostEqual(replay.score.exploration_nll, payload['fit_result']['score']['exploration_nll'])
            with patch.object(fit, 'fit_exploration', side_effect=AssertionError('must resume')):
                self.assertIn('pending=0', self.run_script('--datasets', self.names[0]))
            output = self.directory / kind
            save = plot._save

            def checked_save(figure, path, note):
                if path.name == 'parameter_diagnostics.png':
                    observation_axis = figure.axes[1]
                    self.assertIn('Observation', observation_axis.get_title())
                    labels = [label.get_text() for label in observation_axis.get_yticklabels()]
                    self.assertTrue(labels)
                    self.assertFalse(any('readout' in label for label in labels))
                    self.assertFalse(any('readout_' in label.get_text()
                                         for axis in figure.axes for label in axis.get_yticklabels()))
                save(figure, path, note)

            with contextlib.redirect_stdout(io.StringIO()), patch.object(plot, '_save', side_effect=checked_save):
                plot.plot_parameters([payload], output, kind, 'Synthetic test')
                expanded = copy.deepcopy(payload)
                rules = expanded['config']['fit']['parameters']
                shared = rules.pop('readout')
                rules.update({f'readout_{i}': shared for i in range(params.readout_parameters.size)})
                plot.plot_parameters([expanded], output / 'expanded', kind, 'Expanded bounds test')
            for name in ('parameter_diagnostics.png', 'readout_weights.png'):
                with Image.open(output / name) as image:
                    self.assertGreater(np.asarray(image).std(), 1.)

    def test_local_defaults_and_mixed_readouts(self):
        self.configure('local')
        with patch.object(fit, 'fit_exploration', side_effect=fixture.mock_fit):
            self.run_script('--datasets', self.names[0])
        path = self.result_path(self.names[0])
        saved = joblib.load(path)
        for name in ('readout', 'readout_hidden_size'):
            saved['config']['model'].pop(name)
        joblib.dump(saved, path)
        with patch.object(fit, 'fit_exploration', side_effect=AssertionError('must resume')):
            self.assertIn('pending=0', self.run_script('--datasets', self.names[0]))
        changed = copy.deepcopy(saved)
        changed['config']['model']['readout'] = 'linear'
        joblib.dump(changed, path.with_name('other.joblib'))
        with self.assertRaisesRegex(ValueError, 'Mixed.*readout'):
            plot._load_results(path.parent)
        self.configure('linear')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.run_script('--datasets', self.names[0])

    def test_weight_matrices_use_best_mlp_seed_but_mean_linear_weights(self):
        for kind in ('linear', 'mlp'):
            self.configure(kind)
            with patch.object(fit, 'fit_exploration', side_effect=fixture.mock_fit):
                self.run_script('--datasets', self.names[0], '--no-skip-existing')
            first = joblib.load(self.result_path(self.names[0]))
            best = copy.deepcopy(first)
            first['fit_seed'], best['fit_seed'] = 10, 20
            # Lower raw NLL is not necessarily the best full fitting objective.
            first['fit_result']['score']['exploration_nll'] = 1.
            first['fit_result']['accuracy_penalty'] = 100.
            best['fit_result']['score']['exploration_nll'] = 2.
            best['fit_result']['accuracy_penalty'] = 0.
            first['fit_result']['params']['readout_parameters'][:] = -.6
            best['fit_result']['params']['readout_parameters'][:] = .8

            def inspect(figure, path, note):
                title = figure._suptitle.get_text()
                if kind == 'mlp':
                    self.assertIn('best objective seed=20', title)
                    self.assertIn('no cross-seed averaging', title)
                else:
                    self.assertIn('selected-fit mean', title)
                    self.assertIn('not an averaged-model prediction', title)
                images = [image for axis in figure.axes for image in axis.images]
                self.assertEqual(len(images), 4 if kind == 'mlp' else 2)
                for image in images:
                    np.testing.assert_allclose(image.get_array(), .8 if kind == 'mlp' else .1)
                plot.plt.close(figure)

            with patch.object(plot, '_save', side_effect=inspect):
                plot.plot_readout_weights([first, best], self.directory, kind, 'Test')
                plot.plot_readout_weights([best, first], self.directory, kind, 'Test')

    def test_pool_resume_checks_all_models_and_duplicate_roots(self):
        self.configure('linear')
        with patch.object(fit, 'fit_exploration', side_effect=fixture.mock_fit):
            self.run_script('--datasets', self.names[0])
        args = ['--experiment', str(self.config_path), str(self.output), '--datasets', self.names[0],
                '--data-dir', str(self.directory), '--n-seeds', '1', '--dry-run']
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pool.main(args), 0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pool.main(args + ['--experiment', str(self.config_path), str(self.output)])
        self.configure('mlp')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            pool.main(args)

    def test_shared_and_expanded_weight_rules(self):
        rules = {'readout': {'bounds': [-1., 1.]}, 'readout_1': {'bounds': [-.5, .5]}}
        self.assertEqual(plot.parameter_rule(rules, 'readout_0')['bounds'], [-1., 1.])
        self.assertEqual(plot.parameter_rule(rules, 'readout_1')['bounds'], [-.5, .5])

    def test_pool_dry_run_pairs_starts_without_fitting_or_saving(self):
        self.configure('mlp')
        args = ['--experiment', str(self.config_path), str(self.output), '--datasets', *self.names,
                '--data-dir', str(self.directory), '--n-seeds', '2', '--dry-run']
        stream = io.StringIO()
        with patch.object(pool, 'fit_one', side_effect=AssertionError('dry run')), contextlib.redirect_stdout(stream):
            self.assertEqual(pool.main(args), 0)
        self.assertIn('pooled pending=4', stream.getvalue())
        self.assertIn('readout=mlp', stream.getvalue())
        self.assertFalse(self.output.exists())

    def test_help_names_all_three_readouts(self):
        for module in (fit, pool, plot, comparison, errors):
            with self.subTest(module=module.__name__):
                stream = io.StringIO()
                with patch('sys.argv', [module.__file__, '--help']), contextlib.redirect_stdout(stream):
                    with self.assertRaises(SystemExit) as raised:
                        module.main()
                self.assertEqual(raised.exception.code, 0)
                for kind in ('local', 'linear', 'mlp'):
                    self.assertIn(kind, stream.getvalue())


if __name__ == '__main__':
    unittest.main()
