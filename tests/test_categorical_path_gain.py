"""Exact conditioned path gain, replay isolation, and cached derivatives."""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import joblib
import numpy as np
import pandas as pd
import yaml

from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.categorical.path_information import (
    conditionals_batch_kernel, fill_node_conditionals_batch,
    node_path_conditionals, node_path_joint_probabilities,
)
from uncertainty.task import make_geometry, prepare_trials
from scripts.descriptive.categorical import fit_multiseed as script, plot_diagnostics as plot
from scripts.descriptive.categorical import fit_experiment_pool as pool_script
from test_categorical_model import _configuration, _params, _trials


def case(information=False, forgetting=False):
    config = _configuration()
    config['model'].update(path_choice_gain=True, path_information=information, forgetting=forgetting)
    config['fit']['parameters']['beta_path_gain'] = {'bounds': [-100., 100.]}
    if information:
        config['fit']['parameters']['beta_path_information'] = {'bounds': [0., 100.]}
    if forgetting:
        config['fit']['parameters']['retention'] = {'bounds': [0., 1.]}
    model = fit.parse_model_config(config['model'])
    params = replace(_params(), beta_path_gain=-.3,
                     beta_path_information=1.2 if information else None,
                     retention=.8 if forgetting else None)
    trials = _trials() + [dict(_trials()[0], trial_id=3, fixation_seq=[]),
                          dict(_trials()[1], trial_id=4, fixation_seq=[14])]
    geometry = make_geometry(1.)
    data = gen.prepare_data(prepare_trials(trials, geometry), model)
    return config, model, params, geometry, data


class PathGainTests(unittest.TestCase):
    def test_config_parameter_order_and_inactive_defaults(self):
        config, model, params, geometry, data = case()
        old = replace(model, path_choice_gain=False)
        self.assertEqual(fit.parameter_names(model), (*fit.parameter_names(old), 'beta_path_gain'))
        parsed = fit.parse_fit_config(config['fit'], model)
        self.assertEqual(parsed.free_parameters[-1].name, 'beta_path_gain')
        config['fit']['parameters']['beta_path_gain'] = {'fixed': -2.}
        parsed = fit.parse_fit_config(config['fit'], model)
        self.assertNotIn('beta_path_gain', [p.name for p in parsed.free_parameters])
        with self.assertRaises(ValueError):
            fit.parse_fit_config(config['fit'], old)
        del config['fit']['parameters']['beta_path_gain']
        with self.assertRaises(ValueError):
            fit.parse_fit_config(config['fit'], model)
        with self.assertRaises(ValueError):
            gen.score_model(replace(data, chosen_paths=None), geometry, model, params)

    def test_native_conditionals_and_gain_match_full_dp(self):
        _, model, params, geometry, _ = case()
        rng = np.random.default_rng(17)
        beliefs = rng.dirichlet(np.ones(6), size=(67, 14))
        beliefs[0] = 1 / 6
        beliefs[1] = 0.
        beliefs[1, :, 2] = 1.
        beliefs[2, :, 3:] = 0.
        beliefs[2] /= beliefs[2].sum(axis=1, keepdims=True)
        function, _ = conditionals_batch_kernel()
        native = np.empty((67, 14, 6, 8))
        fill_node_conditionals_batch(beliefs, native, function)
        np.testing.assert_allclose(native.sum(axis=3), 1., atol=1e-12, rtol=0)
        kernels = np.empty((15, 14, 6, 6))
        gen._fill_observation_kernels(geometry.distances, model.confusion, gen._pack_params(model, params), kernels)
        signs = []
        for b, w in zip(beliefs[:6], native[:6]):
            before = b.copy()
            np.testing.assert_allclose(w, node_path_conditionals(b, geometry.paths), atol=1e-12, rtol=0)
            values = rng.integers(6, size=14)
            gain = np.empty(14)
            gen._fill_path_choice_gain(b, values, w, kernels, 3, gain)
            baseline = node_path_joint_probabilities(b, geometry.paths)[0].sum(axis=0)
            for node in range(14):
                temporary = b.copy()
                temporary[node] = gen.enumerated_update(b[node], int(values[node]), kernels[node+1, node])
                probability = node_path_joint_probabilities(temporary, geometry.paths)[0].sum(axis=0)
                np.testing.assert_allclose(temporary[node] @ w[node], probability, atol=1e-12, rtol=0)
                expected = np.log(max(probability[3], 1e-300)) - np.log(max(baseline[3], 1e-300))
                self.assertAlmostEqual(gain[node], expected, places=11)
            np.testing.assert_array_equal(before, b)
            self.assertTrue(np.isfinite(gain).all())
            signs.extend(gain)
        self.assertLess(min(signs), 0.)
        self.assertGreater(max(signs), 0.)

    def test_replay_public_policy_zero_coefficient_and_cache_gradients(self):
        for information, forgetting, accuracy, coefficient in (
                (False, False, 0., -.3), (False, True, 2., .3),
                (True, False, 2., -.3), (True, True, 0., .3)):
            config, model, params, geometry, data = case(information, forgetting)
            params = replace(params, beta_path_gain=coefficient)
            run = gen.run_model(data, geometry, model, params)
            self.assertAlmostEqual(run.score.exploration_nll, gen.score_model(data, geometry, model, params).exploration_nll, places=10)
            old_model = replace(model, path_choice_gain=False)
            old = gen.run_model(data, geometry, old_model, replace(params, beta_path_gain=None))
            zero = gen.run_model(data, geometry, model, replace(params, beta_path_gain=0.))
            np.testing.assert_allclose(old.fixation_probabilities, zero.fixation_probabilities, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(old.belief_trajectory, run.belief_trajectory)
            for trial, length in enumerate(data.lengths):
                for step in range(length):
                    previous = int(data.fixations[trial, step-1]) if step else 0
                    logits = gen.policy_logits(run.belief_trajectory[trial, step+1], previous, geometry,
                                               model, params, node_values=model.value_levels[data.value_indices[trial]],
                                               chosen_path=data.chosen_paths[trial])
                    probability = np.exp(logits-logits.max()); probability /= probability.sum()
                    np.testing.assert_allclose(probability, run.fixation_probabilities[trial, step], atol=1e-12, rtol=0)
            parsed = replace(fit.parse_fit_config(config['fit'], model), accuracy_lambda=accuracy)
            flat = asdict(params); flat.update({f'beta_class{i+1}': x for i, x in enumerate(params.beta_class)})
            vector = np.array([flat[p.name] for p in parsed.free_parameters])
            scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy>0, accuracy_tau=parsed.accuracy_tau)
            local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
            value, gradient = local(vector)
            self.assertAlmostEqual(value, fit.exploration_objective(vector, data, geometry, model, parsed, scorer=scorer), places=9)
            for index, parameter in enumerate(parsed.free_parameters):
                if not parameter.name.startswith('beta_'):
                    continue
                plus, minus = vector.copy(), vector.copy()
                plus[index] += 1e-5; minus[index] -= 1e-5
                numeric = (local(plus)[0]-local(minus)[0]) / 2e-5
                self.assertAlmostEqual(gradient[index], numeric, delta=2e-5)

    def test_autonomous_simulation_rejected_and_target_is_required(self):
        _, model, params, geometry, data = case()
        with self.assertRaisesRegex(ValueError, 'autonomous'):
            gen.simulate_model(np.ones((1,14)), geometry, model, params, 2, 7)
        with self.assertRaisesRegex(ValueError, 'chosen_path'):
            gen.policy_logits(np.tile(model.prior,(14,1)), 0, geometry, model, params)
        with self.assertRaises(ValueError):
            gen.score_model(replace(data, chosen_paths=np.ones((4,3))), geometry, model, params)

    def test_saved_chosen_paths_and_replay_validation(self):
        config, model, params, geometry, data = case()
        with TemporaryDirectory() as directory:
            path = Path(directory)/'Example.joblib'
            trials = _trials() + [dict(_trials()[0],trial_id=3,fixation_seq=[]), dict(_trials()[1],trial_id=4,fixation_seq=[14])]
            frame = pd.DataFrame([{**t, 'trial_uid':t['trial_id'], 'choice_valid':True} for t in trials])
            joblib.dump(frame,path)
            result = fit.FitResult(params, gen.score_model(data,geometry,model,params), (), np.empty(0), {}, True, 'mock', 1, 1234)
            output_root = Path(directory)/'data'
            output = output_root/'Example'/'Example_seed-1234.joblib'
            with patch.object(script, 'fit_exploration', return_value=result):
                script.fit_one((path,output,1234,config,False,None))
            payload = joblib.load(output)
            np.testing.assert_array_equal(payload['chosen_paths'], data.chosen_paths)
            metrics = plot.replay_metrics([payload],data,geometry,model)
            self.assertTrue(np.isfinite(metrics['overall_accuracy']).all())
            config_path = Path(directory)/'config.yaml'
            config_path.write_text(yaml.safe_dump(config))
            args = ['--config', str(config_path), '--datasets', 'Example', '--data-dir', directory,
                    '--output-dir', str(output_root), '--n-seeds', '1', '--dry-run']
            pool_args = ['--experiment', str(config_path), str(output_root), '--datasets', 'Example',
                         '--data-dir', directory, '--n-seeds', '1', '--dry-run']
            self.assertEqual(script.main(args), 0)
            self.assertEqual(pool_script.main(pool_args), 0)
            payload['chosen_paths'] = np.roll(payload['chosen_paths'],1,axis=0)
            with self.assertRaises(ValueError):
                plot.replay_metrics([payload],data,geometry,model)
            joblib.dump(payload, output)
            with self.assertRaises(ValueError):
                script.main(args)
            with self.assertRaises(ValueError):
                pool_script.main(pool_args)

    def test_new_yaml_only_adds_gain(self):
        root = Path(__file__).resolve().parents[1]/'scripts/descriptive'
        old = yaml.safe_load((root/'categorical_entropy_static_raw.yaml').read_text())
        new = yaml.safe_load((root/'categorical_entropy_static_raw_path_gain.yaml').read_text())
        self.assertEqual(len(fit.parse_fit_config(new['fit'],fit.parse_model_config(new['model'])).free_parameters),18)
        self.assertTrue(new['model'].pop('path_choice_gain'))
        self.assertEqual(new['fit']['parameters'].pop('beta_path_gain'), {'bounds':[-100.,100.]})
        self.assertEqual(new,old)

    def test_policy_cache_and_optimizer_smokes(self):
        from test_categorical_ga import ga_configuration
        config, model, params, geometry, data = case()
        flat = asdict(params)
        flat.update({f'beta_class{i+1}': x for i, x in enumerate(params.beta_class)})
        config['fit']['parameters'] = {
            name: {'fixed': flat[name]} for name in fit.parameter_names(model)
        }
        config['fit']['parameters']['beta_path_gain'] = {'bounds': [-2., 2.]}
        parsed = fit.parse_fit_config(config['fit'], model)
        scorer = gen._prepare_score(data, geometry, model)
        local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
        with patch.object(gen, '_replay_trials', wraps=gen._replay_trials) as replay:
            local(np.array([.1]))
            local(np.array([.2]))
            self.assertEqual(replay.call_count, 1)
        config['fit']['parameters']['q_near'] = {'bounds': [.6, .95]}
        config['fit']['parameters']['a_far'] = {'bounds': [.1, .4]}
        config['fit']['parameters']['gamma'] = {'bounds': [.8, 2.]}
        for optimizer in ('lbfgsb', 'de_lbfgsb', 'profile_de_lbfgsb', 'ga'):
            with self.subTest(optimizer=optimizer):
                config['fit']['optimizer'] = optimizer
                config['fit']['optimizer_options'] = dict(
                    population_size=1, de_maxiter=0, lbfgsb_maxiter=2)
                if optimizer == 'ga':
                    config['fit']['optimizer_options'] = ga_configuration()['fit']['optimizer_options']
                    config['fit']['optimizer_options'].update(ga_population_size=8, ga_max_generations=2)
                parsed = fit.parse_fit_config(config['fit'], model)
                result = fit.fit_exploration(data, geometry, model, parsed)
                self.assertTrue(np.isfinite(result.objective_value))
                self.assertEqual(result.score.prediction_count, data.lengths.sum())
                self.assertEqual(result.free_parameter_names, ('q_near', 'a_far', 'gamma', 'beta_path_gain'))


if __name__ == '__main__':
    unittest.main()
