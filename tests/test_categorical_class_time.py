"""Small-sample checks for per-dataset time/layer lookup features."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import yaml
from PIL import Image

from test_categorical_model import _configuration, _params, _trials
import test_categorical_gradient as gradient_tests
from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.task import make_geometry, prepare_trials


class ClassTimeTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)
        self.base = fit.parse_model_config(_configuration()["model"])
        trials = [dict(_trials()[0], trial_id=i, fixation_seq=seq)
                  for i, seq in enumerate(([1, 3, 7], [2, 8], [5], []))]
        self.data = gen.prepare_data(prepare_trials(trials, self.geometry), self.base)
        self.counts = gen.class_time_counts(self.data, self.geometry)
        self.model = replace(self.base, class_mode="time_table",
                             class_probabilities=self.counts / self.counts.sum(axis=1, keepdims=True))
        self.params = replace(_params(), beta_class=None, beta_class_time=1.7)

    def test_counts_configuration_and_parameters(self):
        np.testing.assert_array_equal(self.counts, [[2, 1, 0], [0, 1, 1], [0, 0, 1]])
        self.assertFalse(self.model.class_probabilities.flags.writeable)
        self.assertIn("beta_class_time", fit.parameter_names(self.model))
        self.assertNotIn("beta_class1", fit.parameter_names(self.model))
        self.assertEqual(gen._pack_params(self.model, self.params)[28], 1.7)
        for changes in ({"class_mode": "invalid"}, {"separate_first_biases": True},
                        {"class_probabilities": [[.1, .2, .3]]}):
            with self.assertRaises(ValueError):
                replace(self.model, **changes)
        with self.assertRaises(ValueError):
            gen.validate_parameters(self.model, _params())
        with self.assertRaises(ValueError):
            gen.validate_parameters(self.base, self.params)
        raw = yaml.safe_load((Path(__file__).resolve().parents[1] /
            "scripts/descriptive/categorical_entropy.yaml").read_text())
        raw["model"]["class_mode"] = "time_table"
        for key in ("beta_class1", "beta_class2", "beta_class3"):
            del raw["fit"]["parameters"][key]
        raw["fit"]["parameters"]["beta_class_time"] = {"bounds": [-10., 10.]}
        model = fit.parse_model_config(raw["model"])
        configuration = fit.parse_fit_config(raw["fit"], model)
        self.assertEqual(len(configuration.free_parameters), 15)
        raw["fit"]["parameters"]["beta_class_time"] = {"fixed": 2.}
        configuration = fit.parse_fit_config(raw["fit"], model)
        vector = np.array([(p.lower+p.upper)/2 for p in configuration.free_parameters])
        self.assertEqual(fit.decode_parameters(vector, model, configuration).beta_class_time, 2.)
        raw["fit"]["parameters"]["beta_class1"] = {"fixed": 0.}
        with self.assertRaises(ValueError):
            fit.parse_fit_config(raw["fit"], model)

    def test_lookup_contribution_and_missing_time(self):
        belief = np.tile(self.base.prior, (14, 1))
        off = replace(self.base, enabled_biases=tuple(b for b in self.base.enabled_biases if b != "class"))
        baseline = replace(_params(), beta_class=None)
        for step in (1, 2, 3):
            old = gen.policy_logits(belief, 1, self.geometry, off, baseline)
            new = gen.policy_logits(belief, 1, self.geometry, self.model, self.params, fixation_number=step)
            expected = 1.7 * self.model.class_probabilities[step-1, np.minimum(self.geometry.node_class[1:], 2)]
            np.testing.assert_allclose(new-old, expected, atol=1e-12, rtol=0)
        for number in (None, 0, 4):
            with self.assertRaises(ValueError):
                gen.policy_logits(belief, 1, self.geometry, self.model, self.params, fixation_number=number)
        with self.assertRaises(ValueError):
            gen.score_model(self.data, self.geometry, replace(self.model, class_probabilities=None), self.params)

    def test_replay_score_simulation_and_unchanged_beliefs(self):
        for forgetting in (False, True):
            model = replace(self.model, forgetting=forgetting, switch_mode="exponential",
                            switch_center=2.66, switch_tau=1.762726437)
            params = replace(self.params, retention=.8 if forgetting else None)
            replay = gen.run_model(self.data, self.geometry, model, params)
            baseline = gen.run_model(self.data, self.geometry, replace(model, class_mode="fixed",
                                     class_probabilities=None), replace(params, beta_class_time=None, beta_class=_params().beta_class))
            np.testing.assert_array_equal(replay.belief_trajectory, baseline.belief_trajectory)
            score = gen.score_model(self.data, self.geometry, model, params, include_accuracy=True)
            self.assertAlmostEqual(score.exploration_nll, replay.score.exploration_nll, delta=1e-8)
            simulation = gen.simulate_model(model.value_levels[self.data.value_indices[:1]], self.geometry,
                                            model, params, 3, 42)
            repeated = gen.simulate_model(model.value_levels[self.data.value_indices[:1]], self.geometry,
                                          model, params, 3, 42)
            np.testing.assert_array_equal(simulation.fixations, repeated.fixations)
            for run in (replay, simulation):
                nll = accuracy = 0.
                for trial, length in enumerate(run.lengths):
                    current = streak = 0
                    for step in range(length):
                        logits = gen.policy_logits(run.belief_trajectory[trial, step+1], current,
                            self.geometry, model, params, same_side_run=streak, fixation_number=step+1)
                        probabilities = np.exp(logits-logits.max()); probabilities /= probabilities.sum()
                        np.testing.assert_allclose(run.fixation_probabilities[trial, step], probabilities, atol=1e-12, rtol=0)
                        target = int(run.fixations[trial, step])
                        nll += gen._nll_from_logits(logits, target-1)
                        accuracy += gen._accuracy_loss_from_logits(logits, target-1)
                        streak = gen._advance_same_side_run(current, target, streak, self.geometry.side)
                        current = target
                self.assertAlmostEqual(run.score.exploration_nll, nll, delta=1e-8)
                if run is replay:
                    self.assertAlmostEqual(score.accuracy_loss, accuracy, delta=1e-8)
            with self.assertRaises(ValueError):
                gen.simulate_model(model.value_levels[self.data.value_indices[:1]], self.geometry, model, params, 4, 42)

    def test_zero_and_disabled_mode(self):
        off = replace(self.model, enabled_biases=tuple(b for b in self.model.enabled_biases if b != "class"))
        baseline = gen.run_model(self.data, self.geometry, off, replace(self.params, beta_class_time=None))
        zero = gen.run_model(self.data, self.geometry, self.model, replace(self.params, beta_class_time=0.))
        np.testing.assert_array_equal(zero.fixation_probabilities, baseline.fixation_probabilities)
        np.testing.assert_array_equal(gen.run_model(self.data, self.geometry,
            replace(off, class_mode="fixed", class_probabilities=None), replace(self.params, beta_class_time=None)).fixation_probabilities,
            baseline.fixation_probabilities)

    def test_cached_gradients_and_feature_reuse(self):
        for information, accuracy in ((False, 0.), (False, 2.), (True, 2.)):
            data, geometry, model, configuration, vector = gradient_tests.CategoricalGradientTests().setup_case(information=information, rank=accuracy)
            counts = gen.class_time_counts(data, geometry)
            model = replace(model, class_mode="time_table", class_probabilities=counts/counts.sum(axis=1, keepdims=True),
                enabled_biases=(*model.enabled_biases, "target_vertical"), forgetting=True)
            keep = [i for i, p in enumerate(configuration.free_parameters) if not p.name.startswith("beta_class")]
            configuration = replace(configuration,
                free_parameters=tuple(configuration.free_parameters[i] for i in keep) + (
                    fit.FreeParameter("beta_class_time", -10., 10.),
                    fit.FreeParameter("beta_vertical_left", -10., 10.),
                    fit.FreeParameter("beta_vertical_right", -10., 10.)),
                fixed_parameters={**configuration.fixed_parameters, "retention": .8})
            vector = np.r_[vector[keep], 1.7, .4, -.2]
            scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy>0)
            records = []
            def prepare(*args, **kwargs):
                record = Mock(wraps=gen._prepare_score(*args, **kwargs)); records.append(record)
                return record
            with patch.object(fit, "_prepare_score", side_effect=prepare):
                local = fit._prepare_local_objective(data, geometry, model, configuration, scorer)
            for sign in (-1., 1.):
                values = vector.copy(); values[-3] *= sign
                loss, gradient = local(values)
                self.assertAlmostEqual(loss, fit.exploration_objective(values, data, geometry, model, configuration, scorer=scorer), delta=1e-8)
                for i, parameter in enumerate(configuration.free_parameters):
                    if not parameter.name.startswith("beta_"):
                        continue
                    delta = np.eye(len(values))[i] * 1e-5
                    numerical = (local(values+delta)[0]-local(values-delta)[0])/2e-5
                    self.assertAlmostEqual(gradient[i], numerical, delta=5e-5)
            self.assertEqual(records[0].call_count, 1)

    def test_saved_table_and_plot(self):
        from scripts.descriptive.categorical.plot_diagnostics import plot_class_time_table, _load_results
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            raw = _configuration()["model"]
            raw.update(class_mode="time_table", class_probabilities=self.model.class_probabilities.tolist())
            joblib.dump(raw, path / "model.joblib")
            restored = fit.parse_model_config(joblib.load(path / "model.joblib"))
            np.testing.assert_array_equal(restored.class_probabilities, self.model.class_probabilities)
            plot_class_time_table(restored, self.counts, path, "Synthetic trials")
            with Image.open(path / "class_time_table.png") as image:
                image.verify()
            results = path / "fits"
            results.mkdir()
            payload = {"schema_version": "categorical-exploration-v4-accuracy", "fit_seed": 1,
                       "config": {"model": raw}, "fit_result": {"score": {"exploration_nll": 1.}}}
            joblib.dump(payload, results / "one.joblib")
            self.assertEqual(len(_load_results(results)), 1)
            payload["fit_seed"] = 2
            payload["config"]["model"] = {**raw, "class_probabilities": [[1., 0., 0.]]*3}
            joblib.dump(payload, results / "two.joblib")
            with self.assertRaisesRegex(ValueError, "Mixed class"):
                _load_results(results)


if __name__ == "__main__":
    unittest.main()
