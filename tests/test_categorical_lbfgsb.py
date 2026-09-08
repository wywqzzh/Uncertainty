"""Small-data checks for independent paired-LHS local fits."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from uncertainty.categorical import fitting, generative
from uncertainty.categorical_hierarchical import fitting as hierarchical_fit
import test_categorical_gradient as gradient_tests


class CategoricalLbfgsbTests(unittest.TestCase):
    def test_initialization_matches_hierarchical_rules(self):
        _, _, _, fit, _ = gradient_tests.CategoricalGradientTests().setup_case(information=True)
        for count in (1, 5, 220):
            starts = fitting.generate_lbfgsb_starts(fit, count)
            assert_array_equal(starts, hierarchical_fit.generate_lbfgsb_starts(fit, count))
            self.assertEqual(starts.shape, (count, len(fit.free_parameters)))
            for column, parameter in enumerate(fit.free_parameters):
                self.assertTrue(np.all(starts[:, column] >= parameter.lower))
                self.assertTrue(np.all(starts[:, column] <= parameter.upper))
                if not parameter.name.startswith("beta_"):
                    assert_array_equal(starts[1::2, column], starts[0:count - 1:2, column])

    def test_single_local_fit_uses_supplied_start_and_gradient(self):
        for information in (False, True):
            data, geometry, model, fit, _ = gradient_tests.CategoricalGradientTests().setup_case(information=information, rank=1.)
            model = replace(model, normalize_features=True)
            fit = replace(fit, optimizer="lbfgsb", optimizer_options={"lbfgsb_maxiter": 2})
            initial = fitting.generate_lbfgsb_starts(fit, 4)[1]
            original = initial.copy()
            with patch.object(fitting, "differential_evolution", side_effect=AssertionError("DE must not run")), \
                    patch.object(fitting, "minimize", wraps=fitting.minimize) as optimizer:
                result = fitting.fit_exploration(data, geometry, model, fit, initial_values=initial)
            self.assertEqual(optimizer.call_count, 1)
            self.assertTrue(optimizer.call_args.kwargs["jac"])
            assert_array_equal(optimizer.call_args.args[1], original)
            assert_array_equal(initial, original)
            assert_array_equal(result.initial_parameter_values, original)
            self.assertIsNone(result.de_converged)
            self.assertIsNone(result.de_message)
            self.assertIsInstance(result.lbfgsb_converged, bool)
            self.assertEqual(result.success, result.converged)
            self.assertLessEqual(result.objective_value, fitting.exploration_objective(
                initial, data, geometry, model, fit) + 1e-9)
            replay = generative.run_model(data, geometry, model, result.params)
            self.assertAlmostEqual(result.score.exploration_nll, replay.score.exploration_nll, places=10)
            repeated = fitting.fit_exploration(data, geometry, model, fit, initial_values=initial)
            assert_array_equal(result.free_parameter_values, repeated.free_parameter_values)

    def test_fixed_subsets_and_default_single_start(self):
        data, geometry, model, full, vector = gradient_tests.CategoricalGradientTests().setup_case(information=False)
        for free_names in (set(), {"gamma"}, {"beta_value"}, {"gamma", "beta_value"}):
            fixed = dict(full.fixed_parameters)
            fixed.update((p.name, float(v)) for p, v in zip(full.free_parameters, vector) if p.name not in free_names)
            fit = replace(full, optimizer="lbfgsb", optimizer_options={"lbfgsb_maxiter": 2},
                          free_parameters=tuple(p for p in full.free_parameters if p.name in free_names),
                          fixed_parameters=fixed)
            result = fitting.fit_exploration(data, geometry, model, fit)
            assert_array_equal(result.initial_parameter_values, fitting.generate_lbfgsb_starts(fit, 1)[0])
            assert_allclose(result.objective_value, fitting.exploration_objective(
                result.free_parameter_values, data, geometry, model, fit), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
