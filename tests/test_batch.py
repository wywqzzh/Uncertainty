from __future__ import annotations

import unittest

import numpy as np

from uncertainty.model import decode_parameters, fit_exploration, parse_fit_config, parse_model_config
from uncertainty.task import make_geometry, prepare_trials


def _model():
    return parse_model_config(
        {
            "prior_mean": 3.5,
            "prior_std": 5.0,
            "sigma_max_cap": 30.0,
            "policy": "direct",
            "lookahead_objective": None,
            "forgetting": False,
            "enabled_biases": ["distance"],
        }
    )


def _fit(parameters, optimizer="de_lbfgsb", restarts=1):
    return {
        "optimizer": optimizer,
        "seed": 7,
        "restarts": restarts,
        "optimizer_options": {},
        "parameters": parameters,
    }


def _fixed_parameters():
    return {
        "log_sigma_min": {"fixed": float(np.log(0.2))},
        "sigma_max_fraction": {"fixed": 0.4},
        "gamma": {"fixed": 1.0},
        "beta_value": {"fixed": 0.8},
        "beta_uncertainty": {"fixed": 1.2},
        "beta_distance": {"fixed": 0.3},
    }


class FitConfigurationTests(unittest.TestCase):
    def test_fixed_and_bounded_parameters_are_detected_automatically(self) -> None:
        parameters = _fixed_parameters()
        parameters["beta_value"] = {"bounds": [0.0, 10.0]}
        fit = parse_fit_config(_fit(parameters), _model())
        self.assertEqual(tuple(p.name for p in fit.free_parameters), ("beta_value",))
        self.assertNotIn("beta_value", fit.fixed_parameters)
        params = decode_parameters(np.array([0.8]), _model(), fit)
        self.assertEqual(params.exploration.beta_value, 0.8)
        self.assertAlmostEqual(params.exploration.sigma_min, 0.2)

    def test_initial_is_rejected(self) -> None:
        parameters = _fixed_parameters()
        parameters["beta_value"] = {"bounds": [0.0, 10.0], "initial": 1.0}
        with self.assertRaisesRegex(ValueError, "initial has been removed"):
            parse_fit_config(_fit(parameters), _model())

    def test_fixed_and_bounds_are_mutually_exclusive(self) -> None:
        parameters = _fixed_parameters()
        parameters["beta_value"] = {"fixed": 1.0, "bounds": [0.0, 10.0]}
        with self.assertRaisesRegex(ValueError, "exactly one"):
            parse_fit_config(_fit(parameters), _model())

    def test_inactive_parameter_is_rejected(self) -> None:
        parameters = _fixed_parameters()
        parameters["beta_tree"] = {"fixed": 1.0}
        with self.assertRaisesRegex(ValueError, "inactive or unknown"):
            parse_fit_config(_fit(parameters), _model())

    def test_de_lbfgsb_requires_one_restart(self) -> None:
        with self.assertRaisesRegex(ValueError, "restarts=1"):
            parse_fit_config(_fit(_fixed_parameters(), restarts=2), _model())

    def test_choice_side_parameter_is_optional_and_explicit(self) -> None:
        rules = {
            "beta_choice_value": {"fixed": 1.0},
            "beta_choice_uncertainty": {"fixed": 0.5},
            "beta_choice_side": {"bounds": [-3.0, 3.0]},
        }
        fit = parse_fit_config(_fit(rules), _model(), stage="choice")
        self.assertEqual(tuple(parameter.name for parameter in fit.free_parameters), ("beta_choice_side",))

    def test_all_fixed_fit_uses_no_manual_start(self) -> None:
        model = _model()
        fit = parse_fit_config(_fit(_fixed_parameters()), model)
        geometry = make_geometry(1.0)
        batch = prepare_trials(
            [{
                "trial_id": 1,
                "node_values": np.arange(14, dtype=float) % 6 + 1,
                "fixation_seq": [1, 3, 7],
                "chosen_path": (1, 3, 7),
                "optimal_path": (2, 6, 14),
            }],
            geometry,
        )
        result = fit_exploration(batch, geometry, model, fit)
        self.assertEqual(result.evaluations, 1)
        self.assertEqual(result.free_parameter_names, ())
        self.assertTrue(np.isfinite(result.score.exploration_nll))


if __name__ == "__main__":
    unittest.main()
