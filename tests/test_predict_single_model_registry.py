from __future__ import annotations

import unittest

from scripts.descriptive.predict_single import model_registry
from uncertainty.model.descriptive.params import exploration_param_keys


class PredictSingleModelRegistryTests(unittest.TestCase):
    def test_registry_contains_twenty_seven_unique_models(self) -> None:
        configs = model_registry.MODEL_CONFIGS
        self.assertEqual(len(configs), 27)
        self.assertEqual(len({config.name for config in configs}), 27)
        self.assertEqual(
            model_registry.group_ids(),
            (
                "dir_no-forget_free-u",
                "dir_forget_free-u",
                "dir_forget_fixed-u",
                "lav_no-forget_no-u",
                "lav_forget_no-u",
                "lac_no-forget_no-u",
                "lac_forget_no-u",
            ),
        )

    def test_bias_tokens_are_positive_and_ordered(self) -> None:
        self.assertEqual(model_registry.enabled_biases_from_token("none"), ())
        self.assertEqual(
            model_registry.enabled_biases_from_token("d-sw-cl-tr"),
            ("distance", "switch", "class", "tree"),
        )
        with self.assertRaises(ValueError):
            model_registry.enabled_biases_from_token("tr-d")

    def test_model_specs_match_policy_and_u_mode(self) -> None:
        direct = model_registry.CONFIG_BY_NAME["dir_no-forget_free-u_d-cl-tr"]
        direct_keys = exploration_param_keys(direct.model_spec())
        self.assertIn("beta_u", direct_keys)
        self.assertIn("beta_v", direct_keys)

        fixed = model_registry.CONFIG_BY_NAME["dir_forget_fixed-u_d-cl-tr"]
        with self.assertRaisesRegex(ValueError, "fixed beta_u"):
            fixed.model_spec()
        fixed_keys = exploration_param_keys(fixed.model_spec(fixed_beta_u=1.2))
        self.assertNotIn("beta_u", fixed_keys)
        self.assertIn("retention", fixed_keys)

        lookahead = model_registry.CONFIG_BY_NAME["lac_forget_no-u_d-cl-tr"]
        lookahead_keys = exploration_param_keys(lookahead.model_spec())
        self.assertIn("beta_q", lookahead_keys)
        self.assertIn("beta_v_path", lookahead_keys)
        self.assertIn("beta_u_path", lookahead_keys)
        self.assertNotIn("beta_u", lookahead_keys)


if __name__ == "__main__":
    unittest.main()
