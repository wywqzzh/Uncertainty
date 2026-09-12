"""Duration experiments differ only by aligned versus shuffled input times."""

from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
import yaml

from uncertainty.categorical import parse_fit_config, parse_model_config, generate_lbfgsb_starts


class DurationConfigTests(unittest.TestCase):
    def test_locked_configs_and_paired_starts(self):
        directory = Path(__file__).resolve().parents[1] / "scripts/descriptive/sequence/configs"
        anchor = yaml.safe_load((directory / "joint-c03.yaml").read_text())
        configs = [yaml.safe_load((directory / f"{name}.yaml").read_text())
                   for name in ("joint-time", "joint-time-shuffled")]
        starts = []
        for config, mode in zip(configs, ("actual", "shuffled")):
            fit = parse_fit_config(config["fit"], parse_model_config(config["model"]))
            self.assertEqual(len(fit.free_parameters), 20)
            self.assertEqual(fit.choice_lambda, .3)
            self.assertEqual(config["duration"]["mode"], mode)
            starts.append(generate_lbfgsb_starts(fit, 200))
            index = [p.name for p in fit.free_parameters].index("observation_tau_ms")
            bins = np.floor(200*np.log(starts[-1][:, index])/np.log(1000.)).astype(int)
            np.testing.assert_array_equal(np.sort(bins), np.arange(200))
            reduced = deepcopy(config)
            reduced.pop("duration")
            self.assertTrue(reduced["model"].pop("duration_observation"))
            self.assertEqual(reduced["fit"]["parameters"].pop("observation_tau_ms"), {"bounds": [1., 1000.]})
            self.assertEqual(reduced, anchor)
        np.testing.assert_array_equal(starts[0], starts[1])


if __name__ == "__main__":
    unittest.main()
