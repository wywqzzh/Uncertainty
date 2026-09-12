"""Small temporary duration figures, using the production plotting functions."""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.descriptive.sequence.duration import plot
from test_categorical_joint_choice import case


class DurationPlotTests(unittest.TestCase):
    def test_duration_figures_are_readable_and_use_training_only(self):
        config, model, params, geometry, data = case()
        params = replace(params, observation_tau_ms=150.)
        active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
        data = replace(data, fixation_duration_ms=np.where(active, 200., 0.))
        main = {"evaluation_params": asdict(params), "evaluation_config": config, "split": {}}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(plot, "load_subset", return_value=(data, geometry, model, None)) as load:
                plot.plot_durations(data, main, [main], output, title="Synthetic TRAIN duration diagnostics")
            self.assertEqual(load.call_args.args[2], "train")
            self.assertEqual({path.name for path in output.iterdir()}, {
                "duration_distribution.png", "duration_observation.png", "duration_parameter_tradeoff.png"})
            for path in output.iterdir():
                with Image.open(path) as image:
                    self.assertGreater(image.width, 500)
                    image.verify()


if __name__ == "__main__":
    unittest.main()
