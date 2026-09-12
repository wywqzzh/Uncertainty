"""Dataset comparison rendering without fitting or changing real data."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from PIL import Image
from scripts.descriptive.categorical import plot_dataset_comparison as script


class DatasetComparisonTests(unittest.TestCase):
    def test_static_and_dynamic_switch_contributions(self):
        r = np.arange(1, 6)
        model = SimpleNamespace(switch_mode='static', switch_center=None, switch_tau=None)
        np.testing.assert_array_equal(script.switch_contribution(model, -.3, r), np.full(5, -.6))
        model = SimpleNamespace(switch_mode='exponential', switch_center=2.6, switch_tau=1.7)
        np.testing.assert_allclose(script.switch_contribution(model, .2, r), .4*np.expm1((r-2.6)/1.7))

    def test_requires_matching_labels(self):
        with self.assertRaises(SystemExit):
            script.main(['--result-dirs', 'a', 'b', '--labels', 'one', '--output-dir', 'unused'])

    def test_three_figures_with_fixed_and_calibrated_datasets(self):
        items = []
        for index in range(5):
            states = index+4
            metrics = dict(overall_accuracy=np.array([.5]), overall_top2=np.array([.8]),
                           replay_nll=np.array([8.]), step_count=np.ones(states-2)*10,
                           accuracy=np.full((1, states-2), .5), top2_accuracy=np.full((1, states-2), .8),
                           confusion=np.eye(14)[None], beliefs=dict(
                               overall_mean=np.linspace(1, .2, states), overall_low=np.linspace(.95, .1, states),
                               overall_high=np.linspace(1, .3, states), terminal_mean=np.eye(6)*.5+1/12,
                               terminal_std=np.full((6, 6), .1)))
            model = SimpleNamespace(switch_mode='static' if index >= 3 else 'exponential',
                                    switch_center=2.6, switch_tau=1.7, value_levels=np.arange(1, 7))
            params = SimpleNamespace(q_near=.9, a_far=.2, gamma=3., beta_switch=-.03)
            items.append(dict(label=f'mask-{index}', title=f'mask-{index}',
                              subject='Xixi' if index < 3 else 'Yaya', metrics=metrics, model=model,
                              params=params, geometry=SimpleNamespace(distances=np.array([[0., 1.]])),
                              selected=[dict(fit_result=dict(params=dict(gamma=3., beta_switch=-.03)))], total=150,
                              counts=np.array([20, 10]), observed=np.array([.2, .3]), predicted=np.array([.25, .3]),
                              calibration=None if index>=2 else dict(run_lengths=[1, 2], fitted_rates=[.2, .3])))
        with TemporaryDirectory() as directory:
            output = Path(directory)
            script.plot_comparison(items, output)
            files = list(output.glob('*.png'))
            self.assertEqual(len(files), 3)
            for file in files:
                with Image.open(file) as image:
                    self.assertGreater(image.width, 2000)
                    image.verify()


if __name__ == '__main__':
    unittest.main()
