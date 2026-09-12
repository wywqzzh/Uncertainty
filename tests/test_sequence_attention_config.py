"""The attention contrast changes persistence only, on the frozen joint anchor."""

from pathlib import Path
import unittest
import yaml

from uncertainty.categorical import parse_model_config, parse_fit_config


class AttentionConfigTests(unittest.TestCase):
    def test_configurations_share_joint_loss_and_observation_rules(self):
        root = Path(__file__).resolve().parents[1] / 'scripts/descriptive/sequence/configs'
        anchor = yaml.safe_load((root / 'joint-c03.yaml').read_text())
        for name, count in (('attention', 22), ('attention-iid', 21)):
            config = yaml.safe_load((root / f'{name}.yaml').read_text())
            model = parse_model_config(config['model'])
            fit = parse_fit_config(config['fit'], model)
            self.assertTrue(model.path_attention)
            self.assertEqual(len(fit.free_parameters), count)
            self.assertEqual(fit.choice_lambda, .3)
            for parameter, rule in anchor['fit']['parameters'].items():
                self.assertEqual(config['fit']['parameters'][parameter], rule)
            self.assertEqual(config['fit']['regularization'], anchor['fit']['regularization'])
            if name.endswith('iid'):
                self.assertEqual(fit.fixed_parameters['attention_retention'], 0.)


if __name__ == '__main__':
    unittest.main()
