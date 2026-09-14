"""Train, save and replay real joint models using a small temporary dataset."""

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import yaml

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from uncertainty.differentiable import TrialTensors
    from uncertainty.task import make_geometry
    from scripts.descriptive.differentiable import common, fit, evaluate


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(torch is None, "Differentiable model requires PyTorch")
class DifferentiableScriptTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = yaml.safe_load((ROOT / 'scripts/descriptive/differentiable/configs/linear.yaml').read_text())
        geometry = make_geometry(1.)
        rows = []
        for session in ('train', 'validation', 'test'):
            for i, sequence in enumerate(([1, 3, 7], [2, 2], [], [14])):
                rows.append(dict(trial_uid=len(rows), session_id=session, choice_valid=True,
                                 node_values=np.resize(np.roll(np.arange(1., 7.), i), 14),
                                 fixation_seq=sequence, chosen_path=geometry.paths[i], optimal_path=geometry.paths[0]))
        source = self.root / 'example.joblib'
        joblib.dump(pd.DataFrame(rows), source)
        self.config['split'] = dict(dataset='example', path=str(source),
                                    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                    train_sessions=['train'], validation_sessions=['validation'], test_sessions=['test'])
        self.config['training'].update(max_epochs=3, batch_size=2)
        self.config.update(count=2)
        self.prepared = {name: common.load_subset(self.config, name) for name in ('train', 'validation')}
        self.cache = self.root / 'cache.joblib'
        joblib.dump(self.prepared, self.cache)

    def test_both_readouts_fit_and_restore_the_best_joint_state(self):
        for kind in ('linear', 'mlp', 'voi', 'ig', 'both'):
            config = deepcopy(self.config)
            config['model']['readout'] = kind if kind in ('linear', 'mlp') else 'mlp'
            if kind in ('voi', 'ig', 'both'):
                config['model']['path_information'] = dict(mode=kind, chunk_size=128)
            output = self.root / kind
            fit.fit_one(config, 1234, self.cache, output)
            path = output / 'data/example/example_seed-1234.joblib'
            result = common.load_result(path)
            model = common.restore_model(result)
            best = result['history'][result['best_epoch']-1]
            for name, value in common.observation_parameters(model).items():
                self.assertEqual(value, best[name])
            self.assertNotEqual(model.belief.q_near.item(), config['model']['belief']['initial']['q_near'])
            torch.manual_seed(1234)
            initial = common.build_model(config, self.prepared['train']['geometry'])
            self.assertFalse(torch.equal(initial.eye_head.weight, model.eye_head.weight))
            self.assertFalse(torch.equal(initial.choice_head.weight, model.choice_head.weight))
            prepared = self.prepared['validation']
            values = TrialTensors.from_trials(prepared['trials'], prepared['geometry'], range(1,7))
            state = {k: v.clone() for k,v in model.state_dict().items()}
            replay = common.evaluate(model, values, prepared, result['train_mean_length'], 1)
            batched = common.evaluate(model, values, prepared, result['train_mean_length'], 4)
            for key in ('objective', 'selection_score', 'eye_nll_mean', 'choice_nll_mean', 'eye_top1', 'choice_top1'):
                self.assertAlmostEqual(replay[key], result['validation'][key], places=12)
                self.assertAlmostEqual(replay[key], batched[key], places=12)
            for key, value in state.items():
                torch.testing.assert_close(model.state_dict()[key], value, rtol=0., atol=0.)
            if kind == 'both':
                from scripts.descriptive.path_information.plot import main as plot_information
                with redirect_stdout(io.StringIO()):
                    plot_information(['--result-dir', str(self.root), '--modes', 'both',
                                      '--device', 'cpu', '--features'])
                self.assertTrue((self.root / 'figs/model_comparison.png').exists())
                self.assertTrue((output / 'figs/information_features.png').exists())

    def test_cli_smoke_and_dry_run_do_not_prepare_test_or_save_results(self):
        path = self.root / 'config.yaml'
        path.write_text(yaml.safe_dump(self.config))
        output = self.root / 'smoke'
        arguments = ['--config', str(path), '--output-dir', str(output), '--max-workers', '1']
        for option in ('--smoke-test', '--dry-run'):
            with patch.object(fit, 'load_subset', wraps=common.load_subset) as loader, redirect_stdout(io.StringIO()):
                self.assertEqual(fit.main(arguments + [option]), 0)
            self.assertEqual([call.args[1] for call in loader.call_args_list], ['train', 'validation'])
            self.assertFalse(output.exists())

    def test_final_evaluation_selects_before_test_and_uses_learned_belief(self):
        output = self.root / 'results'
        fit.fit_one(self.config, 1234, self.cache, output)
        with patch.object(evaluate, 'load_subset', side_effect=AssertionError('Dry run must not load data')), redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main(['--result-dir', str(output)]), 0)
        self.assertFalse((output / 'final').exists())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main(['--result-dir', str(output), '--unlock-test']), 0)
        saved = common.load_result(output / 'data/example/example_seed-1234.joblib')
        final = joblib.load(output / 'final/evaluation.joblib')
        self.assertEqual(set(final['subsets']), {'train', 'validation', 'test'})
        self.assertAlmostEqual(final['subsets']['validation']['selection_score'], saved['validation']['selection_score'], places=12)
        self.assertEqual(final['checkpoint']['sha256'], hashlib.sha256((output / 'data/example/example_seed-1234.joblib').read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
