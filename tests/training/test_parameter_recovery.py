"""Small synthetic tasks only. No stored weights or animal behaviors are needed."""

from contextlib import ExitStack, redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import joblib
import numpy as np
import torch

from analysis.parameter_recovery.data import digest, generate_one, seed_for, synthetic_data
from analysis.parameter_recovery.metrics import center, q, same_state_policy
from uncertainty.experiments.paired import initialize
from uncertainty.training.paired import fit_dataset


class TestParameterRecovery(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.splits = dict(train=list(range(32)), validation=list(range(32, 41)))
        stack.enter_context(
            patch('uncertainty.experiments.paired.frozen_split', return_value=self.splits)
        )
        self.model, self.rec = initialize('xixi', 'no_mask', 'expected', 1234, 'depth', True)
        data = {'names': list(self.rec['split'])}
        for s, ids in self.splits.items():
            for name, val in dict(
                ids=ids,
                values=np.resize(np.arange(1, 7), (len(ids), 14)),
                lengths=np.resize([0, 1, 2], len(ids)),
                fixations=np.resize([[-1, -1], [7, -1], [2, 2]], (len(ids), 2)),
                choice=np.arange(len(ids)) % 8,
            ).items():
                data[f'c0_{s}_{name}'] = val
        (self.root / 'datasets').mkdir()
        self.source = self.root / 'datasets' / 'tiny.npz'
        np.savez(self.source, **data)
        self.row = dict(job='tiny', sha256=digest(self.source))
        self.loader = partial(synthetic_data, self.root, self.row)

    def test_preserve_trials_and_detect_tampering(self):
        _, t = self.loader(self.rec, ('validation',), 'cpu')
        d = next(iter(t.values()))['validation']
        self.assertEqual(d.lengths[:3].tolist(), [0, 1, 2])
        self.assertEqual(d.fixations[2].tolist(), [2, 2])
        self.assertEqual(
            same_state_policy(self.model, self.model, d, 0),
            dict(events=9, agreement=1.0, tv=0.0, kl=0.0),
        )
        with self.assertRaises(ValueError):
            self.loader(self.rec, ('test',), 'cpu')
        self.source.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'Synthetic input changed'):
            self.loader(self.rec, ('train',), 'cpu')

    def test_reproducibility_and_truncation(self):
        self.assertNotEqual(seed_for(1234, 0, 1, 0), seed_for(1234, 0, 1, 1))
        v = torch.arange(14).remainder(6).expand(20, -1)
        for a, b in zip(generate_one(self.model, v, 0, 7), generate_one(self.model, v, 0, 7)):
            np.testing.assert_array_equal(a, b)
        with patch(
            'analysis.parameter_recovery.data.simulate',
            return_value={'truncated': torch.tensor([True])},
        ):
            with self.assertRaisesRegex(ValueError, 'Truncated'):
                generate_one(self.model, v, 0, 7)

    def test_equivalent_logits_and_observation(self):
        w = self.model.gaze.weight.detach().numpy().T
        rng = np.random.default_rng(3)
        shifted = w + rng.normal(size=(43, 1))
        np.testing.assert_allclose(center(w), center(shifted), atol=1e-14)
        self.assertAlmostEqual(q(4, 0, 6), 1.0)
        self.assertAlmostEqual(q(4, 6, 6), 1 / 6)

    def test_resume_matches_uninterrupted(self):
        args = SimpleNamespace(
            monkey='xixi',
            group='no_mask',
            method='expected',
            choice='depth',
            unit_weights=True,
            seed=100,
            device='cpu',
            eager=True,
            reference_kernels=True,
            smoke_test=False,
            epochs=3,
            resume=False,
        )
        d1, d2 = self.root / 'full', self.root / 'interrupted'
        d2.mkdir()
        with redirect_stdout(StringIO()):
            fit_dataset(args, d1, self.loader)
            (d2 / 'STOP').touch()
            fit_dataset(args, d2, self.loader)
            self.assertTrue((d2 / 'progress.pt').exists())
            self.assertFalse((d2 / 'fit.joblib').exists())
            (d2 / 'STOP').unlink()
            args.resume = True
            fit_dataset(args, d2, self.loader)
        a, b = [joblib.load(d / 'fit.joblib') for d in (d1, d2)]
        for key in (
            'state_sha256',
            'best_epoch',
            'final_by_condition',
            'parameters',
            'input_sha256',
        ):
            self.assertEqual(a[key], b[key])
        for x, y in zip(a['history'], b['history'], strict=True):
            for key in x.keys() - {'seconds'}:
                self.assertEqual(x[key], y[key])
        self.assertEqual(
            *(
                torch.load(d / 'last.pt', map_location='cpu', weights_only=False)['model_sha256']
                for d in (d1, d2)
            )
        )

    def test_condition_pairing_and_parameter_counts(self):
        import pandas as pd

        from analysis.parameter_recovery.diagnostics import low_contrast_pairs
        from analysis.parameter_recovery.metrics import scalar_values, summarize

        model, rec = initialize('xixi', 'low', 'expected', 5, 'depth', True)
        self.assertEqual(len(list(scalar_values(model, rec['config']))), 25)
        # Two simulated repetitions have different offsets but agree on only one pair of ranks.
        obs = []
        for i, v in enumerate(((0.7, 0.5, 0.6), (0.6, 0.65, 0.45))):
            for c, a, b in zip(('0.25', '0.125', '0.0625'), (0.65, 0.55, 0.50), v):
                obs.append(
                    dict(
                        job=i,
                        monkey='xixi',
                        group='low',
                        condition=c,
                        parameter='q1',
                        truth=a,
                        estimate=b,
                        error=b - a,
                    )
                )
        df = pd.DataFrame(obs)
        pairs = low_contrast_pairs(df)
        self.assertEqual(pairs.correct_order.tolist(), [1, 2, 1])
        self.assertTrue((summarize(df).n == 2).all())
