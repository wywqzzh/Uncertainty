import unittest
from unittest.mock import patch

import torch

from analysis.stop_without_stop_loss.fit import GazeChoice
from uncertainty.data.tensors import TrialTensors
from uncertainty.experiments.paired import initialize


class NoStopTest(unittest.TestCase):
    def setUp(self):
        with patch(
            "uncertainty.experiments.paired.frozen_split",
            return_value=dict(train=[], validation=[]),
        ):
            self.ref, _ = initialize("xixi", "c1", "expected", 1234, "depth", True)
        self.model = GazeChoice(self.ref)
        self.d = TrialTensors(
            torch.arange(42).view(3, 14) % 6,
            torch.tensor([[-1, -1, -1], [2, -1, -1], [2, 6, 13]]),
            torch.tensor([0, 1, 3]),
            torch.tensor([2, 6, 5]),
        )

    def test_loss_gradient(self):
        d = self.d
        fx, obs, stop, path, _ = self.ref.per_history(
            d.value_indices, d.fixations, d.lengths, None, 0
        )
        target = -obs.sum() / 4 - path[torch.arange(3), 0, d.choices].mean()
        actual = self.model(d, None, 0, 4 / 3, None)
        torch.testing.assert_close(target, actual)
        params = list(self.model.parameters())
        self.assertEqual(sum(p.numel() for p in params), 610)
        for a, b in zip(torch.autograd.grad(target, params), torch.autograd.grad(actual, params)):
            torch.testing.assert_close(a, b)
        with torch.no_grad():
            self.ref.stop_bias.fill_(float("nan"))
            self.ref.log_certainty.fill_(float("nan"))
            d.fixations[0] = 12
            torch.testing.assert_close(actual, self.model(d, None, 0, 4 / 3, None))

    def test_prefix(self):
        d = self.d
        d.value_indices[1] = d.value_indices[2]
        b, p, _ = self.model.states(d, 0)
        torch.testing.assert_close(b[1, 1], b[2, 1])
        torch.testing.assert_close(
            self.model.predict(d, 0)[0][1, 1], self.model.predict(d, 0)[0][2, 1]
        )

    def test_step_sequence(self):
        from uncertainty.belief.recursion import belief_sequence

        d = self.d
        all_b, prev, active = self.model.states(d, 0)
        prior = None
        for t in range(prev.shape[1]):
            hist, _ = belief_sequence(
                self.model.belief,
                "expected",
                d.value_indices,
                prev[:, t : t + 1],
                active[:, t : t + 1],
                None,
                0,
                prior,
                False,
            )
            prior = hist[:, 0]
            torch.testing.assert_close(all_b[:, t], prior[:, 0])

    def test_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from copy import deepcopy
        import numpy as np
        from uncertainty.training.cuda_graph import save_progress, make_update
        from uncertainty.training.checkpoint import restore_optimizer

        resumed = deepcopy(self.model)
        config = dict(
            gradient_clip=5.0, batch_size=3, capacities=[None], train_mean_fixations=[4 / 3]
        )
        opt = torch.optim.Adam(self.model.parameters(), lr=0.001, fused=False)
        generator = torch.Generator().manual_seed(1)
        rng = np.random.default_rng(1234)
        step = make_update(self.model, [self.d], opt, generator, config, False)
        step([rng.permutation(3)])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "progress.pt"
            save_progress(path, {}, self.model, opt, rng, generator)
            expected = step([rng.permutation(3)])
            other = torch.optim.Adam(resumed.parameters(), lr=0.001, fused=False)
            s = torch.load(path, weights_only=False)
            restore_optimizer(s, resumed, other)
            rng.bit_generator.state = s["rng"]
            generator.set_state(s["sampler"])
            again = make_update(resumed, [self.d], other, generator, config, False)
            torch.testing.assert_close(expected, again([rng.permutation(3)]), atol=0, rtol=0)
            torch.testing.assert_close(
                self.model.state_dict(), resumed.state_dict(), atol=0, rtol=0
            )


class AnalysisTest(unittest.TestCase):
    def test_pairs(self):
        import numpy as np
        import pandas as pd
        from analysis.stop_without_stop_loss.validation import ranking

        d = pd.DataFrame(
            dict(condition=list("AAAABB"), stop=[0, 1, 0, 1, 0, 1], step=[1, 1, 2, 2, 1, 1])
        )
        idx = np.array([0, 1, 1, 0, 0, 1])
        scores = {"u": np.array([1.0, 2.0, 4.0, 4.0, 10.0, 9.0])}
        for same, pairs, credit in [(True, 3, 1.5), (False, 5, 2.5)]:
            point, reps, n = ranking(d, scores, idx, np.ones((3, 2)), same)["u"]
            self.assertEqual(n, pairs)
            self.assertAlmostEqual(point, credit / pairs)
            np.testing.assert_allclose(reps, point)

    def test_training_policy(self):
        import numpy as np
        from analysis.stop_without_stop_loss.replay import static_policy

        pi = np.array([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]])
        p = static_policy(pi, np.array([1, 1, 2]))
        np.testing.assert_allclose(p[[1, 2, 3]], [[0.3, 0.7], [0.9, 0.1], [0.5, 0.5]])

    def test_high_value_comparison(self):
        import numpy as np
        import pandas as pd
        from analysis.stop_without_stop_loss.high_value import estimates

        # The last step lacks a high-U decision and must drop out entirely.
        d = pd.DataFrame(
            dict(
                best=[12.0] * 5,
                best_path=[0.5] * 5,
                session=[1] * 5,
                condition=["1"] * 5,
                step=[1, 1, 1, 2, 2],
                stop=[1, 0, 0, 1, 1],
                dataset=["D"] * 5,
                trial=np.arange(5),
                uncertainty=[0.3, 0.4, 0.6, 0.3, 0.45],
            )
        )
        r = estimates({"a": d, "b": d}, "shared")
        self.assertEqual(len(r), 6)
        for row in r:
            self.assertEqual(row["retained"], 3)
            self.assertEqual(row["low_minus_high"], 1.0)
            self.assertEqual(row["decisions"], 1)

    def test_training_standardization(self):
        import pandas as pd
        from analysis.stop_without_stop_loss.validation import design, CONTROLS

        d = pd.DataFrame(
            dict(
                split=["train", "train", "validation"],
                condition="1",
                step=1,
                node=1,
                n=0,
                both=False,
                revisit=False,
                layer=1,
                unique=1,
                max_visits=1,
                uncertainty=[0.0, 0.2, 0.9],
                **{k: [1.0, 1.0, 2.0] for k in CONTROLS}
            )
        )
        self.assertEqual(design(d).uncertainty.tolist(), [-1.0, 1.0, 8.0])
