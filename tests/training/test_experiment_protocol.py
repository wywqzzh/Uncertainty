"""Contract tests for the shared fitting protocol, using synthetic trials only."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.data import datasets
from uncertainty.evaluation.metrics import evaluate_prediction
from uncertainty.evaluation.validation import score_predictions
from uncertainty.experiments import queue as run
from uncertainty.experiments.paired import initialize
from uncertainty.experiments.registry import EXPERIMENTS, PAIRED, output_root
from uncertainty.task import make_geometry, prepare_trials
from uncertainty.training import paired as fit
from uncertainty.training.cuda_graph import resume_progress, save_progress


class ProtocolTests(unittest.TestCase):
    def test_unique_records(self):
        self.assertEqual(set(EXPERIMENTS), set(range(1, 17)))
        paths = [path for spec in EXPERIMENTS.values() for path in spec.checkpoints()]
        self.assertEqual(len(paths), 92)
        self.assertEqual(len(set(paths)), len(paths))
        for index in (8, 9, 10):
            original, unit, expected = (PAIRED[i] for i in (index, index + 3, index + 6))
            self.assertEqual(original.choice, unit.choice)
            self.assertEqual(unit.choice, expected.choice)
            self.assertEqual(
                (original.update, unit.update, expected.update), ('sampled', 'sampled', 'expected')
            )
            self.assertEqual(
                (original.terminal_weight, unit.terminal_weight, expected.terminal_weight), (2, 1, 1)
            )

    def test_registered_fit_and_six_job_queue_share_protocol(self):
        for number, spec in PAIRED.items():
            with patch.object(
                sys, 'argv', ['fit', '--model-id', str(number), '--group', 'c1', '--monkey', 'yaya']
            ), patch.object(fit, 'fit') as call:
                fit.main()
                options = call.call_args.args[0]
            self.assertEqual(options.output, output_root(number))
            self.assertEqual(options.unit_weights, spec.terminal_weight == 1)
            with patch.object(sys, 'argv', ['run', '--model-id', str(number)]), patch.object(
                run, 'run_one'
            ) as queue:
                run.main()
            jobs = set()
            for item in queue.call_args_list:
                (method, monkey, group, choice), args = item.args
                self.assertEqual((method, choice), (options.method, options.choice))
                self.assertEqual(
                    (args.output, args.unit_weights), (output_root(number), options.unit_weights)
                )
                jobs.add((monkey, group))
            self.assertEqual(jobs, {(m, g) for m in ('xixi', 'yaya') for g in ('no_mask', 'c1', 'low')})

    def test_rebuild_without_checkpoints_and_detect_reordering(self):
        name = 'Xixi5_dedup'
        frame = pd.DataFrame(dict(trial_uid=np.arange(40), choice_valid=True))
        split = datasets.trial_split(frame, 1234)
        digests = {
            k: hashlib.sha256(np.array(split[k], '<i8').tobytes()).hexdigest()
            for k in ('train', 'validation')
        }
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'trials.joblib'
            joblib.dump(frame, source)
            manifest = Path(folder) / 'protocol.json'
            manifest.write_text(
                json.dumps(dict(seed=1234, method='trial', yaya_reveal_radius=2.4, sha256={name: digests}))
            )
            with patch.dict(datasets.DATASET_PATHS, {name: source}), patch.object(
                datasets, 'SPLIT_MANIFEST', manifest
            ):
                # The initialization seed must never change the held-out population.
                _, record = initialize('xixi', 'no_mask', 'sampled', seed=9876)
                self.assertEqual(record['split'][name], {k: split[k] for k in digests})
                joblib.dump(frame.iloc[::-1], source)
                with self.assertRaisesRegex(ValueError, 'IDs differ'):
                    datasets.frozen_split(name)

    def test_validation_agrees_across_interfaces(self):
        geom = make_geometry(1, layout='bhv')
        rng = np.random.default_rng(1234)
        for lengths in ((0, 0), (3, 0, 2)):
            trials = prepare_trials(
                [
                    dict(
                        trial_id=i,
                        node_values=np.resize(np.arange(1, 7), 14),
                        fixation_seq=[1, 3, 7][:n],
                        chosen_path=geom.paths[i],
                        optimal_path=geom.paths[0],
                    )
                    for i, n in enumerate(lengths)
                ],
                geom,
            )
            n, steps = trials.fixations.shape
            fx, stop, choice = [
                torch.tensor(rng.normal(size=shape)).log_softmax(-1)
                for shape in ((n, steps, 14), (n, steps + 1, 2), (n, 8))
            ]
            pred = SimpleNamespace(
                fixation_probabilities=fx.exp().numpy(),
                stop_probabilities=stop.exp().numpy(),
                choice_probabilities=choice.exp().numpy(),
                choice_log_probabilities=choice.numpy(),
            )
            baseline = evaluate_prediction(pred, trials, geom, ['s'] * n)
            paired = score_predictions(
                fx.numpy(), choice, stop, trials, torch.arange(n), torch.tensor(lengths)
            )
            for key, value in paired.items():
                legacy = (
                    'selection_score' if key == 'score' else key + '_mean' if key.endswith('_nll') else key
                )
                self.assertAlmostEqual(value, baseline[legacy], places=13, msg=key)

    def test_resume_restores_model_optimizer_and_both_rng_streams(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters())
        sampler = torch.Generator().manual_seed(47)
        rng = np.random.default_rng(19)
        record = dict(
            schema_version='fixture',
            split={},
            config={},
            device='cpu',
            cuda_graph=False,
            replay_seeds={},
            fast_cuda=False,
        )
        model.fast_cuda = False

        def step():
            optimizer.zero_grad()
            x = torch.rand((3, 2), generator=sampler) * float(rng.random())
            model(x).sum().backward()
            optimizer.step()
            return model.weight.detach().clone()

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'progress.pt'
            step()
            save_progress(path, record, model, optimizer, rng, sampler)
            expected = step()
            resume_progress(path, record, model, optimizer, rng, sampler)
            torch.testing.assert_close(step(), expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
                resume_progress(path, dict(record, config={'seed': 2}), model, optimizer, rng, sampler)
