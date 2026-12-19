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

from scripts.fit import (
    fit_batch,
    fit_single_model,
    step1_fit_belief_search,
    step2_fit_hybrid,
    step5_fit_belief_without_stop as no_stop,
    step6_verify_model_fits as checks,
)
from uncertainty.data import datasets
from uncertainty.evaluation.metrics import evaluate_prediction, score_predictions
from uncertainty.evaluation.prediction import evaluate_model
from uncertainty.experiments.jobs import EXPERIMENTS, PAIRED, jobs, output_root
from uncertainty.task import make_geometry, prepare_trials
from uncertainty.training.bayesian import initialize
from uncertainty.training.checkpoint import (
    restore_optimizer,
    resume_progress,
    save_progress,
)


class ProtocolTests(unittest.TestCase):
    def test_unique_records(self):
        self.assertEqual(set(EXPERIMENTS), {1, 2, 12, 15, 17})
        paths = [job.archive for number in EXPERIMENTS for job in jobs(number)]
        self.assertEqual(len(paths), 34)
        self.assertEqual(len(set(paths)), len(paths))
        self.assertEqual(set(PAIRED), {12, 15, 17})
        self.assertEqual((PAIRED[12]['update'], PAIRED[15]['update']), ('sampled', 'expected'))
        for spec in PAIRED.values():
            self.assertEqual((spec['choice'], spec['terminal_weight']), ('depth', 1))

    def test_formal_entry_points_only_schedule_their_own_six_groups(self):
        for entry, number in ((step1_fit_belief_search, 15), (step2_fit_hybrid, 17)):
            with patch.object(sys, "argv", ["fit", "--dry-run"]), patch.object(
                fit_batch, "run_batch"
            ) as batch:
                entry.main()
            self.assertCountEqual(batch.call_args.args[0], jobs(number))
            self.assertTrue(batch.call_args.kwargs["dry_run"])

    def test_no_stop_seeds_and_groups(self):
        primary = [(j.monkey, j.group, 1234) for j in jobs(15)]
        repeats = [(m, g, seed) for seed in (1235, 1236) for m, g, _ in primary if g != "no_mask"]
        self.assertCountEqual(no_stop.tasks_for("primary"), primary)
        self.assertCountEqual(no_stop.tasks_for("replicate"), repeats)
        self.assertCountEqual(no_stop.tasks_for("all"), primary + repeats)
        with (
            patch.object(sys, "argv", ["fit", "--verify-only"]),
            patch.object(no_stop, "verify_fits") as verify,
            patch.object(no_stop, "run_logged") as launch,
            patch.object(no_stop, "train") as train,
        ):
            no_stop.main()
        self.assertCountEqual(verify.call_args.args[0], primary + repeats)
        launch.assert_not_called()
        train.assert_not_called()

    def test_paper_checks_include_history_and_no_stop_without_writing(self):
        for flag in ("--all", "--paper"):
            with (
                patch.object(sys, "argv", ["verify", flag]),
                patch.object(checks, "verify_pairs", return_value=[]) as pairs,
                patch.object(checks.step3_fit_history_choice, "run") as choice,
                patch.object(checks.step4_fit_history_stop, "run") as stop,
                patch.object(no_stop, "verify_fits") as extra,
                patch.object(checks, "write_summary") as write,
            ):
                checks.main()
            pairs.assert_called_once_with(False, "cuda")
            write.assert_not_called()
            if flag == "--paper":
                choice.assert_called_once_with(verify_only=True)
                stop.assert_called_once_with(verify_only=True)
                self.assertEqual(len(list(extra.call_args.args[0])), 14)
            else:
                choice.assert_not_called()
                stop.assert_not_called()
                extra.assert_not_called()

    def test_single_and_batch_entries_select_the_same_jobs(self):
        for number in (12, 15, 17):
            argv = ["fit", "--model-id", str(number), "--group", "c1", "--monkey", "yaya"]
            with patch.object(sys, "argv", argv), patch.object(fit_single_model, "fit_one") as fit:
                fit_single_model.main()
            job = fit.call_args.args[0]
            self.assertEqual(job.number, number)
            self.assertTrue(job.path().is_relative_to(output_root(number)))
            with patch.object(sys, "argv", ["run", "--model-id", str(number)]), patch.object(
                fit_batch, "run_batch"
            ) as batch:
                fit_batch.main()
            tasks = batch.call_args.args[0]
            self.assertEqual(len(tasks), 6)
            self.assertIn(job, tasks)
            self.assertEqual(
                {(j.monkey, j.group) for j in tasks},
                {(m, g) for m in ("xixi", "yaya") for g in ("no_mask", "c1", "low")},
            )

    def test_rebuild_without_checkpoints_and_detect_reordering(self):
        name = 'Xixi15_dedup'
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
                json.dumps(
                    dict(seed=1234, method='trial', yaya_reveal_radius=2.4, sha256={name: digests})
                )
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
                    'selection_score'
                    if key == 'score'
                    else key + '_mean' if key.endswith('_nll') else key
                )
                self.assertAlmostEqual(value, baseline[legacy], places=13, msg=key)

    def test_reference_scoring_skips_belief_copy_and_preserves_ties(self):
        geometry = make_geometry(1, layout="bhv")
        trials = prepare_trials(
            [
                dict(
                    trial_id=i,
                    node_values=np.resize(np.arange(1, 7), 14),
                    fixation_seq=seq,
                    chosen_path=geometry.paths[i],
                    optimal_path=geometry.paths[0],
                )
                for i, seq in enumerate(([2, 1], []))
            ],
            geometry,
        )
        part = dict(trials=trials, sessions=["a", "b"])
        batch = SimpleNamespace(
            fixations=torch.tensor(trials.fixations),
            lengths=torch.tensor(trials.lengths),
            value_indices=None,
        )
        batch.select = lambda _: batch

        class TiedModel(torch.nn.Module):
            def forward(self, values, fixations, lengths):
                # A scoring-only pass must not try to transfer the fourth output.
                return (
                    torch.zeros(2, 2, 14, dtype=torch.float64),
                    torch.zeros(2, 3, 2, dtype=torch.float64),
                    torch.zeros(2, 8, dtype=torch.float64),
                    None,
                )

        scores = evaluate_model(TiedModel(), batch, part, geometry, 2)
        np.testing.assert_array_equal(scores["fixation_step_top1"], [0, 1])
        np.testing.assert_array_equal(scores["fixation_step_top2"], [1, 1])
        np.testing.assert_array_equal(scores["trial_fixation_nll"], [2 * np.log(14), 0])
        np.testing.assert_array_equal(scores["stop_confusion"], [[2, 0], [2, 0]])
        np.testing.assert_array_equal(scores["trial_choice_hits1"], [True, False])
        np.testing.assert_array_equal(scores["trial_choice_hits2"], [True, True])
        self.assertAlmostEqual(scores["stopping_time_nll_mean"], 2 * np.log(2))

    def test_partial_adam_state_is_rejected_before_loading_weights(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters())
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "progress.pt"
            save_progress(path, {}, model, optimizer, np.random.default_rng(1), torch.Generator())
            with torch.no_grad():
                model.weight.fill_(42)
            for failure in ("missing", "extra", "moment", "step", "negative", "dtype", "order"):
                saved = torch.load(path, weights_only=False)
                snapshot = saved["optimizer"]
                states = snapshot["state"]
                if failure == "missing":
                    del states[0]
                elif failure == "extra":
                    states[2] = states[0]
                elif failure == "moment":
                    del states[0]["exp_avg_sq"]
                elif failure == "step":
                    states[0]["step"].fill_(1.5)
                elif failure == "negative":
                    states[0]["exp_avg_sq"].fill_(-1)
                elif failure == "dtype":
                    states[0]["exp_avg"] = states[0]["exp_avg"].long()
                else:
                    snapshot["param_groups"][0]["params"].reverse()
                with self.subTest(failure=failure), self.assertRaises(ValueError):
                    restore_optimizer(saved, model, optimizer)
                self.assertTrue((model.weight == 42).all())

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
