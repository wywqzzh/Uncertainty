"""Numerical checks of grouped training and matched validation without real trials."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import joblib
import numpy as np

from uncertainty.data.datasets import DATASETS, contrast_group
from uncertainty.evaluation.formal import matched_transitions, verify_pair
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import group_dir, validation_path
from uncertainty.models.tree_search import (
    TARGETS,
    build_choices,
    clustered_covariance,
    fit_history,
    fit_static,
    history_logp,
    transition_counts,
)
from uncertainty.paths import FITS, ROOT
from uncertainty.training.tree import TREE_ROOT, training_events, tree_fit


def padded(*sequences):
    lengths = np.array(list(map(len, sequences)))
    fixations = np.zeros((len(sequences), lengths.max()), dtype=int)
    for i, seq in enumerate(sequences):
        fixations[i, : len(seq)] = seq
    return SimpleNamespace(fixations=fixations, lengths=lengths)


class TestFormalFits(TestCase):
    def test_only_hybrid_has_extended_horizon(self):
        self.assertEqual({j.epochs for j in jobs(17)}, {2000})
        self.assertEqual({j.epochs for j in jobs(15)}, {1000})

    def test_short_formal_paths_do_not_change_archives(self):
        self.assertEqual(FITS, ROOT / 'data' / 'fits')
        for job in jobs(15):
            slug = f'{job.monkey}_{job.group}'
            folder = FITS / 'belief_search' / slug
            self.assertEqual(job.path(), folder / 'fit.joblib')
            self.assertEqual(job.path(FITS), job.path())
            self.assertEqual(group_dir(TREE_ROOT, job.monkey, job.group), FITS / 'tree_history' / slug)
            self.assertEqual(validation_path(folder, 'trial'), folder / 'validation_trial.joblib')
            self.assertEqual(job.path(job.spec.root), job.archive)
        for job in jobs(12):
            archived = job.archive.parent / 'validation' / 'trial' / 'predictions.joblib'
            self.assertEqual(validation_path(job.archive.parent, 'trial'), archived)

    def test_read_only_does_not_fit_missing_tree(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                tree_fit('xixi', 'low', root=Path(root), verify_only=True)
            self.assertFalse(list(Path(root).iterdir()))

    def test_mismatched_trials_block_comparison(self):
        with TemporaryDirectory() as root:
            path = Path(root) / 'fit.joblib'
            job = SimpleNamespace(number=15, path=lambda: path)
            metadata = dict(monkey='yaya', group='low', split={'validation': [1]})
            joblib.dump(metadata, path)
            tree = dict(metadata, split={'validation': [2]})
            with self.assertRaisesRegex(ValueError, 'disagree on split'):
                list(verify_pair(job, tree, 'cpu'))

    def test_groups(self):
        names = []
        for monkey in ('xixi', 'yaya'):
            groups = [contrast_group(monkey, g) for g in ('no_mask', 'c1', 'low')]
            self.assertEqual(list(map(len, groups)), [1, 1, 3])
            self.assertNotIn('mask', groups[0][0])
            self.assertIn('-c1_', groups[1][0])
            for group in groups:
                names.extend(group)
        self.assertCountEqual(names, DATASETS)

    def test_equal_weight_and_trial_boundaries(self):
        parts = [
            dict(trials=padded([], [2], [1, 3]), sessions=['a', 'a', 'b']),
            dict(trials=padded([4, 10, 4, 9]), sessions=['a']),
        ]
        events, weights, unit, clusters, counts = training_events(parts)
        self.assertEqual(unit, 'session')
        np.testing.assert_array_equal(counts, [1, 3])
        np.testing.assert_array_equal(events.trial, [2, 3, 3, 3])
        np.testing.assert_array_equal(clusters, [1, 0, 0, 0])
        np.testing.assert_allclose(weights, [2, 2 / 3, 2 / 3, 2 / 3])

    def test_frequency_weights_match_repeated_trials(self):
        rng = np.random.default_rng(17)
        seqs = []
        for _ in range(60):
            seq = [rng.integers(1, 15)]
            for _ in range(10):
                seq.append(rng.choice(TARGETS[seq[-1] - 1]))
            seqs.append(seq)
        events = build_choices(seqs)
        frequency = rng.integers(1, 3, len(seqs))
        ids = np.repeat(np.arange(len(seqs)), frequency)
        expanded = build_choices([seqs[i] for i in ids])
        weights = frequency[events.trial].astype(float)
        counts = transition_counts(events, weights)
        np.testing.assert_array_equal(counts, transition_counts(expanded))
        initial, _ = fit_static(counts, 0.5)
        b, h, _ = fit_history(events, initial, 0.5, weights)
        b2, h2, _ = fit_history(expanded, initial, 0.5)
        np.testing.assert_allclose(history_logp(events, b, h), history_logp(events, b2, h2), atol=1e-4)
        cov, _ = clustered_covariance(events, b, h, events.trial, 0.5, weights)
        cov2, _ = clustered_covariance(expanded, b, h, ids[expanded.trial], 0.5)
        np.testing.assert_allclose(cov, cov2, atol=1e-12)

    def test_matched_support_and_time(self):
        trials = padded([1, 3, 7], [2], [])
        logits = np.zeros((3, 4, 14))
        logits[0, 1, 0] = logits[0, 2, 2] = 80
        logits[0, 1, 2] = logits[0, 2, 6] = np.log(12)
        metrics = matched_transitions(trials, logits)
        self.assertEqual(metrics['events'], 2)
        self.assertEqual(metrics['top1'], 1.0)
        self.assertAlmostEqual(metrics['nll'], np.log(2))
