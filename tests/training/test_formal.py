"""Numerical checks of grouped training and matched validation without real trials."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import joblib
import numpy as np

from uncertainty.data.datasets import DATASETS, contrast_group
from uncertainty.evaluation.metrics import matched_transitions
from uncertainty.evaluation.verification import verify_pair
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FITS, ROOT, validation_path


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
            self.assertEqual(validation_path(folder, 'trial'), folder / 'validation_trial.joblib')
            self.assertEqual(job.path(job.spec['root']), job.archive)
        for job in jobs(12):
            archived = job.archive.parent / 'validation' / 'trial' / 'predictions.joblib'
            self.assertEqual(validation_path(job.archive.parent, 'trial'), archived)

    def test_mismatched_trials_block_comparison(self):
        with TemporaryDirectory() as root:
            path = Path(root) / 'fit.joblib'
            job = SimpleNamespace(number=15, path=lambda: path)
            hybrid = SimpleNamespace(number=17, path=lambda: Path(root) / 'hybrid.joblib')
            metadata = dict(monkey='yaya', group='low', split={'validation': [1]})
            joblib.dump(metadata, path)
            joblib.dump(dict(metadata, split={'validation': [2]}), hybrid.path())
            with self.assertRaisesRegex(ValueError, 'disagree on split'):
                list(verify_pair(job, hybrid, 'cpu'))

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

    def test_matched_support_and_time(self):
        trials = padded([1, 3, 7], [2], [])
        logits = np.zeros((3, 4, 14))
        logits[0, 1, 0] = logits[0, 2, 2] = 80
        logits[0, 1, 2] = logits[0, 2, 6] = np.log(12)
        metrics = matched_transitions(trials, logits)
        self.assertEqual(metrics['events'], 2)
        self.assertEqual(metrics['top1'], 1.0)
        self.assertAlmostEqual(metrics['nll'], np.log(2))
