"""Monitoring detects failed or stalled fits without changing their contents."""

import json
import os
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib

from analysis.comparison.monitor import inspect, inspect_job


class ChoiceMonitorTests(unittest.TestCase):
    def checkpoint(self, folder, epoch=5, age=0, complete=False):
        folder.mkdir(parents=True, exist_ok=True)
        record = dict(
            epochs=epoch,
            best_epoch=epoch,
            config=dict(training=dict(max_epochs=500)),
            evaluation_stage='validation_only',
            stop_enabled=True,
            normalize_values=True,
            validation=dict(mean=dict(choice_top1=0.5)),
            history=[
                dict(
                    epoch=e,
                    seconds=4.0,
                    train_objective=2.0,
                    gradient_norm_mean=1.0,
                    validation=dict(choice_top1=0.5),
                )
                for e in range(1, epoch + 1)
            ],
        )
        path = folder / ('fit.joblib' if complete else 'fit.progress.joblib')
        joblib.dump(record, path)
        os.utime(path, (10000 - age, 10000 - age))
        with zipfile.ZipFile(folder / 'training_state.pt', 'w') as archive:
            archive.writestr('state', 'checked')
        if complete:
            (folder / 'analysis.json').write_text('{}')
        return path

    def test_healthy_and_stale_checkpoint(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / 'xixi/mask/path_entropy'
            path = self.checkpoint(folder)
            before = path.read_bytes()
            with patch('analysis.comparison.monitor.process_matches', return_value=True):
                row, alerts = inspect_job(
                    folder, dict(stage='running', pid=123, started_unix=9900), 10000, 500
                )
                self.assertFalse(alerts)
                self.assertEqual(row['epoch'], 5)
                row, alerts = inspect_job(
                    folder, dict(stage='running', pid=123, started_unix=9900), 12000, 500
                )
                self.assertTrue(any('not updated' in a for a in alerts))
            self.assertEqual(before, path.read_bytes())

    def test_dead_worker_corruption_and_early_completion(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / 'xixi/mask/path_entropy'
            path = self.checkpoint(folder, complete=True)
            with patch('analysis.comparison.monitor.process_matches', return_value=False):
                _, alerts = inspect_job(
                    folder, dict(stage='running', pid=123, started_unix=9900), 10000, 500
                )
                self.assertIn('worker process missing', alerts)
            _, alerts = inspect_job(folder, dict(stage='complete'), 10000, 500)
            self.assertTrue(any('below epoch budget' in a for a in alerts))
            path.write_bytes(b'broken checkpoint')
            _, alerts = inspect_job(folder, dict(stage='complete'), 10000, 500)
            self.assertTrue(any('checkpoint read failure' in a for a in alerts))

    def test_completion_requires_reports_and_successful_scheduler(self):
        with TemporaryDirectory() as temp:
            output = Path(temp)
            jobs = {}
            for monkey in ('xixi', 'yaya'):
                for part in ('mask', 'no_mask'):
                    for variant in ('path_entropy', 'depth_weights', 'node_weights'):
                        name = f'{monkey}/{part}/{variant}'
                        self.checkpoint(output / name, 500, complete=True)
                        jobs[name] = dict(stage='complete')
            (output / 'status.json').write_text(
                json.dumps(dict(stage='complete', max_epochs=500, jobs=jobs))
            )
            with patch(
                'analysis.comparison.monitor.command',
                side_effect=lambda a: (
                    'ActiveState=inactive\nResult=success' if a[0] == 'systemctl' else '0, 200, 24564, 40'
                ),
            ):
                self.assertFalse(inspect(output)['finished'])
                (output / 'summary').mkdir()
                for name in (
                    'validation_means.csv',
                    'validation_conditions.csv',
                    '1_xixi_accuracy.png',
                    '1_yaya_accuracy.png',
                ):
                    (output / 'summary' / name).touch()
                self.assertTrue(inspect(output)['finished'])
            # Successful transient services may be unloaded by systemd.
            with patch(
                'analysis.comparison.monitor.command',
                side_effect=lambda a: (
                    'LoadState=not-found\nActiveState=inactive' if a[0] == 'systemctl' else ''
                ),
            ):
                self.assertTrue(inspect(output)['finished'])


if __name__ == '__main__':
    unittest.main()
