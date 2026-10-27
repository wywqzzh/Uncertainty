"""The joint queue cannot start before the existing full pipeline succeeds."""

import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.descriptive.bayesian_dynamic_decision.race.joint.run import predecessor_ready, preserve_results


class JointQueueTests(unittest.TestCase):
    def test_live_predecessor_blocks_even_after_status_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'status.json').write_text(json.dumps(dict(stage='complete', jobs={'a': dict(stage='complete')})))
            with (path / 'run.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(predecessor_ready(path), (False, 'complete'))
            self.assertEqual(predecessor_ready(path), (True, 'complete'))

    def test_failed_or_partial_predecessor_does_not_release_joint_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for report in [dict(stage='failed', jobs={'a': dict(stage='failed')}),
                           dict(stage='fitting', jobs={'a': dict(stage='fitted')}),
                           dict(stage='complete', jobs={'a': dict(stage='fitted')})]:
                (path / 'status.json').write_text(json.dumps(report))
                with self.assertRaises(RuntimeError):
                    predecessor_ready(path)

    def test_old_results_are_retained_and_modifications_detected(self):
        module = 'scripts.descriptive.bayesian_dynamic_decision.race.joint.run'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old, output = root / 'old', root / 'new'
            old.mkdir(); output.mkdir()
            result = old / 'result.joblib'
            result.write_bytes(b'unchanged old result')
            with patch(module + '.ROOT', root), patch(module + '.DATA_DIR', old), \
                    patch(module + '.FIGURE_DIR', old), patch(module + '.VARIANTS', {}):
                self.assertEqual(preserve_results(output), 1)
                self.assertEqual(result.read_bytes(), b'unchanged old result')
                result.write_bytes(b'changed')
                with self.assertRaises(RuntimeError):
                    preserve_results(output)


if __name__ == '__main__':
    unittest.main()
