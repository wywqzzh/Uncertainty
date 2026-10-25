"""Dataset isolation and the predeclared two-stage DDM fitting protocol."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib

from scripts.descriptive.bayesian_dynamic_decision.common import fit_path
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive import run


class RaceBatchTests(unittest.TestCase):
    def test_two_stages_start_fresh_and_continue_only_validation_checkpoint(self):
        dataset = 'Yaya_mask_mvb-c0.125_dedup'
        for variant in tuple(run.VARIANTS):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                initial = fit_path(root / 'initial/history/data', dataset)
                initial.parent.mkdir(parents=True)
                commands = []

                def execute(script, arguments, log):
                    commands.append((script, arguments))
                    if len(commands) == 1:
                        joblib.dump(dict(dataset=dataset, experiment=variant, best_epoch=345), initial)

                with patch.dict(run.VARIANTS, {variant: root}, clear=True), patch.object(run, 'run_cli', execute):
                    run.fit_candidate(dataset, variant, 'cuda', lambda *args, **kwargs: None)
                first, second = [arguments for script, arguments in commands]
                self.assertEqual(first[first.index('--dataset') + 1], dataset)
                self.assertEqual(first[first.index('--max-epochs') + 1], '600')
                self.assertEqual('--forgetting' in first, variant.endswith('forgetting'))
                self.assertNotIn('--continue-from', first)
                self.assertNotIn('--forgetting', second)
                self.assertEqual(second[second.index('--continue-from') + 1], str(initial))
                self.assertEqual(second[second.index('--max-epochs') + 1], '1345')
                self.assertTrue(all(script == 'fit.py' for script, arguments in commands))

    def test_interrupted_initial_stage_restores_optimizer_without_fresh_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, variant = 'Xixi5_dedup', 'F8-8-forgetting'
            initial = fit_path(root / 'initial/history/data', dataset)
            initial.parent.mkdir(parents=True)
            (initial.parent / 'training_state.pt').touch()
            calls = []

            def execute(script, arguments, log):
                calls.append(arguments)
                joblib.dump(dict(dataset=dataset, experiment=variant, best_epoch=10), initial)

            with patch.dict(run.VARIANTS, {variant: root}, clear=True), patch.object(run, 'run_cli', execute):
                run.fit_candidate(dataset, variant, 'cuda', lambda *args, **kwargs: None)
            self.assertIn('--resume', calls[0])
            self.assertNotIn('--forgetting', calls[0])

    def test_test_exposed_initial_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, variant = 'Yaya20_dedup', 'F8-8'
            initial = fit_path(root / 'initial/history/data', dataset)
            initial.parent.mkdir(parents=True)
            joblib.dump(dict(dataset=dataset, experiment=variant, best_epoch=10, test={}), initial)
            with patch.dict(run.VARIANTS, {variant: root}, clear=True), patch.object(run, 'run_cli') as execute:
                with self.assertRaisesRegex(ValueError, 'validation-only'):
                    run.fit_candidate(dataset, variant, 'cuda', lambda *args, **kwargs: None)
                execute.assert_not_called()

    def test_information_criteria_use_raw_training_likelihood_and_trial_count(self):
        metrics = dict(fixation_top1=.6, stop_top1=.9, terminal_stop_top1=.5, choice_top1=.6,
                       selection_score=4., stopping_time_nll_mean=1.5)
        record = dict(test=metrics, train=dict(fixation_nll=12., stop_nll=7., choice_nll=3., trial_count=10),
                      parameter_count=998, best_epoch=20, parameters=dict(memory_retention=.9))
        row = run.comparison_row('example', 'F8-8-forgetting', record)
        self.assertEqual(row['raw_train_nll'], 22.)
        self.assertEqual(row['aic'], 2 * 998 + 44)
        self.assertEqual(row['train_trials'], 10)
        self.assertEqual(row['memory_retention'], .9)
        self.assertIn('not an MLE', row['criteria_note'])

    def test_protection_manifest_excludes_live_batch_logs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / 'race'
            batch = output / 'batch'
            batch.mkdir(parents=True)
            result = output / 'retained.joblib'
            result.write_bytes(b'original parameters')
            log = batch / 'runner.log'
            log.write_text('starting\n')
            with patch.multiple(run, ROOT=root, OUTPUT=output, BATCH=batch,
                                DATA_DIR=root / 'data', FIGURE_DIR=root / 'figures',
                                FORGETTING_OUTPUT=root / 'forgetting'):
                self.assertEqual(run.check_protected(), 1)
                log.write_text('progress\n')
                self.assertEqual(run.check_protected(), 1)
                result.write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError, 'Protected results changed'):
                    run.check_protected()


if __name__ == '__main__':
    unittest.main()
