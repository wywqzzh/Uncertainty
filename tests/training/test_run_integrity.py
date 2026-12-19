"""Exercise the actual trainers against a tiny synthetic population. No archive reads."""

import hashlib
import json
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

from analysis.prediction import baseline as plots
from scripts.fit import batch as batch_cli
from scripts.legacy.baseline import fit as baseline_cli
from uncertainty.config import default_config
from uncertainty.data import datasets
from uncertainty.experiments import jobs as dispatch
from uncertainty.experiments import records
from uncertainty.paths import ensure_writable_destination
from uncertainty.task import make_geometry
from uncertainty.training import baseline
from uncertainty.training import diffusion as trainer
from uncertainty.training.checkpoint import resume_path, save_result
from uncertainty.training.integrity import state_digest


class RunIntegrityTests(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.log = stack.enter_context(redirect_stdout(StringIO()))
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.name = 'Xixi5_dedup'
        self.source = self.root / 'inputs.joblib'
        geometry = make_geometry(1.0)
        frame = pd.DataFrame(
            [
                dict(
                    trial_uid=i,
                    choice_valid=True,
                    session_id=str(i % 3),
                    node_values=np.resize(np.roll(np.arange(1, 7), i), 14),
                    fixation_seq=[1, 3, 7][: 1 + i % 3],
                    chosen_path=geometry.paths[i % 8],
                    optimal_path=geometry.paths[0],
                )
                for i in range(24)
            ]
        )
        joblib.dump(frame, self.source)
        split = datasets.trial_split(frame, 1234)
        manifest = self.root / 'splits.json'
        manifest.write_text(
            json.dumps(
                {
                    'sha256': {
                        self.name: {
                            s: hashlib.sha256(np.asarray(split[s], '<i8').tobytes()).hexdigest()
                            for s in ('train', 'validation')
                        }
                    }
                }
            )
        )
        sources = {name: self.source for name in datasets.group_datasets('xixi_bhv')}
        stack.enter_context(patch.dict(datasets.DATASET_PATHS, sources))
        for module in (baseline, trainer):
            stack.enter_context(patch.object(module, 'ROOT', self.root))
        for module in (records, trainer):
            stack.enter_context(patch.object(module, 'SPLIT_MANIFEST', manifest))
        for module in ('uncertainty.data.datasets', 'uncertainty.training.bayesian'):
            stack.enter_context(patch(module + '.frozen_split', return_value=split))
        self.job = next(dispatch.jobs(1, 'xixi', self.name))

    def run_fit(self, job, root, resume=False):
        dispatch.fit_one(job, 'cpu', output=root, epochs=3, resume=resume)
        return joblib.load(job.path(root))

    def test_default_load_retains_split_ids_without_constructing_test(self):
        prepared = datasets.load_dataset(self.name, default_config())
        self.assertTrue(prepared['split']['test'])
        self.assertEqual(set(prepared['subsets']), {'train', 'validation'})
        for key, batch in prepared['subsets'].items():
            self.assertCountEqual(batch['trials'].trial_ids, prepared['split'][key])

    def test_output_alias_cannot_point_into_archive(self):
        alias = self.root / "alias"
        alias.symlink_to(self.job.spec['root'], target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'archive'):
            ensure_writable_destination(self.job.path(alias))
        ensure_writable_destination(self.job.path(self.root))

    def test_successful_process_without_completed_fit_is_not_a_successful_batch(self):
        with patch.object(batch_cli.subprocess, 'run'), self.assertRaisesRegex(
            RuntimeError, 'incomplete'
        ):
            batch_cli.run_batch([self.job], 1, 'cpu', output=self.root, epochs=3)

    def test_partial_numerical_audit_blocks_evaluation_before_loading_data(self):
        from analysis.evidence import analyze

        record = dict(
            config={'model': {'joint_contrast': {'datasets': ['a', 'b']}}},
            stop_reason='max_epochs',
            evaluation_stage='validation_only',
        )
        with patch.object(analyze, 'prepare_conditions', side_effect=AssertionError('held-out access')):
            for names in ([], ['a'], ['a', 'c']):
                record['numerical_audit'] = {name: dict(passed=True) for name in names}
                with self.assertRaisesRegex(ValueError, 'Every condition'):
                    analyze.evaluate_and_save(None, None, record, self.root, 'cpu')

    def test_interrupted_baseline_does_not_open_test_even_with_finalize_flag(self):
        path = self.job.path(self.root)
        path.parent.mkdir()
        (path.parent / 'STOP').touch()
        with patch.object(baseline, 'load_dataset', wraps=datasets.load_dataset) as loader:
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                baseline_cli.main(
                    [
                        '--datasets',
                        self.name,
                        '--device',
                        'cpu',
                        '--output-dir',
                        str(self.root),
                        '--max-epochs',
                        '3',
                        '--finalize-test',
                    ]
                )
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(loader.call_args.kwargs['subsets_to_load'], ('train', 'validation'))
        self.assertNotIn('test', joblib.load(path))
        (path.parent / 'STOP').unlink()
        self.assertEqual(self.run_fit(self.job, self.root, True)['epochs'], 3)

    def test_paired_resume_and_reuse_require_the_original_protocol(self):
        job = next(dispatch.jobs(12, 'xixi', 'no_mask'))
        path = job.path(self.root)
        path.parent.mkdir(parents=True)
        stop = path.parent / 'STOP'
        stop.touch()
        dispatch.fit_one(job, 'cpu', output=self.root, epochs=3)
        stop.unlink()
        progress = resume_path(path, job.spec['family'])
        saved = torch.load(progress, map_location='cpu', weights_only=False)
        for key, value in [('selection_seed', 42), ('monkey', 'yaya'), ('initial_state_dict', {})]:
            with self.subTest(field=key):
                broken = deepcopy(saved)
                broken['record'][key] = value
                torch.save(broken, progress)
                with self.assertRaises(ValueError):
                    self.run_fit(job, self.root, True)
                self.assertFalse(path.exists())
        torch.save(saved, progress)
        result = self.run_fit(job, self.root, True)
        result['final_by_condition'].clear()
        save_result(path, result)
        with self.assertRaisesRegex(ValueError, 'final validation'):
            self.run_fit(job, self.root)

    # 小网格只检查扩散模型的续训一致性，数值精度由正式网格回放单独验证。
    @patch.object(
        trainer, 'settings', return_value=dict(grid_size=33, max_distance=12.0, quadrature_order=8)
    )
    def test_registered_models_resume_exactly(self, _settings):
        for n in (1, 2, 12, 15, 17):
            with self.subTest(model=n):
                group = 'joint' if n == 2 else 'no_mask'
                job = self.job if n == 1 else next(dispatch.jobs(n, 'xixi', group))
                full = self.run_fit(job, self.root / 'full')
                out = self.root / 'interrupted'
                path = job.path(out)
                path.parent.mkdir(parents=True, exist_ok=True)
                stop = path.parent / 'STOP'
                stop.touch()
                dispatch.fit_one(job, 'cpu', output=out, epochs=3)
                self.assertTrue(resume_path(path, job.spec['family']).is_file())
                with self.assertRaisesRegex(ValueError, 'STOP'):
                    self.run_fit(job, out, True)
                stop.unlink()
                with self.assertRaises(FileExistsError):
                    self.run_fit(job, out)
                actual = self.run_fit(job, out, True)
                self.assertEqual(full['best_epoch'], actual['best_epoch'])
                self.assertEqual(actual['epochs'], 3)
                self.assertEqual(full['state_sha256'], actual['state_sha256'])
                self.assertNotIn('test', actual)
                for row, expected in zip(actual['history'], full['history'], strict=True):
                    for key in expected.keys() - {'seconds'}:
                        np.testing.assert_equal(row[key], expected[key])
                with patch('torch.optim.Adam', side_effect=AssertionError('unexpected refit')):
                    self.run_fit(job, out)

    def test_wrong_protocol_and_damaged_selection_never_skip(self):
        job = next(dispatch.jobs(15, 'xixi', 'no_mask'))
        record = self.run_fit(job, self.root)
        path = job.path(self.root)

        def wrong_scope(r):
            r['config']['model']['choice_scope'] = 'node'

        key = 'belief.log_gamma'
        changes = [
            lambda r: r['config']['training'].update(learning_rate=0.01),
            wrong_scope,
            lambda r: r.update(schema_version='wrong'),
            lambda r: r.pop('state_dict'),
            lambda r: r['state_dict'].update({key: np.zeros(9)}),
            lambda r: r['state_dict'].update({key: r['state_dict'][key].astype('float32')}),
            lambda r: r['state_dict'][key].fill(np.nan),
            lambda r: r['state_dict'][key].fill(0.4),
            lambda r: r['history'][0].update(epoch=3),
            lambda r: r.pop('input_sha256'),
            lambda r: r.pop('state_sha256'),
        ]
        for i, change in enumerate(changes):
            with self.subTest(case=i):
                broken = deepcopy(record)
                change(broken)
                save_result(path, broken)
                with self.assertRaises(ValueError):
                    self.run_fit(job, self.root)
        save_result(path, record)
        frame = joblib.load(self.source)
        frame['fixation_seq'] = [[2, 5]] * len(frame)
        joblib.dump(frame, self.source)
        with self.assertRaisesRegex(ValueError, "Input changed"):
            self.run_fit(job, self.root)

    def test_baseline_reuse_loads_once_and_checks_weights(self):
        record = self.run_fit(self.job, self.root)
        with patch.object(baseline, 'load_result', wraps=baseline.load_result) as load:
            baseline.fit_dataset(self.name, self.root, 1234, 'cpu', {'max_epochs': 3})
            load.assert_called_once()
        record['state_dict']['belief.log_gamma'].fill(0.9)
        save_result(self.job.path(self.root), record)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            baseline.fit_dataset(self.name, self.root, 1234, 'cpu', {'max_epochs': 3})

    def test_baseline_state_only_crash_and_dry_run(self):
        path = self.job.path(self.root)
        with patch.object(baseline, 'save_result', side_effect=RuntimeError("power loss")):
            with self.assertRaisesRegex(RuntimeError, 'power loss'):
                self.run_fit(self.job, self.root)
        self.assertFalse(path.exists())
        self.assertTrue(resume_path(path, 'baseline').exists())
        with self.assertRaises(FileExistsError):
            self.run_fit(self.job, self.root)
        batch_cli.run_batch([self.job], 1, 'cpu', output=self.root, epochs=3, dry_run=True)
        self.assertIn('--resume', self.log.getvalue())
        resumed = self.run_fit(self.job, self.root, True)
        self.assertEqual(resumed['epochs'], 3)

    def test_legacy_progress_alone_never_overwritten(self):
        path = self.job.path(self.root).with_suffix('.progress.joblib')
        path.parent.mkdir()
        path.write_bytes(b'best only')
        with self.assertRaises(FileExistsError):
            self.run_fit(self.job, self.root)
        with self.assertRaises(FileNotFoundError):
            self.run_fit(self.job, self.root, True)
        self.assertEqual(path.read_bytes(), b'best only')

    def test_resume_rejects_changed_optimizer_protocol_and_inputs(self):
        job = self.job
        path = job.path(self.root)
        path.parent.mkdir(parents=True)
        stop = path.parent / 'STOP'
        stop.touch()
        self.run_fit(job, self.root)
        stop.unlink()
        progress = resume_path(path, job.spec['family'])
        original = torch.load(progress, map_location='cpu', weights_only=False)
        for edit in ('training', 'optimizer', 'model', 'input_sha256'):
            with self.subTest(edit=edit):
                state = deepcopy(original)
                if edit == 'training':
                    state['result']['config']['training']['learning_rate'] *= 2
                elif edit == 'optimizer':
                    state['optimizer']['param_groups'][0]['lr'] *= 2
                elif edit == 'model':
                    state['model']['belief.log_gamma'].fill_(0.9)
                else:
                    state['result']['input_sha256'][self.name]['train'] = 'wrong'
                torch.save(state, progress)
                with self.assertRaises(ValueError):
                    self.run_fit(job, self.root, True)
                self.assertEqual(joblib.load(path)['epochs'], 1)

    def test_explicit_finalization_uses_frozen_best_once(self):
        record = self.run_fit(self.job, self.root)
        self.assertNotIn('test', record)
        path = self.job.path(self.root)
        cmd = [
            '--output-dir',
            str(self.root),
            '--datasets',
            self.name,
            '--device',
            'cpu',
            '--finalize-test',
        ]
        with patch.object(baseline, 'train_epoch', side_effect=AssertionError('refit')), patch.object(
            baseline, 'evaluate_model', wraps=baseline.evaluate_model
        ) as evaluate:
            baseline_cli.main(cmd)
            baseline_cli.main(cmd)
        self.assertEqual(evaluate.call_count, 1)
        selected = evaluate.call_args.args[0]
        self.assertEqual(state_digest(selected.state_dict()), record['state_sha256'])
        final = joblib.load(path)
        self.assertEqual(final['evaluation_stage'], 'test_finalized')
        self.assertEqual(final['best_epoch'], record['best_epoch'])
        with self.assertRaisesRegex(ValueError, 'Finalized'):
            baseline.fit_dataset(self.name, self.root, 1234, 'cpu', resume=True)
        with self.assertRaisesRegex(ValueError, 'Finalized'):
            baseline.fit_dataset(self.name, self.root, 1234, 'cpu', overwrite=True)

    def test_plot_subsets_are_isolated_and_labeled(self):
        self.run_fit(self.job, self.root)
        outputs = set()

        def inspect(fig, path, note=''):
            try:
                outputs.add(path)
                text = ' '.join(t.get_text() for t in fig.findobj(plt.Text)) + ' ' + note
                self.assertNotIn('test subset', text.lower())
                if path.name.startswith(('1.', '2.2', '4.1')):
                    self.assertIn(subset, text.lower())
            finally:
                plt.close(fig)

        with patch.object(plots, 'save', side_effect=inspect), patch.object(
            plots, 'load_dataset', wraps=datasets.load_dataset
        ) as loader:
            for subset in ('train', 'validation'):
                plots.plot_one(self.root, self.root / 'fig', self.name, 'cpu', subset)
                self.assertEqual(loader.call_args.kwargs['subsets_to_load'], (subset,))
                self.assertEqual(list(loader.call_args.kwargs['split']), [subset])
            with self.assertRaisesRegex(ValueError, 'test'):
                plots.plot_one(self.root, self.root / 'fig', self.name, 'cpu', 'test')
            self.assertEqual(loader.call_count, 2)
        self.assertEqual(len(outputs), 14)
