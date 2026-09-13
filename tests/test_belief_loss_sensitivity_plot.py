"""Standalone synthetic freeze-barrier and plotting tests; never read study results."""

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import joblib
import numpy as np

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.sensitivity import plot


class SensitivityPlotTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.root_patch = patch.object(common, 'ROOT', self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.study = dict(output='results', dataset='synthetic', seed=1234, initial_total=100,
            folds={fold: {subset: [f'{fold}-{subset}-a', f'{fold}-{subset}-b']
                          for subset in plot.SUBSETS} for fold in ('F1', 'F2')})
        self.selections = {}

    def metric(self, fold, subset, accuracy):
        data = SimpleNamespace(max_fixations=3, trial_count=2, lengths=np.array([1, 3]),
            trial_ids=np.array([11, 12]), fixations=np.array([[1, -1, -1], [1, 1, 1]]))
        active = np.arange(3)[None, :] < data.lengths[:, None]
        hits = np.array([False, True, True, True]) if accuracy == 2. else np.array([True, False, False, False])
        prob = np.full((4, 14), .2 / 12)
        prob[:, 0] = np.where(hits, .65, .15)
        prob[:, 1] = np.where(hits, .15, .65)
        probabilities, losses = np.zeros((2, 3, 14)), np.zeros((2, 3))
        probabilities[active], losses[active] = prob, -np.log(prob[:, 0])
        return common.eye_metrics(probabilities, losses, data, self.study['folds'][fold][subset])

    def freeze(self, result, stage, count=20):
        path = common.result_path(self.study, stage, result['model'], result['fold'], result['fit_seed'])
        common.atomic_save(result, path)
        selection = dict(source=str(path.relative_to(self.root)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         study=self.study, count=count, fit_seed=result['fit_seed'])
        common.atomic_save(selection, common.selection_path(self.study, stage, result['model'], result['fold']))
        return selection

    def build(self, readouts=('R0',), variants=('O0',), folds=('F1',),
              selection_stage=plot.fit.STAGE, control_stage=plot.fit.obs.STAGE):
        for fold in folds:
            anchor = self.freeze(dict(model='anchor', fold=fold, fit_seed=1234), '00_baseline', 100)
            for readout in readouts:
                source_stage = '00_baseline_confirm' if readout == 'R0' else '01_readout_confirm'
                source = self.freeze(dict(model=readout, fold=fold, fit_seed=1234), source_stage, 100)
                for variant in variants:
                    for accuracy, stage, fit_stage in ((2., control_stage, plot.fit.obs.STAGE),
                                                        (0., selection_stage, plot.fit.STAGE)):
                        name = f'{readout}-{variant}'
                        result = dict(schema='belief-observation-v1', stage=fit_stage, model=name,
                            fold=fold, readout=readout, variant=variant, study=self.study,
                            fit_seed=1234 if accuracy == 2. else 1235, parameter_count=17,
                            config={'model': {'normalize_features': False}}, baseline_config={'fit': 'joint'},
                            regularization=0. if readout == 'R0' else .001, bias_names=('distance',),
                            network_shapes=None, columns=None, interaction_center=None,
                            bounds=[(0., 1.)], parameter_names=['synthetic'],
                            anchor_stage='00_baseline', anchor_selection=anchor,
                            source_stage=source_stage, source_selection=source,
                            loss_settings=dict(plot.fit.LOSS_SETTINGS, accuracy_lambda=accuracy),
                            train=self.metric(fold, 'train', accuracy), validation=self.metric(fold, 'validation', accuracy))
                        if accuracy == 0.:
                            result.update(source_observation_stage=None, observation_selection=None)
                        selection = self.freeze(result, stage)
                        evaluation = dict(schema='belief-evaluation-v1', stage=stage, model=name, fold=fold,
                            study=self.study, fit_seed=result['fit_seed'], parameter_count=17, selection=selection,
                            train=result['train'], validation=result['validation'], development=self.metric(fold, 'development', accuracy))
                        if accuracy == 0.:
                            evaluation.update(loss_settings=result['loss_settings'], source_selection=source, observation_selection=None)
                        path = common.selection_path(self.study, stage, name, fold)
                        common.atomic_save(evaluation, path.with_name('evaluation.joblib'))
                        self.selections[accuracy, readout, variant, fold] = path

    def load(self, **kwargs):
        return plot.load_frozen(self.study, kwargs.pop('readouts', ['R0']), kwargs.pop('variants', ['O0']),
                                kwargs.pop('folds', ['F1']), **kwargs)

    def mutate_result(self, key, update):
        path = self.selections[key]
        selection = joblib.load(path)
        result_path = self.root / selection['source']
        result = joblib.load(result_path)
        update(result)
        common.atomic_save(result, result_path)
        selection['sha256'] = hashlib.sha256(result_path.read_bytes()).hexdigest()
        common.atomic_save(selection, path)
        evaluation = joblib.load(path.with_name('evaluation.joblib'))
        evaluation['selection'] = selection
        common.atomic_save(evaluation, path.with_name('evaluation.joblib'))

    def test_complete_freeze_barrier_before_any_evaluation_read(self):
        self.build(readouts=plot.fit.READOUTS, variants=('O0', 'Oc'), folds=('F1', 'F2'))
        self.selections[0., 'R5', 'Oc', 'F2'].unlink()
        original = joblib.load
        opened = []
        def load(path, *args, **kwargs):
            opened.append(Path(path).name)
            return original(path, *args, **kwargs)
        with patch.object(plot.joblib, 'load', side_effect=load), patch.object(plot, 'save') as save:
            with self.assertRaises(FileNotFoundError):
                self.load(readouts=list(plot.fit.READOUTS), variants=['O0', 'Oc'], folds=['F1', 'F2'])
        self.assertNotIn('evaluation.joblib', opened)
        save.assert_not_called()

    def test_real_checkpoint_hash_change_blocks_evaluations(self):
        self.build()
        selection = joblib.load(self.selections[0., 'R0', 'O0', 'F1'])
        path = self.root / selection['source']
        row = joblib.load(path)
        row['parameter_count'] += 1
        common.atomic_save(row, path)
        with patch.object(plot.joblib, 'load', wraps=joblib.load) as load:
            with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
                self.load()
        self.assertFalse(any(Path(c.args[0]).name == 'evaluation.joblib' for c in load.call_args_list))

    def test_upstream_hash_change_blocks_evaluations(self):
        self.build()
        path = common.selection_path(self.study, '00_baseline', 'anchor', 'F1')
        selection = joblib.load(path)
        source = self.root / selection['source']
        result = joblib.load(source)
        result['changed'] = True
        common.atomic_save(result, source)
        with patch.object(plot.joblib, 'load', wraps=joblib.load) as load:
            with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
                self.load()
        self.assertFalse(any(Path(c.args[0]).name == 'evaluation.joblib' for c in load.call_args_list))

    def test_pair_count_and_metadata_must_match_before_evaluations(self):
        for field, value in (('regularization', .01), ('bounds', [(0., 2.)]),
                             ('source_stage', 'missing-source'), ('loss_settings', plot.fit.LOSS_SETTINGS)):
            with self.subTest(field=field):
                self.build()
                self.mutate_result((2., 'R0', 'O0', 'F1'), lambda row: row.update({field: value}))
                with patch.object(plot.joblib, 'load', wraps=joblib.load) as load:
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        self.load()
                self.assertFalse(any(Path(c.args[0]).name == 'evaluation.joblib' for c in load.call_args_list))
        self.build()
        path = self.selections[0., 'R0', 'O0', 'F1']
        selection = joblib.load(path)
        selection['count'] = 50
        common.atomic_save(selection, path)
        with patch.object(plot.joblib, 'load', wraps=joblib.load) as load:
            with self.assertRaisesRegex(ValueError, 'same start count'):
                self.load()
        self.assertFalse(any(Path(c.args[0]).name == 'evaluation.joblib' for c in load.call_args_list))

    def test_stale_evaluation_and_changed_av_or_trials_are_rejected(self):
        for change, message in ((lambda e: e.update(selection={'sha256': 'stale'}), 'identity/selection'),
                                (lambda e: e['train'].update(eye_top1=.1), 'A/V differs'),
                                (lambda e: e['development']['trial_ids'].__setitem__(0, 99), 'identical ordered'),
                                (lambda e: e.update(loss_settings=dict(plot.fit.LOSS_SETTINGS, accuracy_lambda=2.)), 'metadata mismatch')):
            with self.subTest(message=message):
                self.build()
                path = self.selections[0., 'R0', 'O0', 'F1'].with_name('evaluation.joblib')
                evaluation = joblib.load(path)
                change(evaluation)
                common.atomic_save(evaluation, path)
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_alias_stages_non_o0_variant_and_observation_warm_start(self):
        self.build(readouts=('R5',), variants=('Oc',), selection_stage='sensitivity_confirm', control_stage='observation_confirm')
        control = joblib.load(self.selections[2., 'R5', 'Oc', 'F1'])
        self.mutate_result((0., 'R5', 'Oc', 'F1'), lambda r: r.update(observation_selection=control))
        path = self.selections[0., 'R5', 'Oc', 'F1'].with_name('evaluation.joblib')
        evaluation = joblib.load(path)
        evaluation['observation_selection'] = control
        common.atomic_save(evaluation, path)
        rows = self.load(readouts=['R5'], variants=['Oc'], selection_stage='sensitivity_confirm', control_stage='observation_confirm')
        self.assertEqual(set(rows), {(0., 'R5', 'Oc', 'F1'), (2., 'R5', 'Oc', 'F1')})
        self.mutate_result((0., 'R5', 'Oc', 'F1'), lambda r: r.update(observation_selection={'sha256': 'wrong'}))
        with self.assertRaisesRegex(ValueError, 'warm start'):
            self.load(readouts=['R5'], variants=['Oc'], selection_stage='sensitivity_confirm', control_stage='observation_confirm')

    def test_bootstrap_reuses_shared_math_with_correct_direction_and_weighting(self):
        self.build()
        evaluations = self.load()
        original = plot.observation_plot.paired_statistics
        with patch.object(plot.observation_plot, 'paired_statistics', wraps=original) as shared:
            first = plot.paired_statistics(evaluations, 'R0', 'O0', ['F1'])
        self.assertEqual(shared.call_args.kwargs, {'seed': 20260913, 'resamples': 2000})
        repeated = plot.paired_statistics(evaluations, 'R0', 'O0', ['F1'])
        self.assertAlmostEqual(first['eye_top1']['mean'], -.5)
        np.testing.assert_array_equal(first['eye_top1']['interval'], [-1., 1.])
        self.assertGreater(first['eye_nll_mean']['mean'], 0.)
        np.testing.assert_array_equal(first['eye_top2']['interval'], [0., 0.])
        for metric in plot.METRICS:
            np.testing.assert_array_equal(first[metric]['interval'], repeated[metric]['interval'])
            self.assertEqual(len(first[metric]['sessions']), 2)
        duplicated = dict(evaluations)
        for accuracy in (2., 0.):
            duplicated[accuracy, 'R0', 'O0', 'F2'] = deepcopy(evaluations[accuracy, 'R0', 'O0', 'F1'])
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            plot.paired_statistics(duplicated, 'R0', 'O0', ['F1', 'F2'])

    def test_cli_checks_every_evaluation_before_any_output_or_replay(self):
        self.build(variants=('O0', 'Oc'))
        self.selections[0., 'R0', 'Oc', 'F1'].with_name('evaluation.joblib').unlink()
        with patch.object(common, 'load_study', return_value=self.study), \
                patch.object(common, 'load_data', side_effect=AssertionError('no raw data')) as data, \
                patch.object(plot.fit.obs, 'predict', side_effect=AssertionError('no replay')) as replay, \
                patch.object(plot, 'save') as save:
            with self.assertRaises(FileNotFoundError):
                plot.main(['--readouts', 'R0', '--variants', 'O0', 'Oc', '--folds', 'F1'])
        save.assert_not_called()
        data.assert_not_called()
        replay.assert_not_called()

    def test_synthetic_cli_renders_two_nonblank_figures_and_reports_avd_ci(self):
        self.build()
        with patch.object(common, 'load_study', return_value=self.study), \
                patch.object(common, 'load_data', side_effect=AssertionError('no raw data')) as data, \
                patch.object(plot.fit.obs, 'predict', side_effect=AssertionError('no replay')) as replay, \
                patch.object(plot, 'save', wraps=plot.save) as save, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(plot.main(['--readouts', 'R0', '--folds', 'F1']), 0)
        self.assertEqual(save.call_count, 2)
        for call in save.call_args_list:
            figure, path = call.args
            self.assertIn('joint', figure._suptitle.get_text())
            self.assertIn('L-BFGS-B', figure._suptitle.get_text())
            pixels = plot.plt.imread(path)
            self.assertGreater(pixels.shape[0], 500)
            self.assertGreater(pixels[:, :, :3].std(), .05)
        self.assertEqual(len(list(self.root.rglob('*.png'))), 2)
        for label in ('train', 'validation', 'development', 'pooled D', 'session CIs', 'eye_top2', 'eye_nll_mean'):
            self.assertIn(label, output.getvalue())
        data.assert_not_called()
        replay.assert_not_called()

    def test_last_pair_bootstrap_failure_prevents_partial_figures(self):
        self.build(variants=('O0', 'Oc'))
        path = self.selections[0., 'R0', 'Oc', 'F1'].with_name('evaluation.joblib')
        evaluation = joblib.load(path)
        session = self.study['folds']['F1']['development'][0]
        evaluation['development']['per_session'][session]['prediction_count'] += 1
        common.atomic_save(evaluation, path)
        with patch.object(common, 'load_study', return_value=self.study), patch.object(plot, 'save') as save:
            with self.assertRaisesRegex(ValueError, 'matching sessions/predictions'):
                plot.main(['--readouts', 'R0', '--variants', 'O0', 'Oc', '--folds', 'F1'])
        save.assert_not_called()


if __name__ == '__main__':
    unittest.main()
