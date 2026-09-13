"""Temporary synthetic frozen plots, no fits or access to behavioral datasets."""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.observation import fit, plot
from uncertainty.benchmarks import belief_readout as br
from uncertainty.categorical import generative as cg, parse_model_config
from uncertainty.categorical.observation_variants import replay_beliefs
from uncertainty.task import make_geometry
import joblib
import matplotlib.pyplot as plt
import numpy as np
import yaml


class ObservationPlotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = yaml.safe_load((fit.ROOT / 'scripts/descriptive/sequence/configs/baseline.yaml').read_text())
        self.model = parse_model_config(self.config['model'])
        self.geometry = make_geometry(self.config['task']['scale'])
        self.params = cg.CategoricalParams(.76, .18, 1.4, .006, -.007, .002, .001, -.001,
            (.001, -.002, .002), .001, beta_descendant=.001, beta_ancestor=-.001,
            beta_same_level=.001, beta_vertical_left=.002, beta_vertical_right=-.001)
        self.study = dict(output='output', dataset='synthetic', seed=1234, initial_total=100,
            nll_tolerance=.01, excluded_test_sessions=['oldtest'], folds={
                f'F{i}': dict(train=[f'{i}01'], validation=[f'{i}02'], development=[f'{i}03', f'{i}04'])
                for i in range(1, 4)})
        self.study_path = self.root / 'study.yaml'
        self.study_path.write_text(yaml.safe_dump(self.study))
        root_patch = patch.object(common, 'ROOT', self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.addCleanup(plt.close, 'all')
        self.states = {}
        for i, fold in enumerate(self.study['folds']):
            data = cg.CategoricalData(value_indices=np.tile(np.arange(14) % 6, (3, 1)),
                fixations=np.array([[1, 1, 2, 1], [2, 5, 2, -1], [-1, -1, -1, -1]]),
                lengths=np.array([4, 3, 0]), trial_ids=np.arange(3) + i * 10)
            active = np.arange(4)[None, :] < data.lengths[:, None]
            current = np.zeros_like(data.fixations)
            current[:, 1:] = data.fixations[:, :-1]
            self.states[fold] = dict(data=data, config=self.model, geometry=self.geometry,
                sessions=np.array([f'{i+1}03', f'{i+1}04', f'{i+1}04']), active=active,
                current=current[active], targets=data.fixations[active])

    def result(self, readout='R0', variant='O0', fold='F1'):
        _, bias_names = br.categorical_bias_features(self.geometry, self.model)
        shapes = None
        if readout == 'R0':
            theta = np.r_[.006, -.007, np.zeros(len(bias_names))]
        else:
            inputs, hidden = br.NETWORK_SIZES['R5']
            shapes = dict(zip(fit.NETWORK_KEYS, ((hidden, inputs), (hidden,), (14, hidden), (14,))))
            theta = np.r_[np.random.default_rng(2).normal(scale=.003, size=sum(np.prod(s) for s in shapes.values())),
                          np.zeros(len(bias_names))]
        result = dict(schema='belief-observation-v1', stage=fit.STAGE, study=self.study,
            model=fit.model_name(readout, variant), fold=fold, readout=readout, variant=variant,
            config=self.config, baseline_config=self.config, params=asdict(self.params),
            strength=1.2 if variant == 'Orep' else 1. if variant == 'O0' else .4,
            theta=theta, interaction_center=None, columns=None, network_shapes=shapes,
            fit_seed=1234, parameter_count=len(theta) + 3 + (variant != 'O0'),
            source_selection={'source': 'frozen-source', 'sha256': 'readout'},
            anchor_selection={'source': 'frozen-anchor', 'sha256': 'anchor'},
            objective_mean=1., fit_seconds=.01)
        metric = fit.metrics(fit.predict(result, self.states[fold]), self.states[fold])
        result.update(train=deepcopy(metric), validation=deepcopy(metric))
        return result, metric

    def freeze(self, readouts=('R0',), variants=('O0', 'Oc'), folds=('F1',), stage=fit.STAGE):
        for readout in readouts:
            for variant in variants:
                for fold in folds:
                    result, metric = self.result(readout, variant, fold)
                    common.atomic_save(result, common.result_path(self.study, fit.STAGE, result['model'], fold, 1234))
                    common.freeze_selection(self.study, fit.STAGE, result['model'], fold, 1, selection_stage=stage)
                    path = common.selection_path(self.study, stage, result['model'], fold)
                    evaluation = dict(schema='belief-evaluation-v1', stage=stage, study=self.study,
                        model=result['model'], fold=fold, fit_seed=1234, parameter_count=result['parameter_count'],
                        selection=joblib.load(path), train=result['train'], validation=result['validation'], development=metric)
                    common.atomic_save(evaluation, path.with_name('evaluation.joblib'))

    def load(self, **kwargs):
        return plot.load_frozen(self.study, kwargs.get('stage', fit.STAGE), kwargs.get('readouts', ['R0']),
                                kwargs.get('variants', ['O0', 'Oc']), kwargs.get('folds', ['F1']))

    def arguments(self, *extra):
        return ['--study', str(self.study_path), '--readouts', 'R0', '--variants', 'O0', 'Oc', '--folds', 'F1', *extra]

    def test_missing_last_selection_blocks_any_d_evaluation_or_replay(self):
        self.freeze(readouts=('R0', 'R5'), folds=('F1', 'F2', 'F3'))
        common.selection_path(self.study, fit.STAGE, 'R5-Oc', 'F3').unlink()
        original = joblib.load

        def guarded(path, *args, **kwargs):
            self.assertNotEqual(Path(path).name, 'evaluation.joblib')
            return original(path, *args, **kwargs)

        with patch.object(plot.joblib, 'load', side_effect=guarded), patch.object(fit, 'load_state') as load:
            with self.assertRaises(FileNotFoundError):
                plot.main(['--study', str(self.study_path), '--variants', 'O0', 'Oc'])
            load.assert_not_called()

    def test_missing_evaluation_and_stale_evaluation_block_replay_and_figures(self):
        self.freeze()
        path = common.selection_path(self.study, fit.STAGE, 'R0-Oc', 'F1').with_name('evaluation.joblib')
        original = joblib.load(path)
        for stale in (False, True):
            with self.subTest(stale=stale):
                if stale:
                    value = deepcopy(original)
                    value['selection']['sha256'] = 'changed'
                    common.atomic_save(value, path)
                else:
                    path.unlink()
                with patch.object(fit, 'load_state') as load, patch.object(plot, 'save') as save:
                    with self.assertRaises(ValueError if stale else FileNotFoundError):
                        plot.main(self.arguments())
                    load.assert_not_called()
                    save.assert_not_called()

    def test_changed_checkpoint_hash_is_rejected(self):
        self.freeze()
        path = common.result_path(self.study, fit.STAGE, 'R0-Oc', 'F1', 1234)
        row = joblib.load(path)
        row['strength'] = .2
        common.atomic_save(row, path)
        with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
            self.load()

    def test_misaligned_paired_trials_and_changed_av_metrics_are_rejected(self):
        self.freeze()
        path = common.selection_path(self.study, fit.STAGE, 'R0-Oc', 'F1').with_name('evaluation.joblib')
        original = joblib.load(path)
        for subset in ('development', 'train'):
            row = deepcopy(original)
            row[subset]['trial_ids'] = row[subset]['trial_ids'][::-1]
            common.atomic_save(row, path)
            with self.subTest(subset=subset), self.assertRaises(ValueError):
                self.load()

    def test_alternate_selection_stage_follows_source_for_all_fits(self):
        self.freeze(stage='03_confirm')
        for variant in ('O0', 'Oc'):
            row, _ = self.result(variant=variant)
            row['fit_seed'] = 1235
            row['params']['a_far'] = .3
            common.atomic_save(row, common.result_path(self.study, fit.STAGE, row['model'], 'F1', 1235))
        _, _, candidates = self.load(stage='03_confirm')
        self.assertEqual(len(candidates['R0', 'Oc', 'F1']), 2)
        self.assertEqual(set(candidates['R0', 'Oc', 'F1'][0]), {'params', 'strength'})
        self.assertEqual(candidates['R0', 'Oc', 'F1'][1]['params']['a_far'], .3)

    def test_mixed_candidate_provenance_is_rejected(self):
        self.freeze()
        row, _ = self.result(variant='Oc')
        row['source_selection']['sha256'] = 'other source'
        common.atomic_save(row, common.result_path(self.study, fit.STAGE, 'R0-Oc', 'F1', 1235))
        with self.assertRaisesRegex(ValueError, 'mixed provenance'):
            self.load()

    def test_bootstrap_uses_own_o0_paired_sessions_and_prediction_weights(self):
        evaluations = {}
        for readout, baseline in (('R0', .1), ('R5', .7)):
            for variant in ('O0', 'Oc'):
                rows = {}
                for session, count, delta in (('a', 1, .2), ('b', 3, -.1)):
                    score = baseline + (delta if variant == 'Oc' else 0.)
                    rows[session] = dict(prediction_count=count, **dict.fromkeys(plot.METRICS, score))
                evaluations[readout, variant, 'F1'] = dict(development=dict(per_session=rows))
        for readout in ('R0', 'R5'):
            first = plot.paired_statistics(evaluations, readout, ['O0', 'Oc'], ['F1'])
            second = plot.paired_statistics(evaluations, readout, ['O0', 'Oc'], ['F1'])
            for metric in plot.METRICS:
                self.assertAlmostEqual(first['Oc'][metric]['mean'], -.025)
                np.testing.assert_allclose(first['Oc'][metric]['deltas'], [.2, -.1])
                np.testing.assert_allclose(first['Oc'][metric]['interval'], [-.1, .2])
                np.testing.assert_array_equal(first['Oc'][metric]['interval'], second['Oc'][metric]['interval'])
                np.testing.assert_array_equal(first['O0'][metric]['interval'], [0., 0.])
        evaluations['R0', 'Oc', 'F1']['development']['per_session']['a']['prediction_count'] = 2
        with self.assertRaisesRegex(ValueError, 'matching'):
            plot.paired_statistics(evaluations, 'R0', ['O0', 'Oc'], ['F1'])

    def test_bootstrap_rejects_overlapping_d_sessions(self):
        self.freeze()
        _, evaluations, _ = self.load()
        for variant in ('O0', 'Oc'):
            evaluations['R0', variant, 'F2'] = evaluations['R0', variant, 'F1']
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            plot.paired_statistics(evaluations, 'R0', ['O0', 'Oc'], ['F1', 'F2'])

    def test_kernel_context_mixtures_confusion_and_endpoints_match_core(self):
        base, _ = self.result()
        original = deepcopy(base)
        reference = plot.kernel_diagnostics(base)
        kernels = np.empty((15, 14, 6, 6))
        cg._fill_observation_kernels(self.geometry.distances, self.model.confusion, cg._pack_params(self.model, self.params), kernels)
        np.testing.assert_array_equal(reference['kernels'], kernels)
        np.testing.assert_array_equal(reference['distance'], self.geometry.distances[:, 1:])
        for variant, endpoint in (('Oc', 1.), ('Op', 1.), ('Oconf', 0.), ('Orep', 0.)):
            row = dict(base, variant=variant, strength=endpoint)
            np.testing.assert_array_equal(plot.kernel_diagnostics(row)['kernels'], kernels)
        for variant, context in (('Oc', 'center'), ('Op', 'peripheral')):
            row = plot.kernel_diagnostics(dict(base, variant=variant, strength=0.))
            mask = row['contexts'][context]
            np.testing.assert_array_equal(row['kernels'][~mask], kernels[~mask])
            np.testing.assert_allclose(row['kernels'][mask], 1/6)
            np.testing.assert_array_equal(row['weight'][mask], 0.)
        confusion = plot.kernel_diagnostics(dict(base, variant='Oconf', strength=1.))
        np.testing.assert_allclose(confusion['confusion'], (np.ones((6, 6)) - np.eye(6)) / 5)
        np.testing.assert_allclose(confusion['kernels'].sum(axis=-2), 1.)
        np.testing.assert_allclose(confusion['correct'], reference['correct'])
        self.assertEqual(joblib.hash(base), joblib.hash(original))

    def test_revisit_timing_entropy_and_empty_padding_match_real_replay(self):
        result, expected = self.result(variant='Orep')
        state = self.states['F1']
        row = plot.replay_diagnostics(result, state, expected)
        # Trial 1: new, immediate, new, nonconsecutive; trial 2: new, new, nonconsecutive.
        np.testing.assert_array_equal(row['stratum_count'], [4, 1, 2])
        np.testing.assert_array_equal(row['step_count'], [2, 2, 2, 1])
        self.assertAlmostEqual(row['totals'][:, 2].sum(), expected['eye_nll'])
        self.assertEqual(row['totals'][:, 0].sum(), expected['trial_eye_hits1'].sum())
        replay = replay_beliefs(state['data'], self.geometry, self.model, self.params, 'Orep', 1.2)
        self.assertAlmostEqual(row['entropy_sum'][0, 0], replay.entropy[[0, 4]].mean(1).sum())
        self.assertAlmostEqual(row['entropy_sum'][1, 0], replay.entropy[0, 0] + replay.entropy[4, 1])

    def test_replay_rejects_d_row_or_metric_drift(self):
        result, expected = self.result()
        for field in ('trial_ids', 'eye_nll_mean'):
            changed = deepcopy(expected)
            changed[field] = changed[field] + 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'D replay'):
                plot.replay_diagnostics(result, self.states['F1'], changed)

    def test_unsupported_revisit_strata_remain_empty(self):
        state = self.states['F1']
        old = state['data']
        state['data'] = cg.CategoricalData(value_indices=old.value_indices,
            fixations=np.array([[1, 3, 4, 5], [2, 3, 4, -1], [-1, -1, -1, -1]]),
            lengths=old.lengths, trial_ids=old.trial_ids)
        current = np.zeros_like(state['data'].fixations)
        current[:, 1:] = state['data'].fixations[:, :-1]
        state['current'] = current[state['active']]
        state['targets'] = state['data'].fixations[state['active']]
        result, expected = self.result()
        row = plot.replay_diagnostics(result, state, expected)
        np.testing.assert_array_equal(row['stratum_count'], [7, 0, 0])
        np.testing.assert_array_equal(row['totals'][1:], 0.)

    def test_full_default_grid_smoke_outputs_only_figures_and_uses_frozen_d_config(self):
        self.freeze(readouts=('R0', 'R5'), variants=tuple(fit.VARIANTS), folds=tuple(self.study['folds']))
        saved = []
        real_save = plot.save
        before = {p: p.read_bytes() for p in self.root.rglob('*.joblib')}

        def load_state(study, fold, subset, config):
            self.assertEqual(study, self.study)
            self.assertEqual(subset, 'development')
            self.assertEqual(config, self.config)
            return self.states[fold]

        def save(fig, path):
            self.assertEqual(path.parent, self.root / 'output/03_observation/figs')
            self.assertEqual(path.suffix, '.png')
            saved.append(path.name)
            # Exercise real layout and rasterization without real study plots.
            if path.name in ('R0_confusion_matrices.png', 'R5_entropy_trajectory.png'):
                fig.canvas.draw()
                pixels = np.asarray(fig.canvas.buffer_rgba())
                self.assertGreater(pixels[:, :, :3].std(), 10.)
                real_save(fig, path)
            plt.close(fig)

        with patch.object(fit, 'load_state', side_effect=load_state) as load, patch.object(plot, 'save', side_effect=save), redirect_stdout(io.StringIO()):
            self.assertEqual(plot.main(['--study', str(self.study_path)]), 0)
        self.assertEqual(load.call_count, 30)
        self.assertEqual(len(saved), 24)
        self.assertEqual(len(set(saved)), 24)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*.joblib')})
        self.assertFalse(list(self.root.rglob('*.csv')))
        self.assertFalse(list(self.root.rglob('*.log')))
        self.assertEqual(len(list(self.root.rglob('*.png'))), 2)
        self.assertEqual(plt.get_fignums(), [])

    def test_cli_rejects_missing_o0_duplicate_and_unknown_folds(self):
        for args in (['--variants', 'Oc'], ['--folds', 'F1', 'F1'], ['--folds', 'unknown']):
            with self.subTest(args=args), redirect_stdout(io.StringIO()), patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
                plot.main(['--study', str(self.study_path), *args])


if __name__ == '__main__':
    unittest.main()
