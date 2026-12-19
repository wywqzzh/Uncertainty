"""Parameter sharing, condition-balanced training and independent-fit regression."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import torch

from uncertainty.evaluation.diffusion_audit import check_numerics
from uncertainty.data.datasets import (
    BELIEF,
    TrialTensors,
    balanced_indices,
    group_datasets,
    prepare_conditions,
)
from uncertainty.models.bayesian import joint_loss
from uncertainty.models.belief import Belief
from uncertainty.models.diffusion import build_model, condition_snapshot
from uncertainty.simulation.diffusion import simulate_adaptive_race
from uncertainty.task import make_geometry, prepare_trials
from uncertainty.training.checkpoint import state_copy
from uncertainty.training.diffusion import (
    SCHEMA,
    initial_record,
    load_model,
    train_epoch,
)


class JointContrastTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.0, layout='bhv')
        self.config = dict(
            task=dict(scale=1.0, layout='bhv'),
            training=dict(gamma_lambda=0.01),
            model=dict(
                belief=dict(deepcopy(BELIEF), memory_retention=0.99),
                race_variant='F8-8-forgetting',
                joint_contrast=dict(datasets=['c1', 'c.25', 'c.125', 'c.0625']),
                adaptive_race=dict(grid_size=129, max_distance=40.0, quadrature_order=24),
            ),
        )
        trials = prepare_trials(
            [
                dict(
                    trial_id=i,
                    node_values=np.resize(np.arange(1, 7), 14),
                    fixation_seq=seq,
                    chosen_path=self.geometry.paths[i],
                    optimal_path=self.geometry.paths[0],
                )
                for i, seq in enumerate(([1, 3], [2], []))
            ],
            self.geometry,
        )
        self.batch = TrialTensors.from_trials(trials, self.geometry, range(1, 7))
        self.model = build_model(self.config, self.geometry)
        with torch.no_grad():
            self.model.drift_head.weight.uniform_(-0.1, 0.1)

    def test_five_conditions_keep_reference_separate_and_count_parameters(self):
        split = dict(train=[1], validation=[2], test=[3])
        module = 'uncertainty.data.datasets'
        for group, reference in [('xixi_bhv', 'Xixi15_dedup'), ('yaya_mvb', 'Yaya20_dedup')]:
            datasets = group_datasets(group)
            self.assertEqual(datasets[0], reference)
            self.assertEqual(len(set(datasets)), 5)
            with patch(module + '.frozen_split', return_value=split) as load_split:
                record = initial_record(group, True)
            self.assertEqual([args.args[0] for args in load_split.call_args_list], datasets)
            self.assertEqual(
                record['config']['model']['joint_contrast']['contrasts'],
                ['reference', '1', '0.25', '0.125', '0.0625'],
            )
            self.assertEqual(list(record['split']), datasets)
            for candidate, count in [(record, 1002)]:
                model = build_model(candidate['config'], self.geometry)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                self.assertEqual(tuple(model.belief.log_gamma.shape), (5,))

    def test_joint_and_single_use_the_same_model_and_require_correct_condition(self):
        joint = self.model
        single = condition_snapshot(joint, self.config, self.geometry, 0)
        self.assertIs(type(joint), type(single))
        self.assertIsInstance(joint.belief, Belief)
        self.assertIsInstance(single.belief, Belief)
        self.assertEqual(joint.parameters_summary()["gamma"], joint.belief.gamma.tolist())
        self.assertEqual(single.parameters_summary()["gamma"], joint.belief.gamma[0].item())
        with self.assertRaises(ValueError):
            joint.belief.observation_kernels()
        with self.assertRaises(ValueError):
            single.belief.observation_kernels(0)

    def test_shared_parameter_count_and_exact_single_condition_replay(self):
        m, b = self.model, self.batch
        self.assertEqual(sum(p.numel() for p in m.parameters()), 1001)
        self.assertEqual(m.belief.log_gamma.shape, (4,))
        state = torch.get_rng_state().clone()
        snapshot = condition_snapshot(m, self.config, self.geometry, 2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in snapshot.parameters()), 998)
        for actual, expected in zip(
            m(b.value_indices, b.fixations, b.lengths, 2), snapshot(b.value_indices, b.fixations, b.lengths)
        ):
            torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
        # Inference snapshots own their copies; changing one cannot mutate the fit.
        with torch.no_grad():
            snapshot.fixation_head.weight.zero_()
        self.assertGreater(float(m.fixation_head.weight.abs().sum()), 0.0)

    def test_gamma_changes_only_peripheral_information_and_selected_condition_gradient(self):
        m, b = self.model, self.batch
        with torch.no_grad():
            m.belief.log_gamma.copy_(torch.tensor([1.0, 3.0, 5.0, 8.0]).log())
        k0, k3 = m.belief.observation_kernels(0), m.belief.observation_kernels(3)
        sources, nodes = torch.arange(1, 15), torch.arange(14)
        torch.testing.assert_close(k0[sources, nodes], k3[sources, nodes], atol=0.0, rtol=0.0)
        torch.testing.assert_close(k0.sum(-2), torch.ones_like(k0.sum(-2)), atol=1e-14, rtol=0.0)
        self.assertGreater(float((k0[0] - k3[0]).abs().sum()), 0.0)
        m.gamma_lambda = 0.0
        out = m(b.value_indices, b.fixations, b.lengths, 2)
        joint_loss(m, out, b, 1.0).backward()
        gradient = m.belief.log_gamma.grad
        self.assertGreater(float(gradient[2].abs()), 0.0)
        torch.testing.assert_close(
            gradient[[0, 1, 3]], torch.zeros(3, dtype=torch.float64), atol=0.0, rtol=0.0
        )

    def test_joint_loss_matches_average_of_four_single_condition_losses(self):
        m, b = self.model, self.batch
        with torch.no_grad():
            m.belief.log_gamma.add_(torch.tensor([0.0, 0.1, 0.2, 0.3]))
        actual, expected = 0.0, 0.0
        for condition in range(4):
            output = m(b.value_indices, b.fixations, b.lengths, condition)
            actual = actual + joint_loss(m, output, b, 1.0) / 4
            single = condition_snapshot(m, self.config, self.geometry, condition)
            reference = single(b.value_indices, b.fixations, b.lengths)
            expected = expected + joint_loss(single, reference, b, 1.0) / 4
        torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0.0)
        actual.backward()
        for name, parameter in m.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertTrue((m.belief.log_gamma.grad.abs() > 0).all())
        self.assertGreater(float(m.belief.parametrizations.q_near.original.grad.abs()), 0.0)

    def test_shapes_padding_zero_fixation_and_checkpoint_schema(self):
        m, b = self.model, self.batch
        out = m(b.value_indices, b.fixations, b.lengths, 1)
        self.assertEqual([tuple(x.shape) for x in out], [(3, 2, 14), (3, 3, 2), (3, 8), (3, 3, 14, 6)])
        padding = b.fixations.clone()
        padding[torch.arange(2)[None] >= b.lengths[:, None]] = 14
        for x, y in zip(out, m(b.value_indices, padding, b.lengths, 1)):
            torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)
        empty = b.select(slice(-1, None))
        empty.fixations = empty.fixations[:, :0]
        zero = m(empty.value_indices, empty.fixations, empty.lengths, 1)
        self.assertTrue(
            torch.isfinite(joint_loss(m, zero, empty, 1.0))
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'joint.joblib'
            record = dict(schema_version=SCHEMA, config=self.config, state_dict=state_copy(m))
            joblib.dump(record, path)
            loaded, _, _ = load_model(path)
            for x, y in zip(out, loaded(b.value_indices, b.fixations, b.lengths, 1)):
                torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)
            record['schema_version'] = 'old'
            joblib.dump(record, path)
            with self.assertRaises(ValueError):
                load_model(path)

    def test_forgetting_shared_retention_and_simulation_replay(self):
        config = deepcopy(self.config)
        config['model']['race_variant'] = 'F8-8-forgetting'
        config['model']['belief']['memory_retention'] = 0.8
        m, b = build_model(config, self.geometry), self.batch
        self.assertEqual(sum(p.numel() for p in m.parameters()), 1001)
        out = m(b.value_indices, b.fixations, b.lengths, 0)
        joint_loss(m, out, b, 1.0).backward()
        self.assertTrue(torch.isfinite(m.belief.memory_retention.grad))
        self.assertGreater(float(m.belief.memory_retention.grad.abs()), 0.0)
        snapshot = condition_snapshot(m, config, self.geometry, 3)
        values = b.value_indices.repeat(4, 1)
        first = simulate_adaptive_race(snapshot, values, max_fixations=3, seed=7)
        second = simulate_adaptive_race(snapshot, values, max_fixations=3, seed=7)
        for key in vars(first):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
        replay = m.belief(values, torch.from_numpy(first.fixations), torch.from_numpy(first.lengths), 3)
        active = np.arange(4)[None] <= first.lengths[:, None]
        np.testing.assert_allclose(replay.detach().numpy()[active], first.beliefs[active], atol=1e-14)

    def test_balanced_batches_and_optimizer_update_all_conditions(self):
        batches = list(balanced_indices([3, 5, 8, 10], 4, np.random.default_rng(31)))
        self.assertEqual(len(batches), 3)
        for condition, n in enumerate([3, 5, 8, 10]):
            indices = np.concatenate([batch[condition] for batch in batches])
            self.assertEqual(len(indices), 12)
            self.assertEqual(set(indices[:n]), set(range(n)))
        before = state_copy(self.model)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        training = dict(batch_size=3, gradient_clip=5.0)
        values = {name: self.batch for name in self.config['model']['joint_contrast']['datasets']}
        report = train_epoch(
            self.model,
            optimizer,
            values,
            {name: 1.0 for name in values},
            training,
            np.random.default_rng(5),
        )
        self.assertEqual(report['optimizer_steps'], 1)
        self.assertTrue(np.isfinite(report['train_objective']))
        self.assertFalse(
            np.array_equal(before['belief.log_gamma'], state_copy(self.model)['belief.log_gamma'])
        )
        self.assertFalse(
            np.array_equal(before['fixation_head.weight'], state_copy(self.model)['fixation_head.weight'])
        )

    def test_training_loader_never_constructs_test_trials(self):
        names = self.config['model']['joint_contrast']['datasets']
        record = dict(
            config=self.config, split={name: dict(train=[1], validation=[2], test=[3]) for name in names}
        )
        module = 'uncertainty.data.datasets'
        with patch(module + '.load_dataset', return_value={}) as loader, patch(
            module + '.make_tensors', return_value={}
        ):
            prepare_conditions(record, ('train', 'validation'), 'cpu')
        self.assertEqual(loader.call_count, 4)
        for call in loader.call_args_list:
            self.assertEqual(call.kwargs['split'], dict(train=[1], validation=[2]))

    def test_numerical_failure_blocks_finalization(self):
        record = dict(config=self.config, state_dict=state_copy(self.model))
        module = 'uncertainty.evaluation.diffusion_audit'
        with tempfile.TemporaryDirectory() as folder, patch(
            module + '.prepare_conditions', return_value=({}, {})
        ) as prepare, patch(module + '.audit_conditions', return_value={'c1': dict(passed=False)}):
            with self.assertRaisesRegex(RuntimeError, 'TEST remains closed'):
                check_numerics(self.model, self.geometry, record, Path(folder) / 'joint.joblib', 'cpu')
            self.assertEqual(prepare.call_args.args[1], ('validation',))


if __name__ == '__main__':
    unittest.main()
