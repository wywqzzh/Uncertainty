"""Real-model parity, differentiability and variable-length regression tests."""

from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
import yaml

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from uncertainty.differentiable import (
        BeliefFilter, CategoricalModel, TrialTensors)
    from uncertainty.benchmarks.recurrent import make_network, sequence_loss
    from uncertainty.categorical import CategoricalParams, parse_model_config, prepare_data, run_model, observation_matrix
    from uncertainty.task import make_geometry, prepare_trials


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(torch is None, "Differentiable model requires PyTorch")
class DifferentiableModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        self.config = yaml.safe_load((ROOT / 'tests/fixtures/differentiable.yaml').read_text())
        self.geometry = make_geometry(1.)
        self.trials = prepare_trials([
            dict(trial_id=i, node_values=np.resize(np.roll(np.arange(1., 7.), i), 14),
                 fixation_seq=sequence, chosen_path=self.geometry.paths[i], optimal_path=self.geometry.paths[0])
            for i, sequence in enumerate(([1, 3, 3, 7], [2], [], [2, 5]))
        ], self.geometry)
        self.batch = TrialTensors.from_trials(self.trials, self.geometry, range(1, 7))

    def model(self, kind='linear', initial=None):
        settings = deepcopy(self.config['model']['belief'])
        if initial is not None:
            settings['initial'] = initial
        return CategoricalModel(BeliefFilter(distances=self.geometry.distances, **settings), kind)

    def forward(self, model, batch=None):
        batch = self.batch if batch is None else batch
        return model(batch.value_indices, batch.fixations, batch.lengths)

    def loss(self, model, batch=None, gamma_lambda=None):
        batch = self.batch if batch is None else batch
        eyes, choices, _ = self.forward(model, batch)
        original = model.gamma_lambda
        if gamma_lambda is not None:
            model.gamma_lambda = gamma_lambda
        try:
            return model.loss(eyes, choices, batch.fixations, batch.lengths, batch.choices,
                              float(self.batch.lengths.double().mean()))
        finally:
            model.gamma_lambda = original

    def test_kernels_trajectories_features_and_readouts_match_existing_model(self):
        settings = self.config['model']['belief']
        old_config = parse_model_config(dict(value_levels=settings['value_levels'], prior=settings['prior'],
                                            confusion_matrix=settings['confusion'], enabled_biases=[]))
        data = prepare_data(self.trials, old_config)
        starts = [settings['initial'], dict(q_near=.77, a_far=.21, gamma=1.7),
                  dict(q_near=1., a_far=1., gamma=100.), dict(q_near=.9, a_far=0., gamma=.05)]
        for initial in starts:
            model = self.model(initial=initial)
            params = CategoricalParams(**initial, beta_value=0., beta_uncertainty=0.,
                                       beta_distance=None, beta_side=None, beta_switch=None,
                                       beta_class=None, beta_tree=None)
            old = run_model(data, self.geometry, old_config, params)
            out = self.forward(model)
            mask = np.arange(self.trials.max_fixations + 1)[None, :] <= self.trials.lengths[:, None]
            np.testing.assert_allclose(out[2].detach().numpy()[mask], old.belief_trajectory[:, 1:][mask], rtol=1e-10, atol=1e-12)
            features = model.features(out[2], self.batch.fixations, self.batch.lengths)
            self.assertEqual(features.shape, (4, 5, 43))
            reference_beliefs = old.belief_trajectory[:, 1:][mask]
            np.testing.assert_allclose(features.detach().numpy()[mask, :14],
                                       reference_beliefs @ np.arange(1., 7.), atol=1e-12)
            reference_entropy = -np.sum(reference_beliefs * np.log(np.maximum(reference_beliefs, 1e-300)), axis=-1) / np.log(6)
            np.testing.assert_allclose(features.detach().numpy()[mask, 14:28], reference_entropy, atol=1e-12)
            previous = np.column_stack((np.zeros(4, dtype=int), self.trials.fixations))
            np.testing.assert_array_equal(features.detach().numpy()[mask, 28:], np.eye(15)[previous[mask]])
            kernels = model.belief.observation_kernels().detach().numpy()
            expected = np.array([[observation_matrix(float(d), float(self.geometry.distances.max()),
                                  old_config.confusion, **initial) for d in row[1:]] for row in self.geometry.distances])
            np.testing.assert_allclose(kernels, expected, rtol=1e-10, atol=1e-12)
            for kind in ('linear', 'mlp'):
                joint = self.model(kind, initial)
                reference = make_network(kind, 43)
                reference.load_state_dict({k: v for k, v in joint.state_dict().items() if not k.startswith('belief.')})
                for actual, target in zip(self.forward(joint)[:2], reference(features, self.batch.lengths)):
                    torch.testing.assert_close(actual, target, rtol=0., atol=0.)

    def test_local_biases_match_original_policy_and_joint_gradients(self):
        from uncertainty.categorical.generative import _fill_policy_logits, _parameter_names
        settings = self.config['model']['belief']
        model = CategoricalModel(BeliefFilter(distances=self.geometry.distances, **settings),
                                 'local', geometry=self.geometry)
        coefficients = np.linspace(-.3, .4, 14)
        with torch.no_grad():
            model.eye_head.weight.copy_(torch.tensor(coefficients[None]))
        means = np.linspace(1., 6., 14)
        entropy = np.linspace(.1, .9, 14)
        names = ('beta_value', 'beta_uncertainty', 'beta_distance', 'beta_side',
                 'beta_switch', 'beta_class1', 'beta_class2', 'beta_class3', 'beta_tree',
                 'beta_descendant', 'beta_ancestor', 'beta_same_level',
                 'beta_vertical_left', 'beta_vertical_right')
        params = np.zeros(len(_parameter_names))
        for name, value in zip(names, coefficients):
            params[_parameter_names.index(name)] = value
        g = self.geometry
        for source in range(15):
            expected = np.empty(14)
            _fill_policy_logits(means, entropy, np.zeros(14), False, source,
                                g.distances, g.tree_distances, g.descendants, g.ancestors,
                                g.same_level, g.side, np.sign(g.coordinates[:, 1]),
                                g.node_class, np.ones(9, dtype=bool), params, expected)
            features = torch.cat((torch.tensor(means[:, None]), torch.tensor(entropy[:, None]),
                                  model.bias_features[source]), dim=-1)
            np.testing.assert_allclose(model.eye_head(features).detach().numpy()[:, 0], expected,
                                       atol=1e-12)
        self.loss(model).backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(model.eye_head.weight.grad.abs().sum().item(), 0.)
        # Future fixation edits cannot affect the current prediction.
        before = self.forward(model)[0]
        changed = deepcopy(self.batch)
        changed.fixations[0, 2] = 6
        after = self.forward(model, changed)[0]
        torch.testing.assert_close(before[0, :3], after[0, :3])

    def test_loss_matches_reference_and_gamma_is_differentiable(self):
        for kind in ('linear', 'mlp'):
            model = self.model(kind)
            out = self.forward(model)
            actual = self.loss(model)
            reference = sequence_loss((out[0], out[1]), self.batch.fixations - 1,
                                      self.batch.lengths, self.batch.choices, 1.75) + .01 * model.belief.gamma
            torch.testing.assert_close(actual, reference, rtol=1e-14, atol=1e-14)
            gradients = torch.autograd.grad(actual, tuple(model.parameters()))
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
            gamma_term = self.loss(model) - self.loss(model, gamma_lambda=0.)
            derivative = torch.autograd.grad(gamma_term, model.belief.log_gamma)[0]
            torch.testing.assert_close(derivative, .01 * model.belief.gamma)

    def test_observation_gradients_match_finite_differences_for_each_head(self):
        for kind in ('linear', 'mlp'):
            for head in ('eye', 'choice'):
                model = self.model(kind, dict(q_near=.81, a_far=.15, gamma=2.1))
                def objective():
                    out = self.forward(model)
                    if head == 'choice':
                        return torch.nn.functional.cross_entropy(out[1], self.batch.choices)
                    active = torch.arange(4)[None, :] < self.batch.lengths[:, None]
                    return torch.nn.functional.cross_entropy(out[0][active], self.batch.fixations[active] - 1)
                parameters = (model.belief.q_near, model.belief.a_far, model.belief.log_gamma)
                gradients = torch.autograd.grad(objective(), parameters)
                for parameter, gradient in zip(parameters, gradients):
                    original = parameter.item()
                    with torch.no_grad():
                        parameter.fill_(original + 1e-6)
                    plus = objective().item()
                    with torch.no_grad():
                        parameter.fill_(original - 1e-6)
                    minus = objective().item()
                    with torch.no_grad():
                        parameter.fill_(original)
                    self.assertGreater(abs(gradient.item()), 1e-9)
                    np.testing.assert_allclose(gradient.item(), (plus-minus)/2e-6, rtol=2e-5, atol=2e-8)

    def test_padding_extent_and_batch_partition_do_not_change_loss_or_gradients(self):
        for kind in ('linear', 'mlp'):
            model = self.model(kind)
            base = self.loss(model)
            expected = torch.autograd.grad(base, tuple(model.parameters()))
            padded = deepcopy(self.batch)
            padded.fixations = torch.cat((padded.fixations, torch.full((4, 3), -999, dtype=torch.int64)), 1)
            active = torch.arange(7)[None, :] < padded.lengths[:, None]
            padded.fixations[~active] = -999
            loss = self.loss(model, padded)
            torch.testing.assert_close(loss, base, rtol=0., atol=1e-14)
            for actual, target in zip(torch.autograd.grad(loss, tuple(model.parameters())), expected):
                torch.testing.assert_close(actual, target, rtol=1e-10, atol=1e-12)
            partition = sum(self.loss(model, self.batch.select(slice(i, i+1))) for i in range(4)) / 4
            torch.testing.assert_close(partition, base, rtol=1e-13, atol=1e-13)
            for actual, target in zip(torch.autograd.grad(partition, tuple(model.parameters())), expected):
                torch.testing.assert_close(actual, target, rtol=1e-10, atol=1e-12)

    def test_causality_terminal_states_and_empty_sequences(self):
        model = self.model()
        original = self.forward(model)
        changed = deepcopy(self.batch)
        changed.fixations[0, 2:] = torch.tensor([14, 13])
        future = self.forward(model, changed)
        torch.testing.assert_close(original[0][0, :3], future[0][0, :3], rtol=0., atol=0.)
        for i, length in enumerate(self.batch.lengths):
            single = self.batch.select(slice(i, i+1))
            single.fixations = single.fixations[:, :length]
            output = self.forward(model, single)
            torch.testing.assert_close(original[1][i], output[1][0], rtol=1e-13, atol=1e-13)
            torch.testing.assert_close(original[2][i, length:], original[2][i, length].expand(5-int(length), -1, -1))
            self.assertTrue(torch.isfinite(self.loss(model, single)))

    def test_boundary_gradients_projection_and_state_roundtrip(self):
        for initial in (dict(q_near=1., a_far=1., gamma=100.), dict(q_near=.9, a_far=0., gamma=.05)):
            model = self.model(initial=initial)
            gradients = torch.autograd.grad(self.loss(model), tuple(model.parameters()))
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        model = self.model()
        with torch.no_grad():
            model.belief.q_near.fill_(2.)
            model.belief.a_far.fill_(-1.)
            model.belief.log_gamma.fill_(9.)
        model.belief.project_parameters_()
        self.assertEqual(model.belief.q_near.item(), 1.)
        self.assertEqual(model.belief.a_far.item(), 0.)
        self.assertAlmostEqual(model.belief.gamma.item(), 100.)
        for kind, count in (('linear', 971), ('mlp', 1081)):
            model = self.model(kind)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertTrue(all(p.dtype == torch.float64 for p in model.parameters()))
            copy = self.model(kind)
            copy.load_state_dict(model.state_dict())
            torch.testing.assert_close(self.forward(model)[2], self.forward(copy)[2], rtol=0., atol=0.)
            torch.testing.assert_close(self.forward(model)[0], self.forward(copy)[0], rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
