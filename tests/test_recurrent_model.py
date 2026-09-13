"""Optional PyTorch benchmark tests; the categorical environment can skip these."""

from copy import deepcopy
import importlib
import math
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from torch.nn import functional as F
    from uncertainty.benchmarks.recurrent import Predictor, make_network, sequence_loss, validate_batch


class OptionalBenchmarkTests(unittest.TestCase):
    def test_benchmark_package_does_not_require_torch(self):
        package = importlib.import_module("uncertainty.benchmarks")
        self.assertFalse(hasattr(package, "torch"))


@unittest.skipIf(torch is None, "PyTorch is only required in the recurrent benchmark environment")
class RecurrentModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)

    def example(self, input_size=5):
        inputs = torch.randn(4, 4, input_size, dtype=torch.float64)
        lengths = torch.tensor([3, 1, 0, 2])
        targets = torch.tensor([[0, 2, 6], [13, -1, -1], [-1, -1, -1], [1, 4, -1]])
        choices = torch.tensor([0, 7, 3, 2])
        return inputs, lengths, targets, choices

    def test_architecture_float64_shapes_and_terminal_index(self):
        inputs, lengths, _, _ = self.example()
        for kind in ("gru", "mlp", "linear"):
            model = make_network(kind, 5)
            self.assertIsInstance(model, Predictor)
            self.assertTrue(all(parameter.dtype == torch.float64 for parameter in model.parameters()))
            eyes, choices = model(inputs, lengths)
            self.assertEqual(eyes.shape, (4, 3, 14))
            self.assertEqual(choices.shape, (4, 8))
            self.assertEqual(eyes.dtype, torch.float64)
            if kind == "gru":
                self.assertEqual(model.encoder.num_layers, 1)
                self.assertFalse(model.encoder.bidirectional)
                self.assertEqual(model.encoder.hidden_size, 16)
                hidden, _ = model.encoder(inputs, torch.zeros(1, 4, 16, dtype=torch.float64))
            else:
                hidden = model.encoder(inputs)
            expected_choice = model.choice_head(hidden[torch.arange(4), lengths])
            torch.testing.assert_close(choices, expected_choice, rtol=0., atol=0.)
            mask = torch.arange(3)[None, :] < lengths[:, None]
            torch.testing.assert_close(eyes[mask], model.eye_head(hidden[:, :-1])[mask], rtol=0., atol=0.)
            torch.testing.assert_close(eyes[~mask], torch.zeros_like(eyes[~mask]), rtol=0., atol=0.)

    def test_linear43_affine_heads_and_choice_gradient_isolation(self):
        inputs, lengths, targets, choices = self.example(43)
        model = make_network("linear", 43)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 968)
        self.assertEqual(len(list(model.encoder.parameters())), 0)
        eyes, terminal = model(inputs, lengths)
        mask = torch.arange(3)[None, :] < lengths[:, None]
        expected = inputs[:, :-1] @ model.eye_head.weight.T + model.eye_head.bias
        torch.testing.assert_close(eyes[mask], expected[mask], rtol=0., atol=1e-15)
        expected = inputs[torch.arange(4), lengths] @ model.choice_head.weight.T + model.choice_head.bias
        torch.testing.assert_close(terminal, expected, rtol=0., atol=1e-15)
        gradients = []
        for labels in (choices, (choices + 1) % 8):
            loss = sequence_loss(model(inputs, lengths), targets, lengths, labels, 1.5)
            gradients.append(torch.autograd.grad(loss, tuple(model.parameters())))
        for a, b in zip(gradients[0][:2], gradients[1][:2]):
            torch.testing.assert_close(a, b, rtol=0., atol=0.)
        self.assertGreater((gradients[0][2] - gradients[1][2]).abs().max().item(), 0.)

    def test_existing_network_initialization_and_state_keys_unchanged(self):
        for kind in ("mlp", "gru"):
            torch.manual_seed(512)
            legacy = torch.nn.Module()
            if kind == "mlp":
                legacy.encoder = torch.nn.Sequential(torch.nn.Linear(43, 16, dtype=torch.float64), torch.nn.Tanh())
            else:
                legacy.encoder = torch.nn.GRU(43, 16, batch_first=True, dtype=torch.float64)
            legacy.eye_head = torch.nn.Linear(16, 14, dtype=torch.float64)
            legacy.choice_head = torch.nn.Linear(16, 8, dtype=torch.float64)
            torch.manual_seed(512)
            actual = make_network(kind, 43)
            self.assertEqual(actual.state_dict().keys(), legacy.state_dict().keys())
            for key, value in actual.state_dict().items():
                torch.testing.assert_close(value, legacy.state_dict()[key], rtol=0., atol=0.)

    def test_future_inputs_and_future_time_channels_cannot_affect_past(self):
        inputs = torch.randn(2, 5, 45, dtype=torch.float64)
        lengths = torch.tensor([4, 4])
        for kind in ("gru", "mlp", "linear"):
            model = make_network(kind, 45)
            original, _ = model(inputs, lengths)
            changed = inputs.clone()
            changed[:, 2:, -2:] += 20.
            changed[:, 3:, :-2] -= 7.
            future, _ = model(changed, lengths)
            torch.testing.assert_close(original[:, :2], future[:, :2], rtol=0., atol=0.)
            self.assertGreater((original[:, 2:] - future[:, 2:]).abs().max().item(), 1e-6)
            shorter, _ = model(inputs, torch.tensor([2, 3]))
            torch.testing.assert_close(original[0, :2], shorter[0, :2], rtol=0., atol=0.)
            torch.testing.assert_close(original[1, :3], shorter[1, :3], rtol=0., atol=0.)

    def test_padding_values_and_extent_do_not_change_outputs_or_gradients(self):
        inputs, lengths, targets, choices = self.example()
        input_mask = torch.arange(4)[None, :] <= lengths[:, None]
        for kind in ("gru", "mlp", "linear"):
            model = make_network(kind, 5)
            outputs = model(inputs, lengths)
            loss = sequence_loss(outputs, targets, lengths, choices, 1.5, tau=.2)
            gradient = torch.autograd.grad(loss, tuple(model.parameters()))
            changed = inputs.clone().masked_fill(~input_mask[..., None], torch.nan)
            padded = torch.cat((changed, torch.full((4, 2, 5), torch.nan, dtype=torch.float64)), dim=1)
            altered_outputs = model(padded, lengths)
            torch.testing.assert_close(outputs[0], altered_outputs[0][:, :3], rtol=0., atol=1e-15)
            torch.testing.assert_close(outputs[1], altered_outputs[1], rtol=0., atol=1e-15)
            padded_targets = torch.cat((targets, torch.full((4, 2), -999, dtype=torch.int64)), dim=1)
            altered_loss = sequence_loss(altered_outputs, padded_targets, lengths, choices, 1.5, tau=.2)
            altered_gradient = torch.autograd.grad(altered_loss, tuple(model.parameters()))
            torch.testing.assert_close(loss, altered_loss, rtol=0., atol=1e-14)
            for expected, actual in zip(gradient, altered_gradient):
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(expected, actual, rtol=0., atol=1e-13)

    def test_terminal_only_changes_choice_and_has_no_eye_gradient(self):
        inputs, lengths, targets, choices = self.example()
        for kind in ("gru", "mlp", "linear"):
            model = make_network(kind, 5)
            differentiable_inputs = inputs.clone().requires_grad_()
            outputs = model(differentiable_inputs, lengths)
            eye_only = sequence_loss(outputs, targets, lengths, choices, 1.5, choice_lambda=0., tau=.2)
            derivative, = torch.autograd.grad(eye_only, differentiable_inputs)
            terminal_and_padding = torch.arange(4)[None, :] >= lengths[:, None]
            torch.testing.assert_close(derivative[terminal_and_padding], torch.zeros_like(derivative[terminal_and_padding]),
                                       rtol=0., atol=0.)
            changed = inputs.clone()
            changed[torch.arange(4), lengths] += 3.
            other = model(changed, lengths)
            torch.testing.assert_close(outputs[0], other[0], rtol=0., atol=0.)
            self.assertGreater((outputs[1] - other[1]).abs().max().item(), 1e-6)

    def test_mlp_is_memoryless_and_gru_uses_history(self):
        inputs = torch.randn(1, 4, 3, dtype=torch.float64)
        changed = inputs.clone()
        changed[:, 0] += 2.
        lengths = torch.tensor([3])
        mlp = make_network("mlp", 3)
        original_eye, original_choice = mlp(inputs, lengths)
        other_eye, other_choice = mlp(changed, lengths)
        torch.testing.assert_close(original_eye[:, 1:], other_eye[:, 1:], rtol=0., atol=0.)
        torch.testing.assert_close(original_choice, other_choice, rtol=0., atol=0.)
        gru = make_network("gru", 3)
        original_eye, original_choice = gru(inputs, lengths)
        other_eye, other_choice = gru(changed, lengths)
        self.assertGreater((original_eye[:, 1:] - other_eye[:, 1:]).abs().max().item(), 1e-6)
        self.assertGreater((original_choice - other_choice).abs().max().item(), 1e-6)

    def test_trial_state_reset_batch_order_and_repeated_calls(self):
        inputs, lengths, _, _ = self.example()
        for kind in ("gru", "mlp", "linear"):
            model = make_network(kind, 5)
            expected = model(inputs, lengths)
            model(torch.randn_like(inputs) * 10., lengths)
            repeated = model(inputs, lengths)
            for before, after in zip(expected, repeated):
                torch.testing.assert_close(before, after, rtol=0., atol=0.)
            permutation = torch.tensor([2, 0, 3, 1])
            permuted = model(inputs[permutation], lengths[permutation])
            for before, after in zip(expected, permuted):
                torch.testing.assert_close(before[permutation], after, rtol=0., atol=1e-15)
            for row in range(4):
                single = model(inputs[row:row + 1], lengths[row:row + 1])
                for before, after in zip(expected, single):
                    torch.testing.assert_close(before[row:row + 1], after, rtol=0., atol=1e-15)

    def test_zero_fixations_still_predict_choice_and_backward(self):
        for kind in ("gru", "mlp", "linear"):
            for steps in (0, 3):
                model = make_network(kind, 5)
                inputs = torch.randn(2, steps + 1, 5, dtype=torch.float64)
                inputs[:, 1:] = torch.nan
                lengths = torch.zeros(2, dtype=torch.int64)
                targets = torch.full((2, steps), -999, dtype=torch.int64)
                choices = torch.tensor([0, 7])
                outputs = model(inputs, lengths)
                loss = sequence_loss(outputs, targets, lengths, choices, 6.)
                torch.testing.assert_close(loss, .3 * F.cross_entropy(outputs[1], choices), rtol=0., atol=1e-15)
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                torch.testing.assert_close(model.eye_head.weight.grad, torch.zeros_like(model.eye_head.weight), rtol=0., atol=0.)

    def test_loss_matches_direct_formula_and_fixed_training_scale(self):
        lengths = torch.tensor([3, 1, 0])
        targets = torch.tensor([[0, 4, 13], [2, -1, -1], [-1, -1, -1]])
        choices = torch.tensor([7, 2, 0])
        eye = torch.randn(3, 3, 14, dtype=torch.float64, requires_grad=True)
        choice = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
        total = eye.sum() * 0.
        for row in range(3):
            for step in range(int(lengths[row])):
                logits, target = eye[row, step], int(targets[row, step])
                wrong = torch.cat((logits[:target], logits[target + 1:])).max()
                total = total + torch.logsumexp(logits, dim=0) - logits[target]
                total = total + 2. * torch.sigmoid((wrong - logits[target]) / .2)
        expected = total / (3. * 6.) + .3 * F.cross_entropy(choice, choices)
        actual = sequence_loss((eye, choice), targets, lengths, choices, 6., tau=.2)
        torch.testing.assert_close(actual, expected, rtol=0., atol=1e-14)
        wrong_batch_scale = total / lengths.sum() + .3 * F.cross_entropy(choice, choices)
        self.assertGreater(abs((actual - wrong_batch_scale).item()), 1.)

    def test_minibatch_weighted_loss_and_parameter_gradients_equal_full_batch(self):
        inputs, lengths, targets, choices = self.example()
        for kind in ("gru", "mlp", "linear"):
            model = make_network(kind, 5)
            parameters = tuple(model.parameters())
            full = sequence_loss(model(inputs, lengths), targets, lengths, choices, 1.5, tau=.2)
            full_gradient = torch.autograd.grad(full, parameters)
            parts = []
            for indices in (torch.tensor([0]), torch.tensor([1, 2]), torch.tensor([3])):
                output = model(inputs[indices], lengths[indices])
                parts.append(len(indices) / 4. * sequence_loss(
                    output, targets[indices], lengths[indices], choices[indices], 1.5, tau=.2))
            mini = sum(parts)
            mini_gradient = torch.autograd.grad(mini, parameters)
            torch.testing.assert_close(full, mini, rtol=0., atol=1e-14)
            for expected, actual in zip(full_gradient, mini_gradient):
                torch.testing.assert_close(expected, actual, rtol=0., atol=1e-13)

    def test_loss_gradcheck_and_extreme_logits_without_clipping(self):
        lengths, targets, choices = torch.tensor([2, 1]), torch.tensor([[2, 9], [6, -1]]), torch.tensor([1, 7])
        eye = torch.randn(2, 2, 14, dtype=torch.float64, requires_grad=True)
        choice = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda eye, choice: sequence_loss((eye, choice), targets, lengths, choices, 1.5, tau=.3),
            (eye, choice), eps=1e-6, atol=1e-6, rtol=1e-5))
        eye = torch.full((1, 1, 14), 1000., dtype=torch.float64)
        eye[0, 0, 3] = -1000.
        eye.requires_grad_()
        choice = torch.full((1, 8), 1000., dtype=torch.float64)
        choice[0, 5] = -1000.
        choice.requires_grad_()
        loss = sequence_loss((eye, choice), torch.tensor([[3]]), torch.tensor([1]), torch.tensor([5]), 1.)
        expected = 2000. + math.log(13.) + 2. + .3 * (2000. + math.log(7.))
        self.assertAlmostEqual(loss.item(), expected, places=11)
        loss.backward()
        self.assertTrue(torch.isfinite(eye.grad).all() and torch.isfinite(choice.grad).all())
        self.assertLess(F.log_softmax(eye, dim=-1)[0, 0, 3].item(), -2000.)

    def test_accuracy_tie_uses_smallest_wrong_node(self):
        eye = torch.zeros(1, 1, 14, dtype=torch.float64, requires_grad=True)
        choice = torch.zeros(1, 8, dtype=torch.float64, requires_grad=True)
        for target, competitor in ((13, 0), (0, 1)):
            loss = sequence_loss((eye, choice), torch.tensor([[target]]), torch.tensor([1]),
                                 torch.tensor([0]), 1., choice_lambda=0., tau=.02)
            gradient, = torch.autograd.grad(loss, eye)
            expected = torch.full_like(eye, 1. / 14.)
            expected[0, 0, target] -= 1. + 2. * .25 / .02
            expected[0, 0, competitor] += 2. * .25 / .02
            torch.testing.assert_close(gradient, expected, rtol=0., atol=1e-14)

    def test_network_parameter_derivatives_match_finite_differences(self):
        inputs = torch.randn(2, 3, 2, dtype=torch.float64)
        lengths, targets, choices = torch.tensor([2, 0]), torch.tensor([[1, 4], [-1, -1]]), torch.tensor([3, 5])
        for kind in ("gru", "mlp", "linear"):
            model = make_network(kind, 2, hidden_size=2)
            parameters = tuple(model.parameters())
            loss = sequence_loss(model(inputs, lengths), targets, lengths, choices, 1., tau=.3)
            gradients = torch.autograd.grad(loss, parameters)
            for parameter, gradient in zip(parameters, gradients):
                with torch.no_grad():
                    value = parameter.flatten()[0].item()
                    parameter.flatten()[0] = value + 1e-6
                    plus = sequence_loss(model(inputs, lengths), targets, lengths, choices, 1., tau=.3)
                    parameter.flatten()[0] = value - 1e-6
                    minus = sequence_loss(model(inputs, lengths), targets, lengths, choices, 1., tau=.3)
                    parameter.flatten()[0] = value
                self.assertAlmostEqual(gradient.flatten()[0].item(), ((plus - minus) / 2e-6).item(), delta=1e-7)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_float64_matches_cpu_outputs_loss_and_gradients(self):
        inputs, lengths, targets, choices = self.example()
        for kind in ("gru", "mlp", "linear"):
            cpu = make_network(kind, 5)
            gpu = deepcopy(cpu).cuda()
            cpu_outputs = cpu(inputs, lengths)
            gpu_outputs = gpu(inputs.cuda(), lengths.cuda())
            for expected, actual in zip(cpu_outputs, gpu_outputs):
                torch.testing.assert_close(actual.cpu(), expected, rtol=1e-10, atol=1e-12)
            cpu_loss = sequence_loss(cpu_outputs, targets, lengths, choices, 1.5, tau=.2)
            gpu_loss = sequence_loss(gpu_outputs, targets.cuda(), lengths.cuda(), choices.cuda(), 1.5, tau=.2)
            torch.testing.assert_close(gpu_loss.cpu(), cpu_loss, rtol=1e-10, atol=1e-12)
            cpu_loss.backward()
            gpu_loss.backward()
            for expected, actual in zip(cpu.parameters(), gpu.parameters()):
                torch.testing.assert_close(actual.grad.cpu(), expected.grad, rtol=1e-9, atol=1e-11)

    def test_seed_and_in_memory_checkpoint_reproduce_outputs_and_gradients(self):
        inputs, lengths, targets, choices = self.example()
        for kind in ("gru", "mlp", "linear"):
            torch.manual_seed(19)
            first = make_network(kind, 5)
            torch.manual_seed(19)
            second = make_network(kind, 5)
            for a, b in zip(first.parameters(), second.parameters()):
                torch.testing.assert_close(a, b, rtol=0., atol=0.)
            state = deepcopy(first.state_dict())
            restored = make_network(kind, 5)
            restored.load_state_dict(state)
            expected = first(inputs, lengths)
            for model in (second, restored):
                for a, b in zip(expected, model(inputs, lengths)):
                    torch.testing.assert_close(a, b, rtol=0., atol=0.)
            for model in (first, second, restored):
                sequence_loss(model(inputs, lengths), targets, lengths, choices, 1.5).backward()
            for a, b, c in zip(first.parameters(), second.parameters(), restored.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=0., atol=0.)
                torch.testing.assert_close(a.grad, c.grad, rtol=0., atol=0.)

    def test_invalid_inputs_and_loss_contract(self):
        inputs, lengths, targets, choices = self.example()
        model = make_network("gru", 5)
        validate_batch(inputs, lengths, targets, choices)
        for kind in ("bidirectional", "gru16", "lstm"):
            with self.assertRaises(ValueError):
                make_network(kind, 5)
        with self.assertRaises(ValueError):
            make_network("gru", 0)
        with self.assertRaises(TypeError):
            model(inputs.float(), lengths)
        for invalid in (lengths.float(), torch.tensor([4, 1, 0, 2]), torch.tensor([-1, 1, 0, 2])):
            with self.assertRaises(ValueError):
                validate_batch(inputs, invalid, targets, choices)
        broken = inputs.clone()
        broken[2, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            validate_batch(broken, lengths, targets, choices)
        with self.assertRaises(ValueError):
            model(inputs[:0], lengths[:0])
        outputs = model(inputs, lengths)
        for mean in (0., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                sequence_loss(outputs, targets, lengths, choices, mean)
        for kwargs in ({"tau": 0.}, {"choice_lambda": -1.}, {"accuracy_lambda": math.nan}):
            with self.assertRaises(ValueError):
                sequence_loss(outputs, targets, lengths, choices, 1.5, **kwargs)
        bad = targets.clone()
        bad[0, 0] = 14
        with self.assertRaises(ValueError):
            validate_batch(inputs, lengths, bad, choices)
        with self.assertRaises(ValueError):
            validate_batch(inputs, lengths, targets, torch.tensor([8, 0, 0, 0]))


if __name__ == "__main__":
    unittest.main()
