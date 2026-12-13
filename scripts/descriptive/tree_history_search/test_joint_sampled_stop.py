"""Check K=1 three-stage likelihood, score gradient, and causal marginalization."""
import unittest
from copy import deepcopy
from itertools import product
from unittest.mock import patch

import numpy as np
import torch

from scripts.descriptive.tree_history_search.fit_stop_a3 import (
    a3_state, initialize_a3, make_update, restore_training, stop_metrics,
)
from scripts.descriptive.tree_history_search.test_joint_observation import example
from uncertainty.bayesian_dynamic_decision.data import TrialTensors
from uncertainty.bayesian_dynamic_decision.joint_sampled_stop import JointSampledStop, PathPolicy, decision_events
from uncertainty.bayesian_dynamic_decision.sampled_gaze import single_history_loss
from uncertainty.task import make_geometry


class TestThreeStages(unittest.TestCase):
    def setUp(self):
        paths = make_geometry(1., layout='bhv').paths
        self.policy = PathPolicy(example(), paths, 5., 3.)
        self.model = JointSampledStop(self.policy, paths)
        self.val = torch.arange(42).reshape(3, 14) % 6
        self.fix = torch.tensor([[1, 3, 7], [2, -1, -1], [-1, -1, -1]])
        self.n = torch.tensor([3, 1, 0])
        self.y = torch.tensor([2, 0, 1])
        self.u = torch.rand(3, 4, 14, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
        self.one = self.u[..., :1].contiguous()

    def test_extension_reproduces_next_update_and_preserves_best(self):
        from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
        cfg = dict(task=dict(scale=1., layout='bhv'), training=dict(max_epochs=1, patience=2),
                   model=dict(belief=deepcopy(BELIEF), fixed_observation={'q_near': 1.},
                              path_entropy_choice={}, sampled_observation='categorical',
                              samples_per_look=1, joint_contrast=dict(datasets=['a'])))
        source = dict(monkey='yaya', scope='no_mask', config=cfg, split={'a': {'train': [0]}},
                      device='cpu', cuda_graph=False, replay_seeds={'a': [3, 4]}, selection_seed=5)
        with patch('scripts.descriptive.tree_history_search.fit_stop_a3.setup_joint', return_value=source):
            model, record = initialize_a3('yaya', 'no_mask')
        new = deepcopy(record)
        new['config']['training'].update(max_epochs=2, patience=3)
        rng = np.random.default_rng(7)
        sampler = torch.Generator().manual_seed(8)
        adam = torch.optim.Adam(model.parameters(), lr=.001)
        train = TrialTensors(self.val, self.fix, self.n, self.y)
        options = dict(batch_size=3, train_draws=1, gradient_clip=5.)
        update = make_update(model, [train], adam, sampler, options, False)
        update([rng.permutation(3)])
        record.update(epochs=1, best_epoch=1, parameters=model.settings(), state_dict=deepcopy(model.state_dict()))
        snapshot = deepcopy(dict(record=record, model=model.state_dict(), optimizer=adam.state_dict(),
                                 rng=rng.bit_generator.state, sampler=sampler.get_state()))
        expected = update([rng.permutation(3)])
        for scalar in (False, True):
            saved = deepcopy(snapshot)
            old = saved['record']
            if scalar:
                old['config']['model']['stop_terms'] = 'count'
                for row in (old['initial'], old['parameters']):
                    for key in ('count_weight', 'stop_bias', 'policy_confirmation_weight', 'path_confirmation_weight'):
                        row[key] = row[key][0]
                for state in (old['initial_state_dict'], old['state_dict'], saved['model']):
                    for key in list(state):
                        if key.startswith('stop.0.'):
                            state[key.replace('stop.0.', 'stop.')] = state.pop(key)
                    state['count_weight'] = state['count_weight'].reshape(())
                for key in ('exp_avg', 'exp_avg_sq'):
                    moments = saved['optimizer']['state'][0]
                    moments[key] = moments[key].reshape(())
            other = deepcopy(model)
            opt = torch.optim.Adam(other.parameters(), lr=.001)
            stream = torch.Generator()
            gen = np.random.default_rng(9)
            resumed = restore_training(saved, new, other, opt, gen, stream, extend=True)
            actual = make_update(other, [train], opt, stream, options, False)([gen.permutation(3)])
            torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
            torch.testing.assert_close(other.state_dict(), model.state_dict(), atol=0., rtol=0.)
            torch.testing.assert_close(a3_state(resumed['state_dict']), snapshot['model'], atol=0., rtol=0.)
            self.assertEqual(resumed['best_epoch'], 1)
            self.assertEqual(resumed['config']['training']['max_epochs'], 2)
        with self.assertRaisesRegex(ValueError, 'higher epoch limit'):
            restore_training(deepcopy(snapshot), record, other, opt, gen, stream, extend=True)

    def test_random_init_reproducible_without_fitted_parameters(self):
        from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
        config = dict(task=dict(scale=1., layout='bhv'),
                      model=dict(belief=deepcopy(BELIEF), fixed_observation={'q_near': 1.},
                                 path_entropy_choice={}, sampled_observation='categorical',
                                 samples_per_look=1, joint_contrast=dict(datasets=['Xixi5_dedup'])))
        source = dict(config=config, split={'Xixi5_dedup': {'train':[1], 'validation':[2]}})
        rng = torch.random.get_rng_state()
        with patch('scripts.descriptive.tree_history_search.fit_stop_a3.setup_joint',
                   side_effect=lambda *_: deepcopy(source)):
            model, rec = initialize_a3('xixi', 'no_mask', 1234)
            same, _ = initialize_a3('xixi', 'no_mask', 1234)
            other, _ = initialize_a3('xixi', 'no_mask', 1235)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(rec['parameter_count'], 625)
        self.assertEqual(model.settings()['q_near'], 1.)
        for key, p in model.named_parameters():
            self.assertTrue(torch.equal(p, same.state_dict()[key]), key)
            if key == 'count_weight':
                self.assertEqual(p.item(), 0.)
            else:
                self.assertFalse(torch.equal(p, other.state_dict()[key]), key)
            np.testing.assert_array_equal(p.detach().numpy(), rec['initial_state_dict'][key])

        # The retained No mask file stores the only STOP head with scalar keys.
        state = {k.replace('stop.0.', 'stop.'): v for k,v in rec['initial_state_dict'].items()}
        state['count_weight'] = state['count_weight'].reshape(())
        other.load_state_dict(a3_state(state))
        args = (self.val, self.fix, self.n, self.u, 0)
        torch.testing.assert_close(model.predict(*args), other.predict(*args), rtol=0., atol=0.)

    def test_single_draw_loss_and_gradients(self):
        with self.assertRaisesRegex(ValueError, 'exactly one sensory history'):
            self.model(self.val, self.fix, self.n, self.y, self.u, 0, 1.5)
        loss = self.model(self.val, self.fix, self.n, self.y, self.one, 0, 1.5)
        f, c, _, h = self.model.predict(self.val, self.fix, self.n, self.one, 0)
        expected = 0.
        for i, n in enumerate(self.n.tolist()):
            expected -= h[i, :n, 0].sum() + h[i, n, 1] + c[i, self.y[i]]
            for j in range(n):
                expected -= f[i, j, self.fix[i,j]-1] / 1.5
        torch.testing.assert_close(loss, expected / len(self.n))
        loss.backward()
        for name, p in self.model.named_parameters():
            if name.startswith('stop.1.'):
                self.assertIsNone(p.grad)
                continue
            self.assertTrue(p.grad.isfinite().all(), name)
            self.assertGreater(float(p.grad.abs().sum()), 0., name)

    def test_mask_random_history_starts(self):
        from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
        source = dict(config=dict(task=dict(scale=1., layout='bhv'), model=dict(
            belief=deepcopy(BELIEF), fixed_observation={'q_near': 1., 'a_far': 0.},
            path_entropy_choice={}, sampled_observation='categorical', samples_per_look=1,
            joint_contrast=dict(datasets=list('abcd')))))
        with patch('scripts.descriptive.tree_history_search.fit_stop_a3.setup_joint',
                   side_effect=lambda *_: deepcopy(source)):
            m, rec = initialize_a3('xixi', 'mask', 1234)
        self.assertEqual(rec['parameter_count'], 639)
        self.assertEqual(rec['initial']['q_near'], 1.)
        self.assertEqual(rec['initial']['a_far'], 0.)
        self.assertEqual(len(set(rec['initial']['gamma'])), 4)
        self.assertTrue(all(3. <= g < 7. for g in rec['initial']['gamma']))
        for head in m.stop:
            self.assertEqual(head.parameters_summary(), m.stop[0].parameters_summary())
        self.assertEqual(m.count_weight.tolist(), [0.] * 4)
        self.assertTrue(m.policy.gaze.belief.log_gamma.requires_grad)

    def test_mask_subsets_keep_only_selected_data_and_match_joint_start(self):
        from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
        names = list('abcd')
        contrasts = ['1', '0.25', '0.125', '0.0625']
        source = dict(config=dict(task=dict(scale=1., layout='bhv'), model=dict(
            belief=deepcopy(BELIEF), fixed_observation={'q_near': 1., 'a_far': 0.},
            path_entropy_choice={}, sampled_observation='categorical', samples_per_look=1,
            joint_contrast=dict(datasets=names, contrasts=contrasts))),
            split={n: dict(train=[i], validation=[i+8]) for i,n in enumerate(names)},
            replay_seeds={n: [100+i, 200+i] for i,n in enumerate(names)})
        with patch('scripts.descriptive.tree_history_search.fit_stop_a3.setup_joint',
                   side_effect=lambda *_: deepcopy(source)):
            pooled, _ = initialize_a3('xixi', 'mask')
            low, low_record = initialize_a3('xixi', 'mask', low_joint=True)
            self.assertEqual(low_record['parameter_count'], 634)
            self.assertEqual(low_record['source_index'], 1)
            self.assertEqual(low_record['config']['model']['joint_contrast'],
                             dict(datasets=names[1:], contrasts=contrasts[1:]))
            for key in ('split', 'replay_seeds'):
                self.assertEqual(low_record[key], {n:source[key][n] for n in names[1:]})
            for j, (c, name) in enumerate(zip(contrasts, names)):
                single, r = initialize_a3('xixi', 'mask', contrast=c)
                self.assertEqual(r['parameter_count'], 624)
                self.assertEqual(r['source_index'], j)
                self.assertEqual(r['config']['model']['joint_contrast'],
                                 dict(contrasts=[c], datasets=[name]))
                for key in ('split', 'replay_seeds'):
                    self.assertEqual(r[key], {name:source[key][name]})
                self.assertEqual(single.settings(0), pooled.settings(j))
                args = self.val, self.fix, self.n, self.u
                torch.testing.assert_close(single.predict(*args, 0), pooled.predict(*args, j),
                                           rtol=0., atol=0.)
                if j:
                    self.assertEqual(low.settings(j-1), single.settings(0))
                    torch.testing.assert_close(low.predict(*args, j-1), single.predict(*args, 0),
                                               rtol=0., atol=0.)
        with self.assertRaisesRegex(ValueError, 'No mask'):
            initialize_a3('xixi', 'no_mask', contrast='1')
        with self.assertRaisesRegex(ValueError, 'No mask'):
            initialize_a3('xixi', 'no_mask', low_joint=True)
        with self.assertRaisesRegex(ValueError, 'either'):
            initialize_a3('xixi', 'mask', low_joint=True, contrast='1')

    def test_condition_specific_stop_and_gradients(self):
        model = self.model
        with torch.no_grad():
            model.stop[1].stop_bias.fill_(-1.6)
            model.stop[1].log_policy_confirmation_weight.fill_(.4)
            model.stop[1].log_path_confirmation_weight.fill_(-.7)
            model.count_weight[1] = .65
        offsets = model.history_offset(self.fix, self.n, 1)
        expected = torch.tensor([[0,1,2,3],[0,1,0,0],[0,0,0,0]],dtype=torch.float64)*.65
        torch.testing.assert_close(offsets, expected)
        logits = torch.zeros(3,4,1,2,dtype=torch.float64)
        lp = model._stop_logp(logits, self.fix, self.n, 1)
        torch.testing.assert_close(lp[...,0,1].exp(),expected.sigmoid())
        model(self.val, self.fix, self.n, self.y, self.one, 1, 1.5).backward()
        self.assertEqual(float(model.count_weight.grad[0]), 0.)
        self.assertNotEqual(float(model.count_weight.grad[1]), 0.)
        for p in model.stop[0].parameters():
            self.assertIsNone(p.grad)
        for p in model.stop[1].parameters():
            self.assertGreater(float(p.grad.abs()), 0.)
        for p in (self.policy.log_weights, self.policy.gaze.fixation_head.weight):
            self.assertGreater(float(p.grad.abs().sum()), 0.)

    def test_exact_expected_score_gradient(self):
        # Enumerate three binary observations with two continuations and one STOP.
        x = torch.tensor(.7, dtype=torch.float64, requires_grad=True)
        signs = 2 * torch.tensor(list(product((0., 1.), repeat=3)), dtype=torch.float64) - 1
        logs = torch.nn.functional.logsigmoid(signs * x)
        lf = torch.nn.functional.logsigmoid(-signs.cumsum(1)[:, :2] * x + .1)
        lc = torch.stack((x * signs.sum(1), x.expand(8)), dim=1).log_softmax(-1)
        z = x * signs.cumsum(1)
        stop = torch.stack((-z, z), dim=-1).log_softmax(-1)
        mass = logs.sum(1).exp()
        direct = -lf.sum(1) / 2 - lc[:, 0] - stop[:, :2, 0].sum(1) - stop[:, 2, 1]
        true = torch.autograd.grad(mass @ direct, x, retain_graph=True)[0]
        events = decision_events(lf[..., None], stop.unsqueeze(2), lc[:, None],
                                 torch.full((8,), 2), torch.zeros(8, dtype=torch.long), 2.)
        loss = single_history_loss(events, logs[..., None], -x.expand_as(events))
        torch.testing.assert_close(loss, direct)
        estimate = torch.autograd.grad(mass.detach() @ loss, x)[0]
        torch.testing.assert_close(estimate, true, rtol=1.e-12, atol=1.e-12)

    def test_gradient_no_mask(self):
        gaze = example(mask=False)
        with torch.no_grad():
            gaze.belief.a_far.fill_(.2)
        paths = make_geometry(1.).paths
        model = JointSampledStop(PathPolicy(gaze, paths, 7., 1.), paths)
        model(self.val, self.fix, self.n, self.y, self.one, 0, 1.5).backward()
        g = gaze.belief.parametrizations.a_far.original.grad
        self.assertTrue(g.isfinite())
        self.assertNotEqual(float(g), 0.)
        self.assertFalse(gaze.belief.q_near.requires_grad)

    def test_condition_specific_simulation_uses_selected_stop(self):
        from scripts.descriptive.tree_history_search.report_stop_a3 import simulate_counts
        model = self.model
        with torch.no_grad():
            model.stop[0].stop_bias.fill_(100.)
            model.stop[1].stop_bias.fill_(-100.)
            model.count_weight[1] = 200.
        for condition in (0, 1):
            counts, truncated = simulate_counts(model, self.val, 3, cap=3, condition=condition)
            np.testing.assert_array_equal(counts, np.full(9, condition))
            self.assertEqual(truncated, 0.)

    def test_chain_rule_by_direct_probability_and_no_lookahead(self):
        f, c, ess, h = self.model.predict(self.val, self.fix, self.n, self.u, 0)
        gaze, obs, stop, choice, _ = self.model.per_history(self.val, self.fix, self.n, self.u, 0)
        for i, n in enumerate(self.n.tolist()):
            w = torch.ones(8, dtype=torch.float64) / 8
            likelihood = 1.
            for j in range(n+1):
                torch.testing.assert_close(h[i,j].exp(), w @ stop[i,j].exp() / w.sum())
                if j < n:
                    w *= stop[i,j,:,0].exp()
                    torch.testing.assert_close(f[i,j].exp(), w @ gaze[i,j].exp() / w.sum())
                    w *= obs[i,j].exp()
                    likelihood *= (h[i,j,0] + f[i,j,self.fix[i,j]-1]).exp()
            w *= stop[i,n,:,1].exp()
            torch.testing.assert_close(c[i].exp(), w @ choice[i].exp() / w.sum())
            torch.testing.assert_close(ess[i], w.sum().square() / w.square().sum())
            torch.testing.assert_close(likelihood * h[i,n,1].exp() * c[i].exp(), w @ choice[i].exp())
        changed = self.fix.clone()
        changed[0, 1:] = torch.tensor([4, 10])
        f2, _, _, h2 = self.model.predict(self.val, changed, self.n, self.u, 0)
        torch.testing.assert_close(h[0, :2], h2[0, :2])
        torch.testing.assert_close(f[0, :2], f2[0, :2])

    def test_padding_and_zero_fixations(self):
        params = tuple(p for k,p in self.model.named_parameters() if not k.startswith('stop.1.'))
        for i, n in enumerate(self.n.tolist()):
            r = slice(i, i+1)
            def loss(k):
                return self.model(self.val[r], self.fix[r,:k], self.n[r], self.y[r], self.one[r,:k+1], 0, 1.5)
            full, trimmed = loss(3), loss(n)
            torch.testing.assert_close(full, trimmed)
            for a, b in zip(torch.autograd.grad(full, params), torch.autograd.grad(trimmed, params)):
                torch.testing.assert_close(a, b)
            f, p, _, h = self.model.predict(self.val[r], self.fix[r,:n], self.n[r], self.u[r,:n+1], 0)
            self.assertEqual(f.shape, (1, n, 14))
            self.assertEqual(h.shape, (1, n+1, 2))
            self.assertEqual(p.shape, (1, 8))

    def test_stopping_metrics(self):
        h = torch.tensor([[.4, .2, .1, .8], [.6, .2, .9, .9], [.9, .01, .8, .8]], dtype=torch.float64)
        metrics = stop_metrics(torch.stack((1-h,h),-1).log(), self.n)
        self.assertAlmostEqual(metrics['stop_top1'], 5/7)
        self.assertAlmostEqual(metrics['continue_top1'], .75)
        self.assertAlmostEqual(metrics['terminal_stop_top1'], 2/3)
        self.assertAlmostEqual(metrics['stopping_time_nll'], -np.log(.6*.8*.9*.8*.4*.2*.9)/3)

    def test_simulation_uses_condition_kernel(self):
        from scripts.descriptive.tree_history_search.report_stop_a3 import simulate_counts
        obs = self.policy.gaze.belief
        with patch.object(obs, 'observation_kernels', wraps=obs.observation_kernels) as kernel:
            sim, _ = simulate_counts(self.model, self.val, 3, cap=3, condition=1)
            self.assertTrue(kernel.called)
            self.assertTrue(all(c.args==(1,) for c in kernel.call_args_list))
        repeated, _ = simulate_counts(self.model, self.val, 3, cap=3, condition=1)
        np.testing.assert_array_equal(sim, repeated)

    def test_empirical_tail_can_exceed_simulation_cap(self):
        from scripts.descriptive.tree_history_search.report_stop_a3 import count_pmf
        observed = count_pmf([1, 2, 30, 33], support_max=33)
        simulated = count_pmf([1, 2, 30, 30], support_max=33)
        self.assertEqual(observed[33], .25)
        self.assertEqual(simulated[33], 0.)
        self.assertEqual(.5 * np.abs(observed - simulated).sum(), .25)
        with self.assertRaises(ValueError):
            count_pmf([31])

    def test_count_distribution_and_observed_prefix_stop_have_different_denominators(self):
        from scripts.descriptive.tree_history_search.report_stop_a3 import conditional_stop, count_pmf
        counts = np.array([[0, 1, 2], [1, 1, 2]])
        np.testing.assert_allclose(count_pmf(counts), np.mean([count_pmf(row) for row in counts], axis=0))
        np.testing.assert_allclose(count_pmf(counts)[:3], [1/6, 3/6, 2/6])
        h = np.array([[.8, .99, .99], [.4, .6, .99], [.3, .2, .9]])
        np.testing.assert_allclose(conditional_stop(np.array([0, 1, 2]), h), [.5, .4, .9])

    @torch.no_grad()
    def test_original_counts_match_prefix_replay(self):
        from scripts.descriptive.tree_history_search.report_stop_a3 import (
            conditional_stop, count_pmf, simulate_counts,
        )
        from uncertainty.bayesian_dynamic_decision.path_entropy_choice import PathEntropyChoiceModel
        model = PathEntropyChoiceModel(example().belief, make_geometry(1.).paths, stop_confirmation={})
        cap = 5
        sim, trunc = simulate_counts(model,self.val,2,cap=cap,condition=1)
        draws = torch.rand((6,cap+1,16),dtype=torch.float64,generator=torch.Generator().manual_seed(1234))
        expected, capped = [], 0
        for values, sample in zip(self.val.repeat(2,1),draws):
            seq = torch.empty((1,0),dtype=torch.long)
            for t,u in enumerate(sample):
                _, stop, _, b = model(values[None],seq,torch.tensor([t]),1)
                if u[14] < stop[0,t].softmax(-1)[1]:
                    break
                if t == cap:
                    capped += 1
                    break
                features = model.features(b,seq,torch.tensor([t]))
                cdf = model.fixation_head(features[0,t]).softmax(-1).cumsum(0)
                seq = torch.cat([seq, (1+(cdf<=u[15]).sum()).view(1,1)],1)
            expected.append(t)
        np.testing.assert_array_equal(sim,expected)
        self.assertEqual(trunc, capped/6)
        lengths = np.array([0,1,1,2])
        np.testing.assert_allclose(conditional_stop(lengths),[.25,2/3,1.])
        np.testing.assert_allclose(count_pmf(np.array([0,8,9,30]))[[0,8,9,30]],.25)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_graph_matches_eager(self):
        self.check_graph(self.model.cuda())

    def check_graph(self, base):
        copy = deepcopy(base)
        train = TrialTensors(self.val, self.fix, self.n, self.y).to('cuda')
        cfg = dict(batch_size=3, train_draws=1, gradient_clip=5.)
        updates = [make_update(m, [train,train], torch.optim.Adam(m.parameters(), lr=.001, fused=True),
                               torch.Generator(device='cuda').manual_seed(124), cfg, capture)
                   for m, capture in [(base,False), (copy,True)]]
        for i in range(3):
            a, b = [update([np.roll(np.arange(3), i), np.array([1,2,2])]) for update in updates]
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)
            for p, q in zip(base.parameters(), copy.parameters()):
                torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-9)
