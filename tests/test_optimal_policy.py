"""Sampled perception, hidden-state separation and terminal-reward policy checks."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.optimal_policy import (
    FrozenObservation, OptimalPolicy, categorical_sample, rollout, ppo_update,
)


class OptimalPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(10)
        self.paths = make_geometry(1., layout='bhv').paths
        kernel = .7*torch.eye(6, dtype=torch.float64)+.3/6
        self.environment = FrozenObservation(kernel.expand(2,15,14,6,6),
            torch.full((2,6), 1/6, dtype=torch.float64), torch.tensor([1.,.9]), self.paths)
        self.actor = OptimalPolicy(2)
        self.hidden = torch.randint(6, (16,14))
        self.condition = torch.arange(16)%2

    def run_policy(self, **kwargs):
        return rollout(self.actor, self.environment, self.hidden, self.condition,
                       max_fixations=kwargs.pop('max_fixations', 4), cost=.02,
                       generator=torch.Generator().manual_seed(17), **kwargs)

    def test_sampled_bayes_update_matches_hand_calculation(self):
        belief = torch.rand(2,14,6, dtype=torch.float64)
        belief /= belief.sum(-1, keepdim=True)
        condition = torch.tensor([0,1])
        observed = torch.arange(28).reshape(2,14)%6
        source = torch.tensor([0,3])
        actual = self.environment.update(belief, condition, source, observed)
        for i in range(2):
            for j in range(14):
                prior = self.environment.retention[i]*belief[i,j]+(1-self.environment.retention[i])/6
                expected = prior*self.environment.kernels[i,source[i],j,observed[i,j]]
                torch.testing.assert_close(actual[i,j], expected/expected.sum())
        self.assertEqual(len(list(self.environment.parameters())), 0)

    def test_sampling_frequency_and_zero_probability_bins(self):
        probability = torch.tensor([0.,.2,0.,.3,.5,0.]).expand(100000,-1)
        samples = categorical_sample(probability, torch.rand(100000))
        actual = torch.bincount(samples, minlength=6).double()/len(samples)
        torch.testing.assert_close(actual, probability[0].double(), atol=.005, rtol=0)
        self.assertEqual(categorical_sample(probability[:1], torch.zeros(1)).item(), 1)

    def test_no_information_kernel_cannot_reveal_hidden_values(self):
        self.environment.kernels.fill_(1/6)
        one = self.run_policy(collect=True)
        self.hidden = 5-self.hidden
        two = self.run_policy(collect=True)
        for key in ('terminal_belief','fixations','lengths','choices'):
            torch.testing.assert_close(one[key], two[key], rtol=0, atol=0)
        torch.testing.assert_close(one['training']['features'], two['training']['features'], rtol=0, atol=0)

    def test_weak_optimal_choice_and_reward_include_ties(self):
        belief = F.one_hot(torch.zeros(3,14, dtype=torch.long),6).double()
        choice, weak = self.environment.choice(belief)
        torch.testing.assert_close(weak, torch.ones_like(weak))
        success, regret = self.environment.reward(torch.zeros(3,14, dtype=torch.long), torch.tensor([0,4,7]))
        self.assertTrue(torch.all(success == 1))
        self.assertTrue(torch.all(regret == 0))

    def test_zero_fixations_and_forced_budget(self):
        zero = self.run_policy(max_fixations=0, collect=True)
        self.assertTrue(torch.all(zero['lengths'] == 0))
        torch.testing.assert_close(zero['task_return'], zero['success'])
        self.assertNotIn('training', zero)
        with torch.no_grad():
            self.actor.stop_head.weight.zero_()
            self.actor.stop_head.bias.fill_(-100)
        result = self.run_policy(greedy=True, collect=True)
        self.assertTrue(torch.all(result['lengths'] == 4))
        self.assertTrue(torch.all(result['truncated']))
        self.assertEqual(len(result['training']['time']), 4*len(self.hidden))
        self.assertLess(int(result['training']['time'].max()), 4)
        sample = result['training']
        expected = result['success'][sample['episode']]-.02*(4-sample['time']).double()
        torch.testing.assert_close(sample['returns'], expected.float())

    def test_seed_and_state_roundtrip(self):
        first = self.run_policy()
        second = self.run_policy()
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
        copy = OptimalPolicy(2)
        copy.load_state_dict(self.actor.state_dict())
        self.actor = copy
        third = self.run_policy()
        torch.testing.assert_close(first['terminal_belief'], third['terminal_belief'], rtol=0, atol=0)

    def test_policy_gradients_and_frozen_environment(self):
        before = deepcopy(self.environment.state_dict())
        samples = self.run_policy(collect=True)['training']
        losses = ppo_update(self.actor, torch.optim.Adam(self.actor.parameters(),lr=.001), samples,
                            epochs=1, minibatch=10000)
        self.assertTrue(torch.isfinite(torch.tensor(losses)).all())
        for parameter in self.actor.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        for key, value in before.items():
            torch.testing.assert_close(value, self.environment.state_dict()[key], rtol=0, atol=0)

    def test_sampled_episode_can_be_replayed(self):
        generator = torch.Generator().manual_seed(42)
        u = torch.rand((16,5,14), dtype=torch.float64, generator=generator)
        result = self.run_policy(observation_uniform=u)
        for i in range(16):
            condition = self.condition[i:i+1]
            b = self.environment.initial(condition)
            b, _ = self.environment.observe(b, self.hidden[i:i+1], condition, torch.tensor([0]), u[i:i+1,0])
            for t in range(int(result['lengths'][i])):
                b, _ = self.environment.observe(b, self.hidden[i:i+1], condition,
                    result['fixations'][i:i+1,t], u[i:i+1,t+1])
            torch.testing.assert_close(b[0], result['terminal_belief'][i], rtol=0, atol=0)

    def test_training_resume_preserves_optimizer_and_random_stream(self):
        optimizer = torch.optim.Adam(self.actor.parameters(), lr=.001)
        generator = torch.Generator().manual_seed(56)
        def update(actor, optimizer, generator):
            result = rollout(actor, self.environment, self.hidden, self.condition,
                             max_fixations=4, cost=.02, generator=generator, collect=True)
            ppo_update(actor, optimizer, result['training'], epochs=1, generator=generator)
        update(self.actor, optimizer, generator)
        state = deepcopy(self.actor.state_dict())
        optimizer_state = deepcopy(optimizer.state_dict())
        random_state = generator.get_state().clone()
        update(self.actor, optimizer, generator)
        restored = OptimalPolicy(2)
        restored.load_state_dict(state)
        restored_optimizer = torch.optim.Adam(restored.parameters(), lr=.001)
        restored_optimizer.load_state_dict(optimizer_state)
        restored_generator = torch.Generator().set_state(random_state)
        update(restored, restored_optimizer, restored_generator)
        for key, value in self.actor.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)

    def test_episode_specific_costs_do_not_change_policy_inputs(self):
        costs=torch.where(self.condition==0,.03,.07).double()
        result=rollout(self.actor,self.environment,self.hidden,self.condition,max_fixations=4,cost=costs,
                       generator=torch.Generator().manual_seed(17),collect=True)
        scalar=self.run_policy(collect=True)
        torch.testing.assert_close(result['fixations'],scalar['fixations'],rtol=0,atol=0)
        torch.testing.assert_close(result['training']['features'],scalar['training']['features'],rtol=0,atol=0)
        torch.testing.assert_close(result['task_return'],result['success']-costs*result['lengths'].double())
        samples=result['training']
        expected=result['success'][samples['episode']]-costs[samples['episode']]*(result['lengths'][samples['episode']]-samples['time']).double()
        torch.testing.assert_close(samples['returns'],expected.float())

    def test_budget_multiplier_and_validation_selection(self):
        from scripts.descriptive.bayesian_dynamic_decision.optimal.budget import dual_step, selection_rank
        costs=torch.tensor([.01,.01,.01])
        updated=dual_step(costs,torch.tensor([8.,4.,5.]),torch.tensor([5.,5.,5.]),.001)
        torch.testing.assert_close(updated,torch.tensor([.013,.009,.01]))
        self.assertTrue(torch.all(dual_step(costs,torch.zeros(3),torch.ones(3),1.)==0))
        def validation(lengths,accuracy):
            return {'conditions':[{'mean_fixations':x} for x in lengths],'mean':{'optimal_rate':accuracy}}
        # Near-budget correctness wins over a high score obtained by many more looks.
        feasible=selection_rank(validation([3.,6.,6.5],.7),[3.,6.,6.5],.1)
        too_long=selection_rank(validation([10.,17.,17.],.95),[3.,6.,6.5],.1)
        self.assertGreater(feasible,too_long)
        better=selection_rank(validation([3.1,6.,6.5],.75),[3.,6.,6.5],.1)
        self.assertGreater(better,feasible)

    def test_budget_analysis_is_self_contained_and_keeps_checkpoints(self):
        from scripts.descriptive.bayesian_dynamic_decision.optimal import budget
        from scripts.descriptive.bayesian_dynamic_decision.optimal.common import source_manifest
        data = [dict(dataset=str(c), label=str(c), source='unit-test', source_sha256='test',
                     source_condition=c, parameters={}, subsets={
                         name: dict(trial_ids=torch.arange(4), observed_mean_fixations=2.)
                         for name in ('train', 'validation')}) for c in range(2)]
        settings = dict(device='cpu', updates=1000, batch_per_condition=256, max_fixations=30,
                        dual_rate=.0001, tolerance=.1, seed=1234)
        optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        state = deepcopy(self.actor.state_dict())
        record = dict(schema_version=budget.SCHEMA, settings=settings, sources=source_manifest(data),
                      budgets=[2.,2.], costs=[.1,.2], best_costs=[.1,.2], best_update=25,
                      update=50, state_dict=state, best_state=state, optimizer=optimizer.state_dict(),
                      generator_state=torch.Generator().manual_seed(30).get_state(), history=[])
        selected = dict(schema_version=budget.SCHEMA, sources=record['sources'], best_update=25,
                        costs=record['best_costs'], state_dict=state,
                        frozen_state=self.environment.state_dict())
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            torch.save(record, output/'progress.pt')
            torch.save(selected, output/'selected.pt')
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            with patch.object(budget, 'prepare', return_value=(self.environment,data)), \
                    patch.object(budget, 'analyze') as analyze, \
                    patch('sys.argv', ['budget.py','--device','cpu','--analyze-only','--output',folder]):
                budget.main()
            analyze.assert_called_once()
            restored = analyze.call_args.args[0]
            for key, value in state.items():
                torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})


if __name__ == '__main__':
    unittest.main()
