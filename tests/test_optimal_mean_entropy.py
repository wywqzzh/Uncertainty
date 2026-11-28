"""Original behavioral readouts trained only on autonomously generated tasks."""

from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.optimal_policy import (
    FrozenObservation, MeanEntropyPolicy, GroupedMeanEntropyPolicy, rollout,
)
from scripts.descriptive.bayesian_dynamic_decision.optimal.common import training_batch
from scripts.descriptive.bayesian_dynamic_decision.optimal.mean_entropy import update_policy


class MeanEntropyPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(33)
        kernel=.7*torch.eye(6,dtype=torch.float64)+.3/6
        self.env=FrozenObservation(kernel.expand(3,15,14,6,6),
            torch.full((3,6),1/6,dtype=torch.float64),torch.tensor([1.,.98,.98]),
            make_geometry(1.,layout='bhv').paths)
        self.actor=MeanEntropyPolicy(self.env)
        self.hidden=torch.randint(6,(12,14))
        self.condition=torch.arange(12)%3
        self.beliefs=torch.rand(12,14,6,dtype=torch.float64)
        self.beliefs/=self.beliefs.sum(-1,keepdim=True)

    def test_original_fixation_stop_choice_formulas_and_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in self.actor.readout.parameters()),621)
        previous=torch.arange(12)%15
        features=self.actor.features(self.beliefs,previous,self.condition,4,30)
        logp,value=self.actor(features)
        fix,stop,choice=self.actor.readout.decision_logits(self.beliefs,previous)
        expected=torch.cat((stop.softmax(-1)[:,:1]*fix.softmax(-1),stop.softmax(-1)[:,1:]),-1)
        torch.testing.assert_close(logp.exp(),expected,rtol=1e-13,atol=1e-15)
        chosen,prob=self.actor.choice(self.beliefs)
        torch.testing.assert_close(prob,choice.softmax(-1),rtol=0,atol=0)
        torch.testing.assert_close(chosen,choice.argmax(-1))
        self.assertEqual(value.shape,(12,))

    def test_time_and_condition_are_critic_only(self):
        previous=torch.ones(12,dtype=torch.long)
        a=self.actor.features(self.beliefs,previous,self.condition,1,30)
        b=self.actor.features(self.beliefs,previous,(self.condition+1)%3,25,30)
        torch.testing.assert_close(self.actor(a)[0],self.actor(b)[0],rtol=0,atol=0)
        for parameter in self.actor.value.parameters():
            parameter.data.add_(10.)
        torch.testing.assert_close(self.actor(a)[0],self.actor(b)[0],rtol=0,atol=0)

    def test_confirmation_gradient_reaches_predicted_fixation_policy(self):
        features=self.actor.features(self.beliefs,torch.zeros(12,dtype=torch.long),self.condition,0,30)
        loss=-self.actor(features)[0][:,14].mean()
        loss.backward()
        self.assertGreater(float(self.actor.readout.fixation_head.weight.grad.abs().sum()),0.)
        for parameter in self.actor.readout.stop_confirmation.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertEqual(len(list(self.env.parameters())),0)

    def test_choice_loss_counts_all_tied_optima_and_only_updates_choice(self):
        targets=torch.zeros(12,8,dtype=torch.bool)
        targets[:,[1,4]]=True
        probability=self.actor.choice(self.beliefs)[1]
        actual=self.actor.choice_loss(self.beliefs,targets)
        expected=-probability[:,[1,4]].sum(-1).log().mean()
        torch.testing.assert_close(actual,expected)
        actual.backward()
        for parameter in self.actor.choice_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        for parameter in self.actor.policy_parameters():
            self.assertIsNone(parameter.grad)
        all_ties=self.env.optimal_paths(torch.ones(12,14,dtype=torch.long))
        self.assertTrue(all_ties.all())
        self.assertEqual(float(self.actor.choice_loss(self.beliefs,all_ties)),0.)

    def test_rollout_uses_mean_entropy_choice_at_zero_and_nonzero_lengths(self):
        for cap in (0,4):
            with patch.object(self.env,'choice',side_effect=AssertionError('Posterior choice used')):
                output=rollout(self.actor,self.env,self.hidden,self.condition,max_fixations=cap,
                               cost=.01,generator=torch.Generator().manual_seed(5))
            chosen,probability=self.actor.choice(output['terminal_belief'])
            torch.testing.assert_close(output['choices'],chosen)
            torch.testing.assert_close(output['confidence'],probability.gather(-1,chosen[:,None]).squeeze(-1))
            self.assertTrue(torch.all(output['lengths']<=cap))

    def test_hidden_values_do_not_reach_readouts(self):
        self.env.kernels.fill_(1/6)
        outputs=[]
        for hidden in (self.hidden,5-self.hidden):
            outputs.append(rollout(self.actor,self.env,hidden,self.condition,max_fixations=4,
                cost=.01,generator=torch.Generator().manual_seed(42),collect=True))
        for name in ('fixations','lengths','choices','terminal_belief'):
            torch.testing.assert_close(outputs[0][name],outputs[1][name],rtol=0,atol=0)
        torch.testing.assert_close(outputs[0]['training']['features'],outputs[1]['training']['features'],rtol=0,atol=0)

    def test_optimizer_resume_and_frozen_observations(self):
        data=[dict(subsets={'train':{'values':self.hidden}}) for _ in range(3)]
        settings=SimpleNamespace(max_fixations=4)
        costs=torch.tensor([.01,.02,.03],dtype=torch.float64)
        optimizer=torch.optim.Adam(self.actor.policy_parameters(),lr=3e-4)
        choice_optimizer=torch.optim.Adam(self.actor.choice_parameters(),lr=.001)
        generator=torch.Generator().manual_seed(12)
        frozen=deepcopy(self.env.state_dict())
        def step(actor,opt,choice_opt,rng,update):
            result,_=training_batch(actor,self.env,data,rng,4,settings,costs=costs,choice_targets=True)
            return update_policy(actor,opt,choice_opt,result,rng,update)
        step(self.actor,optimizer,choice_optimizer,generator,1)
        record=deepcopy(dict(model=self.actor.state_dict(),optimizer=optimizer.state_dict(),
                            choice_optimizer=choice_optimizer.state_dict(),rng=generator.get_state()))
        step(self.actor,optimizer,choice_optimizer,generator,2)
        restored=MeanEntropyPolicy(self.env)
        restored.load_state_dict(record['model'])
        opt=torch.optim.Adam(restored.policy_parameters(),lr=3e-4)
        opt.load_state_dict(record['optimizer'])
        choice_opt=torch.optim.Adam(restored.choice_parameters(),lr=.001)
        choice_opt.load_state_dict(record['choice_optimizer'])
        rng=torch.Generator().set_state(record['rng'])
        step(restored,opt,choice_opt,rng,2)
        for key,value in self.actor.state_dict().items():
            torch.testing.assert_close(value,restored.state_dict()[key],rtol=0,atol=0)
        for key,value in frozen.items():
            torch.testing.assert_close(value,self.env.state_dict()[key],rtol=0,atol=0)


class GroupedMeanEntropyTests(unittest.TestCase):
    node_weights=False
    behavior_parameters=1242

    def setUp(self):
        MeanEntropyPolicyTests.setUp(self)
        self.actor=GroupedMeanEntropyPolicy(self.env,node_weights=self.node_weights)

    def test_original_readouts_and_condition_routing(self):
        self.assertEqual(sum(p.numel() for p in self.actor.parameters()),self.behavior_parameters+3202)
        self.assertEqual(sum(p.numel() for g in self.actor.groups for p in g.readout.parameters()),self.behavior_parameters)
        previous=torch.arange(12)%15
        features=self.actor.features(self.beliefs,previous,self.condition,4,30)
        logp,value=self.actor(features)
        chosen,probability=self.actor.choice(self.beliefs,self.condition)
        for c in range(3):
            ids=self.condition==c
            group=self.actor.groups[int(c>0)]
            expected,v=group(features[ids])
            choice,prob=group.choice(self.beliefs[ids])
            torch.testing.assert_close(logp[ids],expected)
            torch.testing.assert_close(value[ids],v)
            torch.testing.assert_close(chosen[ids],choice)
            torch.testing.assert_close(probability[ids],prob)
        # Both mask contrasts use exactly the same behavioral parameters.
        one=torch.ones(12,dtype=torch.long)
        a=self.actor.features(self.beliefs,previous,one,1,30)
        b=self.actor.features(self.beliefs,previous,2*one,29,30)
        torch.testing.assert_close(self.actor(a)[0],self.actor(b)[0],rtol=0,atol=0)
        torch.testing.assert_close(self.actor.choice(self.beliefs,one)[1],
                                   self.actor.choice(self.beliefs,2*one)[1],rtol=0,atol=0)

    def test_no_mask_gradients_do_not_update_mask_readouts(self):
        c=torch.zeros(12,dtype=torch.long)
        features=self.actor.features(self.beliefs,c,c,1,30)
        loss=-self.actor(features)[0][:,14].mean()
        loss+=self.actor.choice_loss(self.beliefs,self.env.optimal_paths(self.hidden),c)
        loss.backward()
        for parameter in self.actor.groups[1].parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.all(parameter.grad==0))
        self.assertGreater(float(self.actor.groups[0].readout.fixation_head.weight.grad.abs().sum()),0.)

    def test_band_duals_and_signed_returns(self):
        from scripts.descriptive.bayesian_dynamic_decision.optimal.mean_entropy import band_dual_step
        target=torch.tensor([10.,10.,10.],dtype=torch.float64)
        upper,lower=band_dual_step(torch.zeros(3),torch.zeros(3),torch.tensor([8.,10.,12.]),target,.1,.1)
        torch.testing.assert_close(upper,torch.tensor([0.,0.,.1],dtype=torch.float64))
        torch.testing.assert_close(lower,torch.tensor([.1,0.,0.],dtype=torch.float64))
        # Within the band, both constraints are slack and multipliers decrease.
        up,low=band_dual_step(upper,lower,target,target,.05,.1)
        torch.testing.assert_close(up,upper.clamp_max(.05))
        torch.testing.assert_close(low,lower.clamp_max(.05))
        costs=(upper-lower)[self.condition]
        output=rollout(self.actor,self.env,self.hidden,self.condition,max_fixations=4,cost=costs,
                       generator=torch.Generator().manual_seed(15),collect=True)
        samples=output['training']
        expected=output['success'][samples['episode']]-costs[samples['episode']]*(output['lengths'][samples['episode']]-samples['time'])
        torch.testing.assert_close(samples['returns'],expected.float())
        torch.testing.assert_close(output['choices'],self.actor.choice(output['terminal_belief'],self.condition)[0])

    def test_grouped_hidden_values_are_not_actor_inputs(self):
        self.env.kernels.fill_(1/6)
        outputs=[rollout(self.actor,self.env,h,self.condition,max_fixations=4,cost=0.,
                         generator=torch.Generator().manual_seed(17)) for h in (self.hidden,5-self.hidden)]
        for name in ('fixations','lengths','choices','terminal_belief'):
            torch.testing.assert_close(outputs[0][name],outputs[1][name],rtol=0,atol=0)

    def test_cli_resume_restores_both_duals_optimizers_and_random_stream(self):
        from scripts.descriptive.bayesian_dynamic_decision.optimal import mean_entropy as runner
        from scripts.descriptive.bayesian_dynamic_decision.optimal.common import digest
        source='AGENTS.md'
        data=[dict(dataset=str(c),label=str(c),source=source,source_sha256=digest(Path(source)),
                   source_condition=c,parameters={},subsets={s:dict(values=self.hidden,trial_ids=torch.arange(12),
                       observed_mean_fixations=2.) for s in ('train','validation')}) for c in range(3)]
        validation=dict(conditions=[dict(mean_fixations=2.) for _ in range(3)],mean=dict(optimal_rate=.5))
        frozen=deepcopy(self.env.state_dict())
        with tempfile.TemporaryDirectory() as folder:
            def run(name,updates,resume=False):
                args=['mean_entropy_grouped.py','--device','cpu','--updates',str(updates),
                      '--batch-per-condition','4','--max-fixations','4','--output',str(Path(folder)/name)]
                if resume:
                    args.append('--resume')
                with patch.object(runner,'prepare',return_value=(self.env,data)), \
                        patch.object(runner,'evaluate',return_value=validation), \
                        patch.object(runner,'analyze'),patch.object(runner,'comparison_report'), \
                        patch('sys.argv',args),patch('builtins.print'):
                    runner.main(grouped=True,node_weights=self.node_weights)
                return torch.load(Path(folder)/name/'progress.pt',weights_only=False)
            whole=run('whole',2)
            run('resumed',1)
            resumed=run('resumed',2,True)
            for key in ('state_dict','optimizer','choice_optimizer','generator_state','dual_upper','dual_lower','costs'):
                torch.testing.assert_close(whole[key],resumed[key],rtol=0,atol=0)
            self.assertEqual(resumed['schema_version'],runner.NODE_SCHEMA if self.node_weights else runner.GROUPED_SCHEMA)
            selected=torch.load(Path(folder)/'resumed/selected.pt',weights_only=False)
            self.assertIn('dual_lower',selected)
            for key,value in frozen.items():
                torch.testing.assert_close(value,self.env.state_dict()[key],rtol=0,atol=0)


class NodeWeightPolicyTests(GroupedMeanEntropyTests):
    node_weights=True
    behavior_parameters=1294

    def test_node_choice_matches_hand_formula_and_original_model(self):
        group=self.actor.groups[0]
        model=group.readout
        with torch.no_grad():
            model.raw_value_weights.copy_(torch.linspace(.2,3.,14).double().expm1().log())
            model.raw_entropy_weights.copy_(torch.linspace(.1,1.4,14).double().expm1().log())
        means,entropy=self.env.statistics(self.beliefs)
        utility=(means-3.5)/2.5*model.value_weights-entropy*model.entropy_weights
        expected=utility[:,model.path_nodes].sum(-1)
        torch.testing.assert_close(group.choice_logits(self.beliefs),expected,rtol=1e-13,atol=1e-14)
        previous=torch.arange(12)%15
        fixation,stop,choice=model.decision_logits(self.beliefs,previous)
        features=group.features(self.beliefs,previous,self.condition,5,30)
        logp,_=group(features)
        torch.testing.assert_close(logp.exp(),torch.cat((stop.softmax(-1)[:,:1]*fixation.softmax(-1),
                                                        stop.softmax(-1)[:,1:]),-1))
        torch.testing.assert_close(group.choice(self.beliefs)[1],choice.softmax(-1))
        uniform=torch.full_like(self.beliefs,1/6)
        uniform_mean,_=self.env.statistics(uniform)
        torch.testing.assert_close((uniform_mean-3.5)/2.5,torch.zeros_like(uniform_mean),atol=1e-15,rtol=0)

    def test_choice_loss_updates_only_28_weights_per_group_and_handles_ties(self):
        targets=torch.zeros(12,8,dtype=torch.bool)
        targets[:,[0,3,7]]=True
        _,prob=self.actor.choice(self.beliefs,self.condition)
        loss=self.actor.choice_loss(self.beliefs,targets,self.condition)
        torch.testing.assert_close(loss,-prob[:,[0,3,7]].sum(-1).log().mean())
        loss.backward()
        self.assertEqual(sum(p.numel() for p in self.actor.choice_parameters()),56)
        for p in self.actor.choice_parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        for p in self.actor.policy_parameters():
            self.assertIsNone(p.grad)
        self.assertEqual(float(self.actor.choice_loss(self.beliefs,torch.ones_like(targets),self.condition)),0.)


if __name__=='__main__':
    unittest.main()
