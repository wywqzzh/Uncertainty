"""A/B/C correctness tests; synthetic trials only, never official fitting data."""
from copy import deepcopy
import tempfile
from pathlib import Path
import unittest

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from uncertainty.bayesian_dynamic_decision import TrialTensors
from uncertainty.bayesian_dynamic_decision.race_candidates import CANDIDATES, mix_histories, simulate_candidate
from uncertainty.task import make_geometry, prepare_trials
from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.fit import state_copy
from scripts.descriptive.bayesian_dynamic_decision.race.candidates.common import (
    SCHEMA, build_model, condition_snapshot, load_model, observation_noise, predict,
)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1., layout='bhv')
        self.config = dict(task=dict(scale=1.,layout='bhv'), training=dict(gamma_lambda=.01),
            model=dict(belief=deepcopy(BELIEF), race_variant='F8-8',
                joint_contrast=dict(datasets=['reference','c1','c.25','c.125','c.0625']),
                adaptive_race=dict(grid_size=65,max_distance=20.,quadrature_order=16)))
        trials = prepare_trials([dict(trial_id=i, node_values=np.resize(np.arange(1,7),14),
            fixation_seq=seq,chosen_path=self.geometry.paths[i],optimal_path=self.geometry.paths[0])
            for i,seq in enumerate(([1,3],[2],[]))],self.geometry)
        self.batch = TrialTensors.from_trials(trials,self.geometry,range(1,7))

    def model(self, candidate):
        config = deepcopy(self.config)
        config['model']['race_candidate'] = candidate
        return build_model(config,self.geometry),config

    def test_structures_and_parameter_counts(self):
        for candidate, count in zip(CANDIDATES,(2233,2631,1001)):
            model,_ = self.model(candidate)
            self.assertEqual(sum(p.numel() for p in model.parameters()),count)
            if candidate == 'full_belief':
                self.assertEqual(model.fixation_head.in_features,99)
                self.assertEqual(model.drift_encoder[0].in_features,84)
            if candidate == 'deeper_network':
                self.assertEqual([x.out_features for x in model.fixation_head if isinstance(x,torch.nn.Linear)],[32,16,14])
                self.assertEqual(sum(isinstance(x,torch.nn.Linear) for x in model.drift_encoder),3)

    def test_shapes_padding_gradients_and_zero_fixations(self):
        b = self.batch
        for candidate in CANDIDATES:
            model,_ = self.model(candidate)
            with torch.no_grad():
                model.drift_head.weight.uniform_(-.1,.1)
            noise = observation_noise([0,1,2],2,4,'cpu')
            kwargs = dict(particles=4,noise=noise) if model.belief.sampled else {}
            outputs=model(b.value_indices,b.fixations,b.lengths,**kwargs)
            self.assertEqual([tuple(x.shape) for x in outputs],[(3,2,14),(3,3,2),(3,8),(3,3,14,6)])
            loss=model.loss(*outputs[:3],b.fixations,b.lengths,b.choices,1.)
            loss.backward()
            for parameter in model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            altered=b.fixations.clone();altered[1,1]=14;altered[2]=13
            changed=model(b.value_indices,altered,b.lengths,**kwargs)
            changed_loss=model.loss(*changed[:3],altered,b.lengths,b.choices,1.)
            torch.testing.assert_close(loss,changed_loss,atol=1e-12,rtol=0.)
            zero=b.select(slice(2,3))
            result=model(zero.value_indices,zero.fixations[:,:0],zero.lengths)
            self.assertEqual(result[0].shape,(1,0,14))
            self.assertTrue(torch.isfinite(model.loss(*result[:3],zero.fixations[:,:0],zero.lengths,zero.choices,1.)))

    def test_causal_mixture_matches_enumerated_joint_probability(self):
        fix=torch.full((1,2,1,14),.2/13,dtype=torch.float64)
        fix[0,0,0,0]=.8
        fix[0,1,0]=.8/13;fix[0,1,0,0]=.2
        stop=torch.tensor([[[[.9,.1],[.4,.6]],[[.1,.9],[.6,.4]]]],dtype=torch.float64)
        choice=torch.full((1,2,8),.3/7,dtype=torch.float64)
        choice[0,0,0]=.7
        choice[0,1]=.7/7;choice[0,1,0]=.3
        beliefs=torch.full((1,2,2,14,6),1/6,dtype=torch.float64)
        f,s,c,_=mix_histories(fix.log(),stop.log(),choice.log(),beliefs,
                            torch.tensor([[1]]),torch.tensor([1]))
        probability=(s[0,0,0]+f[0,0,0]+s[0,1,1]+c[0,0]).exp()
        torch.testing.assert_close(probability,probability.new_tensor(.1524))
        # Changing the observed future action cannot change the initial prediction.
        f2,s2,_,_=mix_histories(fix.log(),stop.log(),choice.flip(-1).log(),beliefs,
                              torch.tensor([[2]]),torch.tensor([1]))
        torch.testing.assert_close(f[:,0],f2[:,0],atol=0.,rtol=0.)
        torch.testing.assert_close(s[:,0],s2[:,0],atol=0.,rtol=0.)

    def test_one_particle_recovers_existing_loss(self):
        model,_=self.model('sampled_observation')
        b=self.batch
        noise=observation_noise([0,1,2],2,1,'cpu')
        beliefs,targets,lengths=model.particle_beliefs(b.value_indices,b.fixations,b.lengths,0,1,noise)
        direct=model.forward_beliefs(beliefs,targets,lengths)
        mixed=model(b.value_indices,b.fixations,b.lengths,particles=1,noise=noise)
        loss1=model.loss(*direct[:3],targets,lengths,b.choices,1.)
        loss2=model.loss(*mixed[:3],b.fixations,b.lengths,b.choices,1.)
        torch.testing.assert_close(loss1,loss2,atol=1e-12,rtol=0.)

    def test_exact_observation_posterior_and_enumerated_mean(self):
        model,_=self.model('sampled_observation')
        belief=model.belief.prior.expand(1,14,6)
        kernels=model.belief.observation_kernels(0)[0].unsqueeze(0)
        values=self.batch.value_indices[:1]
        total=torch.zeros_like(belief)
        probability=kernels.gather(-1,values[...,None,None].expand(-1,-1,6,1))[...,0]
        for observation in range(6):
            one_hot=F.one_hot(torch.full((1,14),observation),6).double()
            updated=model.belief.conditioned_step(belief,kernels,one_hot)
            total+=probability[...,observation,None]*updated
            expected=belief*kernels[:,:,observation]
            expected/=expected.sum(-1,keepdim=True)
            torch.testing.assert_close(updated,expected)
        mean=model.belief.step(belief,values,kernels)
        torch.testing.assert_close(total,mean)

    def test_noise_prefix_and_prediction_batch_size(self):
        model,_=self.model('sampled_observation')
        model.eval()
        low=observation_noise([0,1,2],2,4,'cpu')
        high=observation_noise([0,1,2],2,8,'cpu')
        torch.testing.assert_close(low,high[:,:4],atol=0.,rtol=0.)
        first=predict(model,self.batch,[0,1,2],1,particles=4)
        second=predict(model,self.batch,[0,1,2],3,particles=4)
        for name in ['fixation_probabilities','stop_probabilities','choice_probabilities','beliefs']:
            np.testing.assert_allclose(getattr(first,name),getattr(second,name),atol=1e-12,rtol=0.)

    def test_checkpoint_roundtrip_and_condition_snapshot(self):
        for candidate in CANDIDATES:
            model,config=self.model(candidate)
            snapshot=condition_snapshot(model,config,self.geometry,3)
            noise=observation_noise([0,1,2],2,4,'cpu')
            kwargs=dict(particles=4,noise=noise) if model.belief.sampled else {}
            b=self.batch
            expected=model(b.value_indices,b.fixations,b.lengths,3,**kwargs)
            actual=snapshot(b.value_indices,b.fixations,b.lengths,**kwargs)
            for x,y in zip(expected,actual):torch.testing.assert_close(x,y,atol=0.,rtol=0.)
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'checkpoint.joblib'
                joblib.dump(dict(schema_version=SCHEMA,config=config,state_dict=state_copy(model)),path)
                restored,_,_=load_model(path)
                output=restored(b.value_indices,b.fixations,b.lengths,3,**kwargs)
                for x,y in zip(expected,output):torch.testing.assert_close(x,y,atol=0.,rtol=0.)

    def test_simulation_reproducible_and_replays_sampled_observations(self):
        model,config=self.model('sampled_observation')
        model=condition_snapshot(model,config,self.geometry,0)
        values=self.batch.value_indices
        first=simulate_candidate(model,values,max_fixations=2,seed=10)
        second=simulate_candidate(model,values,max_fixations=2,seed=10)
        np.testing.assert_equal(first.beliefs,second.beliefs)
        kernels=model.belief.observation_kernels()
        for i,length in enumerate(first.lengths):
            belief=model.belief.prior.expand(1,14,6)
            for time in range(length+1):
                source=0 if time==0 else first.fixations[i,time-1]
                observed=F.one_hot(torch.tensor(first.observations[i:i+1,time]),6).double()
                belief=model.belief.conditioned_step(belief,kernels[source].unsqueeze(0),observed)
                np.testing.assert_allclose(belief.detach().numpy()[0],first.beliefs[i,time],atol=1e-12,rtol=0.)
        capped=simulate_candidate(model,values,max_fixations=0,seed=10)
        self.assertTrue((capped.lengths==0).all())
        self.assertTrue(((capped.choices>=0)&(capped.choices<8)).all())


if __name__=='__main__':
    unittest.main()
