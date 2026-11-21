"""Two-term confirmation STOP: probabilities, gradients, masking and saved states."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch

from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.checkpoint import (
    UNIFIED_PATH_SCHEMA, UNIFIED_MEAN_ENTROPY_SCHEMA, build_model_from_config, load_fitted_model, unified_schema,
)
from uncertainty.bayesian_dynamic_decision.simulation import simulate_batch
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import (
    condition_snapshot, initial_record, numpy_decision,
)


class UnifiedPathTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        self.values = torch.arange(14).repeat(3, 1) % 6
        self.fixations = torch.tensor([[1, 3, 1], [2, 0, 0], [0, 0, 0]])
        self.lengths = torch.tensor([3, 1, 0])

    def build(self):
        config = default_config()
        config['model']['belief']['memory_retention'] = .9
        config['model'].update(kind='unified_path', unified_path={})
        return build_model_from_config(config, self.geometry), config

    def test_reference_subsample_preserves_held_out_trials(self):
        config = default_config()
        config['model']['acceptance_gain'] = {}
        config['model']['joint_contrast'] = dict(datasets=['reference', 'mask'], contrasts=['reference', '1'])
        split = {name: dict(train=list(range(20)), validation=[20, 21], test=[22, 23])
                 for name in ('reference', 'mask')}
        baseline = dict(config=config, split=split, fit_seed=1234)
        with patch('scripts.descriptive.bayesian_dynamic_decision.unified_path.common.baseline_record',
                   side_effect=lambda *args: deepcopy(baseline)):
            first = initial_record('yaya_mvb', reference_train_size=8)
            second = initial_record('yaya_mvb', reference_train_size=8)
            full = initial_record('yaya_mvb')
            with self.assertRaises(ValueError):
                initial_record('yaya_mvb', reference_train_size=21)
        self.assertEqual(first['split'], second['split'])
        self.assertEqual(len(set(first['split']['reference']['train'])), 8)
        self.assertEqual(first['split']['mask'], split['mask'])
        for subset in ('validation', 'test'):
            self.assertEqual(first['split']['reference'][subset], split['reference'][subset])
        self.assertEqual(full['split'], split)
        self.assertEqual(first['config']['model'], full['config']['model'])
        self.assertEqual(first['stop_terms'], ['policy_node', 'path_max'])

    def test_independent_numpy_and_probability_normalization(self):
        model, _ = self.build()
        states = torch.rand(3, 14, 6, dtype=torch.float64)
        states /= states.sum(-1, keepdim=True)
        logits = torch.randn(3, 14, dtype=torch.float64)
        values = model.decision_values(states, logits)
        choice, stop = numpy_decision(model, states.numpy(), logits.numpy())
        np.testing.assert_allclose(values['choice_probability'].detach(), choice, atol=3e-14, rtol=0)
        np.testing.assert_allclose(values['stop_score'].sigmoid().detach(), stop, atol=3e-14, rtol=0)
        np.testing.assert_allclose(1-stop+(stop[:, None]*choice).sum(-1), 1., atol=2e-15)
        expected = model.stop_bias+values['policy_confirmation_term']+values['path_confirmation_term']
        torch.testing.assert_close(values['stop_score'], expected, atol=0., rtol=0.)

    def test_loss_padding_zero_length_gradients_and_step(self):
        model, _ = self.build()
        output = model(self.values, self.fixations, self.lengths)
        self.assertEqual([tuple(x.shape) for x in output], [(3,3,14),(3,4,2),(3,8),(3,4,14,6)])
        changed = self.fixations.clone()
        changed[torch.arange(3)[None] >= self.lengths[:, None]] = 14
        for a, b in zip(output, model(self.values, changed, self.lengths)):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        choices = torch.tensor([0, 4, 2])
        loss = model.loss(*output[:3], self.fixations, self.lengths, choices, 2.)
        manual = model.observation_penalty()
        for i, length in enumerate(self.lengths.tolist()):
            for t in range(length):
                manual -= output[0][i, t].log_softmax(-1)[self.fixations[i, t]-1]/6.
                manual -= output[1][i, t].log_softmax(-1)[0]/3.
            manual -= output[1][i, length].log_softmax(-1)[1]/3.
            manual -= output[2][i].log_softmax(-1)[choices[i]]/3.
            for t in range(length+1):
                previous = self.fixations[i, t-1] if t else 0
                fixation, stop, choice = model.decision_logits(output[3][i, t], previous)
                torch.testing.assert_close(stop, output[1][i, t])
                if t < length:
                    torch.testing.assert_close(fixation, output[0][i, t])
                if t == length:
                    torch.testing.assert_close(choice, output[2][i])
        torch.testing.assert_close(loss, manual)
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for name in ('stop_bias','raw_entropy_weight','log_policy_confirmation_weight','log_path_confirmation_weight'):
            self.assertGreater(getattr(model,name).grad.abs().sum(),0.)
        lengths = torch.zeros(3, dtype=torch.long)
        empty = model(self.values, self.fixations[:, :0], lengths)
        self.assertTrue(torch.isfinite(model.loss(*empty[:3], self.fixations[:, :0], lengths, choices, 2.)))

    def test_policy_confirmation_depends_on_predicted_fixation_distribution(self):
        model, _ = self.build()
        states = model.belief.prior.expand(2,14,6).clone()
        states[:,0] = torch.nn.functional.one_hot(torch.tensor([5,5]),6).double()
        logits = torch.zeros(2,14,dtype=torch.float64,requires_grad=True)
        values = model.decision_values(states, logits)
        _, entropy = model.belief.statistics(states)
        expected = (logits.softmax(-1)*(1-entropy)).sum(-1)
        torch.testing.assert_close(values['policy_certainty'], expected)
        gradient = torch.autograd.grad(values['policy_confirmation_term'].sum(),logits)[0]
        self.assertGreater(gradient.abs().sum(),0.)
        self.assertNotIn('node_gain',values)
        self.assertNotIn('log_gain_weight', dict(model.named_parameters()))

    def test_condition_snapshot_checkpoint_and_simulation(self):
        _, config = self.build()
        config['model']['joint_contrast'] = dict(datasets=['a','b'])
        config['model']['unified_path']['reward_threshold'] = [9.,12.]
        model = build_model_from_config(config,self.geometry)
        for c in range(2):
            rng = torch.get_rng_state()
            view = condition_snapshot(model,config,self.geometry,c)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            for a,b in zip(model(self.values,self.fixations,self.lengths,c),view(self.values,self.fixations,self.lengths)):
                torch.testing.assert_close(a,b,atol=0.,rtol=0.)
        with TemporaryDirectory() as folder:
            path=Path(folder)/'fit.joblib'
            record=dict(schema_version=UNIFIED_PATH_SCHEMA,config=config,
                        state_dict={k:v.detach().numpy() for k,v in model.state_dict().items()})
            joblib.dump(record,path)
            restored,_,_=load_fitted_model(path)
            for a,b in zip(model(self.values,self.fixations,self.lengths,0),restored(self.values,self.fixations,self.lengths,0)):
                torch.testing.assert_close(a,b,atol=0.,rtol=0.)
        view=condition_snapshot(model,config,self.geometry,0)
        a=simulate_batch(view,self.values,max_fixations=4,seed=91)
        b=simulate_batch(view,self.values,max_fixations=4,seed=91)
        for key in vars(a):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        self.assertEqual(sum(p.numel() for p in model.parameters()),630)

    def test_retained_explicit_flags_load_but_removed_structures_are_rejected(self):
        model,config=self.build()
        options=config['model']['unified_path']
        options.update(use_gain=False,use_confirmation=False,use_score=False,
            use_policy_confirmation=True,use_path_confirmation=True,use_mean_path_confirmation=False,
            use_policy_path_confirmation=False, score_weight=1.,gain_weight=1.,confirmation_weight=1.,
            mean_path_confirmation_weight=1.,policy_path_confirmation_weight=1.)
        restored=build_model_from_config(config,self.geometry)
        restored.load_state_dict(model.state_dict())
        for a,b in zip(model(self.values,self.fixations,self.lengths),restored(self.values,self.fixations,self.lengths)):
            torch.testing.assert_close(a,b,atol=0.,rtol=0.)
        for key in ('use_gain','use_score','use_confirmation','use_mean_confirmation','use_policy_path_confirmation'):
            changed=deepcopy(config)
            changed['model']['unified_path'][key]=True
            with self.assertRaisesRegex(ValueError,'Only policy-weighted'):
                build_model_from_config(changed,self.geometry)

    def test_mechanism_replay_decomposition_and_mask(self):
        import pandas as pd
        from types import SimpleNamespace
        from scripts.descriptive.bayesian_dynamic_decision.unified_path.mechanism import state_table,state_summary
        model,_=self.build()
        frame=pd.DataFrame(dict(trial_uid=[11,12,13],session_id=['a','a','b'],
            fixation_seq=[tuple(row[:n].tolist()) for row,n in zip(self.fixations,self.lengths)],
            node_values=(self.values+1).numpy().tolist(),chosen_path=[tuple(self.geometry.paths[i]) for i in (0,4,2)]))
        with torch.no_grad():
            fixation,stop,choice,beliefs=model(self.values,self.fixations,self.lengths)
        prediction=SimpleNamespace(beliefs=beliefs.numpy(),stop_log_probabilities=stop.log_softmax(-1).numpy(),
                                   choice_probabilities=choice.softmax(-1).numpy())
        rows=state_table(frame,'real',model,self.geometry,prediction)
        self.assertEqual(len(rows),int((self.lengths+1).sum()))
        self.assertEqual(int(rows.terminal.sum()),3)
        keys=[key for key in rows if key.endswith('_contribution')]
        np.testing.assert_allclose(rows[keys].sum(axis=1),rows.stop_log_odds,atol=3e-12,rtol=0.)
        table=state_summary(rows,20,1234)
        self.assertIn('policy_confirmation_contribution',table.metric.to_list())
        self.assertIn('path_confirmation_contribution',table.metric.to_list())

    def test_no_acceptance_removes_seven_parameters_and_preserves_stop(self):
        _, config = self.build()
        config['model']['joint_contrast'] = dict(datasets=list('abcde'))
        config['model']['unified_path']['reward_threshold'] = [10.5]*5
        original = build_model_from_config(config, self.geometry)
        plain_config = deepcopy(config)
        plain_config['model']['unified_path'] = dict(use_acceptance=False)
        plain = build_model_from_config(plain_config, self.geometry)
        plain.load_state_dict({k: v for k, v in original.state_dict().items() if k in plain.state_dict()})
        self.assertEqual(sum(p.numel() for p in original.parameters()), 636)
        self.assertEqual(sum(p.numel() for p in plain.parameters()), 629)
        for name in ('raw_reward_threshold', 'raw_reward_smoothing', 'raw_acceptance_weight'):
            self.assertNotIn(name, dict(plain.named_parameters()))
        with torch.no_grad():
            a = original(self.values, self.fixations, self.lengths, 0)
            b = plain(self.values, self.fixations, self.lengths, 0)
        for index in (0, 1, 3):
            torch.testing.assert_close(a[index], b[index], atol=0., rtol=0.)
        states = torch.rand(3, 14, 6, dtype=torch.float64)
        states /= states.sum(-1, keepdim=True)
        logits = torch.randn(3, 14, dtype=torch.float64)
        view = condition_snapshot(plain, plain_config, self.geometry, 0)
        values = view.decision_values(states, logits)
        rewards = values['reward_distribution']
        entropy = -(rewards*rewards.clamp_min(torch.finfo(rewards.dtype).tiny).log()).sum(-1)/np.log(16.)
        torch.testing.assert_close(values['path_score'], rewards @ view.reward_levels-view.entropy_weight*entropy)
        choice, stop = numpy_decision(view, states.numpy(), logits.numpy())
        np.testing.assert_allclose(choice, values['choice_probability'].detach(), atol=3e-14, rtol=0)
        np.testing.assert_allclose(stop, values['stop_score'].sigmoid().detach(), atol=3e-14, rtol=0)

    def test_no_acceptance_gradients_checkpoint_and_joint_snapshot(self):
        _, config = self.build()
        config['model']['joint_contrast'] = dict(datasets=list('abcde'))
        config['model']['unified_path'] = dict(use_acceptance=False)
        model = build_model_from_config(config, self.geometry)
        outputs = model(self.values, self.fixations, self.lengths, 2)
        model.loss(*outputs[:3], self.fixations, self.lengths, torch.tensor([0, 4, 2]), 2.).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        view = condition_snapshot(model, config, self.geometry, 2)
        for a, b in zip(outputs, view(self.values, self.fixations, self.lengths)):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        self.assertEqual(unified_schema(config), UNIFIED_MEAN_ENTROPY_SCHEMA)
        self.assertNotIn('reward_threshold', model.parameters_summary())
        with TemporaryDirectory() as folder:
            path = Path(folder)/'plain.joblib'
            record = dict(schema_version=unified_schema(config), config=config,
                          state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()})
            joblib.dump(record, path)
            restored, _, _ = load_fitted_model(path)
            for a, b in zip(outputs, restored(self.values, self.fixations, self.lengths, 2)):
                torch.testing.assert_close(a, b, atol=0., rtol=0.)
            record['schema_version'] = UNIFIED_PATH_SCHEMA
            joblib.dump(record, path)
            with self.assertRaises(ValueError):
                load_fitted_model(path)


if __name__=='__main__':
    unittest.main()
