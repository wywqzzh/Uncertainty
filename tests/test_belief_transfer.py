"""Transfer protocols keep study-local fits separate from direct parameter replay."""

from copy import deepcopy
from contextlib import redirect_stdout
from concurrent.futures import Future
from dataclasses import asdict
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import joblib
import yaml
from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.transfer import fit, evaluate
from uncertainty.categorical import decode_parameters, parse_fit_config, parse_model_config
from uncertainty.categorical import generative as cg
from uncertainty.task import make_geometry


class TransferTests(unittest.TestCase):
    def test_prespecified_studies_are_chronological_and_exclude_tail(self):
        source=common.load_study()
        for name in ('transfer_xixi.yaml','transfer_yaya.yaml'):
            study=common.load_study(common.STUDY.parent/name)
            self.assertEqual(len(study['folds']),3)
            self.assertIn('05_transfer',study['output'])
            self.assertEqual((study['seed'],study['initial_total']),(source['seed'],source['initial_total']))
            self.assertEqual(study['base_config'],source['base_config'])
            if name=='transfer_xixi.yaml':self.assertEqual(study['folds'],source['folds'])
            for fold,split in study['folds'].items():
                self.assertFalse(set(split['development'])&set(study['excluded_test_sessions']))
                self.assertLess(max(source['folds'][fold]['train']+source['folds'][fold]['validation']),min(split['development']))

    def test_pooled_anchor_tasks_keep_seeds_paired_and_resume_exactly(self):
        original=common.load_study()
        config=yaml.safe_load((common.ROOT/original['base_config']).read_text())
        with TemporaryDirectory() as directory:
            root=Path(directory);(root/'baseline.yaml').write_text(yaml.safe_dump(config))
            studies=[]
            for dataset in ('a','b'):
                study=dict(original,dataset=dataset,output=f'results/{dataset}',base_config='baseline.yaml')
                path=root/f'{dataset}.yaml';path.write_text(yaml.safe_dump(study));studies.append(path)
            with patch.object(common,'ROOT',root),patch.object(fit,'ROOT',root),patch.object(common,'load_data',side_effect=AssertionError('No data read')):
                tasks=fit.build_tasks(studies,'anchor',2,[],[])
                self.assertEqual(len(tasks),12)
                self.assertEqual([t[2] for t in tasks],sorted(t[2] for t in tasks))
                for study_path in studies:
                    dataset=common.load_study(study_path)['dataset']
                    seeds=[t[1][3] for t in tasks if t[1][0]['dataset']==dataset]
                    self.assertEqual(sorted(seeds),[1234]*3+[1235]*3)
                for index in (0,1):
                    starts=[t[1][5] for t in tasks if t[2]==index]
                    for initial in starts[1:]:
                        np.testing.assert_array_equal(initial,starts[0])
                _,task,_=tasks[0]
                study,fold,phase,seed,current,initial,_=task
                path=common.result_path(study,'00_baseline',phase,fold,seed)
                payload=dict(study=study,config=current,initial_values=initial,model=phase,fold=fold,fit_seed=seed)
                common.atomic_save(payload,path)
                self.assertEqual(len(fit.build_tasks(studies,'anchor',2,[],[])),11)
                payload['initial_values']=initial+1
                common.atomic_save(payload,path)
                with self.assertRaisesRegex(ValueError,'Resume mismatch'):
                    fit.build_tasks(studies,'anchor',2,[],[])

    def test_dispatch_uses_existing_fitters(self):
        with patch.object(fit.readout,'fit_one',return_value='network') as network,patch.object(fit.baseline,'fit_one',return_value='baseline') as baseline:
            self.assertEqual(fit.run_one(('readout',('a',),0)),'network')
            self.assertEqual(fit.run_one(('baseline',('b',),0)),'baseline')
            network.assert_called_once_with(('a',));baseline.assert_called_once_with(('b',))

    def test_missing_selection_blocks_all_development_reads(self):
        study=common.load_study()
        with patch.object(evaluate.common,'load_study',return_value=study),patch.object(evaluate.common,'load_selected',side_effect=FileNotFoundError),patch.object(evaluate,'evaluate_checkpoint') as score:
            with self.assertRaises(FileNotFoundError):
                evaluate.main(['--studies','synthetic.yaml'])
            score.assert_not_called()

    def test_parameter_replay_uses_source_weights_on_target_data(self):
        study=dict(dataset='target');source=dict(model='R5',config={'frozen':True},anchor_params={'q_near':.8},weights={'source':1})
        state={'target':'state'}
        with patch.object(evaluate,'states',return_value=state) as prepare,patch.object(evaluate,'predict',return_value=np.zeros((2,14))) as predict,patch.object(evaluate,'metrics',return_value={'eye_top1':.5}):
            self.assertEqual(evaluate.evaluate_checkpoint(study,'F1',source),{'eye_top1':.5})
            self.assertEqual(prepare.call_args.args[0],study)
            predict.assert_called_once_with(source,state)


class TransferAuditTests(unittest.TestCase):
    def setUp(self):
        self.config=yaml.safe_load((common.ROOT/'scripts/descriptive/sequence/configs/baseline.yaml').read_text())
        original=common.load_study()
        temporary=TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        (self.root/'baseline.yaml').write_text(yaml.safe_dump(self.config))
        for module in (common,fit,evaluate,fit.readout,fit.baseline):
            mocked=patch.object(module,'ROOT',self.root)
            mocked.start();self.addCleanup(mocked.stop)
        self.paths=[];self.studies=[]
        for dataset in ('source','target-a','target-b'):
            study=dict(original,dataset=dataset,output=f'results/{dataset}',base_config='baseline.yaml')
            path=self.root/f'{dataset}.yaml'
            path.write_text(yaml.safe_dump(study))
            self.paths.append(path);self.studies.append(study)
        self.model=parse_model_config(self.config['model'])
        fitting=parse_fit_config(self.config['fit'],self.model)
        values=np.array([dict(q_near=.78,a_far=.16,gamma=1.3).get(p.name,.1) for p in fitting.free_parameters])
        self.params=asdict(decode_parameters(values,self.model,fitting))
        self.geometry=make_geometry(1.)
        self.data=cg.CategoricalData(value_indices=np.tile(np.arange(14)%6,(2,1)),
            fixations=np.array([[1,3,1],[2,5,-1]]),lengths=np.array([3,2]),trial_ids=np.array([13,27]))
        self.score=dict(eye_top1=.4,eye_top2=.6,eye_nll_mean=1.,prediction_count=5,
            trial_ids=self.data.trial_ids,sessions=np.array(['synthetic-a','synthetic-b']),
            trial_prediction_count=self.data.lengths)

    def freeze(self,study,kind,fold,stage='00_baseline',**changes):
        result=dict(study=study,model=kind,fold=fold,fit_seed=study['seed'],config=deepcopy(self.config),
            params=deepcopy(self.params),anchor_params=deepcopy(self.params),
            validation=deepcopy(self.score),train=deepcopy(self.score),parameter_count=17,
            marker=(study['dataset'],fold,kind))
        result.update(changes)
        path=common.result_path(study,stage,kind,fold,study['seed'])
        common.atomic_save(result,path)
        common.freeze_selection(study,stage,kind,fold,1)
        return result

    def freeze_targets(self,kinds=('anchor','R0')):
        for study in self.studies[1:]:
            for fold in study['folds']:
                for kind in kinds:self.freeze(study,kind,fold)

    def freeze_evaluations(self):
        for i,study in enumerate(self.studies):
            for fold in study['folds']:
                for kind in ('R0','R4','R5'):
                    stage=('00_baseline' if kind=='R0' else '01_readout')+('_confirm' if i==0 else '')
                    self.freeze(study,kind,fold,stage)

    def eval_args(self):
        return ['--source-study',str(self.paths[0]),'--studies',*[str(p) for p in self.paths[1:]]]

    def av_data(self,study,fold,subset,config,**kwargs):
        self.assertIn(subset,('train','validation'),'D must never be read by fitting')
        return self.data,self.geometry,self.model,SimpleNamespace(session_id=np.array(study['folds'][fold][subset][:1]*2))

    @staticmethod
    def no_optimize(objective,initial,**kwargs):
        value,_=objective(initial)
        return SimpleNamespace(x=initial.copy(),fun=value,success=True,message='synthetic no optimization',nit=0,nfev=1)

    def test_r0_pool_uses_target_local_anchor_and_paired_policy_lhs(self):
        # Different target observation parameters do not alter shared policy draws.
        for index,study in enumerate(self.studies[1:]):
            for fold in study['folds']:
                self.freeze(study,'anchor',fold,params=dict(self.params,q_near=.78+.02*index))
        with patch.object(common,'load_data',side_effect=AssertionError('task creation must not read data')):
            tasks=fit.build_tasks(self.paths[1:],'R0',2,[],[])
        self.assertEqual(len(tasks),12)
        for index in (0,1):
            same=[t[1][5] for t in tasks if t[2]==index]
            for initial in same[1:]:np.testing.assert_array_equal(initial,same[0])
        for _,payload,_ in tasks:
            anchor,_=fit.load_checkpoint(payload[0],'00_baseline','anchor',payload[1])
            for name in ('q_near','a_far','gamma'):
                self.assertEqual(payload[4]['fit']['parameters'][name],{'fixed':anchor['params'][name]})

    def test_single_global_pool_submits_both_targets_before_selection(self):
        submitted=[]
        def submit(function,task):
            self.assertIs(function,fit.run_one)
            submitted.append(task)
            future=Future();future.set_result({'synthetic':task[1][0]['dataset']})
            return future
        def select(*args,**kwargs):
            self.assertEqual(len(submitted),12)
        read_text=Path.read_text
        def read(path,*args,**kwargs):
            return 'MemAvailable: 1000000000 kB\n' if str(path)=='/proc/meminfo' else read_text(path,*args,**kwargs)
        with patch.object(fit,'ProcessPoolExecutor') as pool, patch.object(fit.os,'sched_getaffinity',return_value=set(range(4))), patch.object(Path,'read_text',read), patch.object(common,'freeze_selection',side_effect=select) as freeze, patch.object(common,'load_data',side_effect=AssertionError('No data read')), redirect_stdout(io.StringIO()):
            pool.return_value.__enter__.return_value.submit.side_effect=submit
            self.assertEqual(fit.main(['--studies',*[str(p) for p in self.paths[1:]],'--phase','anchor',
                                       '--count','2','--max-workers','3','--select']),0)
        pool.assert_called_once()
        self.assertEqual(pool.call_args.kwargs['max_workers'],3)
        self.assertEqual(pool.call_args.kwargs['mp_context'].get_start_method(),'spawn')
        self.assertEqual({task[1][0]['dataset'] for task in submitted},{'target-a','target-b'})
        self.assertEqual(freeze.call_count,6)

    def test_r4_nested_start_and_lhs_delegate_without_d_reads(self):
        self.freeze_targets()
        tasks=fit.build_tasks(self.paths[1:],'readout',2,['R4'],[0.,.001])
        starts={}
        with patch.object(common,'load_data',side_effect=self.av_data) as load, patch.object(fit.readout,'minimize',side_effect=self.no_optimize), patch.object(common,'code_commit',return_value='synthetic'):
            for task in tasks:
                if task[1][1]!='F1':continue
                fit.run_one(task)
                _,payload,index=task
                study=common.load_study(payload[0]);reg=payload[3]
                saved=joblib.load(common.result_path(study,'01_readout',fit.readout.variant_name('R4',reg),'F1',study['seed']+index))
                starts[study['dataset'],reg,index]=saved['initial_values']
                self.assertNotIn('development',saved)
                if index==0:
                    state=fit.readout.states(study,'F1','train',dict(config=self.config,params=self.params))
                    logits=evaluate.predict(saved,state)
                    actual=np.exp(logits-np.logaddexp.reduce(logits,axis=1)[:,None])
                    baseline=cg.run_model(self.data,self.geometry,self.model,cg.CategoricalParams(**self.params))
                    np.testing.assert_allclose(actual,baseline.fixation_probabilities[state['active']],rtol=0,atol=1e-12)
            self.assertTrue(all(call.args[2] in ('train','validation') for call in load.call_args_list))
        for index in (0,1):
            for dataset in ('target-a','target-b'):
                for reg in (0.,.001):
                    np.testing.assert_array_equal(starts[dataset,reg,index],starts['target-a',0.,index])
        self.assertFalse(np.array_equal(starts['target-a',0.,0],starts['target-a',0.,1]))

    def test_r5_pool_preserves_seed_regularization_and_cpu_without_fitting(self):
        self.freeze_targets(('anchor',))
        tasks=fit.build_tasks(self.paths[1:],'readout',2,['R5'],[0.,.001])
        self.assertEqual(len(tasks),24)
        self.assertEqual([task[2] for task in tasks],[0]*12+[1]*12)
        for family,payload,index in tasks:
            self.assertEqual(family,'readout')
            self.assertEqual(payload[2],'R5')
            self.assertEqual(payload[4:],(index,False,'cpu'))

    def test_missing_late_target_r0_blocks_whole_readout_launch(self):
        self.freeze_targets()
        common.selection_path(self.studies[2],'00_baseline','R0','F3').unlink()
        with patch.object(fit,'run_one') as run, patch.object(common,'load_data') as data, redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                fit.main(['--studies',*[str(p) for p in self.paths[1:]],'--phase','readout','--models','R4','--max-workers','1'])
            run.assert_not_called();data.assert_not_called()

    def test_resume_wrong_fold_model_seed_and_anchor_params_are_rejected(self):
        self.freeze_targets()
        study=self.studies[1]
        anchor,selection=fit.load_checkpoint(study,'00_baseline','anchor','F1')
        original=dict(study=study,model='R4',fold='F1',fit_seed=1234,regularization=0.,
            anchor_selection=selection,anchor_params=anchor['params'],config=anchor['config'],device='cpu',objective_mean=1.)
        path=common.result_path(study,'01_readout','R4-reg-0','F1',1234)
        common.atomic_save(original,path)
        self.assertEqual(len(fit.build_tasks(self.paths[1:],'readout',1,['R4'],[0.])),5)
        for field,value in (('model','R5'),('fold','F3'),('fit_seed',1235),('anchor_params',dict(self.params,gamma=2.)),('objective_mean',np.nan)):
            row=dict(original,**{field:value});common.atomic_save(row,path)
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'Resume mismatch'):
                fit.build_tasks(self.paths[1:],'readout',1,['R4'],[0.])

    def test_duplicate_pool_entries_colliding_regs_and_unpaired_seed_budget_rejected(self):
        with self.assertRaisesRegex(ValueError,'distinct'):
            fit.build_tasks([self.paths[1],self.paths[1]],'anchor',1,[],[])
        for regs in ([0.,0.],[-.1],[np.nan],[np.inf],[.0010000001,.0010000002]):
            with self.subTest(regs=regs),self.assertRaisesRegex(ValueError,'unique output'):
                fit.build_tasks(self.paths[1:],'readout',1,['R4'],regs)
        changed=dict(self.studies[2],seed=1235)
        self.paths[2].write_text(yaml.safe_dump(changed))
        with self.assertRaisesRegex(ValueError,'same seed'):
            fit.build_tasks(self.paths[1:],'anchor',1,[],[])

    def test_last_missing_selection_blocks_all_source_target_d_scores(self):
        self.freeze_evaluations()
        common.selection_path(self.studies[2],'01_readout','R5','F3').unlink()
        with patch.object(evaluate,'evaluate_checkpoint') as score:
            with self.assertRaises(FileNotFoundError):evaluate.main(self.eval_args())
            score.assert_not_called()

    def test_hash_valid_wrong_source_fold_rejected_before_d(self):
        self.freeze_evaluations()
        source=self.studies[0]
        wrong=joblib.load(common.selection_path(source,'00_baseline_confirm','R0','F3'))
        common.atomic_save(wrong,common.selection_path(source,'00_baseline_confirm','R0','F1'))
        with patch.object(evaluate,'evaluate_checkpoint') as score:
            with self.assertRaisesRegex(ValueError,'identity'):evaluate.main(self.eval_args())
            score.assert_not_called()

    def test_fold_aligned_source_and_refit_scoring_resume_without_d(self):
        self.freeze_evaluations()
        calls=[]
        def score(study,fold,result):
            self.assertEqual(result['fold'],fold)
            self.assertIn(result['study']['dataset'],('source',study['dataset']))
            calls.append((study['dataset'],fold,result['marker']))
            return deepcopy(self.score)
        from scripts.descriptive.belief_prediction import compare
        import matplotlib.pyplot as plt
        with patch.object(evaluate,'evaluate_checkpoint',side_effect=score),patch.object(compare,'save',side_effect=lambda fig,path:plt.close(fig)),redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main(self.eval_args()),0)
        self.assertEqual(len(calls),36)
        records=list(self.root.glob('results/target-*/comparison/*/*/evaluation.joblib'))
        self.assertEqual(len(records),18)
        for path in records:
            record=joblib.load(path)
            self.assertEqual(record['source_study'],self.studies[0])
            self.assertEqual(record['selections']['parameter_transfer']['study'],self.studies[0])
            self.assertEqual(record['selections']['refit']['study'],record['study'])
        with patch.object(evaluate,'evaluate_checkpoint',side_effect=AssertionError('cached results must not reopen D')),patch.object(compare,'save',side_effect=lambda fig,path:plt.close(fig)),redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main(self.eval_args()),0)

    def test_late_stale_evaluation_blocks_new_d_scoring(self):
        self.freeze_evaluations()
        study=self.studies[2]
        selections={mode:joblib.load(common.selection_path(config,stage,'R5','F3')) for mode,config,stage in
                    [('refit',study,'01_readout'),('parameter_transfer',self.studies[0],'01_readout_confirm')]}
        path=self.root/study['output']/'comparison/R5/F3/evaluation.joblib'
        common.atomic_save(dict(study=study,source_study=self.studies[0],model='R5',fold='F1',selections=selections),path)
        with patch.object(evaluate,'evaluate_checkpoint') as score:
            with self.assertRaisesRegex(ValueError,'Frozen transfer evaluation mismatch'):evaluate.main(self.eval_args())
            score.assert_not_called()

    def test_confirmation_outputs_do_not_replace_initial_evaluations(self):
        self.freeze_evaluations()
        from scripts.descriptive.belief_prediction import compare
        import matplotlib.pyplot as plt
        images=[]
        with patch.object(evaluate,'evaluate_checkpoint',return_value=deepcopy(self.score)),patch.object(compare,'save',side_effect=lambda fig,path:(images.append(path),plt.close(fig))),redirect_stdout(io.StringIO()):
            evaluate.main(self.eval_args())
            original={p:p.read_bytes() for p in self.root.glob('results/target-*/comparison/*/*/evaluation.joblib')}
            evaluate.main([*self.eval_args(),'--comparison-stage','comparison_confirm'])
        self.assertEqual(len(original),18)
        self.assertTrue(all(p.read_bytes()==content for p,content in original.items()))
        self.assertEqual(len(list(self.root.glob('results/target-*/comparison_confirm/*/*/evaluation.joblib'))),18)
        self.assertIn('comparison_confirm',images[-1].parts)

    def test_unpaired_target_trials_are_rejected_before_saving_comparison(self):
        self.freeze_evaluations()
        def score(study,fold,result):
            metric=deepcopy(self.score)
            if result['study']['dataset']=='source':metric['trial_ids']=metric['trial_ids'][::-1]
            return metric
        with patch.object(evaluate,'evaluate_checkpoint',side_effect=score),self.assertRaisesRegex(ValueError,'identical ordered'):
            evaluate.main(self.eval_args())
        self.assertFalse(list(self.root.glob('results/target-*/comparison/*/*/evaluation.joblib')))


if __name__=='__main__':
    unittest.main()
