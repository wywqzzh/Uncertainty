import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd
import torch
from gaussian_decision.config import configuration
from gaussian_decision.data import read_frame, split_manifest, tensorize
from gaussian_decision.training import fit, Sampler
from gaussian_decision.checkpoint import load
from gaussian_decision.metrics import metrics, predict


class PipelineTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([dict(trial_uid=i, node_values=np.arange(14)%6+1,
            fixation_seq=(1,3,7) if i%2 else (2,6), chosen_path=(1,3,7),
            choice_valid=True, session_id=str(i//5)) for i in range(24)])

    def test_data_split_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source=root/'Xixi5_dedup.joblib'
            joblib.dump(self.frame(), source)
            before = source.read_bytes()
            frame = read_frame(source)
            split = split_manifest(frame, source, root/'split.json', 1234)
            self.assertEqual(len(split['train']),16)
            self.assertFalse(set(split['train']) & set(split['validation']))
            self.assertFalse(set(split['train']) & set(split['test']))
            self.assertEqual(before, source.read_bytes())
            batch=tensorize(frame, 'cpu')
            self.assertEqual(batch.values.shape,(24,14))

    def test_sampler_restore(self):
        a=Sampler(7,1234); a.take(128); state=a.state()
        b=Sampler(7,1234); b.restore(state)
        np.testing.assert_array_equal(a.take(128),b.take(128))

    def test_resume_exact(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            joblib.dump(self.frame(), root/'Xixi5_dedup.joblib')
            cfg=configuration('xixi','no_mask','path_mean_sd',data_root=root,epochs=2)
            cfg['validation_interval']=1
            fit(cfg, root/'full', root/'splits', 'cpu')
            first=dict(cfg,epochs=1)
            fit(first,root/'resume',root/'splits','cpu')
            fit(cfg,root/'resume',root/'splits','cpu',resume=True)
            _, a=load(root/'full/last.pt'); _, b=load(root/'resume/last.pt')
            for key in a['state_dict']:
                torch.testing.assert_close(a['state_dict'][key],b['state_dict'][key],rtol=0,atol=0)
            self.assertEqual(a['history'][-1]['validation'],b['history'][-1]['validation'])

    def test_prediction_metrics(self):
        batch=tensorize(self.frame().iloc[:2],'cpu')
        n,t=batch.fixations.shape
        fix=np.full((n,t,14),-100.)
        stop=np.full((n,t+1,2),-100.)
        choice=np.full((n,8),-100.)
        for i in range(n):
            for s in range(int(batch.lengths[i])):
                fix[i,s,int(batch.fixations[i,s])-1]=0.
                stop[i,s,0]=0.
            stop[i,int(batch.lengths[i]),1]=0.
            choice[i,int(batch.choices[i])]=0.
        m=metrics(dict(fixation_log_probs=fix,stop_log_probs=stop,choice_log_probs=choice,
                       posterior_mass_error_max=0.),batch)
        for key in ('fixation_top1','stop_top1','terminal_stop_top1','choice_top1'):
            self.assertEqual(m[key],1.)
        self.assertEqual(np.array(m['stop_confusion']).shape,(2,2))
        self.assertEqual(m['selection_score'],0.)

    def test_no_legacy_imports(self):
        root=Path(__file__).resolve().parents[1]
        for path in list((root/'src').rglob('*.py'))+list((root/'scripts').glob('*.py')):
            tree=ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.Import):
                    names=[alias.name for alias in node.names]
                elif isinstance(node,ast.ImportFrom):
                    names=[node.module or '']
                else:
                    continue
                self.assertFalse(any(n.startswith(('uncertainty','scripts.descriptive','scripts.paper')) for n in names),str(path))
        code=f"import sys;sys.path.insert(0,{str(root/'src')!r});from gaussian_decision.model import GaussianDecision;GaussianDecision('path_mean_sd',1);assert not any(k.startswith('uncertainty') for k in sys.modules)"
        subprocess.run([sys.executable,'-I','-c',code],cwd='/tmp',check=True,capture_output=True)


if __name__ == '__main__':
    unittest.main()
