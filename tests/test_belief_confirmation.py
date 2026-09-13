"""Confirmation selections must not rewrite the first-round checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.readout import fit


class ConfirmationTests(unittest.TestCase):
    def test_larger_budget_keeps_original_selection_immutable(self):
        with TemporaryDirectory() as directory, patch.object(common,'ROOT',Path(directory)):
            study=dict(seed=1234,dataset='synthetic',output='results',nll_tolerance=.01)
            for i in range(2):
                payload=dict(study=study,fit_seed=1234+i,parameter_count=14,
                             validation=dict(eye_nll_mean=1.,eye_top1=.5+.1*i))
                common.atomic_save(payload,common.result_path(study,'00_baseline','R0','F1',1234+i))
            common.freeze_selection(study,'00_baseline','R0','F1',1)
            path=common.selection_path(study,'00_baseline','R0','F1');original=path.read_bytes()
            best=common.freeze_selection(study,'00_baseline','R0','F1',2,selection_stage='00_confirm')
            self.assertEqual(best['fit_seed'],1235)
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(common.load_selected(study,'00_baseline','R0','F1')['fit_seed'],1234)
            self.assertEqual(common.load_selected(study,'00_confirm','R0','F1')['fit_seed'],1235)

    def test_readout_confirmation_reuses_raw_fits_without_copying_them(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(common,'ROOT',root), patch.object(fit,'ROOT',root):
                study=dict(seed=1234,dataset='synthetic',output='results',nll_tolerance=.01)
                for i in range(2):
                    payload=dict(study=study,fit_seed=1234+i,parameter_count=18,
                        validation=dict(eye_nll_mean=1.,eye_top1=.5+.1*i))
                    common.atomic_save(payload,common.result_path(study,'01_readout','R1-reg-0','F1',1234+i))
                fit.freeze(study,'R1','F1',1,[0.])
                before=common.selection_path(study,'01_readout','R1','F1').read_bytes()
                fit.freeze(study,'R1','F1',2,[0.],selection_stage='01_confirm')
                self.assertEqual(before,common.selection_path(study,'01_readout','R1','F1').read_bytes())
                self.assertEqual(common.load_selected(study,'01_confirm','R1','F1')['fit_seed'],1235)
                self.assertEqual(len(list(root.glob('**/data/*/*.joblib'))),2)


if __name__=='__main__':
    unittest.main()
