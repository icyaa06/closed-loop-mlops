import tempfile,unittest,json,shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd,torch
from PIL import Image
from src import evaluation_execution_v1 as cache
from src import controlled_pilot as original

class EvaluationExecutionTests(unittest.TestCase):
    def fixture(self,root):
        (root/'src').mkdir()
        for name in ['evaluation_execution_v1.py','offline_tensor_cache_v1.py','controlled_pilot.py','corruptions.py','retraining.py']:
            shutil.copy2(Path(cache.__file__).parent/name,root/'src'/name)
        for i in range(4):Image.fromarray(((np.arange(24*32*3).reshape(24,32,3)+i*41)%256).astype('uint8')).save(root/f'{i}.png')
        frame=pd.DataFrame(dict(image_id=list('abcd'),path=[f'{i}.png' for i in range(4)],label=[0,1,1,0],group_id=list('abcd'),role=['initial_val']*4))
        cfg=dict(image_size=16,mean=[.485,.456,.406],std=[.229,.224,.225],interpolation='bicubic',batch_size=2,num_classes=43)
        torch.manual_seed(7);model=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,43))
        return frame,cfg,model
    def test_all_corruptions_and_mixtures_match_full_original(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frame,cfg,model=self.fixture(root);engine=cache.Execution()
            cases=[original.CLEAN]+[dict(corruption=k,severity=2,mix_high_fraction=None) for k in ['blur','brightness','gaussian_noise','fog','frost','contrast','pixelation']]+[dict(corruption='blur',severity=2,mix_high_fraction=.5)]
            for c in cases:
                with self.subTest(case=c):
                    expected=cache.ORIGINAL(model,root,frame,cfg,'initial_val',7,'fixture',c,torch.device('cpu'))
                    observed=engine(model,root,frame,cfg,'initial_val',7,'fixture',c,torch.device('cpu'))
                    cache.same(expected,observed)
    def test_clean_reuses_across_run_seeds_but_weights_and_noise_seed_do_not(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frame,cfg,model=self.fixture(root);engine=cache.Execution();device=torch.device('cpu')
            engine(model,root,frame,cfg,'initial_val',7,'one',original.CLEAN,device)
            with patch.object(cache,'evaluate',side_effect=AssertionError('Must reuse exact clean predictions')):
                engine(model,root,frame,cfg,'initial_val',27,'two',original.CLEAN,device)
            with torch.no_grad():model[-1].weight.add_(.01)
            engine(model,root,frame,cfg,'initial_val',7,'one',original.CLEAN,device)
            noise=dict(corruption='gaussian_noise',severity=2,mix_high_fraction=None)
            engine(model,root,frame,cfg,'initial_val',7,'one',noise,device)
            engine(model,root,frame,cfg,'initial_val',17,'one',noise,device)
            self.assertEqual(len(list((root/'results/metrics/development_prediction_cache_v1').glob('*.json'))),4)
    def test_corrupted_predictions_or_proof_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frame,cfg,model=self.fixture(root);engine=cache.Execution();device=torch.device('cpu')
            engine(model,root,frame,cfg,'initial_val',7,'one',original.CLEAN,device)
            packet_path=next((root/'results/metrics/development_prediction_cache_v1').glob('*.json'));packet=json.loads(packet_path.read_text());packet['prediction'][0]=42;packet_path.write_text(json.dumps(packet))
            with self.assertRaises(ValueError):engine(model,root,frame,cfg,'initial_val',7,'one',original.CLEAN,device)
    def test_mismatch_proof_and_forbidden_role_stop(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frame,cfg,model=self.fixture(root);engine=cache.Execution();device=torch.device('cpu')
            with patch.object(cache,'ORIGINAL',return_value=({'loss':999},np.array([0]),np.array([0]))):
                with self.assertRaises(ValueError):engine(model,root,frame,cfg,'initial_val',7,'one',original.CLEAN,device)
            self.assertFalse(list((root/'results/metrics/development_prediction_cache_v1').glob('*.json')))
            with self.assertRaises(ValueError):engine(model,root,frame.assign(role='official_test'),cfg,'official_test',7,'one',original.CLEAN,device)
    def test_final_freeze_protects_execution_evidence_and_rejects_corruption(self):
        from src import final_evaluation_v2 as final
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frame,cfg,model=self.fixture(root);engine=cache.Execution();protocol={'fixture_protocol':1};engine.current=protocol
            engine(model,root,frame,cfg,'initial_val',7,'one',original.CLEAN,torch.device('cpu'))
            folder=root/'results/metrics/closed_loop_v1'/cache.fingerprint(protocol)[:24];protected={};modules=set()
            final.protect_execution(root,folder,protocol,protected,modules)
            self.assertIn('evaluation_execution_v1.py',modules);self.assertGreaterEqual(len(protected),5)
            inputs=next((root/'results/metrics/development_fp32_inputs_v1').glob('*.json'));packet=json.loads(inputs.read_text());packet['labels'][0]=42;inputs.write_text(json.dumps(packet))
            with self.assertRaises(AssertionError):final.protect_execution(root,folder,protocol,{},set())
