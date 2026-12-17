import tempfile,unittest,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src import offline_tensor_cache_v1 as cache
from src.evaluation import IndependentSigns
from src.retraining import evaluate

class TensorCacheTests(unittest.TestCase):
    def fixture(self,root,cfg=None):
        for i in range(2):
            pixels=((np.arange(24*32*3).reshape(24,32,3)+i*67)%256).astype('uint8')
            Image.fromarray(pixels).save(root/f'{i}.png')
        frame=pd.DataFrame(dict(role=['official_test']*2,image_id=['fixture0','fixture1'],path=['0.png','1.png'],label=[0,42]))
        cfg=cfg or dict(image_size=16,mean=[.485,.456,.406],std=[.229,.224,.225],interpolation='bicubic')
        return IndependentSigns(root,frame,cfg,seed=2027,event_id='fixture')
    def test_bits_labels_and_predictions_match_original_preprocessing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ds=self.fixture(root)
            saved=cache.prepare_cache(root/'cache',ds,{'fixture':1},(2,3,16,16))
            try:
                for i in range(2):
                    self.assertTrue(torch.equal(saved[i][0],ds[i][0]));self.assertEqual(saved[i][1],ds[i][1])
                modified,_=saved[0];modified.zero_();self.assertTrue(torch.equal(saved[0][0],ds[0][0]))
                torch.manual_seed(7);model=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,43))
                a,ay,ap=evaluate(model,ds,device=torch.device('cpu'),batch_size=2,num_classes=43)
                b,by,bp=evaluate(model,saved,device=torch.device('cpu'),batch_size=2,num_classes=43)
                self.assertTrue(np.array_equal(ay,by));self.assertTrue(np.array_equal(ap,bp))
                for key in ['loss','accuracy','macro_f1','balanced_accuracy','images']:self.assertEqual(a[key],b[key])
                saved.verify()
            finally:saved.close()
    def test_eviction_regenerates_identical_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ds=self.fixture(root);directory=root/'cache'
            saved=cache.prepare_cache(directory,ds,{'fixture':2},(2,3,16,16));checksum=saved.packet['array_sha256'];path=saved.path;saved.close(evict=True)
            self.assertFalse(path.exists())
            regenerated=cache.prepare_cache(directory,ds,{'fixture':2},(2,3,16,16))
            try:self.assertEqual(regenerated.packet['array_sha256'],checksum);regenerated.verify()
            finally:regenerated.close()
    def test_corrupted_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ds=self.fixture(root);directory=root/'cache'
            saved=cache.prepare_cache(directory,ds,{'fixture':3},(2,3,16,16));path=saved.path;saved.close()
            with path.open('r+b') as f:
                f.seek(-1,2);value=f.read(1);f.seek(-1,2);f.write(bytes([value[0]^1]))
            with self.assertRaises(ValueError):cache.prepare_cache(directory,ds,{'fixture':3},(2,3,16,16))
    def test_interruption_does_not_publish_partial_cache(self):
        class Broken:
            def __len__(self):return 2
            def __getitem__(self,i):
                if i:raise RuntimeError('simulated interrupted preprocessing')
                return torch.zeros(3,16,16),0
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(RuntimeError):cache.prepare_cache(root,Broken(),{'fixture':4},(2,3,16,16))
            self.assertFalse(list(root.glob('*.npy')));self.assertFalse(list(root.glob('*.json')))
    def test_authorization_and_full_mixture_guard(self):
        with self.assertRaises(ValueError):cache.authorize({'status':'dev_frozen'})
        case=dict(corruption='blur',severity=2,mix_high_fraction=None)
        protocol=dict(status='frozen',official_test_authorized=True,full_cases=[case]);protocol['approved_protocol_sha256']=cache.fingerprint(protocol)
        cache.authorize(protocol,case)
        with self.assertRaises(ValueError):cache.authorize(protocol,dict(case,mix_high_fraction=.5))
        protocol['official_test_authorized']=False
        with self.assertRaises(ValueError):cache.authorize(protocol,case)
    @unittest.skipUnless(os.environ.get('CLOSED_LOOP_CACHE_GPU_SMOKE')=='1','Only run sequentially after development GPU job exits')
    def test_actual_frozen_deit_fp16_logits_match_on_synthetic_images(self):
        from src import closed_loop_v1 as cl
        project=Path.cwd().resolve();cl.strict_determinism();ctx=cl.runner.context(project)
        model=cl.load_model(ctx['paths']['initial'],ctx['cfg'],torch.device('cuda:0'));model.eval()
        try:
            with tempfile.TemporaryDirectory() as d:
                root=Path(d);ds=self.fixture(root,ctx['cfg']);size=ctx['cfg']['image_size']
                saved=cache.prepare_cache(root/'cache',ds,{'fixture':'actual_gpu_model_synthetic_pixels'},(2,3,size,size))
                try:
                    original=torch.stack([ds[i][0] for i in range(2)]).cuda();cached=torch.stack([saved[i][0] for i in range(2)]).cuda()
                    self.assertTrue(torch.equal(original,cached))
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                        left=model(original);right=model(cached)
                    self.assertTrue(torch.equal(left,right));self.assertTrue(torch.isfinite(left).all())
                finally:saved.close()
        finally:del model;cl.release(torch.device('cuda:0'));cl.runner.protect(ctx)
