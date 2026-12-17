import unittest, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src.features import sample_groups, FrozenFeatureExtractor, save_batch, load_batch, MonitoringImages
from src.drift_detection import MMDDetector, bandwidth, kernel, distances

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.layer=torch.nn.Linear(3,4)
    def forward_features(self,x): return self.layer(x.mean((2,3)))
    def forward_head(self,x,pre_logits=False):
        if not pre_logits: raise AssertionError('Need pre-logits')
        return x

class DriftTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(3).normal(size=(12,4)); self.s=bandwidth(self.x)
    def test_identity_shift_and_symmetry(self):
        a=MMDDetector(self.x,self.s,'a',12); y=self.x+5
        b=MMDDetector(y,self.s,'a',12)
        self.assertLess(a.score(self.x),1e-12); self.assertGreater(a.score(y),.5); self.assertAlmostEqual(a.score(y),b.score(self.x),places=12)
        np.testing.assert_allclose(np.diag(kernel(self.x,self.x,self.s)),1,atol=1e-12)
        np.testing.assert_allclose(a.score(self.x[::-1]),0,atol=1e-12)
    def test_invalid(self):
        for x in [np.ones((5,4)),np.empty((0,4)),np.full((2,4),np.nan)]:
            with self.assertRaises(ValueError): bandwidth(x)
        a=MMDDetector(self.x,self.s,'a',12,0.)
        for x in [np.ones((11,4)),np.ones((12,3)),np.full((12,4),np.inf),np.ones((2001,4))]:
            with self.assertRaises(ValueError): a.score(x)
        with self.assertRaises(ValueError): MMDDetector(self.x,0,'a',12)
        with self.assertRaises(ValueError): a.detect(self.x,encoder_sha256='b')
    def test_tie_and_calibration(self):
        a=MMDDetector(self.x,self.s,'a',12); pool=np.vstack([self.x,self.x+2]); ids=[np.arange(12),np.arange(12,24)]
        scores=a.fit_clean(pool,ids); self.assertAlmostEqual(scores[1],a.score(pool[12:]),places=12)
        a.threshold=a.score(pool[12:]); self.assertFalse(a.detect(pool[12:],encoder_sha256='a')['detected'])
        with self.assertRaises(ValueError): a.fit_clean(pool,ids)
    def test_sampling(self):
        f=pd.DataFrame([dict(image_id=f'{g}_{i}',group_id=str(g),label=i) for g in range(5) for i in range(4)])
        a=sample_groups(f,3,2,7); b=sample_groups(f.iloc[::-1].assign(label=99),3,2,7)
        self.assertEqual(a.image_id.tolist(),b.image_id.tolist()); self.assertEqual(a.groupby('group_id').size().tolist(),[2,2,2])
    def test_frozen_extraction_and_serialization(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t).resolve(); f=pd.DataFrame([dict(path='a.png',image_id='i',group_id='g',role='initial_train',label=0)])
            Image.new('RGB',(10,10),(45,80,110)).save(p/'a.png'); cfg=dict(image_size=8,mean=[.5]*3,std=[.5]*3,interpolation='bicubic'); c=dict(corruption='clean',severity=0,mix_high_fraction=None)
            m=Tiny(); enc=FrozenFeatureExtractor(m,'cpu','x',4,2); a=enc.extract(p,f,cfg,c,7,'a')
            other=Tiny(); other.load_state_dict(m.state_dict()); opt=torch.optim.SGD(other.parameters(),lr=.1); opt.zero_grad(); other.layer.weight.sum().backward(); opt.step()
            b=enc.extract(p,f.assign(label=42),cfg,c,7,'a'); enc.verify_unchanged(); np.testing.assert_array_equal(a.features,b.features)
            with self.assertRaises(ValueError): MonitoringImages(p,f.assign(role='official_test'),cfg,c,7,'a')
            save_batch(p/'ref.npz',a,{'key':1}); z=load_batch(p/'ref.npz',{'key':1}); np.testing.assert_array_equal(a.features,z.features)
            d=MMDDetector(z.features,1.,'x',1,.1); e=MMDDetector.load(d.state(p/'ref.npz'),p/'ref.npz',encoder_sha256='x'); self.assertEqual(d.score(z.features),e.score(z.features))
            with self.assertRaises(ValueError): load_batch(p/'ref.npz',{'key':2})
    def test_block_distance(self):
        a=np.random.default_rng(10).normal(size=(140,3)); b=a[:17]; np.testing.assert_allclose(distances(a,b),((a[:,None,:]-b[None,:,:])**2).sum(2),atol=1e-12)
