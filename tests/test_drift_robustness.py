import unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
import torch
from src.features import FrozenFeatureExtractor
from src.drift_robustness import *
from threadpoolctl import threadpool_limits

class RobustTests(unittest.TestCase):
    def test_visual(self):
        rng=np.random.default_rng(7); x=rng.random((32,32,3)); a=visual_features(x); b=visual_features(x*.4)
        self.assertEqual(len(a),18); self.assertLess(b[0],a[0]); self.assertGreater(a[10],visual_features(np.ones_like(x)*.4)[10])
    def test_group_split(self):
        f=pd.DataFrame([dict(group_id=str(g),image_id=f'{g}_{i}',role='drift_calibration',label=g%43) for g in range(56) for i in range(30)])
        a,b=group_split(f); c,d=group_split(f.sample(frac=1,random_state=1).assign(label=0)); self.assertEqual(a.image_id.tolist(),c.image_id.tolist()); self.assertFalse(set(a.group_id)&set(b.group_id)); self.assertEqual(len(sample_indices(a,2,7)[0]),144)
    def test_fit_load_and_detect(self):
        with threadpool_limits(limits=2):
            rng=np.random.default_rng(7); a=rng.normal(size=(512,12)); a/=np.linalg.norm(a,axis=1,keepdims=True); v=rng.normal(size=(512,18)); c=a[:300]; w=v[:300]; ix=[rng.choice(300,144,replace=False) for _ in range(12)]
            s,ns=fit_detectors(a,v,c,w,ix,'enc'); m=RobustDetector(json.loads(json.dumps(s))); r=m.detect(c[:144],w[:144]+5,encoder_sha256='enc'); self.assertTrue(r['visual_mmd']['detected']); self.assertEqual(set(r),set(METHODS)); self.assertAlmostEqual(s['hybrid_threshold'],np.quantile(ns['hybrid_mmd'],.95,method='higher'))
            with self.assertRaises(ValueError): m.detect(c[:144],w[:144],encoder_sha256='wrong')
    def test_selection(self):
        a=dict(method='visual_mmd',fpr=.09,tpr=.7,min_condition_tpr=.5,balanced_accuracy=.805); b=dict(a,method='hybrid_mmd',fpr=.2,balanced_accuracy=.9)
        self.assertEqual(recommend([a,b])['selected'],'visual_mmd'); self.assertIsNone(recommend([b])['selected'])
    def test_cache(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.npz'; d=np.ones((2,2),np.float32)/np.sqrt(2); v=np.ones((2,18)); ident={'ids':['a','b']}; save_cache(p,ident,d,v,{'time':1}); a,b,m=load_cache(p,ident); np.testing.assert_array_equal(a,d)
            with self.assertRaises(ValueError): load_cache(p,{'ids':['b','a']})
    def test_real_cpu_extraction(self):
        class Tiny(torch.nn.Module):
            def __init__(self): super().__init__(); self.layer=torch.nn.Linear(3,4)
            def forward_features(self,x): return x.mean((2,3))
            def forward_head(self,x,pre_logits=True): return self.layer(x)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); Image.new('RGB',(12,12),(40,90,130)).save(p/'a.png'); f=pd.DataFrame([dict(path='a.png',image_id='a',group_id='g',role='initial_train',label=0)]); cfg=dict(image_size=8,mean=[.5]*3,std=[.5]*3,interpolation='bicubic'); e=FrozenFeatureExtractor(Tiny(),'cpu','x',4,2)
            a,v,_=extract_both(e,p,f,cfg,CONDITIONS['clean'],7,'a',None); b=e.extract(p,f.assign(label=42),cfg,CONDITIONS['clean'],7,'a'); np.testing.assert_allclose(a,b.features,atol=1e-7); e.verify_unchanged(); self.assertEqual(v.shape,(1,18))
