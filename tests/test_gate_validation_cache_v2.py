import tempfile,unittest
from pathlib import Path
import pandas as pd
import torch
from src.gate_validation_cache_v2 import ExactGateCache

class ExactGateCacheTests(unittest.TestCase):
    def context(self,root):
        return dict(root=root,cfg={'model':'fixture'},hashes={'manifest':'fixture'},versions={'fixture':1},protocol={'modules':{}},gate=pd.DataFrame(dict(image_id=['a','b'],path=['a.png','b.png'],label=[0,1],group_id=['a','b'],role=['gate_val']*2)))
    def test_same_inputs_reuse_exact_values_and_changed_weights_miss(self):
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def original(m,ctx,device):
                calls.append(1);return ({'accuracy':.5,'validation_seconds':len(calls)},{'accuracy':.5},[{'accuracy':.5}])
            cache=ExactGateCache(original,[{'corruption':'clean'}]);ctx=self.context(Path(d));m=torch.nn.Linear(2,2);m.fused_attn=True
            a=cache(m,ctx,torch.device('cpu'));b=cache(m,ctx,torch.device('cpu'));c=cache(m,ctx,torch.device('cpu'))
            self.assertEqual(a,b);self.assertEqual(b,c);self.assertEqual(len(calls),2) # first reuse independently checked
            with torch.no_grad():m.weight.add_(1)
            cache(m,ctx,torch.device('cpu'));self.assertEqual(len(calls),3)
    def test_inexact_reuse_stops_instead_of_accepting_changed_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def original(m,ctx,device):
                calls.append(1);return ({'accuracy':len(calls)/4},{'accuracy':.5},[])
            cache=ExactGateCache(original,[]);ctx=self.context(Path(d));m=torch.nn.Linear(2,2)
            cache(m,ctx,torch.device('cpu'))
            with self.assertRaises(ValueError):cache(m,ctx,torch.device('cpu'))
    def test_other_data_role_cannot_reuse_gate_cache(self):
        with tempfile.TemporaryDirectory() as d:
            def original(m,ctx,device):return ({},{},[])
            cache=ExactGateCache(original,[]);ctx=self.context(Path(d));ctx['gate']['role']='official_test'
            with self.assertRaises(ValueError):cache(torch.nn.Linear(2,2),ctx,torch.device('cpu'))
