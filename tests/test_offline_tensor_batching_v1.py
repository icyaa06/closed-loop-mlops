import unittest,tempfile
from pathlib import Path
import numpy as np,torch
from src import offline_tensor_cache_v1 as cache
from src import offline_tensor_batching_v1 as fast
from src import retraining

class BatchTests(unittest.TestCase):
    def test_all_bits_labels_and_last_batch_match_original_loader(self):
        class Fixture:
            def __len__(self):return 5
            def __getitem__(self,i):return torch.arange(3*8*8,dtype=torch.float32).reshape(3,8,8)/255+i,int(i)
        with tempfile.TemporaryDirectory() as d:
            saved=cache.prepare_cache(Path(d),Fixture(),{'fixture':1},(5,3,8,8))
            try:
                left=list(retraining.loader(saved,2,0,False,torch.device('cpu')));right=list(fast.batches(saved,2,0,False,torch.device('cpu')))
                self.assertEqual([len(x[1]) for x in right],[2,2,1])
                for a,b in zip(left,right):
                    self.assertTrue(torch.equal(a[0],b[0]));self.assertTrue(torch.equal(a[1],b[1]));self.assertEqual(a[0].stride(),b[0].stride())
                right[0][0].zero_();self.assertTrue(torch.equal(saved[0][0],Fixture()[0][0]))
                torch.manual_seed(7);model=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,43))
                a,ay,ap=retraining.evaluate(model,saved,device=torch.device('cpu'),batch_size=2,num_classes=43)
                b,by,bp=fast.evaluate(model,saved,device=torch.device('cpu'),batch_size=2,num_classes=43)
                self.assertEqual({k:v for k,v in a.items() if k!='validation_seconds'},{k:v for k,v in b.items() if k!='validation_seconds'})
                self.assertTrue(np.array_equal(ay,by));self.assertTrue(np.array_equal(ap,bp))
                self.assertIs(retraining.evaluate.__wrapped__.__globals__['loader'],retraining.loader)
                self.assertIs(cache.evaluate_cached.__globals__['evaluate'],retraining.evaluate)
            finally:saved.close()
    def test_official_guard_is_preserved(self):
        with self.assertRaises(ValueError):
            fast.evaluate_cached(Path('.'),{'status':'dev_frozen'},{},{},dict(corruption='clean',severity=0,mix_high_fraction=None),2027,'fixture','pixels',None,None)
