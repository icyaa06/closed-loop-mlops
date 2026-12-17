import unittest
import numpy as np
import pandas as pd
from PIL import Image
from src.corruptions import apply_corruption,KINDS,TRAIN_KINDS,UNSEEN_KINDS
from src.drift_scenarios import make_schedule,partition_stream,SCENARIOS

class VisualDriftTests(unittest.TestCase):
    def setUp(self):
        self.im=Image.fromarray(np.random.default_rng(3).integers(0,256,(31,47,3),dtype=np.uint8),'RGB')
        self.frame=pd.DataFrame([dict(role='adaptation_stream',group_id=f'g{i}',image_id=f'{i}/{j}',label=i%7,path=f'{i}/{j}.ppm') for i in range(29) for j in range(3)])
    def test_identity_and_input_preserved(self):
        raw=self.im.tobytes()
        for kind in KINDS:
            out=apply_corruption(self.im,kind,0,7); self.assertEqual(raw,out.tobytes()); self.assertIsNot(out,self.im)
        self.assertEqual(raw,self.im.tobytes())
    def test_all_levels_and_reproducibility(self):
        raw=self.im.tobytes()
        for kind in KINDS[1:]:
            for level in range(1,6):
                a=apply_corruption(self.im,kind,level,7); b=apply_corruption(self.im,kind,level,7)
                self.assertEqual((a.mode,a.size),('RGB',self.im.size)); self.assertEqual(a.tobytes(),b.tobytes())
                self.assertNotEqual(raw,a.tobytes()); self.assertEqual(raw,self.im.tobytes())
    def test_stochastic_seed(self):
        for k in ('gaussian_noise','fog','frost'):
            self.assertNotEqual(apply_corruption(self.im,k,3,7).tobytes(),apply_corruption(self.im,k,3,17).tobytes())
    def test_invalid_inputs(self):
        for k,s,seed in [('unknown',0,7),('blur',6,7),('blur',1.5,7),('blur',True,7),('clean',1,7),('blur',1,-1)]:
            with self.assertRaises(ValueError): apply_corruption(self.im,k,s,seed)
        with self.assertRaises(ValueError): apply_corruption(self.im.convert('L'),'blur',1,7)
    def test_tiny_images(self):
        for k in KINDS[1:]: self.assertEqual(apply_corruption(Image.new('RGB',(1,2)),k,5,7).size,(1,2))
    def test_schedule(self):
        ids=None
        for scenario in SCENARIOS:
            s=make_schedule(scenario,12,7); self.assertEqual(s,make_schedule(scenario,12,27))
            self.assertEqual(len(s),12); self.assertTrue(all(r['scheduled_attempt'] for r in s))
            self.assertTrue(all(r['corruption'] in ('clean',)+TRAIN_KINDS for r in s))
            current=[r['event_id'] for r in s]; self.assertEqual(len(set(current)),12)
            if ids is not None: self.assertEqual(current,ids)
            ids=current
        self.assertTrue(all(r['severity']==0 for r in make_schedule('no_drift',12,7)))
        self.assertEqual([r['severity'] for r in make_schedule('gradual',12,7)],sorted(r['severity'] for r in make_schedule('gradual',12,7)))
        with self.assertRaises(ValueError): make_schedule('recurring',5,7)
    def test_partition(self):
        a=partition_stream(self.frame,7); b=partition_stream(self.frame.sample(frac=1,random_state=4),7)
        pd.testing.assert_frame_equal(a,b); self.assertEqual(len(a),len(self.frame)); self.assertTrue(a.image_id.is_unique)
        self.assertEqual(a.groupby('group_id').batch_id.nunique().max(),1)
        self.assertEqual(a.batch_id.nunique(),12)
        self.assertNotEqual(a.set_index('image_id').batch_id.to_dict(),partition_stream(self.frame,17).set_index('image_id').batch_id.to_dict())
        with self.assertRaises(ValueError): partition_stream(self.frame.assign(role='official_test'),7)
        with self.assertRaises(ValueError): partition_stream(pd.concat([self.frame,self.frame.iloc[:1]]),7)

if __name__=='__main__': unittest.main()
