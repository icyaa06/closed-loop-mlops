import unittest,numpy as np
from src.research_statistics_v2 import metrics,endpoints,paired_bootstrap
class StatisticalTests(unittest.TestCase):
    def test_exact_weighted_confusion_metrics(self):
        y=np.array([0,0,1,1]);p=np.array([0,1,1,1])
        m=metrics(y,p,classes=2);self.assertAlmostEqual(m['accuracy'],.75);self.assertAlmostEqual(m['macro_f1'],(2/3+.8)/2)
        m=metrics(y,p,[1,2,1,0],classes=2);self.assertAlmostEqual(m['accuracy'],.5);self.assertAlmostEqual(m['macro_f1'],.5)
    def test_trajectory_endpoint_not_independent_windows(self):
        m=endpoints(.9,[.89]*11+[.88],[.75,.85]);self.assertAlmostEqual(m['worst_clean_degradation_pp'],2);self.assertAlmostEqual(m['mean_shifted_accuracy'],.8)
        with self.assertRaises(ValueError):endpoints(.9,[.9]*11,[])
    def test_shared_group_draw_preserves_zero_contrast(self):
        y=np.array([0,0,1,1]);clean=np.tile(y,(12,1));shift=np.tile(y,(2,1))
        m=paired_bootstrap(y,y,clean,clean,shift,shift,groups=np.array(['a','a','b','b']),resamples=20)
        for v in m.values():self.assertEqual(v,{'low':0.,'high':0.})
    def test_invalid_group_and_label_guards(self):
        y=np.array([0,1,0,1]);c=np.tile(y,(12,1));s=np.tile(y,(2,1))
        with self.assertRaises(ValueError):paired_bootstrap(y,y,c,c,s,s,groups=np.array(['a','a','b','b']),resamples=2)
        with self.assertRaises(ValueError):metrics(y,np.array([0,1,0,44]))
