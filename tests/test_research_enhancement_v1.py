import unittest,numpy as np
from analysis.prediction_metrics import flip_metrics,vector_decisions
from src.validation_gates import decide_gate

class ResearchAddonTests(unittest.TestCase):
    def test_accuracy_can_stay_equal_while_negative_flips_occur(self):
        m=flip_metrics(np.array([0,1,2,3]),np.array([0,1,0,0]),np.array([1,1,2,0]))
        self.assertEqual(m['negative_flips'],1);self.assertEqual(m['positive_flips'],1)
        self.assertEqual(m['accuracy_delta_pp'],0);self.assertEqual(m['negative_flip_rate'],.25)
        self.assertEqual(m['conditional_negative_flip_rate'],.5)
    def test_frozen_predictions_have_zero_flips_and_churn(self):
        y=np.array([0,1,2]);p=np.array([0,0,1]);m=flip_metrics(y,p,p)
        self.assertEqual(m['negative_flips'],0);self.assertEqual(m['positive_flips'],0);self.assertEqual(m['prediction_churn_rate'],0)
    def test_no_correct_baseline_has_undefined_conditional_denominator(self):
        m=flip_metrics(np.array([0,1]),np.array([1,0]),np.array([0,1]))
        self.assertIsNone(m['conditional_negative_flip_rate']);self.assertEqual(m['positive_flip_rate'],1)
    def test_bad_inputs_rejected(self):
        with self.assertRaises(ValueError):flip_metrics(np.array([0]),np.array([0,1]),np.array([0]))
        with self.assertRaises(ValueError):flip_metrics(np.array([43]),np.array([0]),np.array([0]))
    def test_both_synthetic_anchor_orderings_match_implemented_gate(self):
        m=lambda a:dict(accuracy=a,macro_f1=a)
        for initial,current,candidate,wantlocal,wantir in [(.95,.94,.93,True,False),(.90,.95,.93,False,True)]:
            args=(m(candidate),m(current),m(initial),m(.82),m(.81))
            local=decide_gate('local_gate',*args,min_shift_gain=.01)['accepted']
            ir=decide_gate('initial_reference_gate',*args,min_shift_gain=.01)['accepted']
            self.assertEqual((local,ir),(wantlocal,wantir))
            a,b=vector_decisions([[candidate,candidate]],[[current,current]],[[initial,initial]],[.01],.01,.01)
            self.assertEqual((bool(a[0]),bool(b[0])),(wantlocal,wantir))
