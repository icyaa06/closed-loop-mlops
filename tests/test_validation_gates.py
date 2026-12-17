import unittest, copy
from src.validation_gates import decide_gate
from src.corruption_calibration import recommend, proposed_schedule
def m(a=.90,f=.88): return dict(accuracy=a,macro_f1=f)
def decide(s,c=None,cur=None,ini=None,cs=None,ds=None,**kw):
    return decide_gate(s,c or m(),cur or m(),ini or m(),cs or m(.72,.70),ds or m(.70,.68),**kw)
class GateTests(unittest.TestCase):
    def test_no_gate(self): self.assertTrue(decide_gate('no_gate')['accepted'])
    def test_equality(self): self.assertTrue(decide('local_gate',c=m(.89,.87),cs=m(.71,.70))['accepted'])
    def test_clean_accuracy(self): self.assertFalse(decide('local_gate',c=m(.88,.88))['accepted'])
    def test_macro_equal_both(self):
        for s in ('local_gate','initial_reference_gate'):
            self.assertFalse(decide(s,c=m(.90,.86))['accepted'])
    def test_shift_gain_both(self):
        for s in ('local_gate','initial_reference_gate'):
            self.assertFalse(decide(s,cs=m(.705,.70))['accepted'])
    def test_cumulative_drop(self):
        kwargs=dict(c=m(.882,.862),cur=m(.89,.87),ini=m(.90,.88))
        self.assertTrue(decide('local_gate',**kwargs)['accepted'])
        self.assertFalse(decide('initial_reference_gate',**kwargs)['accepted'])
    def test_reference_can_be_less_strict_after_improvement(self):
        kwargs=dict(c=m(.90,.88),cur=m(.93,.91),ini=m(.90,.88))
        self.assertFalse(decide('local_gate',**kwargs)['accepted'])
        self.assertTrue(decide('initial_reference_gate',**kwargs)['accepted'])
    def test_no_mutation(self):
        x=m(); before=copy.deepcopy(x); decide('initial_reference_gate',ini=x); self.assertEqual(x,before)
    def test_invalid_inputs(self):
        for x in [float('nan'),float('inf'),94.,-1.,True]:
            with self.assertRaises(ValueError): decide('local_gate',c=m(x,.88))
        with self.assertRaises(ValueError): decide_gate('local_gate')
        with self.assertRaises(ValueError): decide('bogus')
        with self.assertRaises(ValueError): decide('local_gate',macro_f1_tolerance=-1)
    def test_no_gate_invalid_supplied(self):
        with self.assertRaises(ValueError): decide_gate('no_gate',candidate_clean=m(float('nan')))
class CalibrationTests(unittest.TestCase):
    def rows(self):
        return [dict(corruption='clean',severity=0,accuracy=.90,macro_f1=.85)]+[dict(corruption=k,severity=i,accuracy=.90-d,macro_f1=.85-d) for k in ('blur','brightness','gaussian_noise') for i,d in enumerate([.06,.15,.28],1)]
    def test_predeclared_rule(self):
        r=recommend(self.rows()); self.assertTrue(r['proposal_available']); self.assertEqual(r['training_corruptions']['blur']['recommended_severity'],2)
    def test_no_eligible(self):
        rows=self.rows(); rows[1]['accuracy']=.1
        r=recommend(rows); self.assertFalse(r['proposal_available']); self.assertIsNone(proposed_schedule({},r))
    def test_schedule(self):
        from src.drift_scenarios import DESIGN
        original={k:[dict(batch_id=i,event_id=f'window_{i:03d}',corruption=c,severity=s,scheduled_attempt=True) for i,(c,s) in enumerate(v,1)] for k,v in DESIGN.items()}
        before=copy.deepcopy(original); result=proposed_schedule(original,recommend(self.rows())); self.assertEqual(original,before)
        for k,events in result.items():
            self.assertEqual([e['event_id'] for e in events],[e['event_id'] for e in original[k]])
            self.assertTrue(all(e['severity']<=2 for e in events))
        levels=[e['severity'] for e in result['gradual']]; self.assertEqual(levels,sorted(levels)); self.assertEqual(levels[-1],2)
