import copy,unittest
from src.validation_gates import decide_gate
from src.gate_comparison_diagnosis_v1 import pair
class GateExplanationTests(unittest.TestCase):
    thresholds=dict(clean_tolerance=.01,macro_f1_tolerance=.01,min_shift_gain=.01)
    def records(self,bank_candidate):
        values=dict(candidate_clean=dict(accuracy=.882,macro_f1=.9),current_clean=dict(accuracy=.89,macro_f1=.9),initial_clean=dict(accuracy=.90,macro_f1=.9),candidate_bank=dict(accuracy=bank_candidate,macro_f1=.8),current_bank=dict(accuracy=.80,macro_f1=.8),candidate_sha256='same_candidate')
        result=[]
        for policy in ['local_gate','initial_reference_gate']:
            metrics=copy.deepcopy(values);decision=decide_gate(policy,metrics['candidate_clean'],metrics['current_clean'],metrics['initial_clean'],metrics['candidate_bank'],metrics['current_bank'],**self.thresholds);metrics['decision']=decision
            result.append(dict(metrics=metrics,event={'batch_id':2},accepted=decision['accepted'],registry_event={'before':{'sha256':'same_parent'}},deployed={'sha256':'candidate' if decision['accepted'] else 'parent'}))
        return result
    def test_shared_gain_can_hide_real_clean_anchor_difference(self):
        row=pair(*self.records(.805),self.thresholds)
        self.assertEqual(row['explanation'],'common_gain_rejection_masks_clean_anchor_difference')
        self.assertFalse(row['decisions_differ']);self.assertTrue(row['same_candidate'])
    def test_informative_anchor_difference_is_identified(self):
        row=pair(*self.records(.82),self.thresholds)
        self.assertTrue(row['decisions_differ']);self.assertTrue(row['anchor_difference_can_change_decision'])
        self.assertAlmostEqual(row['local_clean_accuracy_margin_pp'],.2);self.assertAlmostEqual(row['ir_clean_accuracy_margin_pp'],-.8)
    def test_different_candidates_are_not_called_an_anchor_only_opportunity(self):
        local,initial=self.records(.82);initial['metrics']['candidate_sha256']='different'
        row=pair(local,initial,self.thresholds)
        self.assertFalse(row['anchor_difference_can_change_decision'])
