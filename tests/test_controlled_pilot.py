import unittest, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from src.controlled_pilot import schedules, corruption_for, check_partition, condition, CLEAN, LEVELS, THRESHOLDS
from src.drift_scenarios import make_schedule, SCENARIOS
from src.validation_gates import decide_gate
from src.model_registry import ModelRegistry, sha256_file
from src.experiment_state import CycleJournal
from src.experiment_runner import run_cycle

class ControlledChecks(unittest.TestCase):
    def setUp(self):
        self.old={s:make_schedule(s,12,7) for s in SCENARIOS}
        self.prop={s:[dict(e,severity=LEVELS.get(e['corruption'],0)) for e in es] for s,es in self.old.items()}
    def test_schedule(self):
        out=schedules(self.old,self.prop)
        self.assertEqual([e['mix_high_fraction'] for e in out['gradual'][3:]], [i/8 for i in range(9)])
        self.assertEqual([e['severity'] for e in out['recurring']], [0,2,2,0,3,3,0,2,2,0,2,2])
        self.assertTrue(all(condition(e)==CLEAN for e in out['no_drift']))
    def test_mixture(self):
        img=Image.fromarray(np.random.default_rng(1).integers(0,256,(40,40,3),dtype=np.uint8))
        from src.corruptions import apply_corruption
        for f,sev in [(0.,1),(1.,2)]:
            fn=corruption_for(dict(corruption='blur',severity=2,mix_high_fraction=f))
            self.assertTrue(np.array_equal(np.asarray(fn(img,'blur',2,7)),np.asarray(apply_corruption(img,'blur',sev,7))))
        fn=corruption_for(dict(corruption='blur',severity=2,mix_high_fraction=.5))
        self.assertTrue(np.array_equal(np.asarray(fn(img,'blur',2,123)),np.asarray(fn(img,'blur',2,123))))
    def test_partition(self):
        f=pd.DataFrame([dict(image_id=str(i),path=str(i),label=i%4,group_id=str(i),role='adaptation_stream') for i in range(12)])
        w=f.drop(columns='role').assign(batch_id=range(1,13),event_id=[f'window_{i:03d}' for i in range(1,13)])
        self.assertEqual(len(check_partition(f,w)),12)
        w.loc[0,'path']='wrong'
        with self.assertRaises(AssertionError): check_partition(f,w)
    def test_paired_deployment_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); ini=root/'initial.safetensors'; ini.write_bytes(b'initial')
            for policy,accepted in [('no_gate',True),('local_gate',True),('initial_reference_gate',False)]:
                r=ModelRegistry(root,root/(policy+'.registry.json'),ini,'manifest','dummy',7)
                j=CycleJournal(root/(policy+'.journal.json'),r,dict(run_id=policy,model='dummy',seed=7,manifest_sha256='manifest'))
                m=lambda x:dict(accuracy=x,macro_f1=x)
                decision=decide_gate(policy,m(.882),m(.89),m(.9),m(.85),m(.80),**THRESHOLDS)
                def work(parent,event,timer):
                    self.assertTrue(parent.samefile(ini)); cand=root/(policy+'.safetensors'); cand.write_bytes(policy.encode())
                    return dict(status='decision',metrics={'gate_decision':decision},candidate_path=cand,accepted=decision['accepted'],reason=decision['reason'],decision_source=policy)
                rec=run_cycle(j,'e',{'batch_id':1},work)
                self.assertIs(rec['accepted'],accepted)
                self.assertEqual(rec['deployed_version'],int(accepted))
                self.assertEqual(run_cycle(j,'e',{'batch_id':1},lambda *a: self.fail('Repeated training')),rec)
                self.assertEqual(sha256_file(ini),r.read()['initial']['sha256'])

if __name__=='__main__': unittest.main()
