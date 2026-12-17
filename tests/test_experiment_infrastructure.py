import unittest, tempfile
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from src.model_registry import ModelRegistry,sha256_file
from src.experiment_state import CycleJournal
from src.experiment_logger import export_cycles,StageTimer
from src.experiment_runner import run_cycle
from src.evaluation import IndependentSigns,evaluate_offline
from src.retraining import Signs

class InfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root=Path(self.tmp.name)
        self.a=self.root/'a.safetensors'; self.b=self.root/'b.safetensors'; self.c=self.root/'c.safetensors'
        for p in (self.a,self.b,self.c): p.write_bytes(p.name.encode())
        self.r=ModelRegistry(self.root,self.root/'registry.json',self.a,'manifest','dummy',7)
        self.identity=dict(run_id='unit_only',model='dummy',seed=7,manifest_sha256='manifest',strategy='unit',scenario='unit')
        self.j=CycleJournal(self.root/'journal.json',self.r,self.identity)
    def prepare(self,event_id,path,accepted):
        self.j.begin(event_id,dict(batch_id=event_id)); self.j.prepare(status='decision',candidate_path=path,accepted=accepted,reason='unit test',decision_source='unit_test',metrics={},timings={'training_seconds':1.})
    def test_reject_accept_export(self):
        self.prepare('one',self.b,False); x=self.j.finish(); self.assertEqual(x['deployed_version'],0); self.assertTrue(self.r.deployed_path().samefile(self.a))
        self.prepare('two',self.c,True); x=self.j.finish(); self.assertEqual(x['deployed_version'],1); self.assertTrue(self.r.deployed_path().samefile(self.c))
        df=export_cycles([self.j.path],self.root/'cycles.csv'); self.assertEqual(len(df),2); self.assertEqual(list(df.deployed_version),[0,1]); self.assertTrue(self.r.verify(self.j.read()['initial']).samefile(self.a))
    def test_recovery_after_registry_commit(self):
        self.prepare('one',self.b,True)
        self.r.decide('one',self.b,sha256_file(self.a),True,'unit test',decision_source='unit_test')
        restarted=CycleJournal(self.j.path,self.r,self.identity); row=restarted.finish(); self.assertTrue(row['recovered']); self.assertIsNone(row['timings']['deployment_seconds']); self.assertEqual(len(self.r.read()['events']),1)
        self.assertEqual(len(restarted.read()['completed']),1)
    def test_resume_before_prepare(self):
        p=self.j.begin('one',{'batch_id':1}); j=CycleJournal(self.j.path,self.r,self.identity)
        self.assertEqual(j.begin('one',{'batch_id':1}),p)
        with self.assertRaises(ValueError): j.begin('two',{'batch_id':2})
        with self.assertRaises(ValueError): CycleJournal(j.path,self.r,{**self.identity,'seed':17})
    def test_no_trigger_idempotence(self):
        calls=[]
        def work(parent,event,timer):
            calls.append(1)
            with timer.measure('detection_seconds'): pass
            return dict(status='no_trigger',metrics={},reason='unit')
        a=run_cycle(self.j,'one',{'batch_id':1},work); b=run_cycle(self.j,'one',{'batch_id':1},work)
        self.assertEqual(a,b); self.assertEqual(len(calls),1); self.assertEqual(len(self.r.read()['events']),0); self.assertIsNone(a['timings']['training_seconds'])
    def test_failure_keeps_model(self):
        self.j.begin('one',{}); self.j.prepare(status='training_failure',metrics={},timings={},reason='unit failure'); row=self.j.finish()
        self.assertIsNone(row['accepted']); self.assertTrue(self.r.deployed_path().samefile(self.a)); self.assertEqual(row['deployed_version'],0)
    def test_official_test_locked_and_roles(self):
        with self.assertRaises(ValueError): evaluate_offline(self.root,{'status':'draft'}, {},self.a,'x',device='cpu',seed=7,event_id='unit',predictions_path=self.root/'p.csv')
        cfg=dict(image_size=16,mean=[.485,.456,.406],std=[.229,.224,.225],interpolation='bicubic')
        Image.new('RGB',(11,13),(20,40,60)).save(self.root/'sample.png')
        frame=pd.DataFrame([dict(path='sample.png',image_id='sample',label=0,role='official_test')])
        with self.assertRaises(ValueError): Signs(self.root,frame,cfg,allowed_role='official_test',seed=7,event_id='unit')
        ds=IndependentSigns(self.root,frame,cfg,seed=7,event_id='unit')
        val=frame.assign(role='initial_val'); other=Signs(self.root,val,cfg,allowed_role='initial_val',seed=7,event_id='unit')
        self.assertTrue(torch.equal(ds[0][0],other[0][0]))
        with self.assertRaises(ValueError): IndependentSigns(self.root,val,cfg,seed=7,event_id='unit')
    def test_timer_and_unrecognized_event(self):
        timer=StageTimer('cpu')
        with timer.measure('training_seconds'): pass
        self.assertGreaterEqual(timer.values['training_seconds'],0)
        self.r.decide('outside',self.b,sha256_file(self.a),True,'unit',decision_source='unit')
        with self.assertRaises(ValueError): self.j.read()

if __name__=='__main__': unittest.main()
