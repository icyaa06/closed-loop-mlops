import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from PIL import Image
import torch
from src.controlled_pilot_v2 import compare_subgroups, gate_diagnostics, gate_work_v2, extend_diagnostic, frozen_row
from src.controlled_pilot import CLEAN, DevelopmentEvaluator
from src.model_registry import ModelRegistry, sha256_file
from src.experiment_state import CycleJournal
from src.experiment_runner import run_cycle
from src.retraining import save_candidate

class V2Tests(unittest.TestCase):
    def test_subgroups(self):
        a=pd.DataFrame(dict(image_id=['1','2','3','4'],group_id=['a','a','b','b'],true_label=[0,0,1,1],predicted_label=[0,1,1,1])); b=a.assign(predicted_label=[0,0,0,1])
        out=compare_subgroups(a,b,[0],2)
        self.assertEqual(out['present_accuracy_delta_pp'],50.)
        self.assertEqual(out['absent_accuracy_delta_pp'],-50.)
        with self.assertRaises(ValueError): compare_subgroups(a,b.iloc[::-1],[0],2)
    def test_no_gate_fields(self):
        out=gate_diagnostics(dict(metrics={'gate_decision':{'checks':{},'deltas':{}}}))
        self.assertTrue(all(v is None for v in out.values()))
    def test_actual_cpu_cycle(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); device=torch.device('cpu')
            def new(): return torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(3*8*8,2))
            def load(p,cfg,device):
                from safetensors.torch import load_file
                m=new(); m.load_state_dict(load_file(str(p))); return m.to(device)
            cfg=dict(image_size=8,mean=[0.,0.,0.],std=[1.,1.,1.],interpolation='bicubic',batch_size=2,num_classes=2,weight_decay=.01,clip_norm=1.)
            frames={}
            for role in ('adaptation_stream','gate_val','initial_val'):
                rows=[]
                for i in range(4):
                    name=f'{role}_{i}.png'; Image.fromarray(np.full((8,8,3),i*60,dtype=np.uint8)).save(root/name)
                    rows.append(dict(image_id=name,group_id=name,path=name,label=i%2,role=role))
                frames[role]=pd.DataFrame(rows)
            initial=root/'initial.safetensors'; digest=save_candidate(new(),initial); artifact=dict(path=initial.name,sha256=digest)
            event=dict(batch_id=1,event_id='window_001',**CLEAN,scheduled_attempt=True)
            from src.controlled_pilot import checked_eval
            init=checked_eval(load(initial,cfg,device),root,frames['gate_val'],cfg,'gate_val',7,'gate_clean',CLEAN,device)[0]
            with patch('src.controlled_pilot_v2.load_model',load),patch('src.controlled_pilot.load_model',load):
                ev=DevelopmentEvaluator(root,root/'cache',frames['initial_val'],cfg,device,7,'test')
                for policy in ('no_gate','local_gate','initial_reference_gate'):
                    r=ModelRegistry(root,root/(policy+'.json'),initial,'manifest','dummy',7)
                    j=CycleJournal(root/(policy+'_journal.json'),r,dict(run_id=policy,model='dummy',seed=7,manifest_sha256='manifest'))
                    def work(parent,e,timer): return gate_work_v2(root,cfg,device,7,frames['adaptation_stream'],frames['gate_val'],e,policy,init,init,root/'candidates'/policy,parent,timer,training={'lr':1e-5,'epochs':2})
                    rec=run_cycle(j,event['event_id'],event,work,device=device)
                    self.assertEqual(len(rec['metrics']['history']),2)
                    row=extend_diagnostic(ev,artifact,rec,frames['adaptation_stream']); self.assertTrue(row['attempted'])
                    self.assertEqual(run_cycle(j,event['event_id'],event,lambda *a: self.fail('retrained')),rec)
                row=frozen_row(ev,artifact,event,frames['adaptation_stream']); self.assertFalse(row['attempted']); self.assertEqual(row['deployed_sha256'],digest); self.assertEqual(row['training_seconds'],0.)
                self.assertEqual(row['clean_initial_present_accuracy_delta_pp'],0.)
            self.assertEqual(sha256_file(initial),digest)
if __name__=='__main__': unittest.main()
