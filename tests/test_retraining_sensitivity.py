import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src import retraining_sensitivity as s
from src.model_registry import sha256_file
from src.controlled_pilot import CLEAN
from src.retraining import save_candidate

class Tests(unittest.TestCase):
    def test_subgroups(self):
        y=[0,0,1,1]; p=[0,1,1,1]
        r=s.subgroup_scores(y,p,[0]); self.assertEqual(r['present_accuracy'],.5); self.assertEqual(r['absent_accuracy'],1.)
        self.assertIsNone(s.subgroup_scores(y,p,[0,1])['absent_accuracy'])
    def test_compare_alignment(self):
        base=dict(truth=[0,1],pred=[0,1],metrics=dict(accuracy=1.,macro_f1=1.,balanced_accuracy=1.))
        after=dict(truth=[0,1],pred=[0,0],metrics=dict(accuracy=.5,macro_f1=.3,balanced_accuracy=.5))
        d,_,_=s.compare(base,after,[0]); self.assertEqual(d['present_accuracy'],0); self.assertEqual(d['absent_accuracy'],-100)
        with self.assertRaises(ValueError): s.compare(base,{**after,'truth':[1,0]},[0])
    def design(self):
        return pd.DataFrame([dict(configuration=k,window=w,corruption='clean' if w==1 else 'blur',lr=v['lr'],epochs=v['epochs'],clean_acc_delta_pp=-.1,clean_f1_delta_pp=-.1,shift_acc_delta_pp=-.1,shift_f1_delta_pp=0.,passes_all_checks=False,clean_absent_delta_pp=-.1,training_seconds=1.) for k,v in s.CONFIGS.items() for w in s.WINDOW_IDS])
    def test_no_selection(self):
        f=self.design(); self.assertIsNone(s.summarize(f)[1]); self.assertRaises(ValueError,s.summarize,f.iloc[:-1])
    def test_selection(self):
        f=self.design(); mask=(f.configuration=='C')&(f.window!=1); f.loc[mask,'shift_acc_delta_pp']=1.5; f.loc[mask,'passes_all_checks']=True
        self.assertEqual(s.summarize(f)[1],'C')
        f.loc[f.configuration=='C','clean_f1_delta_pp']=-3.; self.assertIsNone(s.summarize(f)[1])
    def test_frozen(self):
        f=pd.DataFrame([dict(strategy='local_gate',batch_id=i,event_id=str(i),corruption='clean',severity=0,accepted=False,deployed_version=0,deployed_sha256='x',clean_accuracy=.9,clean_macro_f1=.8,shifted_accuracy=.9,shifted_macro_f1=.8) for i in range(1,13)])
        self.assertEqual(s.frozen_from_prior(f,'x').attempts.sum(),0)
        f.loc[0,'accepted']=True; self.assertRaises(ValueError,s.frozen_from_prior,f,'x')
    def test_real_cpu_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); cfg=dict(image_size=8,mean=[.5]*3,std=[.5]*3,interpolation='bicubic',batch_size=2,num_classes=43,weight_decay=.01,clip_norm=1.)
            def model(): return torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(3*8*8,43))
            torch.manual_seed(3); initial=root/'initial.safetensors'; digest=save_candidate(model(),initial)
            from safetensors.torch import load_file
            def load(path,cfg,device):
                m=model(); m.load_state_dict(load_file(str(path))); return m.to(device)
            def frame(role,n):
                rows=[]
                for i in range(n):
                    p=f'{role}_{i}.png'; Image.fromarray(np.full((8,8,3),i*30,dtype=np.uint8)).save(root/p)
                    rows.append(dict(path=p,image_id=p,group_id=role+str(i),role=role,label=i%2))
                return pd.DataFrame(rows)
            w=frame('adaptation_stream',4); c=frame('drift_calibration',4); device=torch.device('cpu'); event=dict(batch_id=1,event_id='window_001',**CLEAN)
            base=s.eval_packet(load(initial,cfg,device),root,c,cfg,7,CLEAN,device)
            with patch.object(s,'load_model',load):
                result=s.run_trial(root,initial,digest,cfg,device,7,w,event,c,dict(clean=base,shifted=base),s.CONFIGS['D'],root/'candidate')
            self.assertEqual(sha256_file(initial),digest); self.assertEqual(result['history'][0]['images'],4)
            self.assertEqual(sha256_file(root/result['candidate']['path']),result['candidate']['sha256']); self.assertEqual(result['row']['skipped_steps'],0)
            self.assertEqual(len(result['candidate_clean']['pred']),4)

if __name__=='__main__': unittest.main()
