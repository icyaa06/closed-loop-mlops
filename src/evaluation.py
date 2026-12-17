"""Offline independent evaluation, never part of a gate. No official test opened by notebook 04."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from .model_registry import sha256_file
from .retraining import stable_seed, evaluate, load_model, release
from .experiment_state import fingerprint
from .experiment_logger import atomic_csv

class IndependentSigns(Dataset):
    def __init__(self,root,frame,cfg,*,seed,event_id,corruption='clean',severity=0,corrupt_fn=None):
        if set(frame.role)!={'official_test'} or not frame.image_id.is_unique or not len(frame): raise ValueError('Only independent official_test allowed')
        if cfg['interpolation']!='bicubic': raise ValueError('Unsupported preprocessing')
        if type(severity) is not int or not 0<=severity<=5 or (severity and corrupt_fn is None): raise ValueError('Invalid corruption specification')
        self.root=Path(root).resolve(); self.rows=frame[['path','image_id','label']].to_dict('records'); self.cfg=cfg
        self.seed=seed; self.event_id=event_id; self.corruption=corruption; self.severity=severity; self.corrupt_fn=corrupt_fn
        self.mean=torch.tensor(cfg['mean']).view(3,1,1); self.std=torch.tensor(cfg['std']).view(3,1,1)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; p=(self.root/r['path']).resolve(); p.relative_to(self.root)
        with Image.open(p) as im: img=im.convert('RGB')
        if self.severity:
            size=img.size; img=self.corrupt_fn(img,self.corruption,self.severity,stable_seed(self.seed,r['image_id'],self.event_id))
            if not isinstance(img,Image.Image) or img.mode!='RGB' or img.size!=size: raise ValueError('Corruption violated contract')
        size=int(self.cfg['image_size']); img=img.resize((size,size),Image.Resampling.BICUBIC)
        x=torch.from_numpy(np.array(img,copy=True)).permute(2,0,1).contiguous().float().div_(255.)
        return (x-self.mean)/self.std,int(r['label'])

def evaluate_offline(root,protocol,model_cfg,checkpoint,checkpoint_sha,*,device,seed,event_id,corruption='clean',severity=0,corrupt_fn=None,predictions_path):
    # Explicit protocol freeze and predeclared evaluation cases required; this is a workflow guard, not security.
    if protocol.get('status')!='frozen' or not protocol.get('official_test_authorized') or not protocol.get('approved_protocol_sha256'): raise ValueError('Official test locked until protocol is agreed and frozen')
    body={k:v for k,v in protocol.items() if k!='approved_protocol_sha256'}
    if fingerprint(body)!=protocol['approved_protocol_sha256']: raise ValueError('Frozen protocol hash mismatch')
    if {'corruption':corruption,'severity':severity} not in protocol.get('evaluation_cases',[]): raise ValueError('Undeclared evaluation case')
    root=Path(root).resolve(); manifest=root/'data/splits/gtsrb_manifest.csv'
    if sha256_file(manifest)!=protocol['manifest_sha256'] or model_cfg['manifest_sha256']!=protocol['manifest_sha256']: raise ValueError('Manifest mismatch')
    if sha256_file(checkpoint)!=checkpoint_sha: raise ValueError('Checkpoint mismatch')
    frame=pd.read_csv(manifest); frame=frame[frame.role=='official_test'].sort_values('image_id').reset_index(drop=True)
    if len(frame)!=12630 or set(frame.label)!=set(range(43)): raise ValueError('Unexpected official test population')
    ds=IndependentSigns(root,frame,model_cfg,seed=seed,event_id=event_id,corruption=corruption,severity=severity,corrupt_fn=corrupt_fn)
    m=load_model(checkpoint,model_cfg,torch.device(device))
    try: metrics,y,p=evaluate(m,ds,device=torch.device(device),batch_size=model_cfg['batch_size'],num_classes=43)
    finally: del m; release(torch.device(device))
    atomic_csv(pd.DataFrame(dict(image_id=frame.image_id,true_label=y,predicted_label=p,checkpoint_sha256=checkpoint_sha,seed=seed,event_id=event_id,corruption=corruption,severity=severity)),predictions_path)
    return metrics
