"""Derived CSV exports and synchronized stage timings. JSON journal is authoritative."""
from contextlib import contextmanager
from pathlib import Path
import time, os, uuid, json
import pandas as pd

STAGES=('detection_seconds','training_seconds','validation_seconds','checkpoint_seconds','deployment_seconds','evaluation_seconds')

class StageTimer:
    def __init__(self,device=None): self.device=device; self.values={k:None for k in STAGES}
    def sync(self):
        if self.device is not None:
            import torch
            if torch.device(self.device).type=='cuda': torch.cuda.synchronize(self.device)
    @contextmanager
    def measure(self,stage):
        if stage not in STAGES: raise ValueError(stage)
        self.sync(); start=time.perf_counter()
        try: yield
        finally:
            self.sync(); self.values[stage]=(self.values[stage] or 0)+time.perf_counter()-start

def atomic_csv(frame,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('w',encoding='utf-8',newline='') as f:
            frame.to_csv(f,index=False,lineterminator='\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)

def export_cycles(journal_paths,output):
    rows=[]; seen=set()
    for path in sorted(map(Path,journal_paths)):
        s=json.loads(path.read_text(encoding='utf-8')); ident=s['identity']
        if s['schema']!=1: raise ValueError('Unsupported journal schema')
        for c in s['completed']:
            key=(ident['run_id'],c['event_id'])
            if key in seen: raise ValueError('Duplicate run/event')
            seen.add(key)
            row={**ident,'event_id':c['event_id'],'status':c['status'],'accepted':c['accepted'],'reason':c['reason'],'deployed_version':c['deployed_version'],'deployed_sha256':c['deployed']['sha256'],'recovered':c['recovered']}
            for prefix,values in [('event_',c['event']),('metric_',c['metrics']),('',c['timings'])]:
                for k,v in values.items():
                    if prefix+k in row: raise ValueError('Column collision: '+prefix+k)
                    row[prefix+k]=json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v
            rows.append(row)
    frame=pd.DataFrame(rows); atomic_csv(frame,output); return frame
