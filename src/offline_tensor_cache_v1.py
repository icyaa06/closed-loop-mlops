"""Read-only FP32 disk cache for repeated, prospectively authorized test inference.

No quantization or preprocessing changes. One condition/preprocessing cache is live
at a time; mmap bounds application allocations, and blobs are evicted after use.
"""
from pathlib import Path
import json,time,uuid
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .evaluation import IndependentSigns
from .controlled_pilot import corruption_for
from .experiment_state import fingerprint
from .model_registry import sha256_file,atomic_json
from .experiment_logger import atomic_csv
from .retraining import evaluate,load_model,release

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def preprocessing(cfg):
    if cfg['interpolation']!='bicubic':raise ValueError('Unsupported preprocessing')
    return {k:cfg[k] for k in ['image_size','mean','std','interpolation']}

def authorize(protocol,case=None):
    body={k:v for k,v in protocol.items() if k!='approved_protocol_sha256'}
    if protocol.get('status')!='frozen' or not protocol.get('official_test_authorized') or fingerprint(body)!=protocol.get('approved_protocol_sha256'):
        raise ValueError('Independent test remains locked')
    if case is not None and (type(case.get('severity')) is not int or case not in protocol.get('full_cases',[])):
        raise ValueError('Unregistered full case')

def official_frame(root,protocol):
    authorize(protocol);root=Path(root).resolve();path=root/'data/splits/gtsrb_manifest.csv'
    if sha256_file(path)!=protocol['manifest_sha256']:raise ValueError('Manifest changed')
    frame=pd.read_csv(path);frame=frame[frame.role=='official_test'].sort_values('image_id').reset_index(drop=True)
    if len(frame)!=12630 or not frame.image_id.is_unique or set(frame.label)!=set(range(43)):raise ValueError('Unexpected official population')
    return frame

def pixel_fingerprint(root,protocol):
    """Called only AFTER protocol freeze, before the first model evaluation."""
    root=Path(root).resolve();frame=official_frame(root,protocol);rows=[]
    for row in frame.itertuples():
        path=(root/row.path).resolve();path.relative_to(root)
        rows.append(dict(image_id=row.image_id,path=row.path,label=int(row.label),sha256=sha256_file(path)))
    return fingerprint(rows)

class CachedSigns(Dataset):
    def __init__(self,path,packet):
        self.path=Path(path);self.packet=packet;self.identity=packet['identity']
        self.array=np.load(self.path,mmap_mode='r',allow_pickle=False)
        if self.array.dtype!=np.dtype('float32') or list(self.array.shape)!=packet['shape']:
            self.array._mmap.close();raise ValueError('Cached tensor layout changed')
        self.labels=np.asarray(packet['labels'],dtype=np.int64)
        if len(self.labels)!=len(self.array) or (self.labels<0).any() or (self.labels>42).any():
            self.array._mmap.close();raise ValueError('Cached labels invalid')
    def __len__(self):return len(self.labels)
    def __getitem__(self,index):
        # A writable, independent copy prevents torch callers from modifying mmap.
        return torch.from_numpy(np.array(self.array[index],copy=True)),int(self.labels[index])
    def verify(self):
        if sha256_file(self.path)!=self.packet['array_sha256']:raise ValueError('Normalized tensor cache changed')
    def close(self,evict=False):
        self.array._mmap.close()
        if evict:
            resolved=self.path.resolve();resolved.relative_to(self.path.parent.resolve())
            if resolved.suffix!='.npy':raise ValueError('Refuse unexpected cache eviction')
            resolved.unlink()

def prepare_cache(directory,dataset,identity,shape):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    key=fingerprint(identity);path=directory/(key+'.npy');meta=directory/(key+'.json')
    shape=tuple(shape)
    if len(shape)!=4 or shape[0]!=len(dataset) or shape[1]!=3 or min(shape)<=0:raise ValueError('Invalid tensor population')
    old=read(meta) if meta.exists() else None
    if old is not None:
        if old['packet_sha256']!=fingerprint({k:v for k,v in old.items() if k!='packet_sha256'}) or old['identity']!=identity or old['shape']!=list(shape):raise ValueError('Cache packet identity changed')
        if path.exists():
            session=CachedSigns(path,old)
            try:session.verify()
            except BaseException:session.close();raise
            return session
    temporary=directory/(key+'.'+uuid.uuid4().hex+'.building.npy');array=None;start=time.perf_counter()
    try:
        array=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float32,shape=shape)
        labels=[]
        for i in range(len(dataset)):
            x,label=dataset[i]
            if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or tuple(x.shape)!=shape[1:] or not torch.isfinite(x).all():raise ValueError('Unexpected normalized input')
            if type(label) is not int or not 0<=label<43:raise ValueError('Invalid label')
            array[i]=x.numpy();labels.append(label)
        array.flush();array._mmap.close();array=None
        digest=sha256_file(temporary)
        if old is not None and (old['array_sha256']!=digest or old['labels']!=labels):raise ValueError('Cache regeneration is not bit-exact')
        if path.exists():
            if sha256_file(path)!=digest:raise ValueError('Orphan cache content mismatch')
            temporary.unlink()
        else:temporary.replace(path)
        if old is None:
            old=dict(schema=1,identity=identity,shape=list(shape),labels=labels,array_sha256=digest,first_generation_seconds=time.perf_counter()-start,dtype='float32')
            old['packet_sha256']=fingerprint(old);atomic_json(meta,old)
        with (directory/'generation_events.jsonl').open('a',encoding='utf8') as log:
            log.write(json.dumps(dict(unix=time.time(),key=key,seconds=time.perf_counter()-start,bytes=path.stat().st_size,operation='build_or_regenerate'))+'\n')
        return CachedSigns(path,old)
    finally:
        if array is not None:array._mmap.close()
        if temporary.exists():
            temporary.resolve().relative_to(directory);temporary.unlink()

def cache_identity(root,protocol,cfg,case,seed,event_id,pixels_sha):
    authorize(protocol,case)
    if cfg['manifest_sha256']!=protocol['manifest_sha256'] or seed!=protocol['evaluation_seed']:raise ValueError('Evaluation population/seed mismatch')
    names=['offline_tensor_cache_v1.py','evaluation.py','corruptions.py','controlled_pilot.py','retraining.py']
    return dict(manifest_sha256=protocol['manifest_sha256'],official_pixels_sha256=pixels_sha,preprocessing=preprocessing(cfg),condition=case,seed=seed,event_id=event_id,code={n:sha256_file(Path(root)/'src'/n) for n in names},dtype='float32')

def prepare_official(root,protocol,cfg,case,seed,event_id,pixels_sha,directory):
    identity=cache_identity(root,protocol,cfg,case,seed,event_id,pixels_sha)
    frame=official_frame(root,protocol)
    original=IndependentSigns(root,frame,cfg,seed=seed,event_id=event_id,corruption=case['corruption'],severity=case['severity'],corrupt_fn=corruption_for(case))
    session=prepare_cache(directory,original,identity,(len(frame),3,cfg['image_size'],cfg['image_size']))
    if session.labels.tolist()!=frame.label.astype(int).tolist():session.close();raise ValueError('Cached label order changed')
    session.frame=frame;return session

def evaluate_cached(root,protocol,cfg,artifact,case,seed,event_id,pixels_sha,session,predictions_path):
    expected=cache_identity(root,protocol,cfg,case,seed,event_id,pixels_sha)
    if session.identity!=expected or len(session)!=12630:raise ValueError('Wrong input cache for evaluation')
    root=Path(root).resolve();checkpoint=(root/artifact['path']).resolve();checkpoint.relative_to(root)
    if sha256_file(checkpoint)!=artifact['sha256']:raise ValueError('Checkpoint changed')
    model=load_model(checkpoint,cfg,torch.device('cuda:0'))
    try:metrics,y,p=evaluate(model,session,device=torch.device('cuda:0'),batch_size=cfg['batch_size'],num_classes=43)
    finally:del model;release(torch.device('cuda:0'))
    atomic_csv(pd.DataFrame(dict(image_id=session.frame.image_id,true_label=y,predicted_label=p,checkpoint_sha256=artifact['sha256'],seed=seed,event_id=event_id,corruption=case['corruption'],severity=case['severity'])),predictions_path)
    return metrics
