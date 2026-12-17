"""Frozen monitoring features. No class labels enter feature extraction or detector."""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, time, os, uuid
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

ROLES={'initial_train','drift_calibration','adaptation_stream'}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def stable_seed(seed,image_id,event_id):
    return int.from_bytes(hashlib.sha256(f'{seed}|{image_id}|{event_id}'.encode()).digest()[:4],'big')

def sample_groups(frame,n_groups,frames_per_group,seed):
    """Uniform groups and uniform frames, no label-based selection. Canonical input order."""
    require(len(frame)>0 and frame.image_id.is_unique,'Empty or duplicate image IDs')
    groups={str(g):sorted(part.image_id.astype(str)) for g,part in frame.groupby('group_id',sort=True)}
    require(len(groups)>=n_groups and n_groups>0 and frames_per_group>0,'Insufficient groups')
    require(all(len(v)>=frames_per_group for v in groups.values()),'Insufficient frames per group')
    rng=np.random.default_rng(seed); keys=sorted(groups)
    chosen=sorted(rng.choice(keys,size=n_groups,replace=False).tolist())
    ids=[i for g in chosen for i in sorted(rng.choice(groups[g],size=frames_per_group,replace=False).tolist())]
    return frame.assign(image_id=frame.image_id.astype(str)).set_index('image_id',drop=False).loc[ids].reset_index(drop=True)

class MonitoringImages(Dataset):
    def __init__(self,root,frame,cfg,condition,seed,event_id,corrupt_fn=None):
        require(len(frame)>0 and frame.image_id.is_unique and len(set(frame.role))==1 and set(frame.role)<=ROLES,'Monitoring role invalid')
        self.root=Path(root).resolve(); self.rows=frame[['path','image_id']].to_dict('records')
        self.size=int(cfg['image_size']); self.mean=torch.tensor(cfg['mean']).view(3,1,1); self.std=torch.tensor(cfg['std']).view(3,1,1)
        require(cfg['interpolation']=='bicubic','Unsupported preprocessing; verify encoder')
        self.c=condition.copy(); self.seed=seed; self.event_id=event_id; self.corrupt_fn=corrupt_fn
        require((self.c['corruption']=='clean')==(self.c['severity']==0) and 0<=self.c['severity']<=5,'Invalid condition')
        require(not self.c['severity'] or corrupt_fn is not None,'Missing corruption function')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; p=(self.root/r['path']).resolve(); p.relative_to(self.root)
        with Image.open(p) as im: img=im.convert('RGB')
        if self.c['severity']:
            size=img.size; img=self.corrupt_fn(img,self.c['corruption'],self.c['severity'],stable_seed(self.seed,r['image_id'],self.event_id))
            require(isinstance(img,Image.Image) and img.mode=='RGB' and img.size==size,'Invalid corruption output')
        img=img.resize((self.size,self.size),Image.Resampling.BICUBIC)
        x=torch.from_numpy(np.array(img,copy=True)).permute(2,0,1).contiguous().float().div_(255.)
        return (x-self.mean)/self.std, str(r['image_id'])

def model_tensor_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        a=v.detach().cpu().contiguous(); h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(tuple(a.shape)).encode()); h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

@dataclass
class FeatureBatch:
    ids: np.ndarray
    group_ids: np.ndarray
    features: np.ndarray
    metadata: dict

class FrozenFeatureExtractor:
    def __init__(self,model,device,encoder_sha,expected_dim=192,batch_size=64):
        self.device=torch.device(device); self.model=model.to(self.device).eval().requires_grad_(False)
        self.encoder_sha=encoder_sha; self.expected_dim=int(expected_dim); self.batch_size=int(batch_size)
        self.tensor_sha=model_tensor_hash(self.model)
    def verify_unchanged(self):
        require(not self.model.training and not any(p.requires_grad for p in self.model.parameters()) and model_tensor_hash(self.model)==self.tensor_sha,'Monitoring encoder changed')
    @torch.inference_mode()
    def extract(self,root,frame,cfg,condition,seed,event_id,corrupt_fn=None):
        ds=MonitoringImages(root,frame,cfg,condition,seed,event_id,corrupt_fn)
        loader=DataLoader(ds,batch_size=self.batch_size,shuffle=False,num_workers=0,pin_memory=self.device.type=='cuda')
        self.model.eval(); chunks=[]; ids=[]
        if self.device.type=='cuda': torch.cuda.synchronize(self.device)
        t=time.perf_counter()
        for x,bids in loader:
            # Explicit float32 encoder inference, not training AMP. Pooled pre-logits, never probabilities.
            with torch.autocast(device_type=self.device.type,enabled=False):
                z=self.model.forward_head(self.model.forward_features(x.to(self.device)),pre_logits=True).float()
                require(z.ndim==2 and z.shape==(len(bids),self.expected_dim),'Unexpected pre-logits shape')
                norm=torch.linalg.vector_norm(z,dim=1,keepdim=True)
                require(torch.isfinite(z).all().item() and (norm>1e-12).all().item(),'Nonfinite or zero embedding')
                chunks.append((z/norm).cpu().numpy()); ids.extend(bids)
        if self.device.type=='cuda': torch.cuda.synchronize(self.device)
        elapsed=time.perf_counter()-t; z=np.concatenate(chunks).astype(np.float32,copy=False)
        require(ids==frame.image_id.astype(str).tolist(),'Embedding order mismatch')
        return FeatureBatch(np.asarray(ids,dtype=str),frame.group_id.astype(str).to_numpy(dtype=str),z,dict(encoder_sha256=self.encoder_sha,encoder_tensor_sha256=self.tensor_sha,dimension=self.expected_dim,precision='float32',normalization='l2',batch_size=self.batch_size,extraction_seconds=elapsed))

def save_batch(path,batch,identity):
    """Content-addressed cache: NPZ plus verified sidecar; no pickle."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); side=path.with_suffix('.json')
    require(not path.exists() and not side.exists(),'Existing cache: load/verify instead of overwrite')
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('wb') as f: np.savez_compressed(f,ids=batch.ids,group_ids=batch.group_ids,features=batch.features)
        os.replace(tmp,path)
        from .model_registry import atomic_json
        atomic_json(side,dict(identity=identity,npz_sha256=sha(path),metadata=batch.metadata))
    finally: tmp.unlink(missing_ok=True)

def load_batch(path,identity):
    path=Path(path); side=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    require(side['identity']==identity and sha(path)==side['npz_sha256'],'Cache identity/hash mismatch')
    with np.load(path,allow_pickle=False) as d:
        ids=d['ids']; groups=d['group_ids']; x=d['features']
    require(x.ndim==2 and x.dtype==np.float32 and len(ids)==len(groups)==len(x) and len(set(ids))==len(ids) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=2e-5),'Invalid cached features')
    return FeatureBatch(ids,groups,x,side['metadata'])
