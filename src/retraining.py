"""Reusable candidate training; no gate decisions, no test access, no replay."""
from pathlib import Path
import gc, hashlib, random, time, os, uuid
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score, balanced_accuracy_score
import psutil
from .model_registry import sha256_file

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def stable_seed(seed, image_id, event_id):
    return int.from_bytes(hashlib.sha256(f'{seed}|{image_id}|{event_id}'.encode()).digest()[:4],'big')

class Signs(Dataset):
    def __init__(self, root, frame, config, *, allowed_role, seed, event_id, corruption='clean', severity=0, corrupt_fn=None):
        if len(frame)==0 or set(frame.role)!={allowed_role} or not frame.image_id.is_unique: raise ValueError('Invalid or mixed data role')
        if allowed_role not in {'adaptation_stream','initial_val','gate_val','drift_calibration'}: raise ValueError('Role not permitted here')
        if not 0<=severity<=5: raise ValueError('Invalid severity')
        if severity and corrupt_fn is None: raise ValueError('Nonzero severity requires actual corruption function')
        self.root=Path(root).resolve(); self.rows=frame[['path','image_id','label']].to_dict('records')
        self.size=int(config['image_size']); self.mean=torch.tensor(config['mean']).view(3,1,1); self.std=torch.tensor(config['std']).view(3,1,1)
        if config['interpolation']!='bicubic': raise ValueError('Verify preprocessing for new architecture')
        self.seed=seed; self.event_id=event_id; self.corruption=corruption; self.severity=severity; self.corrupt_fn=corrupt_fn
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; path=(self.root/r['path']).resolve(); path.relative_to(self.root)
        with Image.open(path) as im: img=im.convert('RGB')
        if self.severity:
            size=img.size; img=self.corrupt_fn(img,self.corruption,self.severity,stable_seed(self.seed,r['image_id'],self.event_id))
            if not isinstance(img,Image.Image) or img.mode!='RGB' or img.size!=size: raise ValueError('Corruption violated PIL RGB contract')
        img=img.resize((self.size,self.size),Image.Resampling.BICUBIC)
        x=torch.from_numpy(np.array(img,copy=True)).permute(2,0,1).contiguous().float().div_(255.)
        return (x-self.mean)/self.std, int(r['label'])

def loader(ds,batch,seed,shuffle,device):
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(seed),drop_last=False)

def load_model(path, config, device):
    import timm
    m=timm.create_model(config['model'],pretrained=False,num_classes=config['num_classes'])
    m.load_state_dict(load_file(str(path)),strict=True)
    return m.to(device)

def synchronize(device):
    if device.type=='cuda': torch.cuda.synchronize(device)

def release(device):
    gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()

def fit_candidate(model, ds, *, device, batch_size, epochs, lr, weight_decay, clip_norm, seed):
    if epochs<1 or lr<=0 or batch_size<1 or clip_norm<=0: raise ValueError('Invalid hyperparameters')
    if not len(ds): raise ValueError('Empty adaptation data')
    model.train(); model.requires_grad_(True)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    amp=device.type=='cuda'; scaler=torch.amp.GradScaler('cuda',enabled=amp,init_scale=1024.)
    loss_fn=torch.nn.CrossEntropyLoss(); proc=psutil.Process(); rows=[]
    for epoch in range(1,epochs+1):
        es=seed+10000*epoch; seed_all(es); dl=loader(ds,batch_size,es,True,device)
        synchronize(device)
        if amp: torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter(); seen=correct=skips=steps=0; total=0.; rss=proc.memory_info().rss; min_ram=psutil.virtual_memory().available
        for x,y in dl:
            x=x.to(device,non_blocking=amp); y=y.to(device,non_blocking=amp); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                logits=model(x); loss=loss_fn(logits,y)
            if not torch.isfinite(loss).item(): raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip_norm,error_if_nonfinite=False)
            if torch.isfinite(norm).item(): scaler.step(opt)
            else: skips+=1
            scaler.update(); steps+=1; seen+=len(y); total+=loss.detach().item()*len(y); correct+=(logits.detach().argmax(1)==y).sum().item()
            rss=max(rss,proc.memory_info().rss); min_ram=min(min_ram,psutil.virtual_memory().available)
        synchronize(device); seconds=time.perf_counter()-start
        if seen!=len(ds) or skips==steps: raise RuntimeError('Incomplete or invalid epoch')
        row=dict(epoch=epoch,train_loss=total/seen,train_accuracy=correct/seen,train_seconds=seconds,images=seen,
                 optimizer_steps=steps-skips,skipped_steps=skips,peak_allocated_vram_mib=torch.cuda.max_memory_allocated(device)/2**20 if amp else None,
                 peak_reserved_vram_mib=torch.cuda.max_memory_reserved(device)/2**20 if amp else None,
                 observed_process_rss_mib=rss/2**20,min_available_ram_mib=min_ram/2**20)
        rows.append(row); print(f"Retrain epoch {epoch}/{epochs}: loss={row['train_loss']:.4f}, acc={row['train_accuracy']:.4f}, seconds={seconds:.1f}, skips={skips}",flush=True)
    if any(not torch.isfinite(t).all().item() for t in model.state_dict().values() if t.is_floating_point()): raise FloatingPointError('Nonfinite candidate weights')
    return rows

def save_candidate(model,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        save_file({k:v.detach().to('cpu',copy=True).contiguous() for k,v in model.state_dict().items()},str(tmp))
        os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)
    return sha256_file(path)

@torch.inference_mode()
def evaluate(model, ds, *, device, batch_size, num_classes):
    model.eval(); amp=device.type=='cuda'; truth=[]; pred=[]; total=0.
    synchronize(device); start=time.perf_counter()
    for x,y in loader(ds,batch_size,0,False,device):
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
            logits=model(x.to(device,non_blocking=amp)); loss=torch.nn.functional.cross_entropy(logits,y.to(device,non_blocking=amp))
        if not torch.isfinite(loss).item(): raise FloatingPointError('Nonfinite evaluation loss')
        total+=loss.item()*len(y); truth.extend(y.tolist()); pred.extend(logits.argmax(1).cpu().tolist())
    synchronize(device); seconds=time.perf_counter()-start
    a=np.asarray(truth); b=np.asarray(pred)
    if len(a)!=len(ds): raise RuntimeError('Incomplete evaluation')
    return dict(loss=total/len(a),accuracy=float((a==b).mean()),macro_f1=float(f1_score(a,b,labels=list(range(num_classes)),average='macro',zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(a,b)),images=len(a),validation_seconds=seconds),a,b
