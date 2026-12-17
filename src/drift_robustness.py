"""NB12b: image-only alternatives to global embedding MMD. Development selection only."""
import hashlib, json, time, os, uuid
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from .features import MonitoringImages, require, sample_groups, fingerprint
from .drift_detection import MMDDetector, bandwidth

METHODS=('visual_mmd','residual_mmd','hybrid_mmd')
CONDITIONS={'clean':dict(corruption='clean',severity=0,mix_high_fraction=None),
            **{name:dict(corruption=c,severity=s,mix_high_fraction=None) for name,c,s in [('blur1','blur',1),('blur2','blur',2),('brightness3','brightness',3),('noise2','gaussian_noise',2)]}}
NAMES=('lum_mean','lum_std','lum_q05','lum_q25','lum_q50','lum_q75','lum_q95','dark_fraction','saturation_mean','saturation_std','gradient_abs','gradient_relative','laplacian_abs','laplacian_relative','highpass_mad','coarse_gradient','coarse_gradient_relative','fine_coarse_ratio')

def visual_features(rgb):
    """RGB [0,1] after identical monitoring resize; no labels, class, or corruption metadata."""
    a=np.asarray(rgb,dtype=np.float64)
    require(a.ndim==3 and a.shape[2]==3 and min(a.shape[:2])>=4 and np.isfinite(a).all() and a.min()>=-1e-5 and a.max()<=1+1e-5,'Invalid RGB input')
    a=np.clip(a,0,1); y=a@np.array([.299,.587,.114]); sat=a.max(2)-a.min(2); std=float(y.std()); eps=.02
    grad=(np.abs(np.diff(y,axis=0)).mean()+np.abs(np.diff(y,axis=1)).mean())/2
    center=y[1:-1,1:-1]; lap=4*center-y[:-2,1:-1]-y[2:,1:-1]-y[1:-1,:-2]-y[1:-1,2:]
    lp=float(np.abs(lap).mean()); mad=float(np.median(np.abs(lap-np.median(lap))))
    h,w=y.shape; coarse=y[:h//2*2,:w//2*2].reshape(h//2,2,w//2,2).mean(axis=(1,3))
    cg=(np.abs(np.diff(coarse,axis=0)).mean()+np.abs(np.diff(coarse,axis=1)).mean())/2
    result=np.array([y.mean(),std,*np.quantile(y,[.05,.25,.5,.75,.95]),(y<.15).mean(),sat.mean(),sat.std(),grad,grad/(std+eps),lp,lp/(std+eps),mad,cg,cg/(std+eps),grad/(cg+eps)],dtype=np.float64)
    require(len(result)==len(NAMES) and np.isfinite(result).all(),'Invalid visual feature'); return result

@torch.inference_mode()
def extract_both(encoder,root,frame,cfg,condition,seed,event_id,corrupt_fn):
    """Same pixels and float32 pooled features as NB11. One image read, both feature types."""
    ds=MonitoringImages(root,frame,cfg,condition,seed,event_id,corrupt_fn)
    loader=DataLoader(ds,batch_size=encoder.batch_size,shuffle=False,num_workers=0,pin_memory=encoder.device.type=='cuda')
    deep=[]; visual=[]; ids=[]; mean=torch.tensor(cfg['mean']).view(1,3,1,1); std=torch.tensor(cfg['std']).view(1,3,1,1)
    if encoder.device.type=='cuda': torch.cuda.synchronize(encoder.device)
    t=time.perf_counter(); td=0.; tv=0.
    for x,bids in loader:
        ts=time.perf_counter()
        with torch.autocast(device_type=encoder.device.type,enabled=False):
            z=encoder.model.forward_head(encoder.model.forward_features(x.to(encoder.device)),pre_logits=True).float()
            norms=torch.linalg.vector_norm(z,dim=1,keepdim=True)
            require(z.shape==(len(bids),encoder.expected_dim) and torch.isfinite(z).all().item() and (norms>1e-12).all().item(),'Invalid deep features')
            deep.append((z/norms).cpu().numpy())
        td+=time.perf_counter()-ts; ts=time.perf_counter()
        # Process one image at a time to bound CPU RAM.
        for image in x:
            rgb=(image.unsqueeze(0)*std+mean).squeeze(0).permute(1,2,0).numpy()
            visual.append(visual_features(rgb))
        tv+=time.perf_counter()-ts; ids.extend(bids)
    elapsed=time.perf_counter()-t
    require(ids==frame.image_id.astype(str).tolist(),'Feature order mismatch')
    return np.concatenate(deep),np.stack(visual),dict(extraction_seconds=elapsed,deep_seconds=td,visual_seconds=tv)

def group_split(frame,seed=12071):
    require(set(frame.role)=={'drift_calibration'} and frame.group_id.nunique()==56,'Expected 56 calibration groups')
    groups=np.array(sorted(frame.group_id.astype(str).unique())); order=np.random.default_rng(seed).permutation(groups)
    fit=frame[frame.group_id.astype(str).isin(order[:28])].sort_values('image_id').reset_index(drop=True)
    select=frame[frame.group_id.astype(str).isin(order[28:])].sort_values('image_id').reset_index(drop=True)
    require(len(fit)==len(select)==840 and not set(fit.group_id)&set(select.group_id),'Calibration group split invalid')
    return fit,select

def sample_indices(frame,count,seed):
    lookup={v:i for i,v in enumerate(frame.image_id.astype(str))}; seeds=np.random.SeedSequence(seed).generate_state(count)
    return [np.array([lookup[i] for i in sample_groups(frame,18,8,int(s)).image_id.astype(str)],dtype=int) for s in seeds]

def fit_transforms(deep,visual):
    # Unsupervised reference-only prototypes; no true or predicted class labels.
    # Fixed K avoids tuning on observed stream results.
    centers=KMeans(n_clusters=8,random_state=12081,n_init=10,algorithm='lloyd').fit(np.asarray(deep,dtype=np.float64)).cluster_centers_
    med=np.median(visual,axis=0); scale=np.quantile(visual,.75,axis=0)-np.quantile(visual,.25,axis=0)
    scale=np.maximum(scale,1e-3)
    return dict(centers=centers.tolist(),visual_median=med.tolist(),visual_scale=scale.tolist(),feature_names=list(NAMES),visual_clip=8.)

def transform(deep,visual,params):
    d=np.asarray(deep,dtype=np.float64); v=np.asarray(visual,dtype=np.float64); c=np.asarray(params['centers']); med=np.asarray(params['visual_median']); scale=np.asarray(params['visual_scale'])
    require(d.ndim==v.ndim==2 and len(d)==len(v) and d.shape[1]==c.shape[1] and v.shape[1]==len(NAMES) and np.isfinite(d).all() and np.isfinite(v).all(),'Invalid transform input')
    # Subtract nearest frozen reference prototype: approximate semantic nuisance removal.
    # Unlike matching true class proportions, this is available during monitoring.
    nearest=np.argmin((d*d).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*d@c.T,axis=1)
    return np.clip((v-med)/scale,-params['visual_clip'],params['visual_clip']), d-c[nearest]

def fit_detectors(ref_deep,ref_visual,cal_deep,cal_visual,windows,encoder_sha):
    params=fit_transforms(ref_deep,ref_visual); vr,dr=transform(ref_deep,ref_visual,params); vc,dc=transform(cal_deep,cal_visual,params)
    refs={'visual_mmd':vr,'residual_mmd':dr}; pools={'visual_mmd':vc,'residual_mmd':dc}; models={}; scores={}
    for name in refs:
        model=MMDDetector(refs[name],bandwidth(refs[name]),encoder_sha,144)
        scores[name]=model.fit_clean(pools[name],windows,.95); require(model.threshold>0,'Degenerate null threshold')
        models[name]=model
    hybrid=np.maximum(scores['visual_mmd']/models['visual_mmd'].threshold,scores['residual_mmd']/models['residual_mmd'].threshold)
    scores['hybrid_mmd']=hybrid
    state=dict(schema=1,encoder_sha256=encoder_sha,query_size=144,transform=params,models={k:dict(reference=v.reference.tolist(),sigma2=v.sigma2,threshold=v.threshold) for k,v in models.items()},hybrid_threshold=float(np.quantile(hybrid,.95,method='higher')),decision='score > threshold',nominal_fpr=.05)
    return state,scores

class RobustDetector:
    def __init__(self,state):
        self.state=state; self.encoder_sha=state['encoder_sha256']; require(state['schema']==1 and state['query_size']==144 and state['decision']=='score > threshold','Invalid detector state')
        self.models={k:MMDDetector(v['reference'],v['sigma2'],self.encoder_sha,144,v['threshold']) for k,v in state['models'].items()}
        require(set(self.models)==set(METHODS[:2]) and all(m.threshold>0 for m in self.models.values()) and state['hybrid_threshold']>0,'Invalid thresholds')
    def detect(self,deep,visual,*,encoder_sha256):
        require(encoder_sha256==self.encoder_sha,'Wrong encoder identity')
        t=time.perf_counter(); v,d=transform(deep,visual,self.state['transform']); transform_ms=(time.perf_counter()-t)*1000
        out={}
        for name,x in [('visual_mmd',v),('residual_mmd',d)]:
            r=self.models[name].detect(x,encoder_sha256=encoder_sha256)
            out[name]=dict(score=r['score'],threshold=r['threshold'],detected=r['detected'],latency_ms=r['latency_ms'])
        t=time.perf_counter(); score=max(out[k]['score']/out[k]['threshold'] for k in METHODS[:2]); th=self.state['hybrid_threshold']
        out['hybrid_mmd']=dict(score=float(score),threshold=th,detected=bool(score>th),latency_ms=sum(out[k]['latency_ms'] for k in METHODS[:2])+(time.perf_counter()-t)*1000)
        for v in out.values(): v['latency_ms']+=transform_ms
        return out

def recommend(rows):
    """Frozen selection rule: no NB12 outcomes are inputs. Each method needs FPR<=10%, TPR>=60%, each corruption >=30%."""
    eligible=[r for r in rows if r['fpr']<=.10 and r['tpr']>=.60 and r['min_condition_tpr']>=.30]
    if not eligible: return dict(status='no_eligible_configuration',selected=None,reason='No alternative meets development selection criteria')
    best=sorted(eligible,key=lambda r:(-r['balanced_accuracy'],r['fpr'],-r['min_condition_tpr'],METHODS.index(r['method'])))[0]
    return dict(status='development_candidate',selected=best['method'],reason='Highest balanced accuracy among eligible alternatives; tie: lower FPR, higher minimum condition TPR, fixed method order')

def digest_arrays(deep,visual):
    h=hashlib.sha256()
    for a in [deep,visual]:
        a=np.ascontiguousarray(a); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def save_cache(path,identity,deep,visual,meta):
    path=Path(path); require(not path.exists(),'Cache exists'); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('wb') as f: np.savez_compressed(f,deep=deep,visual=visual,metadata=np.array(json.dumps(dict(identity=identity,meta=meta,arrays_sha256=digest_arrays(deep,visual)),sort_keys=True,allow_nan=False)))
        os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)

def load_cache(path,identity):
    with np.load(path,allow_pickle=False) as f:
        deep=f['deep']; visual=f['visual']; m=json.loads(str(f['metadata'].item()))
    require(m['identity']==identity and digest_arrays(deep,visual)==m['arrays_sha256'] and len(deep)==len(visual)==len(identity['ids']) and deep.ndim==visual.ndim==2 and visual.shape[1]==len(NAMES) and np.isfinite(deep).all() and np.isfinite(visual).all() and np.allclose(np.linalg.norm(deep,axis=1),1,atol=2e-5),'Feature cache invalid')
    return deep,visual,m['meta']
