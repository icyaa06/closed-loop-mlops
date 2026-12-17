"""NB12: read-only detector benchmark. No fitting or retraining."""
import math
import numpy as np
import pandas as pd
from .features import sample_groups, fingerprint, require

SCENARIOS=('no_drift','abrupt','gradual','recurring')
SEEDS=(7,17,27)
EPISODES={'no_drift':(), 'abrupt':((4,12),), 'gradual':((4,12),), 'recurring':((2,3),(5,6),(8,9),(11,12))}
CLEAN={'corruption':'clean','severity':0,'mix_high_fraction':None}

def sampling_seed(seed,batch):
    return int(seed)+110000+1000*int(batch)

def select_window(frame,seed,batch):
    require(set(frame.role)=={'adaptation_stream'} and set(frame.batch_id)=={batch},'Invalid adaptation window')
    q=sample_groups(frame,18,8,sampling_seed(seed,batch))
    require(len(q)==144 and q.group_id.nunique()==18,'Sample size changed')
    return q

def episode_id(scenario,batch):
    for i,(start,end) in enumerate(EPISODES[scenario],1):
        if start<=batch<=end: return i
    return None

def condition_for(event):
    return {k:event[k] for k in CLEAN}

def make_plan(windows,events):
    """Frozen scenarios from NB10, no score-dependent selection."""
    rows=[]; samples={}
    for seed in SEEDS:
        for b in range(1,13):
            f=windows[seed]; q=select_window(f[f.batch_id==b],seed,b)
            samples[(seed,b)]=q
        for sc in SCENARIOS:
            es=events[seed][sc]; require(len(es)==12,'Invalid schedule length')
            for b,e in enumerate(es,1):
                require(e['batch_id']==b and e['event_id']==f'window_{b:03d}','Invalid event identity')
                c=condition_for(e); ep=episode_id(sc,b)
                require((c['corruption']!='clean')==(ep is not None),'Unexpected visual truth')
                require((c['severity']==0)==(ep is None),'Unexpected severity')
                if sc=='gradual' and ep is not None:
                    require(c==dict(corruption='blur',severity=2,mix_high_fraction=(b-4)/8),'Gradual protocol changed')
                rows.append(dict(stream_seed=seed,scenario=sc,batch_id=b,event_id=e['event_id'],condition=c,episode_id=ep,visual_positive=ep is not None))
    require(len(rows)==144 and sum(r['visual_positive'] for r in rows)==78,'Unexpected matrix counts')
    return rows,samples

def packet_identity(design_sha,seed,batch,condition,frame):
    return dict(design_sha256=design_sha,stream_seed=int(seed),batch_id=int(batch),event_id=f'window_{batch:03d}',sampling_seed=sampling_seed(seed,batch),condition=condition,ids=frame.image_id.astype(str).tolist(),group_ids=frame.group_id.astype(str).tolist(),paths=frame.path.astype(str).tolist())

def checked_packet(packet,identity,threshold):
    require(packet['identity']==identity,'Cached identity mismatch')
    body={k:v for k,v in packet.items() if k!='packet_sha256'}
    require(packet['packet_sha256']==fingerprint(body),'Cached packet hash mismatch')
    r=packet['result']; v=r['score']; require(math.isfinite(v) and v>=0 and r['threshold']==threshold and r['detected']==(v>threshold) and r['n_query']==144 and r['n_ref']==512,'Invalid frozen detector result')
    for k in ('latency_ms','extraction_seconds','monitoring_seconds'):
        require(math.isfinite(r[k]) and r[k]>=0,'Invalid timing')
    require(abs(r['monitoring_seconds']-r['extraction_seconds']-r['latency_ms']/1000)<1e-8,'Invalid total latency')
    return r

def safe_div(a,b): return float(a/b) if b else None

def confusion_metrics(truth,pred):
    y=np.asarray(truth,dtype=bool); p=np.asarray(pred,dtype=bool)
    require(y.ndim==p.ndim==1 and y.shape==p.shape,'Truth/prediction mismatch')
    tp=int((y&p).sum()); fp=int((~y&p).sum()); tn=int((~y&~p).sum()); fn=int((y&~p).sum())
    return dict(windows=len(y),positive=tp+fn,negative=fp+tn,tp=tp,fp=fp,tn=tn,fn=fn,recall=safe_div(tp,tp+fn),detection_rate=safe_div(tp,tp+fn),fpr=safe_div(fp,fp+tn),precision=safe_div(tp,tp+fp),specificity=safe_div(tn,tn+fp),fnr=safe_div(fn,fn+tp),f1=safe_div(2*tp,2*tp+fp+fn),accuracy=safe_div(tp+tn,len(y)),alarm_rate=safe_div(tp+fp,len(y)))

def episode_metrics(d):
    rows=[]
    for (seed,sc),g in d.groupby(['stream_seed','scenario'],sort=True):
        require(g.batch_id.is_unique and set(g.batch_id)==set(range(1,13)),'Incomplete episode stream')
        for i,(start,end) in enumerate(EPISODES[sc],1):
            e=g[g.batch_id.between(start,end)].sort_values('batch_id')
            require(e.visual_positive.all(),'Episode truth mismatch')
            alarms=e.loc[e.detected,'batch_id'].tolist(); first=int(alarms[0]) if alarms else None
            rows.append(dict(stream_seed=int(seed),scenario=sc,episode_id=i,onset=start,end=end,duration=end-start+1,detected=bool(alarms),first_alarm=first,delay_windows=None if first is None else first-start,missed=not alarms,right_censored=not alarms,alarm_windows=len(alarms),repeated_alarms=max(0,len(alarms)-1)))
    return pd.DataFrame(rows,columns=['stream_seed','scenario','episode_id','onset','end','duration','detected','first_alarm','delay_windows','missed','right_censored','alarm_windows','repeated_alarms'])

def summarize(d,episodes,by):
    rows=[]
    groups=d.groupby(by[0] if len(by)==1 else by,sort=True) if by else [((),d)]
    for k,g in groups:
        keys=dict(zip(by,k if isinstance(k,tuple) else (k,)))
        e=episodes
        for col,val in keys.items(): e=e[e[col]==val]
        det=e[e.detected] if len(e) else e
        delays=det.delay_windows.dropna().to_numpy(float)
        rows.append(dict(**keys,**confusion_metrics(g.visual_positive,g.detected),episodes=len(e),episodes_detected=len(det),episodes_missed=len(e)-len(det),episode_detection_rate=safe_div(len(det),len(e)),mean_delay_detected_windows=float(delays.mean()) if len(delays) else None,median_delay_detected_windows=float(np.median(delays)) if len(delays) else None,repeated_episode_alarms=int(e.repeated_alarms.sum()),mean_extraction_seconds=float(g.extraction_seconds.mean()),mean_kernel_ms=float(g.latency_ms.mean()),mean_monitoring_seconds=float(g.monitoring_seconds.mean()),p95_monitoring_seconds=float(g.monitoring_seconds.quantile(.95)),max_observed_reserved_vram_mib=float(g.peak_reserved_vram_mib.max()),max_observed_rss_mib=float(g.process_rss_mib.max())))
    return pd.DataFrame(rows)

def class_mix(frame,reference):
    """Reporting only, never an input to score or sampling."""
    p=np.bincount(frame.label.to_numpy(dtype=int),minlength=43).astype(float); q=np.bincount(reference.label.to_numpy(dtype=int),minlength=43).astype(float)
    require(len(p)==len(q)==43 and p.sum()>0 and q.sum()>0,'Invalid class support')
    p/=p.sum(); q/=q.sum(); nz=p[p>0]
    return dict(class_count=int((p>0).sum()),class_entropy=float(-(nz*np.log(nz)).sum()),class_tv_reference=float(.5*np.abs(p-q).sum()),dominant_class_share=float(p.max()))
