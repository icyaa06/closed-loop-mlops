"""Development-only retraining sensitivity; no deployment or official test access."""
import json, time, uuid
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from .controlled_pilot import CLEAN, condition, data_for, checked_eval, THRESHOLDS
from .retraining import seed_all, load_model, fit_candidate, save_candidate, release
from .experiment_state import fingerprint
from .model_registry import sha256_file, atomic_json
from .experiment_logger import atomic_csv
from .validation_gates import decide_gate

CONFIGS = {'A': {'lr':1e-4,'epochs':2}, 'B': {'lr':5e-5,'epochs':2},
           'C': {'lr':1e-5,'epochs':2}, 'D': {'lr':5e-5,'epochs':1}, 'E': {'lr':1e-5,'epochs':1}}
WINDOW_IDS = (1,2,5,8)

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def subgroup_scores(y,p,classes,n_classes=43):
    y=np.asarray(y); p=np.asarray(p); labels=set(map(int,classes))
    if y.shape!=p.shape or y.ndim!=1 or not len(y): raise ValueError('Invalid predictions')
    mask=np.isin(y, list(labels)); correct=y==p
    out={}
    for name,m in [('present',mask),('absent',~mask)]:
        out[name+'_n']=int(m.sum())
        out[name+'_accuracy']=float(correct[m].mean()) if m.any() else None
        # Mean recall over classes represented in this subgroup, not global macro F1.
        unique=np.unique(y[m]); out[name+'_mean_recall']=float(np.mean([correct[y==i].mean() for i in unique])) if len(unique) else None
    pr,rc,f1,sup=precision_recall_fscore_support(y,p,labels=list(range(n_classes)),zero_division=0)
    out['per_class']=[dict(label=i,present_in_window=i in labels,precision=float(pr[i]),recall=float(rc[i]),f1=float(f1[i]),support=int(sup[i])) for i in range(n_classes)]
    return out

def compare(base, cand, classes):
    # Predictions must be aligned to the identical calibration population.
    y=np.asarray(base['truth']); p=np.asarray(base['pred']); q=np.asarray(cand['pred'])
    if not np.array_equal(y,cand['truth']): raise ValueError('Prediction order mismatch')
    a=subgroup_scores(y,p,classes); b=subgroup_scores(y,q,classes)
    out={k:100*(cand['metrics'][k]-base['metrics'][k]) for k in ('accuracy','macro_f1','balanced_accuracy')}
    for k in ('present_accuracy','absent_accuracy','present_mean_recall','absent_mean_recall'):
        out[k]=None if a[k] is None else 100*(b[k]-a[k])
    return out,a,b

def eval_packet(model,root,frame,cfg,seed,c,device):
    if set(frame.role)!={'drift_calibration'}: raise ValueError('Sensitivity must use calibration only')
    tag='sensitivity_'+fingerprint(c)[:16] if c!=CLEAN else 'sensitivity_clean'
    m,y,p=checked_eval(model,root,frame,cfg,'drift_calibration',seed,tag,c,device)
    return dict(metrics=m,truth=y.tolist(),pred=p.tolist())

def run_trial(root,initial,initial_sha,cfg,device,seed,window,event,cal,base,setting,candidate_dir):
    if sha256_file(initial)!=initial_sha: raise ValueError('Initial checkpoint changed')
    if set(window.role)!={'adaptation_stream'} or set(cal.role)!={'drift_calibration'}: raise ValueError('Invalid roles')
    if set(window.image_id)&set(cal.image_id) or set(window.group_id)&set(cal.group_id): raise ValueError('Leakage')
    classes=sorted(map(int,window.label.unique())); c=condition(event); es=seed+1000*event['batch_id']
    seed_all(es); model=load_model(initial,cfg,device)
    start=time.perf_counter()
    try:
        train=data_for(root,window,cfg,'adaptation_stream',seed,event['event_id'],c)
        hist=fit_candidate(model,train,device=device,batch_size=cfg['batch_size'],epochs=setting['epochs'],lr=setting['lr'],weight_decay=cfg['weight_decay'],clip_norm=cfg['clip_norm'],seed=es)
        clean=eval_packet(model,root,cal,cfg,seed,CLEAN,device)
        shift=clean if c==CLEAN else eval_packet(model,root,cal,cfg,seed,c,device)
        path=Path(candidate_dir)/(event['event_id']+'_'+uuid.uuid4().hex+'.safetensors')
        digest=save_candidate(model,path)
    finally: del model; release(device)
    dc,bc,ac=compare(base['clean'],clean,classes); ds,bs,ass=compare(base['shifted'],shift,classes)
    # Hypothetical one-step checks on calibration only, not actual gate decisions.
    gate=decide_gate('local_gate',clean['metrics'],base['clean']['metrics'],base['clean']['metrics'],shift['metrics'],base['shifted']['metrics'],**THRESHOLDS)
    row=dict(window=int(event['batch_id']),event_id=event['event_id'],corruption=c['corruption'],severity=c['severity'],lr=setting['lr'],epochs=setting['epochs'],train_images=len(window),train_groups=int(window.group_id.nunique()),train_classes=len(classes),clean_acc_delta_pp=dc['accuracy'],clean_f1_delta_pp=dc['macro_f1'],shift_acc_delta_pp=ds['accuracy'],shift_f1_delta_pp=ds['macro_f1'],clean_present_delta_pp=dc['present_accuracy'],clean_absent_delta_pp=dc['absent_accuracy'],shift_present_delta_pp=ds['present_accuracy'],shift_absent_delta_pp=ds['absent_accuracy'],clean_present_recall_delta_pp=dc['present_mean_recall'],clean_absent_recall_delta_pp=dc['absent_mean_recall'],shift_present_recall_delta_pp=ds['present_mean_recall'],shift_absent_recall_delta_pp=ds['absent_mean_recall'],clean_present_n=ac['present_n'],clean_absent_n=ac['absent_n'],passes_all_checks=gate['accepted'],reason=gate['reason'],training_seconds=sum(x['train_seconds'] for x in hist),evaluation_seconds=clean['metrics']['validation_seconds']+(0 if c==CLEAN else shift['metrics']['validation_seconds']),total_seconds=time.perf_counter()-start,skipped_steps=sum(x['skipped_steps'] for x in hist),peak_reserved_vram_mib=max(x['peak_reserved_vram_mib'] or 0 for x in hist),peak_training_rss_mib=max(x['observed_process_rss_mib'] for x in hist))
    return dict(row=row,history=hist,candidate=dict(path=path.relative_to(root).as_posix(),sha256=digest),baseline_clean=base['clean']['metrics'],baseline_shifted=base['shifted']['metrics'],candidate_clean=clean,candidate_shifted=shift,subgroups=dict(clean_before=bc,clean_after=ac,shift_before=bs,shift_after=ass),gate_checks_calibration=gate,window_labels=classes)

def summarize(frame):
    if len(frame)!=20 or frame.duplicated(['configuration','window']).any() or set(frame.configuration)!=set(CONFIGS): raise ValueError('Expected complete 5 x 4 design')
    rows=[]
    for name,g in frame.groupby('configuration'):
        if set(g.window)!=set(WINDOW_IDS): raise ValueError('Incomplete windows')
        d=g[g.corruption!='clean']; assert len(d)==3
        # Predeclared screening: conservative averages, positive gains on >=2 shifted windows,
        # and >=1 shifted window meeting all original gate criteria. Clean window contributes to retention.
        row=dict(configuration=name,lr=float(g.lr.iloc[0]),epochs=int(g.epochs.iloc[0]),mean_clean_acc_delta_pp=float(g.clean_acc_delta_pp.mean()),mean_clean_f1_delta_pp=float(g.clean_f1_delta_pp.mean()),worst_clean_acc_delta_pp=float(g.clean_acc_delta_pp.min()),worst_clean_f1_delta_pp=float(g.clean_f1_delta_pp.min()),mean_shift_acc_delta_pp=float(d.shift_acc_delta_pp.mean()),mean_shift_f1_delta_pp=float(d.shift_f1_delta_pp.mean()),positive_shift_windows=int((d.shift_acc_delta_pp>0).sum()),passing_shift_windows=int(d.passes_all_checks.sum()),mean_clean_absent_delta_pp=float(g.clean_absent_delta_pp.mean()),mean_training_seconds=float(g.training_seconds.mean()),total_training_seconds=float(g.training_seconds.sum()))
        row['eligible']=bool(row['mean_clean_acc_delta_pp']>=-1-1e-9 and row['mean_clean_f1_delta_pp']>=-1-1e-9 and row['mean_shift_acc_delta_pp']>0 and row['positive_shift_windows']>=2 and row['passing_shift_windows']>=1)
        rows.append(row)
    summary=pd.DataFrame(rows).sort_values('configuration').reset_index(drop=True)
    eligible=summary[summary.eligible].sort_values(['mean_shift_acc_delta_pp','mean_clean_f1_delta_pp','epochs','configuration'],ascending=[False,False,True,True])
    selected=None if eligible.empty else str(eligible.iloc[0].configuration)
    return summary,selected

def frozen_from_prior(frame,initial_sha):
    g=frame[frame.strategy=='local_gate'].sort_values('batch_id').copy()
    if len(g)!=12 or set(g.batch_id)!=set(range(1,13)) or g.accepted.any() or not (g.deployed_version==0).all() or not (g.deployed_sha256==initial_sha).all(): raise ValueError('Prior local gate is not a frozen trajectory')
    cols=['batch_id','event_id','corruption','severity','clean_accuracy','clean_macro_f1','shifted_accuracy','shifted_macro_f1','deployed_sha256']
    out=g[cols].copy(); out['strategy']='frozen_model'; out['attempts']=0; out['deployments']=0; out['training_seconds']=0.; out['gate_validation_seconds']=0.; out['source']='derived from unchanged M0 diagnostics in prior local gate run; not newly timed'
    return out
