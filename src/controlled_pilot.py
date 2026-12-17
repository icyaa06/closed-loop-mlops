"""Paired controlled development study. No drift detector, no official test access.
One writer per run; a journal commits deployment before separate diagnostic evaluation.
"""
from pathlib import Path
import json, uuid, time, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from .model_registry import sha256_file, atomic_json, ModelRegistry
from .experiment_state import fingerprint, CycleJournal
from .experiment_logger import atomic_csv, StageTimer
from .experiment_runner import run_cycle
from .retraining import Signs, seed_all, load_model, fit_candidate, save_candidate, evaluate, release
from .corruptions import apply_corruption
from .validation_gates import decide_gate, STRATEGIES

LEVELS={'blur':2,'brightness':3,'gaussian_noise':2}
THRESHOLDS=dict(clean_tolerance=.01,min_shift_gain=.01,macro_f1_tolerance=.01)
CLEAN=dict(corruption='clean',severity=0,mix_high_fraction=None)

def schedules(original, proposed):
    """Preserve 12 IDs, use calibration recommendation, repair gradual mixture."""
    expected={'no_drift','abrupt','gradual','recurring'}
    if set(original)!=expected or set(proposed)!=expected: raise ValueError('Unexpected scenario names')
    out={}
    for name in sorted(expected):
        old=original[name]; new=proposed[name]
        if len(old)!=12 or len(new)!=12: raise ValueError('Expected twelve windows')
        events=[]
        for i,(a,b) in enumerate(zip(old,new),1):
            if a['event_id']!=b['event_id'] or a['batch_id']!=i or b['batch_id']!=i or a['corruption']!=b['corruption']:
                raise ValueError('Schedule identity mismatch')
            if not b['scheduled_attempt']: raise ValueError('Every window must trigger a controlled attempt')
            kind=b['corruption']; sev=0 if kind=='clean' else LEVELS[kind]
            mix=None
            if name=='gradual' and i>=4:
                if kind!='blur': raise ValueError('Expected gradual blur')
                sev=2; mix=(i-4)/8
            elif int(b['severity'])!=sev: raise ValueError('Calibration recommendation mismatch')
            events.append(dict(batch_id=i,event_id=b['event_id'],corruption=kind,severity=sev,mix_high_fraction=mix,scheduled_attempt=True))
        out[name]=events
    return out

def condition(event):
    return {k:event[k] for k in CLEAN}

def corruption_for(c):
    fraction=c['mix_high_fraction']
    if fraction is None: return apply_corruption
    if c['corruption']!='blur' or c['severity']!=2 or not 0<=fraction<=1: raise ValueError('Invalid mixture')
    def mix(img,kind,severity,seed):
        # Deterministic image-level Bernoulli assignment, same for all policies.
        u=int.from_bytes(hashlib.sha256(f'mixture|{seed}'.encode()).digest()[:8],'big')/2**64
        return apply_corruption(img,kind,2 if u<fraction else 1,seed)
    return mix

def data_for(root,frame,cfg,role,seed,event_id,c):
    return Signs(root,frame,cfg,allowed_role=role,seed=seed,event_id=event_id,corruption=c['corruption'],severity=c['severity'],corrupt_fn=corruption_for(c))

def check_partition(frame, windows):
    pool=frame.loc[frame.role=='adaptation_stream'].copy()
    keys=['image_id','path','label','group_id']
    if len(windows)!=len(pool) or not windows.image_id.is_unique: raise ValueError('Invalid window population')
    a=pool[keys].sort_values('image_id').reset_index(drop=True)
    b=windows[keys].sort_values('image_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False)
    if set(windows.batch_id)!=set(range(1,13)) or windows.groupby('group_id').batch_id.nunique().max()!=1: raise ValueError('Group split leakage')
    if not (windows.event_id==windows.batch_id.map(lambda i:f'window_{i:03d}')).all(): raise ValueError('Window IDs differ')
    return windows.assign(role='adaptation_stream').sort_values(['batch_id','image_id']).reset_index(drop=True)

def checked_eval(model, root, frame, cfg, role, seed, event_id, c, device):
    ds=data_for(root,frame,cfg,role,seed,event_id,c)
    m,y,p=evaluate(model,ds,device=device,batch_size=cfg['batch_size'],num_classes=cfg['num_classes'])
    if not np.array_equal(y,frame.label.to_numpy()) or len(p)!=len(frame): raise ValueError('Evaluation order mismatch')
    return m,y,p

class DevelopmentEvaluator:
    """Cache only diagnostic metrics, never feed them to gate decisions.
    The initial_val role was used for initial checkpoint selection; not final test.
    """
    def __init__(self,root,out,frame,cfg,device,seed,identity):
        self.root=Path(root); self.out=Path(out); self.frame=frame; self.cfg=cfg; self.device=device; self.seed=seed; self.identity=identity
        if set(frame.role)!={'initial_val'}: raise ValueError('Development evaluator only')
    def get(self,artifact,c,event_id):
        path=self.root/artifact['path']; actual=sha256_file(path)
        if actual!=artifact['sha256']: raise ValueError('Evaluation checkpoint corrupted')
        # Clean results can be reused across cycles. Nonclean uses fixed per-condition seed,
        # shared across strategies and repeated occurrences of same condition.
        key=dict(identity=self.identity,checkpoint_sha256=actual,condition=c,role='initial_val',event_id=event_id)
        tag=fingerprint(key); js=self.out/f'{tag}.json'; csv=self.out/f'{tag}.csv'
        if js.exists():
            d=json.loads(js.read_text(encoding='utf-8'))
            if d['key']!=key or sha256_file(csv)!=d['predictions_sha256']: raise ValueError('Invalid cached diagnostic')
            return d['metrics'],0.,tag
        start=time.perf_counter(); model=load_model(path,self.cfg,self.device)
        try: m,y,p=checked_eval(model,self.root,self.frame,self.cfg,'initial_val',self.seed,event_id,c,self.device)
        finally: del model; release(self.device)
        pr,rc,f1,support=precision_recall_fscore_support(y,p,labels=list(range(self.cfg['num_classes'])),zero_division=0)
        m['per_class']=[dict(label=i,precision=float(pr[i]),recall=float(rc[i]),f1=float(f1[i]),support=int(support[i])) for i in range(len(pr))]
        atomic_csv(pd.DataFrame(dict(image_id=self.frame.image_id,group_id=self.frame.group_id,true_label=y,predicted_label=p)),csv)
        elapsed=time.perf_counter()-start
        atomic_json(js,dict(key=key,metrics=m,predictions_sha256=sha256_file(csv),seconds=elapsed))
        return m,elapsed,tag

def gate_work(root, cfg, device, seed, window, gate_frame, event, strategy, initial_clean, current_clean, candidate_dir, parent_path, timer):
    """Identical training hyperparameters for all arms; gate data never trains model."""
    e=event['event_id']; c=condition(event); event_seed=seed+1000*event['batch_id']
    seed_all(event_seed); model=load_model(parent_path,cfg,device)
    try:
        metrics={}; current_shift=None
        if strategy!='no_gate':
            with timer.measure('validation_seconds'):
                if current_clean is None: current_clean=checked_eval(model,root,gate_frame,cfg,'gate_val',seed,'gate_clean',CLEAN,device)[0]
                current_shift=current_clean if c==CLEAN else checked_eval(model,root,gate_frame,cfg,'gate_val',seed,'gate_'+fingerprint(c)[:16],c,device)[0]
        train=data_for(root,window,cfg,'adaptation_stream',seed,e,c)
        with timer.measure('training_seconds'):
            hist=fit_candidate(model,train,device=device,batch_size=cfg['batch_size'],epochs=2,lr=1e-4,weight_decay=cfg['weight_decay'],clip_norm=cfg['clip_norm'],seed=event_seed)
        cand=Path(candidate_dir)/(e+'_'+uuid.uuid4().hex+'.safetensors')
        with timer.measure('checkpoint_seconds'): digest=save_candidate(model,cand)
        metrics.update(history=hist,train_images=len(window),train_groups=int(window.group_id.nunique()),train_classes=int(window.label.nunique()),candidate_sha256=digest)
        if strategy!='no_gate':
            with timer.measure('validation_seconds'):
                cc=checked_eval(model,root,gate_frame,cfg,'gate_val',seed,'gate_clean',CLEAN,device)[0]
                cs=cc if c==CLEAN else checked_eval(model,root,gate_frame,cfg,'gate_val',seed,'gate_'+fingerprint(c)[:16],c,device)[0]
                decision=decide_gate(strategy,cc,current_clean,initial_clean,cs,current_shift,**THRESHOLDS)
            metrics.update(gate_candidate_clean=cc,gate_current_clean=current_clean,gate_candidate_shifted=cs,gate_current_shifted=current_shift,gate_initial_clean=initial_clean)
        else: decision=decide_gate(strategy,**THRESHOLDS)
        metrics['gate_decision']=decision
        return dict(status='decision',metrics=metrics,candidate_path=cand,accepted=decision['accepted'],reason=decision['reason'],decision_source=strategy)
    finally:
        del model; release(device)

def diagnostic_row(evaluator,initial,record):
    event=record['event']; c=condition(event); reg=record['registry_event']; parent=reg['before']; deployed=record['deployed']
    shift_id='dev_'+fingerprint(c)[:16] if c!=CLEAN else 'dev_clean'
    # Evaluation is AFTER deployment and never used by a policy. Cache entries record actual cost.
    base,bt,btag=evaluator.get(initial,CLEAN,'dev_clean')
    before,pt,ptag=evaluator.get(parent,c,shift_id)
    clean,ct,ctag=evaluator.get(deployed,CLEAN,'dev_clean')
    shifted,st,stag=evaluator.get(deployed,c,shift_id)
    baseline_shift,bst,bstag=evaluator.get(initial,c,shift_id)
    row=dict(batch_id=event['batch_id'],event_id=event['event_id'],corruption=c['corruption'],severity=c['severity'],mix_high_fraction=c['mix_high_fraction'],
             accepted=record['accepted'],reason=record['reason'],deployed_version=record['deployed_version'],deployed_sha256=deployed['sha256'],
             train_images=record['metrics']['train_images'],train_groups=record['metrics']['train_groups'],train_classes=record['metrics']['train_classes'],
             clean_accuracy=clean['accuracy'],clean_macro_f1=clean['macro_f1'],shifted_accuracy=shifted['accuracy'],shifted_macro_f1=shifted['macro_f1'],
             clean_accuracy_drop_pp=100*(base['accuracy']-clean['accuracy']),clean_macro_f1_drop_pp=100*(base['macro_f1']-clean['macro_f1']),
             shifted_gain_vs_parent_pp=100*(shifted['accuracy']-before['accuracy']),shifted_gain_vs_initial_pp=100*(shifted['accuracy']-baseline_shift['accuracy']),
             shifted_macro_f1_gain_vs_parent_pp=100*(shifted['macro_f1']-before['macro_f1']),
             clean_worst_class_recall=min(x['recall'] for x in clean['per_class']),shifted_worst_class_recall=min(x['recall'] for x in shifted['per_class']),
             initial_clean_accuracy=base['accuracy'],initial_clean_macro_f1=base['macro_f1'],initial_shifted_accuracy=baseline_shift['accuracy'],
             dev_clean_tag=ctag,dev_shifted_tag=stag,dev_parent_shifted_tag=ptag,dev_initial_clean_tag=btag,dev_initial_shifted_tag=bstag,
             diagnostic_new_eval_seconds=bt+pt+ct+st+bst,**record['timings'])
    row['peak_reserved_vram_mib']=max(x['peak_reserved_vram_mib'] or 0 for x in record['metrics']['history'])
    row['peak_training_rss_mib']=max(x['observed_process_rss_mib'] for x in record['metrics']['history'])
    row['skipped_steps']=sum(x['skipped_steps'] for x in record['metrics']['history'])
    return row
