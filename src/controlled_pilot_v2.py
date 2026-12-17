"""Additive v2 controlled development pilot; no official test or detector."""
from pathlib import Path
import uuid, json
import numpy as np
import pandas as pd
from .controlled_pilot import CLEAN, THRESHOLDS, condition, checked_eval, data_for, diagnostic_row
from .retraining import seed_all, load_model, fit_candidate, save_candidate, release
from .experiment_state import fingerprint
from .validation_gates import decide_gate
from .model_registry import sha256_file
from .retraining_sensitivity import subgroup_scores

def gate_work_v2(root, cfg, device, seed, window, gate_frame, event, strategy, initial_clean, current_clean, candidate_dir, parent_path, timer, *, training):
    """Identical training hyperparameters for all arms; gate data never trains model."""
    if training != {"lr": 1e-5, "epochs": 2}: raise ValueError("Expected reviewed configuration C")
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
            hist=fit_candidate(model,train,device=device,batch_size=cfg['batch_size'],epochs=training["epochs"],lr=training["lr"],weight_decay=cfg['weight_decay'],clip_norm=cfg['clip_norm'],seed=event_seed)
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

def gate_diagnostics(record):
    d=record['metrics']['gate_decision']; m=record['metrics']
    out={f'gate_{k}_pass':d['checks'].get(k) for k in ('clean_accuracy','clean_macro_f1','shifted_accuracy_gain')}
    for k in ('clean_accuracy_vs_reference','clean_macro_f1_vs_reference','shifted_accuracy_vs_current','shifted_macro_f1_vs_current','clean_accuracy_vs_initial','clean_macro_f1_vs_initial'):
        out['gate_'+k+'_pp']=100*d['deltas'][k] if k in d['deltas'] else None
    for k in ('accuracy','macro_f1'):
        out[f'gate_clean_{k}_vs_current_pp']=100*(m['gate_candidate_clean'][k]-m['gate_current_clean'][k]) if 'gate_candidate_clean' in m else None
    return out

def read_predictions(evaluator,tag):
    js=evaluator.out/f'{tag}.json'; csv=evaluator.out/f'{tag}.csv'
    data=json.loads(js.read_text(encoding='utf-8'))
    if fingerprint(data['key'])!=tag or sha256_file(csv)!=data['predictions_sha256']: raise ValueError('Invalid prediction cache')
    f=pd.read_csv(csv,dtype={'image_id':str,'group_id':str})
    if not np.array_equal(f.image_id.to_numpy(),evaluator.frame.image_id.to_numpy()) or not np.array_equal(f.group_id.to_numpy(),evaluator.frame.group_id.to_numpy()) or not np.array_equal(f.true_label.to_numpy(),evaluator.frame.label.to_numpy()): raise ValueError('Prediction order mismatch')
    return f

def compare_subgroups(base,after,classes,n_classes=43):
    if not base[['image_id','group_id','true_label']].equals(after[['image_id','group_id','true_label']]): raise ValueError('Prediction order mismatch')
    a=subgroup_scores(base.true_label,base.predicted_label,classes,n_classes); b=subgroup_scores(after.true_label,after.predicted_label,classes,n_classes)
    out={}
    for s in ('present','absent'):
        out[s+'_n']=b[s+'_n']; out[s+'_accuracy']=b[s+'_accuracy']
        for k in ('accuracy','mean_recall'):
            key=s+'_'+k
            out[key+'_delta_pp']=None if a[key] is None else 100*(b[key]-a[key])
    return out

def extend_diagnostic(evaluator,initial,record,window):
    row=diagnostic_row(evaluator,initial,record); row.update(gate_diagnostics(record),attempted=True)
    _,t,parent_clean=evaluator.get(record['registry_event']['before'],CLEAN,'dev_clean')
    row['dev_parent_clean_tag']=parent_clean; row['diagnostic_new_eval_seconds']+=t
    classes=sorted(map(int,window.label.unique())); row['window_labels']=classes
    for domain,after,parent,base in [('clean','dev_clean_tag','dev_parent_clean_tag','dev_initial_clean_tag'),('shifted','dev_shifted_tag','dev_parent_shifted_tag','dev_initial_shifted_tag')]:
        end=read_predictions(evaluator,row[after]); before=read_predictions(evaluator,row[parent]); origin=read_predictions(evaluator,row[base])
        for ref,f in [('parent',before),('initial',origin)]:
            sub=compare_subgroups(f,end,classes,evaluator.cfg['num_classes'])
            row.update({f'{domain}_{ref}_{k}':v for k,v in sub.items()})
    return row

def frozen_row(evaluator,initial,event,window):
    c=condition(event); shift_id='dev_'+fingerprint(c)[:16] if c!=CLEAN else 'dev_clean'
    b,bt,btag=evaluator.get(initial,CLEAN,'dev_clean'); s,st,stag=evaluator.get(initial,c,shift_id)
    row=dict(strategy='frozen_model',batch_id=event['batch_id'],event_id=event['event_id'],corruption=c['corruption'],severity=c['severity'],mix_high_fraction=c['mix_high_fraction'],attempted=False,accepted=False,reason='no_adaptation',deployed_version=0,deployed_sha256=initial['sha256'],train_images=0,train_groups=0,train_classes=0,clean_accuracy=b['accuracy'],clean_macro_f1=b['macro_f1'],shifted_accuracy=s['accuracy'],shifted_macro_f1=s['macro_f1'],clean_accuracy_drop_pp=0.,clean_macro_f1_drop_pp=0.,shifted_gain_vs_parent_pp=0.,shifted_gain_vs_initial_pp=0.,shifted_macro_f1_gain_vs_parent_pp=0.,clean_worst_class_recall=min(x['recall'] for x in b['per_class']),shifted_worst_class_recall=min(x['recall'] for x in s['per_class']),initial_clean_accuracy=b['accuracy'],initial_clean_macro_f1=b['macro_f1'],initial_shifted_accuracy=s['accuracy'],dev_clean_tag=btag,dev_shifted_tag=stag,dev_parent_clean_tag=btag,dev_parent_shifted_tag=stag,dev_initial_clean_tag=btag,dev_initial_shifted_tag=stag,diagnostic_new_eval_seconds=bt+st,training_seconds=0.,validation_seconds=0.,checkpoint_seconds=0.,deployment_seconds=0.,peak_reserved_vram_mib=None,peak_training_rss_mib=None,skipped_steps=0)
    classes=sorted(map(int,window.label.unique())); row['window_labels']=classes
    for domain,tag in [('clean',btag),('shifted',stag)]:
        f=read_predictions(evaluator,tag); sub=compare_subgroups(f,f,classes,evaluator.cfg['num_classes'])
        for ref in ('parent','initial'): row.update({f'{domain}_{ref}_{k}':v for k,v in sub.items()})
    return row
