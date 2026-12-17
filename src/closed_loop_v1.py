"""Development closed-loop integration. Simulation metadata never selects gate bank."""
from pathlib import Path
import os, json, uuid, time
import numpy as np
import pandas as pd
import torch
from . import run_experiments as runner
from . import drift_evaluation as ev
from . import drift_robustness as rb
from .features import FrozenFeatureExtractor, model_tensor_hash
from .controlled_pilot import CLEAN, THRESHOLDS, condition, corruption_for, checked_eval, DevelopmentEvaluator
from .retraining import seed_all, load_model, fit_candidate, save_candidate, release
from .model_registry import ModelRegistry, atomic_json, sha256_file
from .experiment_state import CycleJournal, fingerprint
from .experiment_runner import run_cycle
from .experiment_logger import atomic_csv
from .validation_gates import decide_gate

BANK=[dict(corruption=k,severity=s,mix_high_fraction=None) for k,s in [('blur',1),('blur',2),('brightness',3),('gaussian_noise',2)]]
ROBUST='results/metrics/mmd_robustness_v1/e7b94bbd73f68014725e5918'

def strict_determinism():
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.set_num_threads(2)

def audit(root):
    root=Path(root).resolve(); ctx=runner.context(root)
    folder=root/ROBUST; report=runner.read(folder/'robustness_report.json')
    assert report['status']=='complete' and report['recommendation']['selected']=='visual_mmd'
    assert report['parent_protocol_sha256']==fingerprint(ctx['protocol'])
    assert not report['official_test_evaluated'] and not report['independent_confirmation']
    for n,h in report['files'].items(): assert sha256_file(folder/n)==h, n
    selection=pd.read_csv(folder/'selection_summary.csv').set_index('method').loc['visual_mmd']
    assert selection.fpr<=.10 and selection.tpr>=.60 and selection.min_condition_tpr>=.30
    state=runner.read(folder/'alternative_detector_state.json')
    assert sha256_file(folder/'alternative_detector_state.json')==report['detector_state_sha256']
    return ctx,report,rb.RobustDetector(state)

def frozen_protocol(root,ctx,report,seed,scenario,mode,lr):
    names=['closed_loop_v1.py','run_experiments.py','features.py','drift_detection.py','drift_robustness.py','drift_evaluation.py','retraining.py','validation_gates.py','controlled_pilot.py','model_registry.py','experiment_state.py','experiment_runner.py']
    return dict(schema=1,status='dev_frozen',official_test_authorized=False,parent_protocol=fingerprint(ctx['protocol']),
        robustness_report_sha256=sha256_file(root/ROBUST/'robustness_report.json'),detector_state_sha256=report['detector_state_sha256'],
        detector='visual_mmd',activation_scope='research integration only; high visual FPR retained and reported',
        stream_seed=seed,initial_seed=7,scenario=scenario,mode=mode,training=dict(lr=lr,epochs=2,batch_size=64,replay=False),
        label_delay_batches=0,label_budget='all current-window labels',gate_protocol='fixed_bank_v1',gate_bank=BANK,
        gate_gain='unweighted mean accuracy across four fixed corruption-bank conditions; candidate minus current',
        clean_constraints='gate_val clean vs current (local) or immutable M0 (initial-reference)',thresholds=THRESHOLDS,
        gate_seed=13001,gate_metadata_access='no current condition/scenario/drift truth',
        deterministic_algorithms=True,cublas_workspace=':4096:8',attention_backend='math',tf32=False,
        modules={n:sha256_file(root/'src'/n) for n in names},
        limitations=['Exploratory development; detector selected after NB12','Fixed bank measures robustness, not current-condition gain',
                    'NB10 oracle-gate results are separate and not directly equivalent','Twelve windows do not establish 100+ window retention',
                    'Three stream seeds conditional on one initial model; not independent initial trainings'])

def gate_metrics(model,ctx,device):
    clean=checked_eval(model,ctx['root'],ctx['gate'],ctx['cfg'],'gate_val',13001,'bank_clean',CLEAN,device)[0]
    metrics=[checked_eval(model,ctx['root'],ctx['gate'],ctx['cfg'],'gate_val',13001,'bank_'+fingerprint(c)[:16],c,device)[0] for c in BANK]
    mean={k:float(np.mean([m[k] for m in metrics])) for k in ['accuracy','macro_f1']}
    return clean,mean,metrics

def train(parent,ctx,window,event,device,seed,lr):
    from .controlled_pilot import data_for
    event_seed=seed+1000*event['batch_id']; seed_all(event_seed)
    model=load_model(parent,ctx['cfg'],device)
    try:
        dataset=data_for(ctx['root'],window,ctx['cfg'],'adaptation_stream',seed,event['event_id'],condition(event))
        hist=fit_candidate(model,dataset,device=device,batch_size=64,epochs=2,lr=lr,
             weight_decay=ctx['cfg']['weight_decay'],clip_norm=ctx['cfg']['clip_norm'],seed=event_seed)
        assert sum(h['skipped_steps'] for h in hist)==0
        return model,hist
    except BaseException:
        del model; release(device); raise

def run(root,seed=7,scenario='recurring',mode='triggered',lr=1e-5,max_windows=12):
    assert mode in ['triggered','scheduled'] and scenario in ev.SCENARIOS and seed in ev.SEEDS
    strict_determinism(); root=Path(root).resolve(); ctx,report,detector=audit(root); device=torch.device('cuda:0')
    protocol=frozen_protocol(root,ctx,report,seed,scenario,mode,lr); key=fingerprint(protocol)[:24]
    out=root/'results/metrics/closed_loop_v1'/key; out.mkdir(parents=True,exist_ok=True)
    runner.immutable(out/'protocol.json',protocol)
    with runner.writer_lock(root/'results/metrics/closed_loop_v1/.writer.lock'):
        model=load_model(ctx['paths']['initial'],ctx['cfg'],device)
        encoder=FrozenFeatureExtractor(model,device,ctx['hashes']['initial'])
        initial_art=dict(path=ctx['paths']['initial'].relative_to(root).as_posix(),sha256=ctx['hashes']['initial'])
        evaluator=DevelopmentEvaluator(root,out/'diagnostics',ctx['dev'],ctx['cfg'],device,seed,fingerprint(protocol))
        cache=out/'gate_metrics'; cache.mkdir(exist_ok=True)
        def bank(artifact):
            file=cache/(artifact['sha256']+'.json')
            if file.exists(): return runner.read(file)
            assert sha256_file(root/artifact['path'])==artifact['sha256']
            m=load_model(root/artifact['path'],ctx['cfg'],device)
            try: c,b,parts=gate_metrics(m,ctx,device)
            finally: del m; release(device)
            result=dict(clean=c,bank=b,conditions=parts); atomic_json(file,result); return result
        initial=bank(initial_art); journals={}
        for policy in ['no_gate','local_gate','initial_reference_gate']:
            registry=ModelRegistry(root,root/'checkpoints/deployed/closed_loop_v1'/key/(policy+'.json'),ctx['paths']['initial'],ctx['hashes']['manifest'],ctx['cfg']['model'],seed)
            journals[policy]=CycleJournal(out/(policy+'_journal.json'),registry,dict(run_id=key,model=ctx['cfg']['model'],seed=seed,manifest_sha256=ctx['hashes']['manifest'],policy=policy,protocol_sha256=fingerprint(protocol)))
        rows=[]; triggers=[]
        for event in ctx['events'][seed][scenario][:max_windows]:
            b=event['batch_id']; window=ctx['windows'][seed].query('batch_id == @b').reset_index(drop=True); c=condition(event)
            triggerfile=out/f'trigger_{b:03d}.json'
            if triggerfile.exists(): trigger=runner.read(triggerfile)
            else:
                q=ev.select_window(window,seed,b)
                deep,visual,timing=rb.extract_both(encoder,root,q,ctx['cfg'],c,seed,event['event_id'],corruption_for(c))
                decision=detector.detect(deep,visual,encoder_sha256=ctx['hashes']['initial'])['visual_mmd']
                trigger=dict(**decision,**timing,ids=q.image_id.tolist(),protocol_sha256=fingerprint(protocol))
                atomic_json(triggerfile,trigger)
            assert trigger['protocol_sha256']==fingerprint(protocol)
            triggers.append(dict(batch_id=b,visual_positive=c!=CLEAN,**trigger))
            active=bool(trigger['detected']) if mode=='triggered' else True
            for policy,journal in journals.items():
                def work(parent,evnt,timer):
                    if not active:return dict(status='no_trigger',metrics=dict(trigger=trigger),reason='below_frozen_detector_threshold')
                    prior=journal.registry.read()['deployed']
                    before=None if policy=='no_gate' else bank(prior)
                    with timer.measure('training_seconds'): candidate,hist=train(parent,ctx,window,evnt,device,seed,lr)
                    try:
                        path=root/'checkpoints/candidates/closed_loop_v1'/key/policy/(evnt['event_id']+'_'+uuid.uuid4().hex+'.safetensors')
                        with timer.measure('checkpoint_seconds'): digest=save_candidate(candidate,path)
                        if policy=='no_gate': decision=decide_gate(policy)
                        else:
                            with timer.measure('validation_seconds'):
                                cc,cb,parts=gate_metrics(candidate,ctx,device)
                                decision=decide_gate(policy,cc,before['clean'],initial['clean'],cb,before['bank'],**THRESHOLDS)
                        metrics=dict(trigger=trigger,history=hist,candidate_sha256=digest,decision=decision,train_images=len(window),train_groups=int(window.group_id.nunique()))
                        if policy!='no_gate':metrics.update(candidate_clean=cc,candidate_bank=cb,current_clean=before['clean'],current_bank=before['bank'],initial_clean=initial['clean'],bank_conditions=parts)
                        return dict(status='decision',metrics=metrics,candidate_path=path,accepted=decision['accepted'],reason=decision['reason'],decision_source='fixed_bank_'+policy)
                    finally: del candidate; release(device)
                rec=run_cycle(journal,event['event_id'],event,work,device=device)
                clean,_,clean_tag=evaluator.get(rec['deployed'],CLEAN,'dev_clean')
                shifted,_,shift_tag=evaluator.get(rec['deployed'],c,'dev_'+fingerprint(c)[:16])
                rows.append(dict(policy=policy,batch_id=b,triggered=trigger['detected'],attempted=rec['status']=='decision',accepted=rec['accepted'],status=rec['status'],clean_accuracy=clean['accuracy'],clean_macro_f1=clean['macro_f1'],shifted_accuracy=shifted['accuracy'],shifted_macro_f1=shifted['macro_f1'],deployed_sha256=rec['deployed']['sha256'],clean_tag=clean_tag,shifted_tag=shift_tag))
                print(key,seed,scenario,mode,b,policy,rec['status'],rec['accepted'],flush=True)
            clean,_,ct=evaluator.get(initial_art,CLEAN,'dev_clean'); shifted,_,st=evaluator.get(initial_art,c,'dev_'+fingerprint(c)[:16])
            rows.append(dict(policy='frozen_model',batch_id=b,triggered=trigger['detected'],attempted=False,accepted=None,status='frozen',clean_accuracy=clean['accuracy'],clean_macro_f1=clean['macro_f1'],shifted_accuracy=shifted['accuracy'],shifted_macro_f1=shifted['macro_f1'],deployed_sha256=initial_art['sha256'],clean_tag=ct,shifted_tag=st))
            atomic_csv(pd.DataFrame(rows),out/'cycles.csv'); atomic_json(out/'triggers.json',triggers)
        encoder.verify_unchanged(); del encoder,model; release(device); runner.protect(ctx)
        if max_windows==12:
            assert len(rows)==48
            for j in journals.values(): assert len(j.read()['completed'])==12 and j.read()['pending'] is None
            atomic_json(out/'completion.json',dict(status='complete',run_id=key,protocol_sha256=fingerprint(protocol),observations=len(rows),attempts=sum(r['attempted'] for r in rows),official_test_evaluated=False,cycles_sha256=sha256_file(out/'cycles.csv')))
        return out
