"""Development closed-loop integration. Simulation metadata never selects gate bank."""
from pathlib import Path
import os, json, uuid, time
import numpy as np
import pandas as pd
import torch
from . import architecture_adapters_v1
from .remote_parent_context_v1 import restore_parent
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

def audit(root,initial_info=None,detector_quantile=.95):
    root=Path(root).resolve(); ctx=restore_parent(runner.context(root),runner.read(root/'configs/conference_protocol_v1.json'))
    folder=root/ROBUST; report=runner.read(folder/'robustness_report.json')
    assert report['status']=='complete' and report['recommendation']['selected']=='visual_mmd'
    assert report['parent_protocol_sha256']==fingerprint(ctx['protocol'])
    assert not report['official_test_evaluated'] and not report['independent_confirmation']
    for n,h in report['files'].items(): assert sha256_file(folder/n)==h, n
    selection=pd.read_csv(folder/'selection_summary.csv').set_index('method').loc['visual_mmd']
    assert selection.fpr<=.10 and selection.tpr>=.60 and selection.min_condition_tpr>=.30
    state=runner.read(folder/'alternative_detector_state.json')
    assert sha256_file(folder/'alternative_detector_state.json')==report['detector_state_sha256']
    assert detector_quantile in (.90,.95,.99)
    if detector_quantile!=.95:
        state=json.loads(json.dumps(state))
        null=pd.read_csv(folder/'alternative_null_scores.csv')['visual_mmd'].to_numpy()
        assert len(null)==500 and np.isfinite(null).all()
        state['models']['visual_mmd']['threshold']=float(np.quantile(null,detector_quantile,method='higher'))
    base=ctx; ctx=dict(base); ctx['monitor_context']=base
    ctx['paths']=dict(base['paths']);ctx['hashes']=dict(base['hashes'])
    if initial_info is not None:
        info_path=(root/initial_info).resolve();info_path.relative_to(root)
        info=runner.read(info_path);checkpoint=info_path.with_suffix('.safetensors')
        assert info['status']=='complete' and info['manifest_sha256']==base['hashes']['manifest']
        assert sha256_file(checkpoint)==info['checkpoint_sha256']
        cfg=info['config'];assert cfg['num_classes']==43 and cfg['interpolation']=='bicubic'
        assert cfg['manifest_sha256']==base['hashes']['manifest']
        ctx['cfg']=cfg;ctx['info']=info
        ctx['paths'].update(initial=checkpoint,info=info_path)
        ctx['hashes'].update(initial=sha256_file(checkpoint),info=sha256_file(info_path))
    return ctx,report,rb.RobustDetector(state)

def frozen_protocol(root,ctx,report,seed,scenario,mode,lr,policies=None,detector_quantile=.95,detector_threshold=None):
    names=['closed_loop_general_remote_v1.py','remote_parent_context_v1.py','closed_loop_v1.py','closed_loop_general.py','architecture_adapters_v1.py','vendor_microvitv2_v1.py','run_experiments.py','features.py','drift_detection.py','drift_robustness.py','drift_evaluation.py','retraining.py','validation_gates.py','controlled_pilot.py','model_registry.py','experiment_state.py','experiment_runner.py']
    return dict(execution_environment=ctx['execution_environment'],hardware_scope='All paired initial/stream runs on this second GPU; timings are not hardware-matched to matrix14',schema=1,status='dev_frozen',official_test_authorized=False,parent_protocol=fingerprint(ctx['protocol']),
        robustness_report_sha256=sha256_file(root/ROBUST/'robustness_report.json'),detector_state_sha256=report['detector_state_sha256'],
        policies=list(policies or ('no_gate','local_gate','initial_reference_gate')),detector_quantile=detector_quantile,detector_threshold=detector_threshold,detector='visual_mmd',activation_scope='research integration only; high visual FPR retained and reported',
        stream_seed=seed,initial_seed=ctx['cfg']['seed'],initial_checkpoint_sha256=ctx['hashes']['initial'],classifier_config=ctx['cfg'],monitoring_encoder='common_frozen_DeiT_M0_seed7_for_all_classifiers',scenario=scenario,mode=mode,training=dict(lr=lr,epochs=2,batch_size=ctx['cfg']['batch_size'],replay=False),
        label_delay_batches=0,label_budget='all current-window labels',gate_protocol='fixed_bank_v1',gate_bank=BANK,
        gate_gain='unweighted mean accuracy across four fixed corruption-bank conditions; candidate minus current',
        clean_constraints='gate_val clean vs current (local) or immutable M0 (initial-reference)',thresholds=THRESHOLDS,
        gate_seed=13001,gate_metadata_access='no current condition/scenario/drift truth',
        deterministic_algorithms=True,cublas_workspace=':4096:8',attention_backend='math',tf32=False,
        modules={n:sha256_file(root/'src'/n) for n in names},
        limitations=['Exploratory development; detector selected after NB12','Fixed bank measures robustness, not current-condition gain',
                    'NB10 oracle-gate results are separate and not directly equivalent','Twelve windows do not establish 100+ window retention',
                    'For default M0: stream-only variation; overridden initial checkpoints: paired initial/stream variation, not separated effects'])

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
        hist=fit_candidate(model,dataset,device=device,batch_size=ctx['cfg']['batch_size'],epochs=2,lr=lr,
             weight_decay=ctx['cfg']['weight_decay'],clip_norm=ctx['cfg']['clip_norm'],seed=event_seed)
        assert sum(h['skipped_steps'] for h in hist)==0
        return model,hist
    except BaseException:
        del model; release(device); raise

def run(root,seed=7,scenario='recurring',mode='triggered',lr=1e-5,max_windows=12,initial_info=None,policies=None,detector_quantile=.95):
    assert mode in ['triggered','scheduled'] and scenario in ev.SCENARIOS and seed in ev.SEEDS
    policies=tuple(policies) if policies is not None else ('no_gate','local_gate','initial_reference_gate')
    assert policies and len(set(policies))==len(policies) and set(policies)<={'no_gate','local_gate','initial_reference_gate'}
    expected_observations=(len(policies)+1)*12
    strict_determinism(); root=Path(root).resolve(); ctx,report,detector=audit(root,initial_info,detector_quantile); device=torch.device('cuda:0')
    protocol=frozen_protocol(root,ctx,report,seed,scenario,mode,lr,policies,detector_quantile,detector.models['visual_mmd'].threshold); key=fingerprint(protocol)[:24]
    out=root/'results/metrics/closed_loop_v1'/key; out.mkdir(parents=True,exist_ok=True)
    runner.immutable(out/'protocol.json',protocol)
    with runner.writer_lock(root/'results/metrics/closed_loop_v1/.writer.lock'):
        monitor=ctx['monitor_context']
        model=load_model(monitor['paths']['initial'],monitor['cfg'],device)
        encoder=FrozenFeatureExtractor(model,device,monitor['hashes']['initial'])
        initial_art=dict(path=ctx['paths']['initial'].relative_to(root).as_posix(),sha256=ctx['hashes']['initial'])
        evaluator=DevelopmentEvaluator(root,out/'diagnostics',ctx['dev'],ctx['cfg'],device,seed,fingerprint(protocol))
        gate_identity=dict(bank=BANK,seed=13001,manifest_sha256=ctx['hashes']['manifest'],
            cfg=ctx['cfg'],gate_ids=ctx['gate'].image_id.tolist(),backend='deterministic_math_no_tf32',
            code={n:sha256_file(root/'src'/n) for n in ['closed_loop_general_remote_v1.py','remote_parent_context_v1.py','closed_loop_general.py','retraining.py','corruptions.py','controlled_pilot.py']})
        gate_tag=fingerprint(gate_identity)
        cache=root/'results/metrics/fixed_bank_cache_v2'/gate_tag; cache.mkdir(parents=True,exist_ok=True)
        def bank(artifact,candidate_model=None):
            file=cache/(artifact['sha256']+'.json')
            assert sha256_file(root/artifact['path'])==artifact['sha256']
            identity=dict(gate_tag=gate_tag,checkpoint_sha256=artifact['sha256'])
            if file.exists():
                packet=runner.read(file)
                assert packet['identity']==identity and packet['sha256']==fingerprint({k:v for k,v in packet.items() if k!='sha256'})
                result=dict(packet['metrics']);result.update(cache_hit=True,original_uncached_bank_seconds=packet['seconds']);return result
            start=time.perf_counter(); m=candidate_model
            if m is None:m=load_model(root/artifact['path'],ctx['cfg'],device)
            try:c,b,parts=gate_metrics(m,ctx,device)
            finally:
                if candidate_model is None:del m;release(device)
            result=dict(clean=c,bank=b,conditions=parts)
            packet=dict(identity=identity,metrics=result,seconds=time.perf_counter()-start)
            packet['sha256']=fingerprint(packet);runner.immutable(file,packet)
            result.update(cache_hit=False,original_uncached_bank_seconds=packet['seconds']);return result
        initial=bank(initial_art); journals={}
        for policy in policies:
            registry=ModelRegistry(root,root/'checkpoints/deployed/closed_loop_v1'/key/(policy+'.json'),ctx['paths']['initial'],ctx['hashes']['manifest'],ctx['cfg']['model'],seed)
            journals[policy]=CycleJournal(out/(policy+'_journal.json'),registry,dict(run_id=key,model=ctx['cfg']['model'],seed=seed,manifest_sha256=ctx['hashes']['manifest'],policy=policy,protocol_sha256=fingerprint(protocol)))
        if (out/'completion.json').exists():
            complete=runner.read(out/'completion.json')
            assert complete['protocol_sha256']==fingerprint(protocol) and complete['observations']==expected_observations
            assert sha256_file(out/'cycles.csv')==complete['cycles_sha256']
            for j in journals.values():
                saved=j.read();assert len(saved['completed'])==12 and saved['pending'] is None
                for rec in saved['completed']:
                    j.registry.verify(rec['deployed'])
                    if rec['registry_event'] is not None and rec['registry_event'].get('candidate'):j.registry.verify(rec['registry_event']['candidate'])
            del encoder,model;release(device);runner.protect(ctx);runner.protect(monitor);return out
        rows=[]; triggers=[]
        for event in ctx['events'][seed][scenario][:max_windows]:
            b=event['batch_id']; window=ctx['windows'][seed].query('batch_id == @b').reset_index(drop=True); c=condition(event)
            triggerfile=out/f'trigger_{b:03d}.json'
            if triggerfile.exists(): trigger=runner.read(triggerfile)
            else:
                q=ev.select_window(window,seed,b)
                deep,visual,timing=rb.extract_both(encoder,root,q,monitor['cfg'],c,seed,event['event_id'],corruption_for(c))
                decision=detector.detect(deep,visual,encoder_sha256=monitor['hashes']['initial'])['visual_mmd']
                trigger=dict(**decision,**timing,ids=q.image_id.tolist(),protocol_sha256=fingerprint(protocol))
                trigger['sha256']=fingerprint(trigger)
                atomic_json(triggerfile,trigger)
            assert trigger['protocol_sha256']==fingerprint(protocol)
            assert trigger['sha256']==fingerprint({k:v for k,v in trigger.items() if k!='sha256'})
            assert trigger['ids']==ev.select_window(window,seed,b).image_id.tolist()
            assert np.isfinite(trigger['score']) and trigger['threshold']==detector.models['visual_mmd'].threshold and trigger['detected']==(trigger['score']>trigger['threshold'])
            triggers.append(dict(batch_id=b,visual_positive=c!=CLEAN,**trigger))
            active=bool(trigger['detected']) if mode=='triggered' else True
            for policy,journal in journals.items():
                def work(parent,evnt,timer):
                    if not active:return dict(status='no_trigger',metrics=dict(trigger=trigger),reason='below_frozen_detector_threshold')
                    prior=journal.registry.read()['deployed']
                    if policy=='no_gate':before=None
                    else:
                        with timer.measure('validation_seconds'):before=bank(prior)
                    with timer.measure('training_seconds'): candidate,hist=train(parent,ctx,window,evnt,device,seed,lr)
                    try:
                        path=root/'checkpoints/candidates/closed_loop_v1'/key/policy/(evnt['event_id']+'_'+uuid.uuid4().hex+'.safetensors')
                        with timer.measure('checkpoint_seconds'): digest=save_candidate(candidate,path)
                        if policy=='no_gate': decision=decide_gate(policy)
                        else:
                            with timer.measure('validation_seconds'):
                                values=bank(dict(path=path.relative_to(root).as_posix(),sha256=digest),candidate)
                                cc,cb,parts=values['clean'],values['bank'],values['conditions']
                                decision=decide_gate(policy,cc,before['clean'],initial['clean'],cb,before['bank'],**THRESHOLDS)
                        metrics=dict(trigger=trigger,history=hist,candidate_sha256=digest,decision=decision,train_images=len(window),train_groups=int(window.group_id.nunique()),train_classes=int(window.label.nunique()),window_labels=sorted(map(int,window.label.unique())))
                        if policy!='no_gate':metrics.update(candidate_clean=cc,candidate_bank=cb,current_clean=before['clean'],current_bank=before['bank'],initial_clean=initial['clean'],bank_conditions=parts,validation_cache_hit=values['cache_hit'],original_uncached_bank_seconds=values['original_uncached_bank_seconds'])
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
        encoder.verify_unchanged(); del encoder,model; release(device); runner.protect(ctx); runner.protect(monitor)
        if max_windows==12:
            assert len(rows)==expected_observations
            for j in journals.values(): assert len(j.read()['completed'])==12 and j.read()['pending'] is None
            atomic_json(out/'completion.json',dict(status='complete',run_id=key,protocol_sha256=fingerprint(protocol),observations=len(rows),attempts=sum(r['attempted'] for r in rows),official_test_evaluated=False,cycles_sha256=sha256_file(out/'cycles.csv')))
        return out
