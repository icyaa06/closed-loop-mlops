"""Notebook 10: versioned, paired development runner. Single writer. No official test."""
from pathlib import Path
import argparse, json, hashlib, os, platform, shutil, time, sys
from contextlib import contextmanager
from .model_registry import sha256_file, atomic_json, ModelRegistry
from .experiment_state import fingerprint, CycleJournal

SEEDS=(7,17,27)
POLICIES=('no_gate','local_gate','initial_reference_gate','frozen_model')
SCENARIOS=('recurring','no_drift','abrupt','gradual')
TRAINING={'lr':1e-5,'epochs':2}
LEGACY_KEY='8220c1b28c008b22'
MANIFEST_SHA='0234ac28c1b267fef098194a26e8823baee26f2fbc48feb7ddd2604994d4bc7f'
M0_SHA='8b0a0568464271c3c1d15209e057b178e86aa175261b8ca062924459c09f52f3'

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def immutable(path, value):
    if Path(path).exists(): require(read(path)==value,f'Immutable file differs: {path}; review/new version required')
    else: atomic_json(path,value)
def authorize_dev(config):
    require(config.get('official_test_authorized') is False,'Official test locked: false required')
    require(config.get('status')=='dev_frozen','Expected dev_frozen protocol')
def key_for(config):
    authorize_dev(config); return fingerprint(config)[:24]
def seed_rules(seed, batch):
    return {'initial_training_seed':7,'stream_seed':seed,'retrain_seed':seed+1000*batch,'corruption_seed_base':seed,'evaluation_seed_base':seed}
def matrix_for(protocol):
    authorize_dev(protocol)
    rows=[]
    for seed in SEEDS:
        for scenario in SCENARIOS:
            ident=dict(status='dev_frozen',official_test_authorized=False,protocol_sha256=fingerprint(protocol),mode='controlled',initial_training_seed=7,stream_seed=seed,scenario=scenario,policies=list(POLICIES),training=TRAINING)
            rows.append(dict(run_id=key_for(ident),identity=ident,stage='A_NB10' if scenario=='recurring' else 'NB14_planned',expected_attempts=36,expected_observations=48))
    return rows
@contextmanager
def writer_lock(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    try: fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError: raise RuntimeError(f'Writer lock exists: {path}. Verify no runner is alive before removing a stale lock manually.')
    try:
        with os.fdopen(fd,'w') as f: f.write(str(os.getpid()))
        yield
    finally: path.unlink(missing_ok=True)

def context(root):
    """Reopen exact source artifacts. Fail closed on mismatches, never repair silently."""
    import numpy as np, pandas as pd, torch, timm, PIL, sklearn, psutil
    from .controlled_pilot import schedules, check_partition, LEVELS, THRESHOLDS
    from .drift_scenarios import partition_stream
    root=Path(root).resolve(); require((root/'.git').exists(),'Not the repository root')
    paths={k:root/p for k,p in dict(manifest='data/splits/gtsrb_manifest.csv',meta='data/splits/gtsrb_split_metadata.json',info='checkpoints/initial/deit_tiny_initial_seed7_v2.json',initial='checkpoints/initial/deit_tiny_initial_seed7_v2.safetensors',legacy_protocol='configs/experiment.yaml',drift='configs/drift_pilot.json',proposal='results/metrics/corruption_calibration/b2c8d7ae914d8679/gate_protocol_proposal.json',calcheck='results/metrics/corruption_calibration/b2c8d7ae914d8679/calibration_check.json',sensitivity='results/metrics/retraining_sensitivity/9947f3b1a0abbf7d/recommendation.json',sens_config='results/metrics/retraining_sensitivity/9947f3b1a0abbf7d/config.json',sens_report='results/metrics/retraining_sensitivity/9947f3b1a0abbf7d/sensitivity_report.json',sens_trials='results/metrics/retraining_sensitivity/9947f3b1a0abbf7d/trial_results.csv',sens_summary='results/metrics/retraining_sensitivity/9947f3b1a0abbf7d/configuration_summary.csv').items()}
    hashes={k:sha256_file(p) for k,p in paths.items()}; info=read(paths['info']); cfg=info['config']; old=read(paths['legacy_protocol']); drift=read(paths['drift']); proposal=read(paths['proposal']); cc=read(paths['calcheck']); sens=read(paths['sensitivity']); sr=read(paths['sens_report']); sc=read(paths['sens_config'])
    require(hashes['manifest']==MANIFEST_SHA==read(paths['meta'])['manifest_sha256']==cfg['manifest_sha256']==info['manifest_sha256']==old['manifest_sha256']==proposal['manifest_sha256']==drift['manifest_sha256']==cc['manifest_sha256'],'Manifest mismatch')
    require(hashes['initial']==M0_SHA==info['checkpoint_sha256']==old['initial_checkpoints']['deit_tiny_seed7']['sha256']==proposal['initial_sha256']==cc['initial_sha256'],'M0 mismatch')
    require(old['official_test_authorized'] is False and old['status']=='draft' and proposal['official_test_authorized'] is False and cc['official_test_evaluated'] is False,'Legacy test lock changed')
    require(cc['proposal_sha256']==hashes['proposal'] and cc['conditions']==36 and cc['recommendation_available'],'Calibration mismatch')
    require(sens==sr['recommendation'] and sens['configuration']=='C' and sens['training']==TRAINING and sens['gate_thresholds_unchanged']==THRESHOLDS and sr['official_test_evaluated'] is False and sr['attempts']==20 and fingerprint(sc)==sr['identity_sha256'] and hashes['sens_trials']==sr['results_sha256'] and hashes['sens_summary']==sr['summary_sha256'],'Sensitivity provenance mismatch')
    require(info['pretrained_sha256']==cfg['pretrained_sha256'],'Pretrained provenance mismatch')
    require(cfg['seed']==7 and cfg['num_classes']==43 and cfg['batch_size']==64 and info['status']=='complete' and drift['n_batches']==12 and drift['historical_replay'] is False,'Unexpected model/stream settings')
    require({k:v['recommended_severity'] for k,v in proposal['severity_recommendation']['training_corruptions'].items()}==LEVELS and all(proposal['gate'][k]==v for k,v in THRESHOLDS.items()),'Gate or severity changed')
    mods=['retraining.py','model_registry.py','experiment_state.py','experiment_logger.py','evaluation.py','model_factory.py','experiment_runner.py','corruptions.py','drift_scenarios.py','validation_gates.py','corruption_calibration.py','controlled_pilot.py','retraining_sensitivity.py','controlled_pilot_v2.py','run_experiments.py']
    module_hashes={m:sha256_file(root/'src'/m) for m in mods}
    require(all(module_hashes.get(m)==h for m,h in sc['modules'].items()),'Existing source differs from NB08')
    frame=pd.read_csv(paths['manifest'],dtype={'image_id':str,'path':str,'group_id':str})
    require(len(frame)==39270 and frame.image_id.is_unique,'Manifest size/ID mismatch')
    require(frame.loc[frame.source=='train'].groupby('group_id').role.nunique().max()==1,'Group leakage')
    gate=frame[frame.role=='gate_val'].sort_values('image_id').reset_index(drop=True); dev=frame[frame.role=='initial_val'].sort_values('image_id').reset_index(drop=True); pool=frame[frame.role=='adaptation_stream'].copy()
    require((len(gate),len(dev),len(pool))==(2730,2820,6510) and pool.group_id.nunique()==217,'Role counts changed')
    for a,b in [(gate,dev),(gate,pool),(dev,pool)]: require(not set(a.group_id)&set(b.group_id) and not set(a.image_id)&set(b.image_id),'Role leakage')
    for p in pd.concat([gate,dev,pool]).path:
        pp=(root/p).resolve(); pp.relative_to(root); require(pp.is_file(),f'Missing image: {p}')
    windows={}; events={}; stream_hashes={}
    for seed in SEEDS:
        wp=root/'data/splits/drift_pilot'/f'windows_seed{seed}.csv'; ep=wp.with_name(f'schedules_seed{seed}.json')
        win=check_partition(frame,pd.read_csv(wp,dtype={'image_id':str,'path':str,'group_id':str})); regenerated=partition_stream(pool,seed)
        cols=['image_id','batch_id','event_id']; pd.testing.assert_frame_equal(win[cols].sort_values('image_id').reset_index(drop=True),regenerated[cols].sort_values('image_id').reset_index(drop=True),check_dtype=False)
        windows[seed]=win; events[seed]=schedules(read(ep),proposal['schedules'][str(seed)])
        stream_hashes[str(seed)]={'windows':sha256_file(wp),'original_schedule':sha256_file(ep),'corrected_schedules':events[seed]}
    versions=dict(python=platform.python_version(),torch=str(torch.__version__),timm=timm.__version__,numpy=np.__version__,pandas=pd.__version__,pillow=PIL.__version__,sklearn=sklearn.__version__,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    # No image bytes from the official test role are opened. Manifest metadata only.
    protocol=dict(schema=1,status='dev_frozen',official_test_authorized=False,architecture=cfg['model'],initial_training_seed=7,initial_checkpoint_sha256=hashes['initial'],manifest_sha256=hashes['manifest'],source_artifacts=hashes,modules=module_hashes,versions=versions,model_config=cfg,stream_seeds=list(SEEDS),stream_artifacts=stream_hashes,thresholds=THRESHOLDS,training=dict(**TRAINING,batch_size=64,weight_decay=cfg['weight_decay'],clip_norm=cfg['clip_norm'],optimizer='AdamW_fresh_each_attempt',loss='unweighted_cross_entropy',amp='fp16',scheduler=None,historical_replay=False),seed_rules={'retrain':'stream_seed + 1000 * batch_id','corruption':'stream seed + existing Signs deterministic image/event rule','evaluation':'stream seed; fixed condition IDs; shared between policies','split':'existing immutable manifest; seed in split metadata'},roles={'training':'adaptation_stream','gate':'gate_val','development':'initial_val (used for initial checkpoint selection)','test':'locked'},label_delay_batches=0,label_budget='all current-window labels',attempts='each window',selection='NB08 C; no tuning on NB10 outcomes',matrix_B={'pairs':[[7,7],[17,17],[27,27]],'status':'planned: independent initial checkpoints in NB15; shared (7,7) counted once'},final_cases='NB17 official clean + known and adaptation-held-out conditions after separate authorization',metrics=['accuracy','macro_f1','retention','shifted_gain','per_class','present_absent','decisions','timings','weights'],limitations=['Fixed initial M0; stream seeds not independent initial training','Seed 7 tuning exposed','Synthetic visual and class mixture drift','Oracle shifted gate condition; no detector in controlled mode','Development not independent final test'])
    return dict(root=root,paths=paths,hashes=hashes,protocol=protocol,cfg=cfg,info=info,windows=windows,events=events,gate=gate,dev=dev,versions=versions,torch=torch,psutil=psutil)

def protect(ctx):
    for k,p in ctx['paths'].items(): require(sha256_file(p)==ctx['hashes'][k],f'Protected file changed: {p}')
    for n,h in ctx['protocol']['modules'].items(): require(sha256_file(ctx['root']/'src'/n)==h,f'Source changed: {n}')
    for s,h in ctx['protocol']['stream_artifacts'].items():
        base=ctx['root']/'data/splits/drift_pilot'
        require(sha256_file(base/f'windows_seed{s}.csv')==h['windows'] and sha256_file(base/f'schedules_seed{s}.json')==h['original_schedule'],'Stream artifact changed')

def plan(ctx, *, persist=False):
    p=ctx['protocol']; m=matrix_for(p)
    if persist:
        require(ctx['torch'].cuda.is_available(),'Freeze on the actual CUDA environment, not CPU')
        immutable(ctx['root']/'configs/conference_protocol_v1.json',p)
        immutable(ctx['root']/'configs/run_matrix_v1.json',dict(protocol_sha256=fingerprint(p),runs=m,independent_initial_pairs=p['matrix_B']))
    return m

def out_for(ctx,row): return ctx['root']/'results/metrics/conference_controlled_v1'/row['run_id']
def verify_artifact(root,artifact):
    root=root.resolve(); path=(root/artifact['path']).resolve(); path.relative_to(root); require(sha256_file(path)==artifact['sha256'],'Artifact hash mismatch')
    return path

def verify_packet(out,tag):
    d=read(out/'diagnostic_cache'/f'{tag}.json'); require(fingerprint(d['key'])==tag and sha256_file(out/'diagnostic_cache'/f'{tag}.csv')==d['predictions_sha256'],'Diagnostic cache mismatch')
    return d

def validate_completed(ctx,out,registry_dir,seed,scenario,settings, *, old=False):
    import pandas as pd
    events=ctx['events'][seed][scenario]; identity_hash=fingerprint(settings); root=ctx['root']
    d=pd.read_csv(out/'cycle_diagnostics.csv'); require(len(d)==48 and not d.duplicated(['strategy','batch_id']).any() and set(d.strategy)==set(POLICIES),'Incomplete cycle CSV')
    for pol in POLICIES:
        g=d[d.strategy==pol].sort_values('batch_id'); require(list(g.batch_id)==list(range(1,13)) and list(g.event_id)==[e['event_id'] for e in events],'Event rows differ')
        require(list(g.corruption)==[e['corruption'] for e in events] and list(g.severity)==[e['severity'] for e in events],'Condition mismatch')
        require(all((pd.isna(v) and e['mix_high_fraction'] is None) or (e['mix_high_fraction'] is not None and abs(float(v)-e['mix_high_fraction'])<1e-10) for v,e in zip(g.mix_high_fraction,events)),'Mixture differs')
        if pol=='frozen_model':
            require(not g.attempted.any() and not g.accepted.any() and set(g.deployed_sha256)=={M0_SHA},'Frozen altered')
        else:
            regpath=registry_dir/(pol+'.json'); jp=out/(pol+'_journal.json'); require(regpath.is_file() and jp.is_file(),'Missing journal or registry')
            r=ModelRegistry(root,regpath,ctx['paths']['initial'],MANIFEST_SHA,ctx['cfg']['model'],seed); js=read(jp); require(js['identity']['pilot_sha256']==identity_hash and js['identity']['strategy']==pol and js['identity']['seed']==seed,'Journal identity mismatch')
            j=CycleJournal(jp,r,js['identity']); state=j.read(); require(state['pending'] is None and len(state['completed'])==12,'Incomplete journal')
            parent=state['initial']; require(parent['sha256']==M0_SHA,'Wrong initial')
            for (_,rr),rec,ev in zip(g.iterrows(),state['completed'],events):
                require(rec['event']==ev and rec['event_id']==ev['event_id'] and rec['status']=='decision' and bool(rr.accepted)==rec['accepted'] and bool(rr.attempted),'Decision mismatch')
                re=rec['registry_event']; require(re['before']==parent and re['after']==rec['deployed'] and rec['deployed']['sha256']==rr.deployed_sha256,'Parent/deployed chain mismatch')
                verify_artifact(root,re['candidate']); verify_artifact(root,rec['deployed']); require(re['candidate']['sha256']==rec['metrics']['candidate_sha256'],'Candidate mismatch')
                packet=read(out/f'{pol}_{ev["event_id"]}_diagnostic.json'); require(packet['journal_record_sha256']==fingerprint(rec),'Diagnostic journal hash mismatch')
                for col in ['clean_accuracy','clean_macro_f1','shifted_accuracy','shifted_macro_f1']: require(abs(float(rr[col])-packet['row'][col])<1e-10,'Diagnostic CSV differs from packet')
                parent=rec['deployed']
    tags=set()
    for col in ['dev_clean_tag','dev_shifted_tag','dev_parent_shifted_tag','dev_parent_clean_tag','dev_initial_clean_tag','dev_initial_shifted_tag']: tags.update(d[col].dropna())
    for tag in tags: verify_packet(out,tag)
    require(int(d.skipped_steps.sum())==0,'Skipped optimizer steps in completed run')
    require(int(d.attempted.sum())==36 and int(d.loc[d.strategy=='no_gate','accepted'].sum())==12,'Count mismatch')
    return d

def try_reuse(ctx,row):
    """Strict NB09 read-only validation. A mismatch means new run, never patch old outputs."""
    if row['identity']['stream_seed']!=7 or row['identity']['scenario']!='recurring': return None,'not NB09 seed/scenario'
    root=ctx['root']; old=root/'results/metrics/controlled_pilot_v2'/LEGACY_KEY; reg=root/'checkpoints/deployed/controlled_pilot_v2'/LEGACY_KEY
    try:
        s=read(old/'config.json'); rep=read(old/'pilot_report.json'); p=ctx['protocol']; seed=7
        require(rep['status']=='controlled_development_pilot_v2_complete' and rep['pilot_sha256']==fingerprint(s) and fingerprint(s)[:16]==LEGACY_KEY and rep['attempts']==36 and rep['frozen_observations']==12 and rep['official_test_evaluated'] is False,'NB09 incomplete')
        require(s['official_test_authorized'] is False and s['seed']==7 and s['scenario']=='recurring' and s['manifest_sha256']==MANIFEST_SHA and s['initial_sha256']==M0_SHA and s['model_config']==ctx['cfg'] and s['schedules']==ctx['events'][7] and s['thresholds']==p['thresholds'] and s['window_sha256']==p['stream_artifacts']['7']['windows'] and s['proposal_sha256']==ctx['hashes']['proposal'],'NB09 protocol mismatch')
        require(s['versions']==ctx['versions'] and set(s['policies'])==set(POLICIES) and s['gate_role']=='gate_val' and s['diagnostic_role']=='initial_val_used_for_checkpoint_selection' and s['evaluation_seed_rule']=='fixed per condition; paired across policies','NB09 environment/roles mismatch')
        require(all(s['training'][k]==v for k,v in p['training'].items()) and s['training']['label_delay_batches']==0 and s['training']['label_budget']=='all current-window labels' and s['training']['scheduled_attempts']=='every window','NB09 training mismatch')
        require(all(p['modules'].get(k)==h for k,h in s['modules'].items()) and set(s['modules'])==set(p['modules'])-{'run_experiments.py'},'NB09 module mismatch')
        require(sha256_file(old/'cycle_diagnostics.csv')==rep['cycle_sha256'] and sha256_file(old/'strategy_summary.csv')==rep['summary_sha256'],'NB09 result hash mismatch')
        validate_completed(ctx,old,reg,7,'recurring',s,old=True)
        return old,'verified NB09 full journal and artifacts'
    except (ValueError,AssertionError,KeyError,OSError,TypeError) as e: return None,f'NB09 reuse refused: {type(e).__name__}: {e}'

def summarize_rows(d):
    import pandas as pd
    rows=[]
    for pol,g in d.groupby('strategy',sort=False):
        g=g.sort_values('batch_id'); end=g.iloc[-1]; shift=g[g.corruption!='clean']; pair=g.loc[g.attempted]
        rows.append(dict(strategy=pol,attempts=int(g.attempted.sum()),accepted=int(g.accepted.sum()),rejected=int((g.attempted & ~g.accepted).sum()),failed=0,acceptance_rate=float(pair.accepted.mean()) if len(pair) else None,final_clean_accuracy=end.clean_accuracy,final_clean_macro_f1=end.clean_macro_f1,final_clean_accuracy_drop_pp=end.clean_accuracy_drop_pp,final_clean_macro_f1_drop_pp=end.clean_macro_f1_drop_pp,max_clean_accuracy_drop_pp=max(0.,g.clean_accuracy_drop_pp.max()),max_clean_macro_f1_drop_pp=max(0.,g.clean_macro_f1_drop_pp.max()),mean_clean_accuracy_drop_pp=g.clean_accuracy_drop_pp.mean(),mean_clean_macro_f1_drop_pp=g.clean_macro_f1_drop_pp.mean(),mean_drifted_shifted_accuracy=shift.shifted_accuracy.mean(),mean_drifted_shifted_macro_f1=shift.shifted_macro_f1.mean(),mean_drifted_shifted_gain_vs_initial_pp=shift.shifted_gain_vs_initial_pp.mean(),mean_drifted_shifted_gain_vs_parent_pp=shift.shifted_gain_vs_parent_pp.mean(),training_seconds=g.training_seconds.sum(),gate_validation_seconds=g.validation_seconds.sum(),checkpoint_seconds=g.checkpoint_seconds.sum(),deployment_seconds_observed=g.deployment_seconds.sum(min_count=1),deployment_timing_missing=int(g.deployment_seconds.isna().sum()),peak_reserved_vram_mib=g.peak_reserved_vram_mib.max(),peak_training_rss_mib=g.peak_training_rss_mib.max(),diagnostic_new_eval_seconds=g.diagnostic_new_eval_seconds.sum(),skipped_steps=g.skipped_steps.sum()))
    return pd.DataFrame(rows)

def write_summary(ctx,row,out,d,source):
    import pandas as pd
    from .experiment_logger import atomic_csv
    ident=row['identity']; tags=['dev_clean_tag','dev_shifted_tag']; pc=[]
    for _,r in d.iterrows():
        import ast
        classes=r.window_labels if isinstance(r.window_labels,list) else ast.literal_eval(r.window_labels)
        for domain,col in zip(['clean','shifted'],tags):
            data=verify_packet(source,r[col])['metrics']['per_class']
            pc.extend(dict(strategy=r.strategy,batch_id=int(r.batch_id),domain=domain,present_in_window=x['label'] in classes,**x) for x in data)
    s=summarize_rows(d); checks=['gate_clean_accuracy_pass','gate_clean_macro_f1_pass','gate_shifted_accuracy_gain_pass']; g=d[d.strategy.isin(POLICIES[1:3])].copy()
    require(len(g)==24 and g[checks].notna().all().all() and (g.accepted==g[checks].all(axis=1)).all(),'Gate decision inconsistent')
    gc=['strategy','batch_id','corruption','accepted','reason']+checks+[k for k in g if k.startswith('gate_') and k.endswith('_pp')]
    sub=['strategy','batch_id','corruption','window_labels','attempted','accepted']+[k for k in d if k.startswith(('clean_parent_','clean_initial_','shifted_parent_','shifted_initial_'))]
    rj=[dict(strategy=pol,attempts=len(x),accepted=int(x.accepted.sum()),**{k.replace('_pass','_failed'):int((~x[k].astype(bool)).sum()) for k in checks}) for pol,x in g.groupby('strategy')]
    pair=g.pivot(index='batch_id',columns='strategy',values=['accepted','deployed_sha256'])
    divergence=int((pair['accepted']['local_gate']!=pair['accepted']['initial_reference_gate']).sum()); weight_div=int((pair['deployed_sha256']['local_gate']!=pair['deployed_sha256']['initial_reference_gate']).sum())
    common=dict(run_id=row['run_id'],initial_training_seed=7,stream_seed=ident['stream_seed'],scenario=ident['scenario'],reused_nb09=source!=out,tuning_exposed=ident['stream_seed']==7)
    outputs={'cycle_diagnostics.csv':d,'strategy_summary.csv':s,'per_class_diagnostics.csv':pd.DataFrame(pc),'gate_decision_diagnostics.csv':g[gc],'gate_rejection_summary.csv':pd.DataFrame(rj),'class_exposure_diagnostics.csv':d[sub]}
    for name,f in outputs.items(): atomic_csv(f.assign(**common),out/name)
    protect(ctx)
    report=dict(status='complete',**common,identity_sha256=fingerprint(ident),protocol_sha256=fingerprint(ctx['protocol']),source_directory=source.relative_to(ctx['root']).as_posix(),source_config_sha256=sha256_file(source/'config.json'),attempts=36,observations=48,frozen_observations=12,gate_decision_divergence_windows=divergence,gate_weight_divergence_windows=weight_div,official_test_evaluated=False,files={n:sha256_file(out/n) for n in outputs})
    atomic_json(out/'completion.json',report)
    return report

def run(ctx,row,*,resume=False,max_windows=12,allow_reuse=True):
    import pandas as pd
    from .controlled_pilot import CLEAN, checked_eval, DevelopmentEvaluator
    from .controlled_pilot_v2 import gate_work_v2, extend_diagnostic, frozen_row
    from .experiment_runner import run_cycle
    from .experiment_logger import atomic_csv, export_cycles
    from .retraining import load_model, release, seed_all
    from .model_factory import validate_preprocessing
    root=ctx['root']; ident=row['identity']; authorize_dev(ident); require(row in matrix_for(ctx['protocol']),'Unknown run identity'); require(1<=max_windows<=12,'max_windows outside 1..12')
    out=out_for(ctx,row); seed=ident['stream_seed']; scenario=ident['scenario']; events=ctx['events'][seed][scenario]; windows=ctx['windows'][seed]; cfg=ctx['cfg']; initial=ctx['paths']['initial']; sha=ctx['hashes']['initial']; initial_art=dict(path=initial.relative_to(root).as_posix(),sha256=sha)
    regdir=root/'checkpoints/deployed/conference_controlled_v1'/row['run_id']; cp=root/'checkpoints/candidates/conference_controlled_v1'/row['run_id']
    require(ctx['torch'].cuda.is_available(),'Use MLOps Research (GPU)'); device=ctx['torch'].device('cuda:0')
    if ctx['psutil'].virtual_memory().available<1.5*2**30: print('WARNING: RAM low; close unused kernels.',flush=True)
    require(shutil.disk_usage(root).free>=3*2**30,'Need >=3 GiB free disk before each run')
    with writer_lock(root/'results/metrics/conference_controlled_v1/.writer.lock'):
        protect(ctx)
        if (out/'completion.json').exists():
            require(resume,'Complete run already exists; use --resume to verify')
            report=read(out/'completion.json'); require(report['identity_sha256']==fingerprint(ident) and all(sha256_file(out/n)==h for n,h in report['files'].items()),'Completed report mismatch')
            source=root/report['source_directory']; require(sha256_file(source/'config.json')==report['source_config_sha256'],'Completed source config changed')
            if report['reused_nb09']:
                reuse,_=try_reuse(ctx,row); require(reuse==source,'Reused NB09 no longer verifies')
            else: validate_completed(ctx,out,regdir,seed,scenario,ident)
            return report
        if (out/'config.json').exists(): require(resume,'Partial run exists; use --resume')
        immutable(out/'config.json',ident)
        if allow_reuse and not any(out.glob('*_journal.json')) and not (out/'cycle_diagnostics.csv').exists():
            old,reason=try_reuse(ctx,row); print(reason,flush=True)
            atomic_json(out/'reuse_audit.json',dict(source=old.relative_to(root).as_posix() if old else None,reason=reason))
            if old is not None:
                return write_summary(ctx,row,out,pd.read_csv(old/'cycle_diagnostics.csv'),old)
        evaluator=DevelopmentEvaluator(root,out/'diagnostic_cache',ctx['dev'],cfg,device,seed,fingerprint(ident))
        base,_,_=evaluator.get(initial_art,CLEAN,'dev_clean'); info=ctx['info']
        require(abs(base['accuracy']-info['val_accuracy'])<1e-6 and abs(base['macro_f1']-info['val_macro_f1'])<1e-6,'Initial dev metrics mismatch')
        refpath=out/'initial_gate_reference.json'
        if refpath.exists():
            ref=read(refpath); require(ref['identity_sha256']==fingerprint(ident) and ref['checkpoint_sha256']==sha,'Initial gate ref mismatch')
        else:
            seed_all(seed); model=load_model(initial,cfg,device)
            try:
                prep=validate_preprocessing(cfg,model); metrics=checked_eval(model,root,ctx['gate'],cfg,'gate_val',seed,'gate_clean',CLEAN,device)[0]
            finally: del model; release(device)
            ref=dict(identity_sha256=fingerprint(ident),checkpoint_sha256=sha,metrics=metrics,preprocessing=prep); atomic_json(refpath,ref)
        initial_gate=ref['metrics']; journals={}
        for pol in POLICIES[:3]:
            reg=ModelRegistry(root,regdir/(pol+'.json'),initial,MANIFEST_SHA,cfg['model'],seed)
            ji=dict(run_id=row['run_id']+'_'+pol,model=cfg['model'],seed=seed,scenario=scenario,strategy=pol,manifest_sha256=MANIFEST_SHA,pilot_sha256=fingerprint(ident))
            journals[pol]=CycleJournal(out/(pol+'_journal.json'),reg,ji)
        rows=[]
        for event in events[:max_windows]:
            bid=event['batch_id']; eid=event['event_id']; win=windows[windows.batch_id==bid].reset_index(drop=True)
            for pol,j in journals.items():
                print(f'{row["run_id"]} seed={seed} {scenario} {bid:02d}/12 {pol}',flush=True)
                try:
                    completed=j.read()['completed']; known=next((x for x in completed if x['event_id']==eid),None)
                    if known is None:
                        last=completed[-1] if completed else None
                        current=None if pol=='no_gate' else (initial_gate if last is None else last['metrics']['gate_candidate_clean' if last['accepted'] else 'gate_current_clean'])
                        def work(parent,ev,timer):
                            result=gate_work_v2(root,cfg,device,seed,win,ctx['gate'],ev,pol,initial_gate,current,cp/pol,parent,timer,training=TRAINING)
                            require(sum(x['skipped_steps'] for x in result['metrics']['history'])==0,'Skipped optimizer steps; stop before deployment')
                            return result
                        rec=run_cycle(j,eid,event,work,device=device)
                    else: require(known['event']==event,'Recovered event differs'); rec=known
                    require(rec['status']=='decision','Unexpected failed attempt; stop for investigation')
                    packet_path=out/f'{pol}_{eid}_diagnostic.json'
                    if packet_path.exists():
                        packet=read(packet_path); require(packet['journal_record_sha256']==fingerprint(rec),'Diagnostic changed'); r=packet['row']
                        for k in ['dev_clean_tag','dev_shifted_tag','dev_parent_shifted_tag','dev_parent_clean_tag','dev_initial_clean_tag','dev_initial_shifted_tag']: verify_packet(out,r[k])
                    else:
                        r=extend_diagnostic(evaluator,initial_art,rec,win); r.update(strategy=pol,scenario=scenario,seed=seed,model=cfg['model']); atomic_json(packet_path,dict(journal_record_sha256=fingerprint(rec),row=r))
                    rows.append(r); export_cycles([j.path for j in journals.values()],out/'gate_journal_cycles.csv')
                    print(f'accepted={r["accepted"]} clean={r["clean_accuracy"]:.4f} shifted={r["shifted_accuracy"]:.4f}',flush=True)
                except Exception as e:
                    atomic_json(out/'last_error.json',dict(window=bid,strategy=pol,error_type=type(e).__name__,message=str(e))); raise
            # Frozen is never trained; reconstruct from immutable cache on resume.
            r=frozen_row(evaluator,initial_art,event,win); r.update(scenario=scenario,seed=seed,model=cfg['model']); rows.append(r)
            # Snapshot only; canonical full CSV is written after 12 windows.
            atomic_csv(pd.DataFrame(rows),out/'progress_cycles.csv')
        protect(ctx)
        if max_windows<12: return dict(status='smoke_or_partial',run_id=row['run_id'],observations=len(rows),official_test_evaluated=False)
        atomic_csv(pd.DataFrame(rows),out/'cycle_diagnostics.csv')
        d=validate_completed(ctx,out,regdir,seed,scenario,ident)
        report=write_summary(ctx,row,out,d,out); (out/'last_error.json').unlink(missing_ok=True)
        return report

def aggregate(ctx,scenario='recurring'):
    import pandas as pd
    import matplotlib.pyplot as plt
    from .experiment_logger import atomic_csv
    selected=[r for r in matrix_for(ctx['protocol']) if r['identity']['scenario']==scenario]; ss=[]; dd=[]; reps=[]
    for row in selected:
        out=out_for(ctx,row); p=out/'completion.json'
        require(p.exists(),f'Incomplete {row["run_id"]}; run/resume it first'); rep=read(p)
        require(rep['status']=='complete' and rep['identity_sha256']==fingerprint(row['identity']) and rep['official_test_evaluated'] is False and all(sha256_file(out/n)==h for n,h in rep['files'].items()),'Result integrity mismatch')
        source=ctx['root']/rep['source_directory']; require(sha256_file(source/'config.json')==rep['source_config_sha256'],'Completed source changed')
        if rep['reused_nb09']:
            reuse,_=try_reuse(ctx,row); require(reuse==source,'Reused NB09 provenance no longer verifies')
        else:
            regdir=ctx['root']/'checkpoints/deployed/conference_controlled_v1'/row['run_id']
            validate_completed(ctx,out,regdir,row['identity']['stream_seed'],scenario,row['identity'])
        ss.append(pd.read_csv(out/'strategy_summary.csv')); dd.append(pd.read_csv(out/'cycle_diagnostics.csv')); reps.append(rep)
    s=pd.concat(ss,ignore_index=True); d=pd.concat(dd,ignore_index=True); require(len(s)==12 and len(d)==144 and not d.duplicated(['stream_seed','strategy','batch_id']).any() and int(d.attempted.sum())==108,'Aggregate count mismatch')
    dest=ctx['root']/'results/metrics/conference_controlled_v1'/('aggregate_'+scenario+'_'+fingerprint(ctx['protocol'])[:16]); dest.mkdir(parents=True,exist_ok=True)
    atomic_csv(s,dest/'strategy_by_seed.csv'); atomic_csv(d,dest/'cycles_all_seeds.csv')
    metrics=['final_clean_accuracy','final_clean_macro_f1','mean_drifted_shifted_accuracy','mean_drifted_shifted_macro_f1','max_clean_accuracy_drop_pp','max_clean_macro_f1_drop_pp','acceptance_rate','training_seconds','gate_validation_seconds']
    summary=s.groupby('strategy')[metrics].agg(['mean','std','min','max']); summary.columns=['_'.join(c) for c in summary.columns]; atomic_csv(summary.reset_index(),dest/'descriptive_summary.csv')
    contrasts=[]
    for seed,g in s.groupby('stream_seed'):
        g=g.set_index('strategy')
        for comparator in ['local_gate','no_gate','frozen_model']:
            for metric in metrics[:6]: contrasts.append(dict(stream_seed=seed,comparison='initial_reference_gate_minus_'+comparator,metric=metric,delta=float(g.loc['initial_reference_gate',metric]-g.loc[comparator,metric]) if pd.notna(g.loc['initial_reference_gate',metric]) and pd.notna(g.loc[comparator,metric]) else None))
    atomic_csv(pd.DataFrame(contrasts),dest/'paired_descriptive_contrasts.csv')
    fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=True)
    for i,(seed,g) in enumerate(d.groupby('stream_seed')):
        for pol,h in g.groupby('strategy'):
            for ax,k in zip(axes[i],['clean_accuracy','clean_macro_f1']): ax.plot(h.sort_values('batch_id').batch_id,h.sort_values('batch_id')[k]*100,marker='.',label=pol); ax.set_title(f'Stream {seed} | {k}'); ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7); fig.tight_layout(); fig.savefig(dest/'retention_by_seed.png',dpi=150); plt.close(fig)
    report=dict(status='matrix_A_complete' if scenario=='recurring' else 'scenario_complete',scenario=scenario,protocol_sha256=fingerprint(ctx['protocol']),runs=reps,logical_attempts=108,new_attempts=sum(r['attempts'] for r in reps if not r['reused_nb09']),reused_attempts=sum(r['attempts'] for r in reps if r['reused_nb09']),observations=144,frozen_observations=36,official_test_evaluated=False,independent_initial_models=1,stream_seeds=list(SEEDS),inference='descriptive only; seed7 tuning exposed, correlated windows',matrix_B_status='planned_not_executed')
    protect(ctx); atomic_json(dest/'matrix_report.json',report); print('Artifacts:',dest,flush=True); return dest,report

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',default='.')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ['list','plan','validate']: sub.add_parser(name)
    p=sub.add_parser('run'); p.add_argument('--run-id',required=True); p.add_argument('--resume',action='store_true'); p.add_argument('--max-windows',type=int,default=12); p.add_argument('--no-reuse',action='store_true')
    p=sub.add_parser('summarize'); p.add_argument('--scenario',choices=SCENARIOS,default='recurring')
    a=parser.parse_args(argv); ctx=context(a.root); rows=plan(ctx,persist=a.command in ('validate','run','summarize'))
    if a.command in ('list','plan','validate'):
        print(json.dumps({'protocol_sha256':fingerprint(ctx['protocol']),'runs':rows},indent=2)); return
    if a.command=='run':
        row=next((r for r in rows if r['run_id']==a.run_id),None); require(row is not None,'Unknown run id'); print(json.dumps(run(ctx,row,resume=a.resume,max_windows=a.max_windows,allow_reuse=not a.no_reuse),indent=2)); return
    _,report=aggregate(ctx,a.scenario); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
