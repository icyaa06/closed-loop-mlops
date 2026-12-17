"""Prospectively frozen independent evaluation of completed primary matrices."""
from pathlib import Path
import json,time
import pandas as pd
from . import closed_loop_general as cl
from .experiment_state import fingerprint
from .model_registry import sha256_file,atomic_json
from .experiment_logger import atomic_csv
from .controlled_pilot import CLEAN,corruption_for
from . import offline_tensor_cache_v1 as tensor_cache

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def require_case(protocol,condition):
    if type(condition.get('severity')) is not int or condition not in protocol.get('full_cases',[]):
        raise ValueError('Undeclared full evaluation condition, including mixture identity')

def ordered_groups(groups):
    """Predeclared primary results first, then all secondary held-out cases."""
    held={'fog','frost','contrast','pixelation'}
    return sorted(groups,key=lambda key:(groups[key][0]['condition']['corruption'] in held,key))

def protect_execution(root,folder,protocol,protected,modules):
    meta=folder/'evaluation_execution_v1.json'
    if not meta.exists():return
    metadata=read(meta)
    assert metadata['original_protocol_sha256']==fingerprint(protocol)
    assert metadata['population_and_criteria_unchanged'] is True and metadata['training_changed'] is False
    assert metadata['helper']=='evaluation_execution_v1.py'
    assert metadata['helper_sha256']==sha256_file(root/'src/evaluation_execution_v1.py')
    assert metadata['original_evaluator_sha256']==sha256_file(root/'src/controlled_pilot.py')
    assert metadata['tensor_helper_sha256']==sha256_file(root/'src/offline_tensor_cache_v1.py')
    modules.add('evaluation_execution_v1.py')
    events_path=folder/'evaluation_events_v1.jsonl'
    events=[json.loads(line) for line in events_path.read_text(encoding='utf8').splitlines() if line.strip()]
    paths={meta,events_path}
    for event in events:
        proof=root/'results/metrics/development_execution_proofs_v1'/(event['proof_key']+'.json');checked=read(proof)
        assert checked['status']=='passed' and checked['exact_non_timing_metrics'] and checked['exact_predictions']
        for name,checksum in checked['identity']['inputs']['code'].items():assert sha256_file(root/'src'/name)==checksum
        paths.add(proof)
        inputs=root/'results/metrics/development_fp32_inputs_v1'/(event['inputs_key']+'.json');packet=read(inputs)
        assert packet['packet_sha256']==fingerprint({k:v for k,v in packet.items() if k!='packet_sha256'})
        assert fingerprint(packet['identity'])==event['inputs_key']
        paths.add(inputs)
        if event['prediction_key'] is not None:
            prediction=root/'results/metrics/development_prediction_cache_v1'/(event['prediction_key']+'.json');packet=read(prediction)
            assert packet['packet_sha256']==fingerprint({k:v for k,v in packet.items() if k!='packet_sha256'})
            assert fingerprint(packet['identity'])==event['prediction_key'] and packet['proof_key']==event['proof_key']
            paths.add(prediction)
    for path in paths:protected[str(path.relative_to(root))]=sha256_file(path)

def plan(root):
    root=Path(root).resolve()
    matrix14=root/'results/metrics/closed_loop_v1/aggregate_matrix14/matrix_report.json'
    matrix15=root/'results/metrics/closed_loop_general/aggregate15/matrix_report.json'
    sensitivity=root/'results/metrics/closed_loop_general/aggregate16/matrix_report.json'
    for p in [matrix14,matrix15,sensitivity]:assert read(p)['status']=='complete'
    base=cl.runner.context(root)
    assert cl.runner.read(root/'configs/conference_protocol_v1.json')==base['protocol']
    ids=sorted({r['run_id'] for r in read(matrix14)['runs']}|{r['run_id'] for r in read(matrix15)['runs']})
    cases=[dict(CLEAN)]+[dict(corruption=c,severity=s,mix_high_fraction=None) for c,s in [('blur',2),('brightness',3),('gaussian_noise',2)]]
    cases += [dict(corruption='blur',severity=2,mix_high_fraction=i/8) for i in range(9)]
    held=[dict(corruption=c,severity=s,mix_high_fraction=None) for c in ['fog','frost','contrast','pixelation'] for s in (3,)]
    cases+=held
    inventory=[]; protected={}; execution_cache_modules=set()
    interaction_plan=root/'configs/diagnostic_interaction16b_v1.json'
    if interaction_plan.exists():
        interaction_folder=root/'results/metrics/closed_loop_general/aggregate16b'
        interaction=read(interaction_folder/'matrix_report.json')
        assert interaction['status']=='complete' and interaction['new_trajectories']==3
        assert interaction['plan_sha256']==sha256_file(interaction_plan)
        for path in [interaction_plan,interaction_folder/'matrix_report.json']:
            protected[str(path.relative_to(root))]=sha256_file(path)
        for name,checksum in interaction['files'].items():
            path=interaction_folder/name;assert sha256_file(path)==checksum
            protected[str(path.relative_to(root))]=checksum
            if name=='gate_comparison_diagnosis.json':
                for relative,digest in read(path)['protected'].items():
                    assert sha256_file(root/relative)==digest;protected[relative]=digest
    batching_audit=root/'results/audit/nb17_exact_batching_v1.json'
    if batching_audit.exists():
        proof=read(batching_audit)
        assert proof['status']=='passed' and proof['full_metrics_and_predictions_exact'] and proof['fp16_logits_exact']
        for name,checksum in proof['source_sha256'].items():assert sha256_file(root/'src'/name)==checksum
        execution_cache_modules.add('offline_tensor_batching_v1.py')
        protected[str(batching_audit.relative_to(root))]=sha256_file(batching_audit)
    for name,checksum in read(sensitivity).get('gate_diagnosis_files',{}).items():
        path=sensitivity.parent/name
        assert sha256_file(path)==checksum
        protected[str(path.relative_to(root))]=checksum
        if path.name=='gate_comparison_diagnosis.json':
            explanation=read(path);assert explanation['status']=='complete' and not explanation['training_or_thresholds_changed_by_analysis']
            for relative,digest in explanation['protected'].items():
                assert sha256_file(root/relative)==digest
                protected[relative]=digest
            assert sha256_file(root/'src/gate_comparison_diagnosis_v1.py')==explanation['source_sha256']
            execution_cache_modules.add('gate_comparison_diagnosis_v1.py')
    for rid in ids:
        folder=root/'results/metrics/closed_loop_v1'/rid
        completion=read(folder/'completion.json');protocol=read(folder/'protocol.json')
        assert completion['status']=='complete' and completion['protocol_sha256']==fingerprint(protocol)
        assert sha256_file(folder/'cycles.csv')==completion['cycles_sha256']
        cfg=protocol.get('classifier_config') or read(root/'checkpoints/initial/deit_tiny_initial_seed7_v2.json')['config']
        for name,checksum in protocol['modules'].items():assert sha256_file(root/'src'/name)==checksum
        execution_cache_modules.update(protocol['modules'])
        for p in [folder/'completion.json',folder/'protocol.json',folder/'cycles.csv']:protected[str(p.relative_to(root))]=sha256_file(p)
        for sidecar in sorted(folder.glob('execution_cache_v*.json')):
            version=sidecar.stem.removeprefix('execution_cache_')
            helper='gate_validation_cache_'+version+'.py'
            metadata=read(sidecar)
            assert metadata['original_protocol_sha256']==fingerprint(protocol)
            assert metadata['population_and_criteria_unchanged'] is True
            assert metadata['cache_source_sha256']==sha256_file(root/'src'/helper)
            assert metadata['original_gate_sha256']==sha256_file(root/'src/closed_loop_v1.py')
            execution_cache_modules.add(helper)
            event_file=folder/('gate_cache_events_'+version+'.jsonl')
            events=[json.loads(line) for line in event_file.read_text(encoding='utf8').splitlines() if line.strip()]
            paths=[sidecar,event_file]
            cache_folder=root/('results/metrics/exact_gate_execution_cache_'+version)
            proof=cache_folder/'equivalence_proof.json'
            if any(event['cache_hit'] for event in events):
                checked=read(proof)
                assert checked['status']=='passed' and checked['exact_non_timing_metrics'] is True
                assert checked['cache_source_sha256']==metadata['cache_source_sha256']
                assert checked['original_gate_sha256']==metadata['original_gate_sha256']
                paths.append(proof)
            for key in {event['key'] for event in events}:
                packet_path=cache_folder/(key+'.json');packet=read(packet_path)
                assert packet['packet_sha256']==fingerprint({k:v for k,v in packet.items() if k!='packet_sha256'})
                assert fingerprint(packet['identity'])==key
                paths.append(packet_path)
            for path in paths:protected[str(path.relative_to(root))]=sha256_file(path)
        protect_execution(root,folder,protocol,protected,execution_cache_modules)
        journals={}
        for p in folder.glob('*_journal.json'):
            j=read(p);assert j['pending'] is None and len(j['completed'])==12
            journals[p.name.removesuffix('_journal.json')]=j;protected[str(p.relative_to(root))]=sha256_file(p)
        initial=next(iter(journals.values()))['initial']
        events=base['events'][protocol['stream_seed']][protocol['scenario']]
        def add(policy,b,artifact,c,kind):
            path=(root/artifact['path']).resolve();path.relative_to(root)
            assert sha256_file(path)==artifact['sha256']
            case_id=fingerprint(c)[:24]
            inventory.append(dict(run_id=rid,mode=protocol['mode'],scenario=protocol['scenario'],stream_seed=protocol['stream_seed'],initial_seed=protocol['initial_seed'],model=cfg['model'],policy=policy,batch_id=b,checkpoint=artifact,model_config=cfg,condition=c,case_id=case_id,evaluation_kind=kind))
        for policy in ['no_gate','local_gate','initial_reference_gate','frozen_model']:
            records=journals[policy]['completed'] if policy!='frozen_model' else [dict(deployed=initial) for _ in range(12)]
            add(policy,0,initial,CLEAN,'initial_clean')
            for b,(record,event) in enumerate(zip(records,events),1):
                c={k:event[k] for k in CLEAN}
                assert c in cases
                parent=initial if b==1 else records[b-2]['deployed']
                add(policy,b,parent,c,'pre_update_current')
                add(policy,b,record['deployed'],CLEAN,'trajectory_clean')
                add(policy,b,record['deployed'],c,'trajectory_current')
            for c in held:add(policy,12,records[-1]['deployed'],c,'adaptation_held_out_final')
    keys=[(x['run_id'],x['policy'],x['batch_id'],x['evaluation_kind'],x['case_id']) for x in inventory]
    assert len(keys)==len(set(keys)) and len(ids)==120 and len(inventory)==19680
    modules=['final_evaluation_v3.py','research_statistics_v2.py','research_supplement_v2.py','offline_tensor_cache_v1.py','architecture_adapters_v1.py','vendor_microvitv2_v1.py','closed_loop_general.py','run_experiments.py','evaluation.py','retraining.py','corruptions.py','controlled_pilot.py','model_registry.py','experiment_state.py']
    modules+=sorted(execution_cache_modules)
    body=dict(schema=3,status='frozen',official_test_authorized=True,
        scope_revision=dict(user_authorized_date='2026-12-14',selection_before_official_test=True,reason='User approved reduced test budget after development review',held_out_types=['fog','frost','contrast','pixelation'],held_out_severity=3,held_out_cases=4,primary_logical_observations=17760,secondary_logical_observations=1920,total_logical_observations=19680,not_measured='Held-out severity1-5 curves'),
        authorization='The study execution scope excludes further training or tuning after official test exposure',
        manifest_sha256=sha256_file(root/'data/splits/gtsrb_manifest.csv'),
        approved_primary_matrices={str(p.relative_to(root)):sha256_file(p) for p in [matrix14,matrix15,sensitivity]},
        modules={name:sha256_file(root/'src'/name) for name in modules},protected=protected,
        evaluation_seed=2027,versions=base['versions'],precision='FP16 deterministic CUDA math attention, TF32 disabled',
        evaluation_order='Predeclared primary clean/current-condition groups first, then four secondary held-out types at fixed severity3. Within each phase stable lexical grouping by full condition/preprocessing; independent of outcomes. Full case set and weighting unchanged.',
        input_tensor_cache=dict(dtype='float32',numerical_rule='Bit-exact copies of original IndependentSigns normalized tensors; no quantization',storage='Single mmap case at a time, verified SHA256, evict after its models complete',timing='Preprocessing logged per cache case; per-model evaluation uses cached tensors, not standalone full-pipeline latency',pixel_integrity='Snapshot all official raw-file hashes after protocol freeze before first model; verify at completion and on resume'),
        full_cases=cases,evaluation_cases=[dict(corruption=c['corruption'],severity=c['severity']) for c in cases],
        inventory=inventory,primary_endpoints=['worst clean accuracy degradation from each initial model across12deployed checkpoints','mean current-condition accuracy across imposed visual-positive windows'],
        weighting='unweighted windows; all43labels for macroF1; paired identical test images and corruption draws',
        uncertainty='official test tracks unavailable; conditional paired image bootstrap only, separate from initial-seed variability',
        limitations=['Held-out corruption types seen in prior calibration but excluded from adaptation','Fixed held-out severity3 only; no severity-response curves or broad severity-average claim','Twelve-window development design, not long-horizon proof','Sensitivity/stress retained as development, not used to choose primary method after test'])
    body['approved_protocol_sha256']=fingerprint(body)
    return body

def run(root):
    root=Path(root).resolve();cl.strict_determinism()
    protocol_path=root/'configs/final_evaluation_protocol_v3.json'
    if protocol_path.exists():protocol=read(protocol_path)
    else:
        protocol=plan(root);cl.runner.immutable(protocol_path,protocol)
    assert fingerprint({k:v for k,v in protocol.items() if k!='approved_protocol_sha256'})==protocol['approved_protocol_sha256']
    for name,checksum in protocol['modules'].items():assert sha256_file(root/'src'/name)==checksum
    for name,checksum in {**protocol['protected'],**protocol['approved_primary_matrices']}.items():assert sha256_file(root/name)==checksum
    cached_evaluate=tensor_cache.evaluate_cached
    if 'offline_tensor_batching_v1.py' in protocol['modules']:
        from .offline_tensor_batching_v1 import evaluate_cached as cached_evaluate
    out=root/'results/metrics/independent_evaluation_v3'/protocol['approved_protocol_sha256'][:24]
    out.mkdir(parents=True,exist_ok=True);cache=out/'predictions';cache.mkdir(exist_ok=True)
    rows=[];groups={}
    for item in protocol['inventory']:
        group=fingerprint(dict(condition=item['condition'],preprocessing=tensor_cache.preprocessing(item['model_config'])))
        groups.setdefault(group,[]).append(item)
    with cl.runner.writer_lock(root/'results/metrics/closed_loop_v1/.writer.lock'):
        pixels_sha=tensor_cache.pixel_fingerprint(root,protocol)
        cl.runner.immutable(out/'official_pixel_snapshot.json',dict(protocol_sha256=protocol['approved_protocol_sha256'],images=12630,official_pixels_sha256=pixels_sha))
        primary_saved=False
        for group in ordered_groups(groups):
            if not primary_saved and groups[group][0]['evaluation_kind']=='adaptation_held_out_final':
                assert len(rows)==sum(item['evaluation_kind']!='adaptation_held_out_final' for item in protocol['inventory'])
                atomic_csv(pd.DataFrame(rows),out/'primary_official_observations.csv')
                atomic_json(out/'primary_evaluation_report.json',dict(status='complete',scope='Primary clean/current-condition evaluation only; secondary held-out evaluation continues',protocol_sha256=protocol['approved_protocol_sha256'],logical_observations=len(rows),unique_prediction_cases=len({row['packet_id'] for row in rows}),observations_sha256=sha256_file(out/'primary_official_observations.csv'),official_test_evaluated=True))
                print('PRIMARY OFFICIAL EVALUATION COMPLETE; continuing all declared held-out cases',flush=True)
                primary_saved=True
            session=None;verified=False
            try:
                for item in groups[group]:
                    c=item['condition'];require_case(protocol,c)
                    artifact=item['checkpoint'];cfg=item['model_config'];event_id='official_'+item['case_id']
                    identity=dict(checkpoint_sha256=artifact['sha256'],model_config=cfg,case=c,seed=2027,official_pixels_sha256=pixels_sha,
                                  manifest_sha256=protocol['manifest_sha256'],precision=protocol['precision'],modules=protocol['modules'])
                    key=fingerprint(identity);packet=cache/(key+'.json');pred=cache/(key+'.csv')
                    if packet.exists():
                        saved=read(packet);assert saved['identity']==identity and sha256_file(pred)==saved['predictions_sha256']
                        assert saved['packet_sha256']==fingerprint({k:v for k,v in saved.items() if k!='packet_sha256'})
                    else:
                        if session is None:
                            print('OFFICIAL prepare FP32 mmap',group[:12],flush=True)
                            session=tensor_cache.prepare_official(root,protocol,cfg,c,2027,event_id,pixels_sha,out/'normalized_tensor_cache')
                        start=time.perf_counter()
                        metrics=cached_evaluate(root,protocol,cfg,artifact,c,2027,event_id,pixels_sha,session,pred)
                        frame=pd.read_csv(pred);assert len(frame)==12630 and frame.image_id.is_unique and frame.predicted_label.between(0,42).all()
                        saved=dict(identity=identity,metrics=metrics,seconds=time.perf_counter()-start,predictions_sha256=sha256_file(pred),timing_scope='Cached FP32 normalized inputs; preprocessing logged separately')
                        saved['packet_sha256']=fingerprint(saved);cl.runner.immutable(packet,saved)
                        print('OFFICIAL unique case',key[:12],len(rows)+1,'/',len(protocol['inventory']),flush=True)
                    row={k:v for k,v in item.items() if k not in ['checkpoint','model_config','condition']}
                    row.update(c,**saved['metrics'],checkpoint_sha256=artifact['sha256'],packet_id=key,predictions_path=str(pred.relative_to(root)))
                    rows.append(row)
                    if len(rows)%100==0:atomic_csv(pd.DataFrame(rows),out/'progress.csv')
                if session is not None:session.verify();verified=True
            finally:
                if session is not None:session.close(evict=verified)
        assert tensor_cache.pixel_fingerprint(root,protocol)==pixels_sha
        checkpoints={item['checkpoint']['path']:item['checkpoint']['sha256'] for item in protocol['inventory']}
        for path,checksum in checkpoints.items():assert sha256_file(root/path)==checksum
        for name,checksum in {**protocol['protected'],**protocol['approved_primary_matrices']}.items():assert sha256_file(root/name)==checksum
        atomic_csv(pd.DataFrame(rows),out/'official_observations.csv')
        assert len(rows)==len(protocol['inventory'])
        atomic_json(out/'official_test_report.json',dict(status='complete',protocol_sha256=protocol['approved_protocol_sha256'],logical_observations=len(rows),unique_prediction_cases=len(list(cache.glob('*.json'))),official_test_evaluated=True,no_training_after_test=True,official_pixels_sha256=pixels_sha,input_cache_scope=protocol['input_tensor_cache'],observations_sha256=sha256_file(out/'official_observations.csv')))
    return out
