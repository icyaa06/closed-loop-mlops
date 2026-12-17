"""Prospectively reduced official evaluation: initial and terminal snapshots.

Original evaluators, all 12630 test images, batches, precision and four held-out
severity-3 types remain unchanged. Origin-scoped development evidence is audited
without mixing GTX1650 and RTX4050 execution caches. Repeated weight checks are
memoized only while Win32 read-sharing locks prevent writes/replacement.
"""
from pathlib import Path
import os,json,time,hashlib,datetime,ctypes,atexit,shutil
import pandas as pd
from . import final_evaluation_v3 as base
from .experiment_state import fingerprint
from .model_registry import atomic_json,sha256_file as original_sha
from .experiment_logger import atomic_csv
from . import offline_tensor_cache_v1 as tensor_cache
cl=base.cl
_LOCKS={};_DIGESTS={}
if os.name=='nt':
    from ctypes import wintypes
    _K=ctypes.WinDLL('kernel32',use_last_error=True)
    _K.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    _K.CreateFileW.restype=wintypes.HANDLE
    _K.CloseHandle.argtypes=[wintypes.HANDLE];_K.CloseHandle.restype=wintypes.BOOL
def close_locks():
    if os.name=='nt':
        for handle in _LOCKS.values():_K.CloseHandle(handle)
    _LOCKS.clear();_DIGESTS.clear()
atexit.register(close_locks)
def sha256_file(path):
    path=Path(path).resolve()
    if path.suffix!='.safetensors' or os.name!='nt':return original_sha(path)
    key=str(path)
    if key not in _LOCKS:
        handle=_K.CreateFileW(key,0x80000000,1,None,3,0x80,None)
        if not handle or handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
        _LOCKS[key]=handle
        _DIGESTS[key]=original_sha(path)
    return _DIGESTS[key]
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def require_case(protocol,condition):return base.require_case(protocol,condition)
def ordered_groups(groups):return base.ordered_groups(groups)

def reuse_identity(identity):
    return fingerprint({k:v for k,v in identity.items() if k!='modules'})

def external_reuse_plan(root,protocol):
    folder=root/'audit/external_stage17';path=folder/'original_frozen_protocol.json'
    original=read(path)
    assert fingerprint({k:v for k,v in original.items() if k!='approved_protocol_sha256'})==original['approved_protocol_sha256']
    assert original['versions']==protocol['versions']
    for name,checksum in original['modules'].items():assert original_sha(root/'src'/name)==checksum
    index={};protected={str(path.relative_to(root)):original_sha(path)}
    for packet in sorted((folder/'original_output/predictions').glob('*.json')):
        saved=read(packet);identity=saved['identity'];pred=packet.with_suffix('.csv')
        assert fingerprint(identity)==packet.stem
        assert saved['packet_sha256']==fingerprint({k:v for k,v in saved.items() if k!='packet_sha256'})
        assert identity['modules']==original['modules'] and identity['precision']==protocol['precision']
        assert identity['manifest_sha256']==protocol['manifest_sha256']
        assert original_sha(pred)==saved['predictions_sha256']
        record=dict(packet=str(packet.relative_to(root)),predictions=str(pred.relative_to(root)),packet_sha256=original_sha(packet),predictions_sha256=saved['predictions_sha256'],original_protocol_sha256=original['approved_protocol_sha256'])
        index[reuse_identity(identity)]=record
        protected[record['packet']]=record['packet_sha256'];protected[record['predictions']]=record['predictions_sha256']
    return index,protected

def import_external_prediction(root,protocol,identity,packet,pred):
    record=protocol['approved_external_prediction_reuse'].get(reuse_identity(identity))
    if record is None:return False
    oldpath=root/record['packet'];old=read(oldpath)
    assert original_sha(oldpath)==record['packet_sha256']
    assert reuse_identity(old['identity'])==reuse_identity(identity)
    assert old['packet_sha256']==fingerprint({k:v for k,v in old.items() if k!='packet_sha256'})
    source=root/record['predictions'];assert original_sha(source)==record['predictions_sha256']
    shutil.copy2(source,pred)
    saved={k:v for k,v in old.items() if k not in ['identity','packet_sha256']}
    saved.update(identity=identity,reused_external_prediction=record)
    saved['packet_sha256']=fingerprint(saved)
    cl.runner.immutable(packet,saved)
    print('REUSED preserved matching official prediction',packet.stem[:12],flush=True)
    return True
def _protect_origin_execution(root,folder,protocol,protected,modules):
    root=Path(root).resolve();origin_map=read(root/'provenance/development_origin_map.json')['runs']
    record=origin_map[folder.name];origin=root/record['evidence_prefix']
    private={}
    origin_folder=origin/'results/metrics/closed_loop_v1'/folder.name
    if record['group']=='local13':
        # The authenticated GTX handoff retained equivalence proofs and events,
        # but deliberately omitted ephemeral input/prediction cache packets.
        # Audit retained evidence without substituting another GPU's packets.
        meta=origin_folder/'evaluation_execution_v1.json';metadata=read(meta)
        assert metadata['original_protocol_sha256']==fingerprint(protocol)
        assert metadata['population_and_criteria_unchanged'] is True and metadata['training_changed'] is False
        assert metadata['helper']=='evaluation_execution_v1.py'
        for field,name in [('helper_sha256','evaluation_execution_v1.py'),('original_evaluator_sha256','controlled_pilot.py'),('tensor_helper_sha256','offline_tensor_cache_v1.py')]:
            assert original_sha(origin/'src'/name)==metadata[field]
        modules.add('evaluation_execution_v1.py')
        events_path=origin_folder/'evaluation_events_v1.jsonl'
        paths={meta,events_path}
        for line in events_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():continue
            event=json.loads(line)
            proof=origin/'results/metrics/development_execution_proofs_v1'/(event['proof_key']+'.json');checked=read(proof)
            assert checked['status']=='passed' and checked['exact_non_timing_metrics'] and checked['exact_predictions']
            identity=checked['identity']
            assert fingerprint(dict(role=event['role'],preprocessing=identity['inputs']['preprocessing'],backend=identity['backend'],batch_size=identity['batch_size'],model_class=identity['model_class'],code=identity['inputs']['code']))==event['proof_key']
            for name,checksum in checked['identity']['inputs']['code'].items():assert original_sha(origin/'src'/name)==checksum
            paths.add(proof)
        for path in paths:private[str(path.relative_to(origin))]=original_sha(path)
    else:
        _ORIGINAL_PROTECT(origin,origin_folder,protocol,private,modules)
    for relative,h in private.items():
        path=origin/relative;path.resolve().relative_to(root)
        protected[str(path.relative_to(root))]=h
    # Bind the unchanged per-run sidecars as well as their separately scoped inputs/proofs.
    for name in ['evaluation_execution_v1.json','evaluation_events_v1.jsonl','amp_recovery_execution_v1.json','amp_recovery_v1.jsonl']:
        path=folder/name
        if path.is_file():protected[str(path.relative_to(root))]=original_sha(path)
    amp=folder/'amp_recovery_execution_v1.json'
    if amp.is_file():
        data=read(amp);helper=origin/data['helper']
        assert original_sha(helper)==data['helper_sha256']
        assert original_sha(root/'src/retraining.py')==data['original_trainer_sha256']
        protected[str(helper.relative_to(root))]=original_sha(helper)
_ORIGINAL_PROTECT=base.protect_execution
def plan(root):
    root=Path(root).resolve();authorization=read(root/'provenance/stage17_user_authorization.json')
    assert authorization['selected_scope']=='terminal_plus_held4' and authorization['scope_pending_user_choice'] is False
    previous_protect=base.protect_execution;previous_sha=base.sha256_file
    base.protect_execution=_protect_origin_execution;base.sha256_file=sha256_file
    try:protocol=base.plan(root)
    finally:base.protect_execution=previous_protect;base.sha256_file=previous_sha
    original_count=len(protocol['inventory']);assert original_count==19680
    keep=[item for item in protocol['inventory'] if item['evaluation_kind']=='initial_clean' or item['batch_id']==12 and item['evaluation_kind'] in ['trajectory_clean','trajectory_current','adaptation_held_out_final']]
    assert len(keep)==3360 and len({x['run_id'] for x in keep})==120
    origins=read(root/'provenance/development_origin_map.json')['runs']
    for item in keep:
        origin=origins[item['run_id']]
        item['development_origin']=origin['group'];item['development_gpu']=origin.get('gpu')
    protocol['inventory']=keep
    needed={fingerprint(x['condition']) for x in keep}
    protocol['full_cases']=[c for c in protocol['full_cases'] if fingerprint(c) in needed]
    protocol['evaluation_cases']=[dict(corruption=c['corruption'],severity=c['severity']) for c in protocol['full_cases']]
    logical_primary=sum(x['evaluation_kind']!='adaptation_held_out_final' for x in keep)
    unique={fingerprint(dict(checkpoint=x['checkpoint']['sha256'],config=x['model_config'],case=x['condition'])) for x in keep}
    assert logical_primary==1440 and len(unique)==871
    protocol['schema']=4
    protocol['scope_revision']=dict(name='terminal_snapshots_with_four_held_out_types_v1',user_authorized_date=authorization['authorized_date'],selection_before_official_test=False,selection_before_this_checkout_official_evaluation=True,reason='User explicitly requested reducing repeated image passes, then selected retaining all four held-out types. A parallel original full evaluation was discovered already running; this is a budget amendment after that external evaluation began, without using its accuracy results for scope selection.',
        original_logical_observations=19680,total_logical_observations=3360,primary_logical_observations=1440,secondary_logical_observations=1920,unique_prediction_cases=871,
        selected_batches=[0,12],full_test_images_per_case=12630,held_out_types=['fog','frost','contrast','pixelation'],held_out_severity=3,
        not_measured=['Intermediate deployed checkpoints 1-11','Worst clean degradation across all twelve windows','Mean current-condition accuracy across all visual-positive windows','Held-out severity-response curves'])
    protocol['authorization']=authorization['authorization']
    protocol['primary_endpoints']=['Terminal clean accuracy change from the corresponding initial classifier','Terminal current-condition accuracy and gain versus the matched frozen-model baseline']
    protocol['evaluation_order']='Primary initial/terminal clean and terminal current-condition cases first; then four held-out types at severity3. Stable lexical condition/preprocessing grouping; independent of outcomes.'
    protocol['limitations'].append('Only initial and terminal states are independently tested. Longitudinal worst-case and twelve-window-average official-test endpoints are not estimated.')
    protocol['limitations'].append('Development origins include both GTX1650 and RTX4050; all official inference uses the single declared RTX4050 backend. Raw development timing is not hardware-matched.')
    protocol['limitations'].append('The authenticated local13 GTX handoff retains source-bound equivalence proofs and execution events, but omits ephemeral development input/prediction cache packets. Those omitted packets cannot be reaudited; no other GPU development cache substitutes for them. Official predictions are independent of development caches; matching completed official predictions from the stopped RTX4050 evaluation may be reused with source-bound checks and explicit provenance.')
    protocol['limitations'].append('A parallel execution started the original full Stage17 official evaluation before this reduced checkout was launched. The terminal-only scope is a user-requested budget amendment, not an untouched original test preregistration. No accuracy results were reviewed to choose this amendment.')
    protocol['execution_compatibility']=dict(origin_scoped_evidence=True,gtx_cache_not_used_for_rtx_official_inference=True,immutable_weight_hash_deduplication='Full SHA256 on first access; reuse only while a Win32 FILE_SHARE_READ handle prevents writes and deletion.',frozen_original_evaluators_unchanged=True)
    protocol['modules']['stage17_terminal_v1.py']=original_sha(Path(__file__))
    reuse,protected=external_reuse_plan(root,protocol)
    protocol['approved_external_prediction_reuse']=reuse
    protocol['protected'].update(protected)
    for name in ['provenance/development_origin_map.json','provenance/stage17_user_authorization.json','provenance/prepared.json','provenance/parallel_stage17_discovery.json','provenance/stage17_takeover.json']:
        protocol['protected'][name]=original_sha(root/name)
    protocol.pop('approved_protocol_sha256',None);protocol['approved_protocol_sha256']=fingerprint(protocol)
    return protocol

# Original run loop: only protocol/output path constants are changed.
def _run_frozen_loop(root):
    root = Path(root).resolve()
    cl.strict_determinism()
    protocol_path = root / 'configs/final_evaluation_protocol_terminal_v1.json'
    if protocol_path.exists():
        protocol = read(protocol_path)
    else:
        protocol = plan(root)
        cl.runner.immutable(protocol_path, protocol)
    assert fingerprint({k: v for k, v in protocol.items() if k != 'approved_protocol_sha256'}) == protocol['approved_protocol_sha256']
    for name, checksum in protocol['modules'].items():
        assert sha256_file(root / 'src' / name) == checksum
    for name, checksum in {**protocol['protected'], **protocol['approved_primary_matrices']}.items():
        assert sha256_file(root / name) == checksum
    cached_evaluate = tensor_cache.evaluate_cached
    if 'offline_tensor_batching_v1.py' in protocol['modules']:
        from .offline_tensor_batching_v1 import evaluate_cached as cached_evaluate
    out = root / 'results/metrics/independent_evaluation_terminal_v1' / protocol['approved_protocol_sha256'][:24]
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'predictions'
    cache.mkdir(exist_ok=True)
    rows = []
    groups = {}
    for item in protocol['inventory']:
        group = fingerprint(dict(condition=item['condition'], preprocessing=tensor_cache.preprocessing(item['model_config'])))
        groups.setdefault(group, []).append(item)
    with cl.runner.writer_lock(root / 'results/metrics/closed_loop_v1/.writer.lock'):
        pixels_sha = tensor_cache.pixel_fingerprint(root, protocol)
        cl.runner.immutable(out / 'official_pixel_snapshot.json', dict(protocol_sha256=protocol['approved_protocol_sha256'], images=12630, official_pixels_sha256=pixels_sha))
        primary_saved = False
        for group in ordered_groups(groups):
            if not primary_saved and groups[group][0]['evaluation_kind'] == 'adaptation_held_out_final':
                assert len(rows) == sum((item['evaluation_kind'] != 'adaptation_held_out_final' for item in protocol['inventory']))
                atomic_csv(pd.DataFrame(rows), out / 'primary_official_observations.csv')
                atomic_json(out / 'primary_evaluation_report.json', dict(status='complete', scope='Primary clean/current-condition evaluation only; secondary held-out evaluation continues', protocol_sha256=protocol['approved_protocol_sha256'], logical_observations=len(rows), unique_prediction_cases=len({row['packet_id'] for row in rows}), observations_sha256=sha256_file(out / 'primary_official_observations.csv'), official_test_evaluated=True))
                print('PRIMARY OFFICIAL EVALUATION COMPLETE; continuing all declared held-out cases', flush=True)
                primary_saved = True
            session = None
            verified = False
            try:
                for item in groups[group]:
                    c = item['condition']
                    require_case(protocol, c)
                    artifact = item['checkpoint']
                    cfg = item['model_config']
                    event_id = 'official_' + item['case_id']
                    identity = dict(checkpoint_sha256=artifact['sha256'], model_config=cfg, case=c, seed=2027, official_pixels_sha256=pixels_sha, manifest_sha256=protocol['manifest_sha256'], precision=protocol['precision'], modules=protocol['modules'])
                    key = fingerprint(identity)
                    packet = cache / (key + '.json')
                    pred = cache / (key + '.csv')
                    if not packet.exists():
                        import_external_prediction(root,protocol,identity,packet,pred)
                    if packet.exists():
                        saved = read(packet)
                        assert saved['identity'] == identity and sha256_file(pred) == saved['predictions_sha256']
                        assert saved['packet_sha256'] == fingerprint({k: v for k, v in saved.items() if k != 'packet_sha256'})
                    else:
                        if session is None:
                            print('OFFICIAL prepare FP32 mmap', group[:12], flush=True)
                            session = tensor_cache.prepare_official(root, protocol, cfg, c, 2027, event_id, pixels_sha, out / 'normalized_tensor_cache')
                        start = time.perf_counter()
                        metrics = cached_evaluate(root, protocol, cfg, artifact, c, 2027, event_id, pixels_sha, session, pred)
                        frame = pd.read_csv(pred)
                        assert len(frame) == 12630 and frame.image_id.is_unique and frame.predicted_label.between(0, 42).all()
                        saved = dict(identity=identity, metrics=metrics, seconds=time.perf_counter() - start, predictions_sha256=sha256_file(pred), timing_scope='Cached FP32 normalized inputs; preprocessing logged separately')
                        saved['packet_sha256'] = fingerprint(saved)
                        cl.runner.immutable(packet, saved)
                        print('OFFICIAL unique case', key[:12], len(rows) + 1, '/', len(protocol['inventory']), flush=True)
                    row = {k: v for k, v in item.items() if k not in ['checkpoint', 'model_config', 'condition']}
                    row.update(c, **saved['metrics'], checkpoint_sha256=artifact['sha256'], packet_id=key, predictions_path=str(pred.relative_to(root)))
                    rows.append(row)
                    if len(rows) % 100 == 0:
                        atomic_csv(pd.DataFrame(rows), out / 'progress.csv')
                if session is not None:
                    session.verify()
                    verified = True
            finally:
                if session is not None:
                    session.close(evict=verified)
        assert tensor_cache.pixel_fingerprint(root, protocol) == pixels_sha
        checkpoints = {item['checkpoint']['path']: item['checkpoint']['sha256'] for item in protocol['inventory']}
        for path, checksum in checkpoints.items():
            assert sha256_file(root / path) == checksum
        for name, checksum in {**protocol['protected'], **protocol['approved_primary_matrices']}.items():
            assert sha256_file(root / name) == checksum
        atomic_csv(pd.DataFrame(rows), out / 'official_observations.csv')
        assert len(rows) == len(protocol['inventory'])
        atomic_json(out / 'official_test_report.json', dict(status='complete', protocol_sha256=protocol['approved_protocol_sha256'], logical_observations=len(rows), unique_prediction_cases=len(list(cache.glob('*.json'))), official_test_evaluated=True, no_training_after_test=True, official_pixels_sha256=pixels_sha, input_cache_scope=protocol['input_tensor_cache'], observations_sha256=sha256_file(out / 'official_observations.csv')))
    return out

def run(root):
    out=_run_frozen_loop(root)
    protocol=read(Path(root)/'configs/final_evaluation_protocol_terminal_v1.json')
    report=read(out/'official_test_report.json')
    assert report['status']=='complete' and report['logical_observations']==3360 and report['unique_prediction_cases']==871
    report['scope_revision']=protocol['scope_revision']
    report['primary_endpoints']=protocol['primary_endpoints']
    report['limitations']=protocol['limitations']
    report['full_original_longitudinal_stage17_complete']=False
    report['selected_stage17_scope_complete']=True
    atomic_json(out/'official_test_report.json',report)
    return out
