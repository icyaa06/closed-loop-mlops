"""Bind original stage15 shards to the previously approved reduced official plan.

Only evidence locations and execution provenance differ. The v3 evaluator, inputs,
precision, cases, checkpoints, metrics and 19,680 logical references are retained.
"""
from pathlib import Path
import json, types, hashlib, ctypes
from contextlib import contextmanager
from . import final_evaluation_v3 as original
from .experiment_state import fingerprint
from .model_registry import sha256_file

RECEIPT='provenance/stage15_full96/import_receipt.json'
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def protect_imported_execution(root,folder,protocol,protected,modules):
    receipt=read(Path(root)/RECEIPT)
    origin=receipt['run_origins'].get(folder.name)
    if origin is None:return original.protect_execution(root,folder,protocol,protected,modules)
    meta=folder/'evaluation_execution_v1.json'
    if not meta.exists():return
    metadata=read(meta)
    assert metadata['original_protocol_sha256']==fingerprint(protocol)
    assert metadata['population_and_criteria_unchanged'] is True and metadata['training_changed'] is False
    assert metadata['helper']=='evaluation_execution_v1.py'
    for field,module in [('helper_sha256','evaluation_execution_v1.py'),('original_evaluator_sha256','controlled_pilot.py'),('tensor_helper_sha256','offline_tensor_cache_v1.py')]:
        assert metadata[field]==sha256_file(root/'src'/module)
    modules.add('evaluation_execution_v1.py')
    event_path=folder/'evaluation_events_v1.jsonl';paths={meta,event_path}
    evidence=root/origin['evidence_root']/'results/metrics'
    for event in [json.loads(line) for line in event_path.read_text(encoding='utf8').splitlines() if line.strip()]:
        proof=evidence/'development_execution_proofs_v1'/(event['proof_key']+'.json');checked=read(proof)
        assert checked['status']=='passed' and checked['exact_non_timing_metrics'] and checked['exact_predictions']
        for name,checksum in checked['identity']['inputs']['code'].items():assert sha256_file(root/'src'/name)==checksum
        paths.add(proof)
        inputs=evidence/'development_fp32_inputs_v1'/(event['inputs_key']+'.json')
        if inputs.exists():
            packet=read(inputs)
            assert packet['packet_sha256']==fingerprint({k:v for k,v in packet.items() if k!='packet_sha256'})
            assert fingerprint(packet['identity'])==event['inputs_key'];paths.add(inputs)
        else:
            assert origin['group']=='local13','Unexpected missing cache evidence outside documented GTX export'
        if event['prediction_key'] is not None:
            prediction=evidence/'development_prediction_cache_v1'/(event['prediction_key']+'.json')
            if prediction.exists():
                packet=read(prediction)
                assert packet['packet_sha256']==fingerprint({k:v for k,v in packet.items() if k!='packet_sha256'})
                assert fingerprint(packet['identity'])==event['prediction_key'] and packet['proof_key']==event['proof_key'];paths.add(prediction)
            else:assert origin['group']=='local13','Unexpected missing prediction evidence outside documented GTX export'
    for path in paths:protected[path.relative_to(root).as_posix()]=sha256_file(path)

def cached_hasher():
    memo={}
    def sha(path):
        path=Path(path);stat=path.stat();key=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
        if key not in memo:memo[key]=sha256_file(path)
        return memo[key]
    return sha

def plan(root):
    root=Path(root).resolve();receipt=read(root/RECEIPT)
    assert receipt['status']=='verified_materialized' and receipt['trajectories']==96 and receipt['observations']==4608
    assert len(receipt['run_origins'])==96
    # Isolated binding of original code; frozen modules and their globals remain untouched.
    env=dict(original.plan.__globals__,protect_execution=protect_imported_execution,sha256_file=cached_hasher())
    p=types.FunctionType(original.plan.__code__,env)(root)
    sha=env['sha256_file']
    for relative,expected in receipt['files'].items():
        assert sha(root/relative)==expected,relative
        p['protected'][relative]=expected
    p['protected'][RECEIPT]=sha(root/RECEIPT)
    p['modules']['final_import_adapter_v1.py']=sha(root/'src/final_import_adapter_v1.py')
    p['stage15_execution_provenance']=dict(import_receipt=RECEIPT,archive_sha256=receipt['archive_sha256'],groups={'remote48':48,'local13':13,'remaining35':35},limitations=receipt['limitations'],numerical_execution_adjustment=read(root/'results/metrics/closed_loop_general/aggregate15/matrix_report.json')['numerical_execution_adjustment'],source_protocols_preserved=True,evaluation_gpu='NVIDIA GeForce RTX 4050 Laptop GPU',all_policies_evaluated_on_same_test_backend=True)
    p['limitations']+=receipt['limitations']
    gaps=[]
    for rid,origin in receipt['run_origins'].items():
        evidence=root/origin['evidence_root']/'results/metrics'
        events=root/'results/metrics/closed_loop_v1'/rid/'evaluation_events_v1.jsonl'
        missing_inputs=set();missing_predictions=set()
        for event in [json.loads(line) for line in events.read_text(encoding='utf8').splitlines() if line.strip()]:
            key=event['inputs_key']
            if not (evidence/'development_fp32_inputs_v1'/(key+'.json')).exists():missing_inputs.add(key)
            key=event['prediction_key']
            if key is not None and not (evidence/'development_prediction_cache_v1'/(key+'.json')).exists():missing_predictions.add(key)
        if missing_inputs or missing_predictions:
            assert origin['group']=='local13'
            gaps.append(dict(run_id=rid,origin='local13',input_metadata_not_exported=sorted(missing_inputs),prediction_cache_packets_not_exported=sorted(missing_predictions)))
    p['development_cache_evidence_gaps']=gaps
    if gaps:p['limitations'].append('Original local13 export omitted disposable FP32-input metadata and memoized-prediction cache packets. Original per-run evaluation events, available equivalence proofs, diagnostic prediction CSVs with SHA metadata, journals and all final/candidate weights are retained. Those missing cache packets are not reconstructed or claimed verified. All official predictions are freshly computed from authenticated weights on the common evaluator.')
    p['execution_adapter']='Resolve origin-specific cache evidence only; use unchanged final_evaluation_v3 evaluator and approved reduced scope'
    p.pop('approved_protocol_sha256');p['approved_protocol_sha256']=fingerprint(p)
    assert len(p['inventory'])==19680
    return p

@contextmanager
def frozen_files(root,protocol):
    """Windows sharing locks protect existing bytes, including hard-linked weights."""
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    kernel.CreateFileW.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
    paths={Path(root)/p for p in protocol['protected']}
    paths.update(Path(root)/'src'/p for p in protocol['modules'])
    paths.update(Path(root)/p for p in protocol['approved_primary_matrices'])
    paths.update(Path(root)/i['checkpoint']['path'] for i in protocol['inventory'])
    seen=set();handles=[]
    try:
        for path in sorted(paths):
            s=path.stat();identity=(s.st_dev,s.st_ino)
            if identity in seen:continue
            seen.add(identity)
            handle=kernel.CreateFileW(str(path.resolve()),0x80000000,1,None,3,0x80,None)
            if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
            handles.append(handle)
        yield
    finally:
        for handle in reversed(handles):kernel.CloseHandle(handle)

def run(root):
    root=Path(root).resolve();path=root/'configs/final_evaluation_protocol_v3.json'
    if not path.exists():original.cl.runner.immutable(path,plan(root))
    protocol=read(path)
    assert protocol['modules']['final_import_adapter_v1.py']==sha256_file(root/'src/final_import_adapter_v1.py')
    with frozen_files(root,protocol):return original.run(root)
