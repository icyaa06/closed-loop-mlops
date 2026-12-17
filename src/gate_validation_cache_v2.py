"""Audited execution cache for unchanged NB13/14 gate mathematics.

Original frozen source files and protocol IDs are preserved. Per-run sidecars
declare this execution layer. The first cache reuse is compared against a fresh
original evaluation; subsequent reuse requires exact tensor/input/code identity.
"""
from pathlib import Path
import inspect,json,os,time,copy
import torch
from .features import model_tensor_hash
from .experiment_state import fingerprint
from .model_registry import sha256_file,atomic_json

def without_timing(value):
    if isinstance(value,dict):return {k:without_timing(v) for k,v in value.items() if k!='validation_seconds'}
    if isinstance(value,list):return [without_timing(v) for v in value]
    return value

class ExactGateCache:
    def __init__(self,original,bank):
        self.original=original;self.bank=copy.deepcopy(bank);self.current_protocol=None
        self.source_sha256=sha256_file(__file__)
        self.original_sha256=sha256_file(inspect.getsourcefile(original))
    def identity(self,model,ctx,device):
        frame=ctx['gate']
        if set(frame.role)!={'gate_val'} or not frame.image_id.is_unique:raise ValueError('Gate cache role mismatch')
        return dict(schema=1,tensors_sha256=model_tensor_hash(model),model_class=type(model).__module__+'.'+type(model).__qualname__,
            config=ctx['cfg'],manifest_sha256=ctx['hashes']['manifest'],gate_population_sha256=fingerprint(frame[['image_id','path','label','group_id','role']].to_dict('records')),gate_images=len(frame),
            bank=self.bank,gate_seed=13001,versions=ctx['versions'],original_modules=ctx['protocol']['modules'],original_gate_sha256=self.original_sha256,cache_source_sha256=self.source_sha256,
            backend=dict(device=str(device),threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),tf32=torch.backends.cuda.matmul.allow_tf32,
                flash=torch.backends.cuda.flash_sdp_enabled(),memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),math=torch.backends.cuda.math_sdp_enabled(),cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                fused_attention=[[name,bool(m.fused_attn)] for name,m in model.named_modules() if hasattr(m,'fused_attn')]))
    def __call__(self,model,ctx,device):
        start=time.perf_counter();model.eval();identity=self.identity(model,ctx,device);key=fingerprint(identity)
        cache=ctx['root']/'results/metrics/exact_gate_execution_cache_v2';cache.mkdir(parents=True,exist_ok=True)
        path=cache/(key+'.json');proof=cache/'equivalence_proof.json';hit=path.exists();verified_now=False
        if hit:
            packet=json.loads(path.read_text(encoding='utf8'))
            if packet['identity']!=identity or packet['packet_sha256']!=fingerprint({k:v for k,v in packet.items() if k!='packet_sha256'}):raise ValueError('Gate cache identity/checksum mismatch')
            values=packet['values']
            if not proof.exists():
                fresh=self.original(model,ctx,device)
                if without_timing(list(fresh))!=without_timing(values):raise ValueError('Cached gate does not match original evaluation exactly')
                atomic_json(proof,dict(status='passed',cache_source_sha256=self.source_sha256,original_gate_sha256=self.original_sha256,key=key,exact_non_timing_metrics=True))
                verified_now=True
            else:
                checked=json.loads(proof.read_text(encoding='utf8'))
                if checked['cache_source_sha256']!=self.source_sha256 or checked['original_gate_sha256']!=self.original_sha256 or checked['status']!='passed':raise ValueError('Execution cache proof changed')
        else:
            values=list(self.original(model,ctx,device));packet=dict(identity=identity,values=values,first_uncached_request_seconds=time.perf_counter()-start)
            packet['packet_sha256']=fingerprint(packet);atomic_json(path,packet)
        if self.current_protocol is not None:
            protocol=self.current_protocol;run_id=fingerprint(protocol)[:24];out=ctx['root']/'results/metrics/closed_loop_v1'/run_id;out.mkdir(parents=True,exist_ok=True)
            scope=dict(original_protocol_sha256=fingerprint(protocol),cache_source_sha256=self.source_sha256,original_gate_sha256=self.original_sha256,
                population_and_criteria_unchanged=True,identity_rule='exact model tensor bytes, complete gate rows, preprocessing, fixed bank/seed, source and backend',
                timing_scope='Outer journal stages record actual time; metrics.validation_seconds may originate from an earlier identical evaluation; cache is not standalone latency')
            meta=out/'execution_cache_v2.json'
            if meta.exists():
                if json.loads(meta.read_text(encoding='utf8'))!=scope:raise ValueError('Execution cache sidecar changed')
            else:atomic_json(meta,scope)
            with (out/'gate_cache_events_v2.jsonl').open('a',encoding='utf8') as log:
                log.write(json.dumps(dict(unix=time.time(),key=key,cache_hit=hit,verified_against_original=verified_now,actual_request_seconds=time.perf_counter()-start))+'\n')
        return tuple(copy.deepcopy(values))

def install(module):
    if getattr(module,'_exact_execution_cache_installed',False):return module.gate_metrics
    cache=ExactGateCache(module.gate_metrics,module.BANK);original_freeze=module.frozen_protocol
    def observed_protocol(*args,**kwargs):
        result=original_freeze(*args,**kwargs);cache.current_protocol=result;return result
    module.frozen_protocol=observed_protocol;module.gate_metrics=cache;module._exact_execution_cache_installed=True
    return cache
