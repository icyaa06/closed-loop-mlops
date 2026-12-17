"""Exact FP32 development inputs and cross-run diagnostic memoization.

No training, gate decisions, populations, batch sizes, or precision are changed.
The first tensor-cache use per role/preprocessing/backend is compared with the
complete original evaluation. Execution records are separate from frozen science.
"""
from pathlib import Path
import copy,json,os,time,shutil
import numpy as np
import torch
import pandas as pd
import PIL
from . import controlled_pilot as controlled
from . import offline_tensor_cache_v1 as tensors
from .retraining import evaluate
from .features import model_tensor_hash
from .experiment_state import fingerprint
from .model_registry import sha256_file,atomic_json

ORIGINAL=controlled.checked_eval

def backend(device):
    return dict(device=str(device),torch=torch.__version__,threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
        tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        flash=torch.backends.cuda.flash_sdp_enabled(),memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),math=torch.backends.cuda.math_sdp_enabled(),cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))

def same(left,right):
    lm,ly,lp=left;rm,ry,rp=right
    if tensors.fingerprint({k:v for k,v in lm.items() if k!='validation_seconds'})!=tensors.fingerprint({k:v for k,v in rm.items() if k!='validation_seconds'}) or not np.array_equal(ly,ry) or not np.array_equal(lp,rp):
        raise ValueError('Optimized evaluation differs from complete original evaluation')

class Execution:
    def __init__(self):
        self.current=None;self.populations={};self.source=sha256_file(__file__)
    def population(self,root,frame):
        rows=frame[['image_id','path','label','group_id','role']].to_dict('records');key=fingerprint(rows)
        if key not in self.populations:
            pixels=[]
            for row in rows:
                p=(root/row['path']).resolve();p.relative_to(root)
                pixels.append(sha256_file(p))
            self.populations[key]=dict(rows_sha256=key,pixels_sha256=fingerprint(pixels),images=len(frame))
        return self.populations[key]
    def record(self,root,**event):
        if self.current is None:return
        protocol=self.current;folder=root/'results/metrics/closed_loop_v1'/fingerprint(protocol)[:24];folder.mkdir(parents=True,exist_ok=True)
        metadata=dict(original_protocol_sha256=fingerprint(protocol),helper='evaluation_execution_v1.py',helper_sha256=self.source,
            original_evaluator_sha256=sha256_file(root/'src/controlled_pilot.py'),tensor_helper_sha256=sha256_file(root/'src/offline_tensor_cache_v1.py'),
            population_and_criteria_unchanged=True,input_dtype='float32',training_changed=False,
            scope='Exact original batches and FP32 tensors. First input reuse per role/preprocessing/backend compared with complete original evaluation. Only initial_val predictions memoized across runs; gate decisions remain in original engine. validation_seconds on reused metrics is historical; events record actual request time. Not standalone end-to-end latency.')
        path=folder/'evaluation_execution_v1.json'
        if path.exists():
            if json.loads(path.read_text(encoding='utf8'))!=metadata:raise ValueError('Evaluation execution metadata changed')
        else:atomic_json(path,metadata)
        with (folder/'evaluation_events_v1.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(unix=time.time(),**event))+'\n')
    def __call__(self,model,root,frame,cfg,role,seed,event_id,case,device):
        start=time.perf_counter();root=Path(root).resolve()
        if role not in ('gate_val','initial_val') or set(frame.role)!={role}:raise ValueError('Development evaluation cache role mismatch')
        model.eval();population=self.population(root,frame)
        code={n:sha256_file(root/'src'/n) for n in ['evaluation_execution_v1.py','offline_tensor_cache_v1.py','controlled_pilot.py','corruptions.py','retraining.py']}
        # For severity0 the original Signs.__getitem__ never invokes corruption,
        # hence seed/event do not influence its pixels. All nonclean IDs stay exact.
        clean=case['severity']==0
        identity=dict(population=population,preprocessing=tensors.preprocessing(cfg),case=case,seed=None if clean else seed,event_id=None if clean else event_id,code=code,dtype='float32',versions=dict(numpy=np.__version__,pandas=pd.__version__,pillow=PIL.__version__,torch=torch.__version__))
        inputs_key=fingerprint(identity);directory=root/'results/metrics/development_fp32_inputs_v1'
        predictions=root/'results/metrics/development_prediction_cache_v1';predictions.mkdir(parents=True,exist_ok=True)
        execution=backend(device)
        fused=[[n,bool(m.fused_attn)] for n,m in model.named_modules() if hasattr(m,'fused_attn')]
        prediction_identity=dict(inputs=identity,tensors_sha256=model_tensor_hash(model),model_class=type(model).__module__+'.'+type(model).__qualname__,batch_size=cfg['batch_size'],num_classes=cfg['num_classes'],backend=execution,fused_attention=fused)
        key=fingerprint(prediction_identity);path=predictions/(key+'.json')
        if role=='initial_val' and path.exists():
            packet=json.loads(path.read_text(encoding='utf8'))
            if packet['identity']!=prediction_identity or packet['packet_sha256']!=fingerprint({k:v for k,v in packet.items() if k!='packet_sha256'}):raise ValueError('Diagnostic cache identity/checksum changed')
            proof=json.loads((root/'results/metrics/development_execution_proofs_v1'/(packet['proof_key']+'.json')).read_text(encoding='utf8'))
            if proof['status']!='passed' or not proof['exact_predictions'] or proof['identity']['inputs']['code']!=code:raise ValueError('Diagnostic equivalence proof changed')
            result=(copy.deepcopy(packet['metrics']),np.asarray(packet['truth'],dtype=np.int64),np.asarray(packet['prediction'],dtype=np.int64))
            self.record(root,role=role,inputs_key=inputs_key,prediction_key=key,prediction_hit=True,proof_key=packet['proof_key'],actual_request_seconds=time.perf_counter()-start)
            return result
        original=controlled.data_for(root,frame,cfg,role,seed,event_id,case)
        directory.mkdir(parents=True,exist_ok=True)
        blobs=sorted(directory.glob('*.npy'),key=lambda p:p.stat().st_mtime);size=sum(p.stat().st_size for p in blobs)
        required=len(frame)*3*int(cfg['image_size'])**2*4
        for blob in blobs:
            if size+required<=48*2**30:break
            blob.resolve().relative_to(directory.resolve());size-=blob.stat().st_size;blob.unlink()
        if shutil.disk_usage(directory).free<required+5*2**30:raise RuntimeError('Insufficient free disk for exact input cache')
        session=tensors.prepare_cache(directory,original,identity,(len(frame),3,cfg['image_size'],cfg['image_size']))
        proof_key=fingerprint(dict(role=role,preprocessing=identity['preprocessing'],backend=execution,batch_size=cfg['batch_size'],model_class=prediction_identity['model_class'],code=code))
        proof_folder=root/'results/metrics/development_execution_proofs_v1';proof_folder.mkdir(parents=True,exist_ok=True);proof=proof_folder/(proof_key+'.json')
        try:
            result=evaluate(model,session,device=device,batch_size=cfg['batch_size'],num_classes=cfg['num_classes'])
            if not proof.exists():
                fresh=ORIGINAL(model,root,frame,cfg,role,seed,event_id,case,device);same(fresh,result)
                atomic_json(proof,dict(status='passed',exact_non_timing_metrics=True,exact_predictions=True,identity=prediction_identity,inputs_key=inputs_key,original_validation_seconds=fresh[0]['validation_seconds'],cached_validation_seconds=result[0]['validation_seconds']))
            else:
                checked=json.loads(proof.read_text(encoding='utf8'))
                if checked['status']!='passed' or checked['identity']['inputs']['code']!=code:raise ValueError('Evaluation proof changed')
        finally:session.close()
        if not np.array_equal(result[1],frame.label.to_numpy()):raise ValueError('Cached evaluation order mismatch')
        if role=='initial_val':
            packet=dict(identity=prediction_identity,metrics=result[0],truth=result[1].tolist(),prediction=result[2].tolist(),proof_key=proof_key)
            packet['packet_sha256']=fingerprint(packet);atomic_json(path,packet)
        self.record(root,role=role,inputs_key=inputs_key,prediction_key=key if role=='initial_val' else None,prediction_hit=False,proof_key=proof_key,actual_request_seconds=time.perf_counter()-start)
        return result

EXECUTION=Execution()
def install(module):
    if getattr(module,'_development_execution_installed',False):return EXECUTION
    original=module.frozen_protocol
    def observed(*args,**kwargs):
        protocol=original(*args,**kwargs);EXECUTION.current=protocol;return protocol
    module.frozen_protocol=observed;module.checked_eval=EXECUTION;controlled.checked_eval=EXECUTION
    module._development_execution_installed=True
    return EXECUTION
