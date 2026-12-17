"""Exact contiguous batches from verified FP32 mmap; frozen evaluators unchanged.

The evaluation function executes its original Python bytecode with an isolated
loader binding. Original module globals, precision, loss reduction, batch order,
last partial batch, metrics and authorization checks are preserved.
"""
import types
import numpy as np
import torch
from . import offline_tensor_cache_v1 as cache
from . import retraining

def batches(dataset,batch,seed,shuffle,device):
    if not isinstance(dataset,cache.CachedSigns):
        return retraining.loader(dataset,batch,seed,shuffle,device)
    if shuffle:raise ValueError('Fast evaluation must not shuffle')
    if type(batch) is not int or batch<1:raise ValueError('Invalid batch size')
    def iterate():
        for start in range(0,len(dataset),batch):
            stop=min(start+batch,len(dataset))
            x=torch.from_numpy(np.array(dataset.array[start:stop],dtype=np.float32,order='C',copy=True))
            y=torch.from_numpy(np.array(dataset.labels[start:stop],dtype=np.int64,copy=True))
            if device.type=='cuda':x=x.pin_memory();y=y.pin_memory()
            yield x,y
    return iterate()

def bound(function,**bindings):
    original=getattr(function,'__wrapped__',function)
    result=types.FunctionType(original.__code__,{**original.__globals__,**bindings},original.__name__,original.__defaults__,original.__closure__)
    result.__kwdefaults__=original.__kwdefaults__
    return result

evaluate=torch.inference_mode()(bound(retraining.evaluate,loader=batches))
# Preserve the original official-test guards and CSV export code, changing only
# its evaluator binding. Neither frozen module receives any mutation.
evaluate_cached=bound(cache.evaluate_cached,evaluate=evaluate)
