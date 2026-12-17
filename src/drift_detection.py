"""RBF biased MMD squared, fixed reference and clean-only empirical threshold."""
import time, json
from pathlib import Path
import numpy as np
from .features import require, sha, sample_groups

MAX_POOL=2000
BLOCK=128
TOL=1e-10

def checked(x,d=None):
    a=np.asarray(x,dtype=np.float64)
    require(a.ndim==2 and 0<len(a)<=MAX_POOL and a.shape[1]>0 and (d is None or a.shape[1]==d) and np.isfinite(a).all(),'Invalid feature matrix')
    return a

def distances(a,b):
    a=checked(a); b=checked(b,a.shape[1]); out=np.empty((len(a),len(b)),dtype=np.float64)
    bn=np.einsum('ij,ij->i',b,b)
    for i in range(0,len(a),BLOCK):
        q=a[i:i+BLOCK]; out[i:i+BLOCK]=np.maximum(np.einsum('ij,ij->i',q,q)[:,None]+bn[None,:]-2*q@b.T,0.)
    return out

def bandwidth(reference):
    x=checked(reference); d=distances(x,x); v=d[np.triu_indices(len(x),1)]; v=v[v>1e-12]
    require(len(v)>0,'No positive pairwise distances for bandwidth'); return float(np.median(v))

def kernel(a,b,sigma2):
    require(np.isfinite(sigma2) and sigma2>0,'Invalid bandwidth'); d=distances(a,b); d*=(-.5/sigma2); np.exp(d,out=d); return d

def nonnegative(v):
    require(np.isfinite(v) and v>=-TOL,'Numerically invalid MMD squared'); return max(0.,float(v))

class MMDDetector:
    def __init__(self,reference,sigma2,encoder_sha256,query_size,threshold=None):
        self.reference=checked(reference).copy(); self.reference.setflags(write=False)
        self.sigma2=float(sigma2); self.encoder_sha256=str(encoder_sha256); self.query_size=int(query_size)
        require(0<self.query_size<=MAX_POOL,'Invalid query size')
        self.rr=float(kernel(self.reference,self.reference,self.sigma2).mean()); self.threshold=None if threshold is None else float(threshold)
        require(self.threshold is None or (np.isfinite(self.threshold) and self.threshold>=0),'Invalid threshold')
    def score(self,batch_features):
        x=checked(batch_features,self.reference.shape[1]); require(len(x)==self.query_size,'Query sample size changed')
        return nonnegative(self.rr+kernel(x,x,self.sigma2).mean()-2*kernel(x,self.reference,self.sigma2).mean())
    def detect(self,batch_features,*,encoder_sha256):
        require(encoder_sha256==self.encoder_sha256,'Wrong encoder hash'); require(self.threshold is not None,'Detector not calibrated')
        t=time.perf_counter(); v=self.score(batch_features)
        return dict(score=v,threshold=self.threshold,detected=bool(v>self.threshold),n_ref=len(self.reference),n_query=self.query_size,sigma2=self.sigma2,bandwidth=float(np.sqrt(self.sigma2)),latency_ms=(time.perf_counter()-t)*1000)
    def fit_clean(self,features,index_windows,quantile=.95):
        require(self.threshold is None,'Threshold already frozen'); x=checked(features,self.reference.shape[1]); require(0<quantile<1,'Invalid quantile')
        # Two bounded matrices, largest 1680 x 1680 in NB11. No [N,M,D] allocation.
        kk=kernel(x,x,self.sigma2); kr=kernel(x,self.reference,self.sigma2).mean(axis=1)
        scores=[]
        for ids in index_windows:
            ix=np.asarray(ids,dtype=int); require(ix.shape==(self.query_size,) and len(np.unique(ix))==len(ix) and ix.min()>=0 and ix.max()<len(x),'Invalid calibration sample')
            scores.append(nonnegative(self.rr+kk[np.ix_(ix,ix)].mean()-2*kr[ix].mean()))
        require(len(scores)>0,'No calibration windows'); scores=np.asarray(scores); self.threshold=float(np.quantile(scores,quantile,method='higher')); return scores
    def state(self,reference_path):
        require(self.threshold is not None,'Detector not calibrated')
        return dict(schema=1,estimator='biased_mmd_squared_rbf',sigma2=self.sigma2,threshold=self.threshold,encoder_sha256=self.encoder_sha256,query_size=self.query_size,reference_sha256=sha(reference_path),dimension=self.reference.shape[1],n_reference=len(self.reference),decision='score > threshold')
    @classmethod
    def load(cls,state,reference_path,*,encoder_sha256):
        require(state['schema']==1 and state['estimator']=='biased_mmd_squared_rbf' and state['decision']=='score > threshold' and state['encoder_sha256']==encoder_sha256 and sha(reference_path)==state['reference_sha256'],'Invalid detector state/provenance')
        with np.load(reference_path,allow_pickle=False) as f: x=f['features']
        require(x.shape==(state['n_reference'],state['dimension']),'Reference shape mismatch')
        return cls(x,state['sigma2'],encoder_sha256,state['query_size'],state['threshold'])
