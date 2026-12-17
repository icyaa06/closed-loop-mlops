"""Draft twelve-window controlled visual drift design; no model/test access."""
from numbers import Integral
import hashlib
import numpy as np
import pandas as pd
from .corruptions import TRAIN_KINDS

# Same adaptation partition and event identifiers across scenarios/policies/models.
# No-drift means no imposed visual corruption, not identical class counts per window.
SCENARIOS=('no_drift','abrupt','gradual','recurring')
N_BATCHES=12
DESIGN={
 'no_drift':[('clean',0)]*12,
 'abrupt':[('clean',0)]*3+[('blur',3)]*9,
 'gradual':[('clean',0)]*3+[('blur',s) for s in (1,1,2,2,3,3,4,4,5)],
 'recurring':[('clean',0),('blur',3),('blur',3),('clean',0),('brightness',3),('brightness',3),('clean',0),('gaussian_noise',3),('gaussian_noise',3),('clean',0),('blur',3),('blur',3)],
}

def _seed(seed):
    if isinstance(seed,bool) or not isinstance(seed,Integral) or not 0<=seed<2**32: raise ValueError('Invalid experiment seed')
    return int(seed)

def make_schedule(scenario,n_batches,seed,config=None):
    seed=_seed(seed)
    if scenario not in SCENARIOS or n_batches!=N_BATCHES: raise ValueError('Draft supports exactly 12 windows and named scenarios')
    if config is not None and (config.get('n_batches',N_BATCHES)!=N_BATCHES or config.get('design_id','visual_drift_pilot_v1')!='visual_drift_pilot_v1'):
        raise ValueError('Unexpected draft schedule config')
    return [dict(batch_id=i,event_id=f'window_{i:03d}',corruption=k,severity=s,scheduled_attempt=True) for i,(k,s) in enumerate(DESIGN[scenario],1)]

def partition_stream(frame,seed,n_batches=N_BATCHES):
    """Assign whole groups once, balance number of groups, not labels.
    Input must contain adaptation_stream only. Random partition is paired by seed.
    """
    seed=_seed(seed)
    required={'role','group_id','image_id','label','path'}
    if not required.issubset(frame.columns) or frame.empty or set(frame.role)!={'adaptation_stream'}: raise ValueError('Expected adaptation_stream only')
    if frame.group_id.isna().any() or frame.image_id.isna().any() or not frame.image_id.is_unique: raise ValueError('Missing groups or duplicate images')
    if frame.groupby('group_id').label.nunique().max()!=1: raise ValueError('Mixed-label group')
    if n_batches!=N_BATCHES: raise ValueError('Expected 12 windows')
    groups=sorted(frame.group_id.astype(str).unique())
    if len(groups)<n_batches: raise ValueError('Not enough groups')
    rng=np.random.default_rng(seed); rng.shuffle(groups)
    # The existing GTSRB manifest has equal 30-frame tracks. No class balancing.
    mapping={g:i for i,chunk in enumerate(np.array_split(groups,n_batches),1) for g in chunk}
    out=frame.copy(); out['batch_id']=out.group_id.astype(str).map(mapping).astype(int)
    out['event_id']=out.batch_id.map(lambda i:f'window_{i:03d}')
    out=out.sort_values(['batch_id','group_id','image_id']).reset_index(drop=True)
    if len(out)!=len(frame) or out.groupby('group_id').batch_id.nunique().max()!=1 or out.batch_id.nunique()!=n_batches: raise RuntimeError('Partition invariant failed')
    return out
