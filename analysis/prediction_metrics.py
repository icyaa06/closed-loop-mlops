"""Prediction regressions and one-step saved-metric decision rules."""
import numpy as np

def flip_metrics(y,baseline,updated):
    y=np.asarray(y);baseline=np.asarray(baseline);updated=np.asarray(updated)
    if y.ndim!=1 or len(y)==0 or baseline.shape!=y.shape or updated.shape!=y.shape:raise ValueError('Mismatched labels')
    for a in [y,baseline,updated]:
        if a.dtype.kind not in 'iu' or a.min()<0 or a.max()>42:raise ValueError('Invalid class labels')
    old=baseline==y;new=updated==y;n=len(y)
    negative=int(np.count_nonzero(old&~new));positive=int(np.count_nonzero(~old&new))
    assert int(new.sum())-int(old.sum())==positive-negative
    return dict(images=n,baseline_correct=int(old.sum()),final_correct=int(new.sum()),negative_flips=negative,positive_flips=positive,
        negative_flip_rate=negative/n,positive_flip_rate=positive/n,
        conditional_negative_flip_rate=None if not old.any() else negative/int(old.sum()),
        prediction_churn_rate=float(np.mean(baseline!=updated)),accuracy_delta_pp=100*(positive-negative)/n,
        baseline_accuracy=float(old.mean()),final_accuracy=float(new.mean()))

def vector_decisions(candidate_clean,current_clean,initial_clean,bank_gain,tolerance,gain):
    candidate_clean=np.asarray(candidate_clean,dtype=float);current_clean=np.asarray(current_clean,dtype=float);initial_clean=np.asarray(initial_clean,dtype=float);bank_gain=np.asarray(bank_gain,dtype=float)
    assert candidate_clean.shape==current_clean.shape==initial_clean.shape and candidate_clean.ndim==2 and candidate_clean.shape[1]==2 and bank_gain.shape==(len(candidate_clean),)
    common=bank_gain>=gain-1e-12
    local=common&np.all(candidate_clean-current_clean>=-tolerance-1e-12,axis=1)
    initial=common&np.all(candidate_clean-initial_clean>=-tolerance-1e-12,axis=1)
    return local,initial
