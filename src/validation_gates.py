"""Pure validation policies. Metrics are fractions, not percentages.
Training failure is handled separately by the caller, not as a gate rejection.
No data loading, state mutation or test access. Initial clean metrics are fixed per run.
"""
from collections.abc import Mapping
from numbers import Real
import math

STRATEGIES=('no_gate','local_gate','initial_reference_gate')

def _fraction(x, name):
    if isinstance(x,bool) or not isinstance(x,Real) or not math.isfinite(x) or not 0<=x<=1:
        raise ValueError(f'{name} must be a finite fraction in [0,1]')
    return float(x)

def _metric(m, key, name):
    if not isinstance(m,Mapping) or key not in m:
        raise ValueError(f'Missing {name}.{key}')
    return _fraction(m[key],f'{name}.{key}')

def decide_gate(strategy, candidate_clean=None, current_clean=None, initial_clean=None,
                candidate_shifted=None, current_shifted=None, clean_tolerance=0.01,
                min_shift_gain=0.01, *, macro_f1_tolerance=0.01):
    """For valid, successfully trained candidates only.
    For gated policies, supply metric mappings with accuracy and macro_f1.
    Shifted accuracy improvement is relative to the current deployed model in BOTH gates.
    Clean accuracy and macro F1 compare with current or immutable initial reference.
    No gate may omit all metrics; it never requires validation for deployment.
    Equality passes. Tolerances are absolute fractions (0.01 = 1 pp).
    """
    if strategy not in STRATEGIES: raise ValueError('Unknown strategy')
    ct=_fraction(clean_tolerance,'clean_tolerance')
    sg=_fraction(min_shift_gain,'min_shift_gain')
    ft=_fraction(macro_f1_tolerance,'macro_f1_tolerance')
    inputs=dict(candidate_clean=candidate_clean,current_clean=current_clean,initial_clean=initial_clean,
                candidate_shifted=candidate_shifted,current_shifted=current_shifted)
    if strategy=='no_gate':
        for name,m in inputs.items():
            if m is not None:
                for key in ('accuracy','macro_f1'): _metric(m,key,name)
        return dict(accepted=True,reason='no_gate_valid_candidate',reference=None,checks={},deltas={})
    vals={n:{k:_metric(m,k,n) for k in ('accuracy','macro_f1')} for n,m in inputs.items()}
    ref='current_clean' if strategy=='local_gate' else 'initial_clean'
    c=vals['candidate_clean']; r=vals[ref]; cs=vals['candidate_shifted']; ds=vals['current_shifted']
    delta=dict(clean_accuracy_vs_reference=c['accuracy']-r['accuracy'],
               clean_macro_f1_vs_reference=c['macro_f1']-r['macro_f1'],
               shifted_accuracy_vs_current=cs['accuracy']-ds['accuracy'],
               shifted_macro_f1_vs_current=cs['macro_f1']-ds['macro_f1'],
               clean_accuracy_vs_initial=c['accuracy']-vals['initial_clean']['accuracy'],
               clean_macro_f1_vs_initial=c['macro_f1']-vals['initial_clean']['macro_f1'])
    eps=1e-12
    checks=dict(clean_accuracy=delta['clean_accuracy_vs_reference']>=-ct-eps,
                clean_macro_f1=delta['clean_macro_f1_vs_reference']>=-ft-eps,
                shifted_accuracy_gain=delta['shifted_accuracy_vs_current']>=sg-eps)
    failed=[k for k,v in checks.items() if not v]
    return dict(accepted=not failed,reason='accepted_all_checks' if not failed else 'rejected:'+','.join(failed),
                reference=ref,checks=checks,deltas=delta)
