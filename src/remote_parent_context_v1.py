"""Authenticate original development evidence while declaring a second GPU."""
import copy
def restore_parent(context,saved):
    actual=context['protocol'];observed=actual['versions'];expected=saved['versions']
    for key,value in expected.items():
        if key in ('device','python'):continue
        if observed[key]!=value:raise ValueError('Pinned scientific library differs: '+key)
    if observed['python'].split('.')[:2]!=expected['python'].split('.')[:2]:raise ValueError('Use the same Python minor version3.12')
    left=copy.deepcopy(actual);left['versions']=copy.deepcopy(expected)
    if left!=saved:raise ValueError('Upstream evidence changed beyond declared GPU/Python patch')
    result=dict(context);result['protocol']=copy.deepcopy(saved)
    result['execution_environment']=copy.deepcopy(observed)
    return result
