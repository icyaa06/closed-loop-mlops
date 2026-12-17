"""Integration skeleton; callers supply actual drift, training and gate implementation.
No test access, no fabricated decision or metrics. One writer per run.
"""
from .experiment_logger import StageTimer, export_cycles


def run_cycle(journal,event_id,event,work,*,device=None):
    """work(parent_path,event,timer) returns explicit journal.prepare kwargs.
    If interrupted before prepare, retry from same parent with a fresh candidate filename.
    If interrupted after prepare, finish recorded decision without retraining.
    Work must use deterministic event seeds and return gate metrics only, never test metrics.
    """
    state=journal.read()
    previous=next((r for r in state['completed'] if r['event_id']==event_id),None)
    if previous is not None:
        if previous['event']!=event: raise ValueError('Completed event changed')
        return previous
    p=journal.begin(event_id,event)
    if p['prepared'] is not None: return journal.finish()
    timer=StageTimer(device)
    result=work(journal.registry.verify(p['parent']),event,timer)
    if 'timings' in result: raise ValueError('Use StageTimer for timings')
    journal.prepare(**result,timings=timer.values)
    return journal.finish()
