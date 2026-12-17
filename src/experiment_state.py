"""Single-writer, cycle-level journal. Registry decisions are recoverable after interruption.
No concurrent writers to a run. Unprepared interrupted attempts must be retried from
unchanged deployed weights with a fresh candidate filename. No intra-epoch resume.
"""
from pathlib import Path
import json, hashlib, time, math
from .model_registry import atomic_json, sha256_file


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

class CycleJournal:
    def __init__(self, path, registry, identity):
        self.path=Path(path); self.registry=registry
        self.identity=json.loads(json.dumps(identity,allow_nan=False))
        if not self.path.exists():
            r=registry.read()
            if r['events'] or r['version']!=0: raise ValueError('New journal requires a fresh registry')
            for k in ('model','seed','manifest_sha256'):
                if self.identity[k]!=r[k]: raise ValueError('Registry identity mismatch: '+k)
            atomic_json(self.path,dict(schema=1,identity=self.identity,identity_sha256=fingerprint(self.identity),initial=r['initial'],completed=[],pending=None))
        self.read()
    def read(self):
        s=json.loads(self.path.read_text(encoding='utf-8'))
        if s['identity']!=self.identity or s['identity_sha256']!=fingerprint(self.identity): raise ValueError('Run identity/configuration changed')
        r=self.registry.read()
        if r['initial']!=s['initial']: raise ValueError('Initial artifact changed')
        expected=[x['registry_event'] for x in s['completed'] if x['registry_event'] is not None]
        actual=r['events']
        if actual[:len(expected)]!=expected: raise ValueError('Registry and journal history diverged')
        extra=actual[len(expected):]
        p=s['pending']
        if extra and (len(extra)!=1 or not p or p['prepared'] is None or extra[0]['event_id']!=p['event_id']): raise ValueError('Unrecognized registry event; stop for manual investigation')
        last=s['completed'][-1]['deployed'] if s['completed'] else s['initial']
        if not extra and r['deployed']!=last: raise ValueError('Deployed pointer mismatch')
        return s
    def begin(self, event_id, event):
        s=self.read(); event=json.loads(json.dumps(event,allow_nan=False))
        if s['pending']:
            p=s['pending']
            if p['event_id']!=event_id or p['event']!=event: raise ValueError('Finish pending cycle first')
            return p
        if any(x['event_id']==event_id for x in s['completed']): raise ValueError('Cycle already completed')
        r=self.registry.read()
        p=dict(event_id=event_id,event=event,parent=r['deployed'],version_before=r['version'],prepared=None)
        s['pending']=p; atomic_json(self.path,s); return p
    def prepare(self, *, status, metrics, timings, candidate_path=None, accepted=None, reason=None, decision_source=None):
        s=self.read(); p=s['pending']
        if not p or p['prepared'] is not None: raise ValueError('Expected unprepared pending cycle')
        if status not in ('decision','no_trigger','training_failure'): raise ValueError('Invalid status')
        if status=='decision':
            if type(accepted) is not bool or not reason or not decision_source: raise ValueError('Explicit gate decision required')
            artifact=self.registry.artifact(candidate_path)
            if artifact['path'] in (s['initial']['path'],p['parent']['path']): raise ValueError('Candidate must be separate')
        else:
            if candidate_path is not None or accepted is not None: raise ValueError('No candidate for this status')
            if not reason: raise ValueError('Explicit reason required')
            artifact=None
        for k,v in timings.items():
            if v is not None and (type(v) not in (int,float) or not math.isfinite(v) or v<0): raise ValueError('Invalid timing: '+k)
        p['prepared']=dict(status=status,metrics=metrics,timings=timings,candidate=artifact,accepted=accepted,reason=reason,decision_source=decision_source)
        atomic_json(self.path,s)
    def finish(self):
        s=self.read(); p=s['pending']
        if not p or p['prepared'] is None: raise ValueError('Prepare cycle before finish')
        q=p['prepared']; r=self.registry.read(); event_id=p['event_id']; found=next((x for x in r['events'] if x['event_id']==event_id),None)
        timings=dict(q['timings']); timings['deployment_seconds']=None
        if found:
            if q['status']=='no_trigger' or found['before']!=p['parent'] or found['version_before']!=p['version_before']: raise ValueError('Recovered event mismatch')
            if q['status']=='decision' and (found.get('candidate')!=q['candidate'] or found.get('accepted') is not q['accepted'] or found.get('reason')!=q['reason'] or found.get('decision_source')!=q['decision_source']): raise ValueError('Recovered decision mismatch')
            if q['status']=='training_failure' and (found.get('status')!='training_failure' or found.get('reason')!=q['reason']): raise ValueError('Recovered failure mismatch')
        elif q['status']!='no_trigger':
            if r['deployed']!=p['parent'] or r['version']!=p['version_before']: raise ValueError('Stale parent')
            start=time.perf_counter()
            if q['status']=='decision':
                path=self.registry.verify(q['candidate'])
                found=self.registry.decide(event_id,path,p['parent']['sha256'],q['accepted'],q['reason'],decision_source=q['decision_source'])
            else: found=self.registry.record_failure(event_id,q['reason'])
            timings['deployment_seconds']=time.perf_counter()-start
        r=self.registry.read()
        row=dict(event_id=event_id,event=p['event'],status=q['status'],accepted=q['accepted'],reason=q['reason'],decision_source=q['decision_source'],metrics=q['metrics'],timings=timings,deployed=r['deployed'],deployed_version=r['version'],registry_event=found,recovered=bool(found and timings['deployment_seconds'] is None))
        s['completed'].append(row); s['pending']=None; atomic_json(self.path,s); return row
