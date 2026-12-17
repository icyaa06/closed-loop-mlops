"""Local single-writer checkpoint registry. Decisions are supplied by caller, not invented here."""
from pathlib import Path
import hashlib, json, os, uuid

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

class ModelRegistry:
    def __init__(self, project_root, state_path, initial_path, manifest_sha, model, seed):
        self.root = Path(project_root).resolve(); self.path = Path(state_path).resolve()
        initial = self.artifact(initial_path)
        expected = dict(schema=1, model=model, seed=int(seed), manifest_sha256=manifest_sha, initial=initial)
        if self.path.exists():
            state = self.read()
            if any(state[k] != v for k,v in expected.items()): raise ValueError('Registry configuration mismatch')
        else:
            atomic_json(self.path, dict(**expected, deployed=initial, version=0, events=[]))
    def artifact(self, path):
        path = Path(path).resolve()
        if path.suffix != '.safetensors': raise ValueError('Expected safetensors artifact')
        return dict(path=path.relative_to(self.root).as_posix(), sha256=sha256_file(path))
    def verify(self, artifact):
        path = (self.root/artifact['path']).resolve(); path.relative_to(self.root)
        if sha256_file(path) != artifact['sha256']: raise ValueError('Artifact checksum mismatch')
        return path
    def read(self):
        state = json.loads(self.path.read_text(encoding='utf-8'))
        self.verify(state['initial']); self.verify(state['deployed'])
        return state
    def deployed_path(self): return self.verify(self.read()['deployed'])
    def decide(self, event_id, candidate_path, parent_sha, accepted, reason, *, decision_source):
        if type(accepted) is not bool or not reason or not decision_source: raise ValueError('Explicit decision required')
        state = self.read()
        if any(e['event_id']==event_id for e in state['events']): raise ValueError('Duplicate event ID')
        if parent_sha != state['deployed']['sha256']: raise ValueError('Stale candidate parent')
        candidate = self.artifact(candidate_path)
        if candidate['path'] in [state['initial']['path'], state['deployed']['path']]: raise ValueError('Candidate must be a separate artifact')
        if any(e.get('candidate',{}).get('path') == candidate['path'] for e in state['events']): raise ValueError('Candidate path already used')
        before = state['deployed'].copy(); before_version = state['version']
        if accepted: state['deployed'] = candidate; state['version'] += 1
        event = dict(event_id=event_id, candidate=candidate, parent_sha256=parent_sha, accepted=accepted,
                     reason=reason, decision_source=decision_source, before=before, after=state['deployed'].copy(),
                     version_before=before_version, version_after=state['version'])
        state['events'].append(event); atomic_json(self.path,state)
        return event
    def record_failure(self, event_id, reason):
        state=self.read()
        if any(e['event_id']==event_id for e in state['events']): raise ValueError('Duplicate event ID')
        event=dict(event_id=event_id, status='training_failure', accepted=None, reason=str(reason),
                   before=state['deployed'].copy(), after=state['deployed'].copy(),
                   version_before=state['version'],version_after=state['version'])
        state['events'].append(event); atomic_json(self.path,state); return event
