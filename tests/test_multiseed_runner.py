import tempfile, unittest
from pathlib import Path
from src.run_experiments import matrix_for, key_for, seed_rules, writer_lock, immutable, authorize_dev, POLICIES, verify_artifact
from src.model_registry import ModelRegistry, sha256_file
from src.experiment_state import CycleJournal

def proto(): return dict(status='dev_frozen',official_test_authorized=False,model='dummy')

class MultiseedTests(unittest.TestCase):
    def test_matrix_and_counts(self):
        rows=matrix_for(proto()); self.assertEqual(len(rows),12); self.assertEqual(len({r['run_id'] for r in rows}),12)
        a=[r for r in rows if r['stage']=='A_NB10']; self.assertEqual({r['identity']['stream_seed'] for r in a},{7,17,27})
        self.assertEqual(sum(r['expected_attempts'] for r in a),108); self.assertEqual(sum(r['expected_observations'] for r in a),144)
        self.assertTrue(all(r['identity']['policies']==list(POLICIES) for r in rows))

    def test_hash_and_lock(self):
        p=proto(); self.assertEqual(key_for(p),key_for(dict(reversed(list(p.items()))))); self.assertNotEqual(key_for(p),key_for(dict(p,model='different')))
        with self.assertRaises(ValueError): authorize_dev(dict(p,official_test_authorized=True))
        with self.assertRaises(ValueError): matrix_for(dict(p,status='final'))

    def test_seed_pairing(self):
        self.assertEqual(seed_rules(17,2)['retrain_seed'],2017); self.assertEqual(seed_rules(27,2)['retrain_seed'],2027)
        self.assertEqual(seed_rules(17,2)['initial_training_seed'],7)

    def test_immutable_and_single_writer(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'cfg.json'; immutable(p,proto()); immutable(p,proto())
            with self.assertRaises(ValueError): immutable(p,dict(proto(),extra=1))
            lock=Path(t)/'lock'
            with writer_lock(lock):
                with self.assertRaises(RuntimeError):
                    with writer_lock(lock): pass
            self.assertFalse(lock.exists())

    def test_registry_separate_and_resume(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve(); a=root/'initial.safetensors'; a.write_bytes(b'm0'); b=root/'candidate.safetensors'; b.write_bytes(b'm1')
            regs=[ModelRegistry(root,root/f'{p}.json',a,'manifest','dummy',17) for p in POLICIES[:3]]
            j=CycleJournal(root/'journal.json',regs[0],dict(model='dummy',seed=17,manifest_sha256='manifest',strategy='no_gate'))
            ev=dict(batch_id=1,event_id='window_001'); j.begin('window_001',ev); self.assertIsNone(j.begin('window_001',ev)['prepared'])
            j.prepare(status='decision',metrics={},timings={'training_seconds':1},candidate_path=b,accepted=True,reason='test',decision_source='test')
            regs[0].decide('window_001',b,sha256_file(a),True,'test',decision_source='test')
            j2=CycleJournal(j.path,regs[0],j.identity); row=j2.finish(); self.assertTrue(row['recovered'] and row['accepted']); self.assertEqual(row['deployed']['sha256'],sha256_file(b))
            self.assertTrue(all(r.deployed_path()==a for r in regs[1:])); self.assertEqual(a.read_bytes(),b'm0')
            self.assertEqual(len(j2.read()['completed']),1); self.assertIsNone(j2.read()['pending'])

    def test_missing_candidate_fails(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(FileNotFoundError): verify_artifact(Path(t),dict(path='absent.safetensors',sha256='no'))

    def test_group_partition_reproducible(self):
        import pandas as pd
        from src.drift_scenarios import partition_stream
        f=pd.DataFrame([dict(role='adaptation_stream',group_id=str(i),image_id=f'{i}_{j}',path=f'{i}/{j}',label=i%43) for i in range(217) for j in range(3)])
        a=partition_stream(f,7); b=partition_stream(f,7); c=partition_stream(f,17)
        pd.testing.assert_frame_equal(a,b); self.assertFalse(a.equals(c))
        self.assertEqual(a.groupby('group_id').batch_id.nunique().max(),1); self.assertEqual(len(a),len(f))
        self.assertEqual(a.groupby('batch_id').group_id.nunique().tolist(),[19]+[18]*11)

if __name__=='__main__': unittest.main()
