import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
from src import final_import_adapter_v1 as adapter
from src.experiment_state import fingerprint
from src.model_registry import sha256_file

class ImportedEvidenceTests(unittest.TestCase):
    def test_hasher_detects_content_change(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'weight';p.write_bytes(b'old');sha=adapter.cached_hasher();first=sha(p)
            p.write_bytes(b'new data');self.assertNotEqual(first,sha(p));self.assertEqual(sha(p),sha256_file(p))
    def test_original_evidence_delegate_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/adapter.RECEIPT;p.parent.mkdir(parents=True);p.write_text(json.dumps({'run_origins':{}}))
            with patch.object(adapter.original,'protect_execution') as delegate:
                adapter.protect_imported_execution(root,root/'run',{}, {},set());delegate.assert_called_once()
    def test_namespaced_evidence_integrity_and_parent_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'runs/r1';folder.mkdir(parents=True);protocol={'fixture':'dev_only'}
            def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d),encoding='utf8')
            save(root/adapter.RECEIPT,{'run_origins':{'r1':{'evidence_root':'origins/group'}}})
            for name in ['evaluation_execution_v1.py','controlled_pilot.py','offline_tensor_cache_v1.py']:
                p=root/'src'/name;p.parent.mkdir(exist_ok=True);p.write_text('# fixture')
            metadata=dict(original_protocol_sha256=fingerprint(protocol),population_and_criteria_unchanged=True,training_changed=False,helper='evaluation_execution_v1.py',helper_sha256=sha256_file(root/'src/evaluation_execution_v1.py'),original_evaluator_sha256=sha256_file(root/'src/controlled_pilot.py'),tensor_helper_sha256=sha256_file(root/'src/offline_tensor_cache_v1.py'))
            save(folder/'evaluation_execution_v1.json',metadata)
            base=root/'origins/group/results/metrics'
            inputs={'identity':{'data':'fixture'},'shape':[1,3,2,2]};inputs['packet_sha256']=fingerprint(inputs);ik=fingerprint(inputs['identity'])
            proof={'status':'passed','exact_non_timing_metrics':True,'exact_predictions':True,'identity':{'inputs':{'code':{}}}}
            save(base/'development_execution_proofs_v1/p.json',proof);ip=base/'development_fp32_inputs_v1'/(ik+'.json');save(ip,inputs)
            (folder/'evaluation_events_v1.jsonl').write_text(json.dumps({'proof_key':'p','inputs_key':ik,'prediction_key':None})+'\n')
            protected={};adapter.protect_imported_execution(root,folder,protocol,protected,set())
            self.assertIn(ip.relative_to(root).as_posix(),protected)
            inputs['shape']=[99];save(ip,inputs)
            with self.assertRaises(AssertionError):adapter.protect_imported_execution(root,folder,protocol,{},set())
            with self.assertRaises(AssertionError):adapter.protect_imported_execution(root,folder,{'other':'protocol'},{},set())
            ip.unlink()
            save(root/adapter.RECEIPT,{'run_origins':{'r1':{'evidence_root':'origins/group','group':'remote48'}}})
            with self.assertRaises(AssertionError):adapter.protect_imported_execution(root,folder,protocol,{},set())
            save(root/adapter.RECEIPT,{'run_origins':{'r1':{'evidence_root':'origins/group','group':'local13'}}})
            adapter.protect_imported_execution(root,folder,protocol,{},set())
    def test_windows_lock_denies_writes_and_releases(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'protected';p.write_text('frozen')
            protocol={'protected':{'protected':'not used by lock'},'modules':{},'approved_primary_matrices':{},'inventory':[]}
            with adapter.frozen_files(root,protocol):
                self.assertEqual(p.read_text(),'frozen')
                with self.assertRaises(PermissionError):p.open('w')
            p.write_text('released');self.assertEqual(p.read_text(),'released')
