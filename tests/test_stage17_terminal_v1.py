import unittest,tempfile,json
from pathlib import Path
from src import stage17_terminal_v1 as t

class PreservedOfficialPredictionTests(unittest.TestCase):
    def fixture(self,root):
        identity=dict(checkpoint_sha256='weight',model_config={'model':'fixture'},case={'corruption':'clean','severity':0},seed=2027,official_pixels_sha256='pixels',manifest_sha256='manifest',precision='FP16',modules={'old.py':'old'})
        pred=root/'preserved.csv';pred.write_text('image_id,true_label,predicted_label\n0,1,1\n')
        old=dict(identity=identity,metrics={'accuracy':1.0},predictions_sha256=t.original_sha(pred),seconds=1.0)
        old['packet_sha256']=t.fingerprint(old)
        packet=root/'preserved.json';t.atomic_json(packet,old)
        record=dict(packet=packet.name,predictions=pred.name,packet_sha256=t.original_sha(packet),predictions_sha256=t.original_sha(pred),original_protocol_sha256='original')
        protocol={'approved_external_prediction_reuse':{t.reuse_identity(identity):record}}
        return identity,protocol
    def test_matching_result_reused_with_provenance_and_exact_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);identity,protocol=self.fixture(root)
            identity=dict(identity,modules={'new_wrapper.py':'new'})
            self.assertTrue(t.import_external_prediction(root,protocol,identity,root/'new.json',root/'new.csv'))
            result=t.read(root/'new.json')
            self.assertEqual(result['identity'],identity)
            self.assertEqual((root/'new.csv').read_bytes(),(root/'preserved.csv').read_bytes())
            self.assertEqual(result['packet_sha256'],t.fingerprint({k:v for k,v in result.items() if k!='packet_sha256'}))
            self.assertIn('reused_external_prediction',result)
    def test_changed_scientific_identity_cannot_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);identity,protocol=self.fixture(root)
            for key,value in [('checkpoint_sha256','other'),('seed',7),('precision','FP32'),('official_pixels_sha256','other'),('case',{'corruption':'fog','severity':3}),('model_config',{'model':'different'})]:
                self.assertFalse(t.import_external_prediction(root,protocol,dict(identity,**{key:value}),root/'new.json',root/'new.csv'))
            self.assertFalse((root/'new.json').exists())
    def test_corrupted_preserved_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);identity,protocol=self.fixture(root)
            (root/'preserved.csv').write_text('corrupted')
            with self.assertRaises(AssertionError):t.import_external_prediction(root,protocol,identity,root/'new.json',root/'new.csv')
