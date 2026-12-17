import unittest,tempfile,copy
from pathlib import Path
from src import closed_loop_general as cl
class GeneralIdentityTests(unittest.TestCase):
    def test_initial_checkpoint_and_seed_are_identity_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'src').mkdir()
            names=['closed_loop_v1.py','closed_loop_general.py','architecture_adapters_v1.py','vendor_microvitv2_v1.py','run_experiments.py','features.py','drift_detection.py','drift_robustness.py','drift_evaluation.py','retraining.py','validation_gates.py','controlled_pilot.py','model_registry.py','experiment_state.py','experiment_runner.py']
            for name in names:(root/'src'/name).write_text('source')
            report=root/cl.ROBUST/'robustness_report.json';report.parent.mkdir(parents=True);report.write_text('{}')
            ctx={'protocol':{'parent':'fixed'},'cfg':{'seed':17,'batch_size':32},'hashes':{'initial':'a'*64}}
            p=cl.frozen_protocol(root,ctx,{'detector_state_sha256':'d'*64},17,'recurring','triggered',1e-5)
            other=copy.deepcopy(ctx);other['hashes']['initial']='b'*64
            q=cl.frozen_protocol(root,other,{'detector_state_sha256':'d'*64},17,'recurring','triggered',1e-5)
            self.assertNotEqual(cl.fingerprint(p),cl.fingerprint(q));self.assertEqual(p['initial_seed'],17)
            self.assertEqual(p['training']['batch_size'],32)
            self.assertEqual(p['monitoring_encoder'],'common_frozen_DeiT_M0_seed7_for_all_classifiers')
            r=cl.frozen_protocol(root,ctx,{'detector_state_sha256':'d'*64},17,'recurring','triggered',1e-5,policies=('local_gate','initial_reference_gate'),detector_quantile=.99,detector_threshold=.04)
            self.assertNotEqual(cl.fingerprint(p),cl.fingerprint(r))
            self.assertEqual(r['policies'],['local_gate','initial_reference_gate'])
            self.assertEqual(r['detector_quantile'],.99)
    def test_gate_signature_cannot_take_current_condition(self):
        self.assertEqual(cl.gate_metrics.__code__.co_varnames[:3],('model','ctx','device'))
