import tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
from src import final_evaluation_v3 as final

class FinalInventoryTests(unittest.TestCase):
    def test_prospective_plan_pairs_current_case_with_previous_deployment(self):
        checksum='a'*64
        initial=dict(path='checkpoints/initial.safetensors',sha256=checksum)
        events=[dict(batch_id=b,event_id=f'window_{b:03d}',corruption='clean',severity=0,mix_high_fraction=None) for b in range(1,13)]
        protocol=dict(classifier_config={'model':'fixture_classifier'},modules={},stream_seed=7,scenario='recurring',mode='triggered',initial_seed=7)
        journal=dict(initial=initial,pending=None,completed=[dict(deployed=dict(path=f'checkpoints/deployed_{b}.safetensors',sha256=checksum)) for b in range(1,13)])
        parent={'status':'dev_frozen'}
        context=dict(protocol=parent,events={7:{'recurring':events}},versions={'test_fixture':True})
        ids=[f'run{i:03d}' for i in range(120)]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for rid in ids:
                folder=root/'results/metrics/closed_loop_v1'/rid;folder.mkdir(parents=True)
                for policy in ['no_gate','local_gate','initial_reference_gate']:(folder/(policy+'_journal.json')).write_text('{}')
            cache_metadata=dict(original_protocol_sha256=final.fingerprint(protocol),population_and_criteria_unchanged=True,cache_source_sha256=checksum,original_gate_sha256=checksum)
            packet=dict(identity={'fixture_tensor_and_input_identity':1},values=[{'accuracy':.5}])
            packet['packet_sha256']=final.fingerprint(packet)
            cache_key=final.fingerprint(packet['identity'])
            def read(path):
                path=Path(path)
                if path.name=='matrix_report.json':
                    selected=ids[:24] if path.parent.name=='aggregate_matrix14' else ids[24:]
                    return dict(status='complete',runs=[{'run_id':r} for r in selected])
                if path.name=='protocol.json':return protocol
                if path.name=='completion.json':return dict(status='complete',protocol_sha256=final.fingerprint(protocol),cycles_sha256=checksum)
                if path.name.endswith('_journal.json'):return journal
                if path.name=='execution_cache_v2.json':return cache_metadata
                if path.name=='equivalence_proof.json':return dict(status='passed',exact_non_timing_metrics=True,cache_source_sha256=checksum,original_gate_sha256=checksum)
                if path.name==cache_key+'.json':return packet
                raise AssertionError('Unexpected read: '+str(path))
            with patch.object(final,'read',side_effect=read),patch.object(final,'sha256_file',return_value=checksum),patch.object(final.cl.runner,'context',return_value=context),patch.object(final.cl.runner,'read',return_value=parent):
                planned=final.plan(root)
                folder=root/'results/metrics/closed_loop_v1'/ids[0]
                (folder/'execution_cache_v2.json').write_text('{}')
                (folder/'gate_cache_events_v2.jsonl').write_text(json.dumps(dict(key=cache_key,cache_hit=True))+'\n')
                audited=final.plan(root)
                self.assertIn('gate_validation_cache_v2.py',audited['modules'])
                self.assertTrue(any(Path(path).name=='equivalence_proof.json' for path in audited['protected']))
                self.assertTrue(any(Path(path).name==cache_key+'.json' for path in audited['protected']))
                cache_metadata['original_protocol_sha256']='changed'
                with self.assertRaises(AssertionError):final.plan(root)
                cache_metadata['original_protocol_sha256']=final.fingerprint(protocol)
                packet['values'][0]['accuracy']=.75
                with self.assertRaises(AssertionError):final.plan(root)
        self.assertEqual(len(planned['inventory']),19680)
        rows=[r for r in planned['inventory'] if r['run_id']=='run000' and r['policy']=='local_gate']
        pre={r['batch_id']:r for r in rows if r['evaluation_kind']=='pre_update_current'}
        post={r['batch_id']:r for r in rows if r['evaluation_kind']=='trajectory_current'}
        self.assertEqual(pre[1]['checkpoint'],initial)
        self.assertEqual(pre[2]['checkpoint']['path'],'checkpoints/deployed_1.safetensors')
        self.assertEqual(post[2]['checkpoint']['path'],'checkpoints/deployed_2.safetensors')
        self.assertTrue(all(pre[b]['condition']==post[b]['condition'] for b in range(1,13)))
        self.assertEqual(sum(r['evaluation_kind']=='adaptation_held_out_final' for r in rows),4)
        held=[r['condition'] for r in rows if r['evaluation_kind']=='adaptation_held_out_final']
        self.assertEqual({c['corruption'] for c in held},{'fog','frost','contrast','pixelation'})
        self.assertEqual({c['severity'] for c in held},{3})
        self.assertEqual(sum(r['evaluation_kind']!='adaptation_held_out_final' for r in planned['inventory']),17760)

