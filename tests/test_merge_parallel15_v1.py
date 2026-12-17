import tempfile,unittest,copy
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src import merge_parallel15_v1 as merge
class ParallelMergeTests(unittest.TestCase):
    def test_complete_cube_merges_once_and_duplicate_is_rejected(self):
        digest='a'*64;items=[];protocols={}
        for arch in ['deit_tiny','mobilevit_xs','efficientformer_l1','research_microvitv2_s2']:
            for seed in (7,17,27):
                for mode in ('triggered','scheduled'):
                    for scenario in ('no_drift','abrupt','gradual','recurring'):
                        protocol=dict(architecture=arch,initial_seed=seed,stream_seed=seed,mode=mode,scenario=scenario,training={'lr':1e-5,'epochs':2,'replay':False},thresholds=dict(clean_tolerance=.01,macro_f1_tolerance=.01,min_shift_gain=.01),modules={},execution_environment={'device':'A' if arch=='deit_tiny' else 'B'})
                        rid=merge.fingerprint(protocol)[:24];protocols[rid]=protocol
                        items.append(dict(architecture=arch,initial_seed=seed,stream_seed=seed,mode=mode,scenario=scenario,run_id=rid,status='complete',cycles_sha256=digest))
        portions=[dict(status='complete',paired_trajectories=24,observations=1152,runs=items[:24],cycles_sha256=digest,execution_environment={'device':'A'}),dict(status='complete',paired_trajectories=72,observations=3456,runs=items[24:],cycles_sha256=digest,execution_environment={'device':'B'})]
        def read(path):
            if path.name=='matrix_report.json':return portions[0 if path.parent.name=='partial15_deit24' else 1]
            rid=path.parent.name
            if path.name=='protocol.json':return protocols[rid]
            if path.name=='completion.json':return dict(status='complete',observations=48,protocol_sha256=merge.fingerprint(protocols[rid]),cycles_sha256=digest)
            if path.name.endswith('_journal.json'):return dict(pending=None,completed=[{}]*12)
            raise AssertionError(str(path))
        frame=pd.DataFrame({'policy':['no_gate','local_gate','initial_reference_gate','frozen_model']*12})
        with tempfile.TemporaryDirectory() as d,patch.object(merge,'read',side_effect=read),patch.object(merge,'sha256_file',return_value=digest),patch.object(merge.pd,'read_csv',return_value=frame),patch.object(merge,'atomic_csv'),patch.object(merge,'atomic_json'):
            report=merge.run(Path(d));self.assertEqual(report['paired_trajectories'],96);self.assertEqual(report['observations'],4608)
            self.assertEqual(len(report['execution_environments_by_architecture']),4)
            original=copy.deepcopy(portions[0]['runs'][1]);portions[0]['runs'][1]=portions[0]['runs'][0]
            with self.assertRaises(AssertionError):merge.run(Path(d))
            portions[0]['runs'][1]=original
            protocols[items[0]['run_id']]['training']['lr']=1e-4
            with self.assertRaises(AssertionError):merge.run(Path(d))
