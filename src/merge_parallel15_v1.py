"""Combine independently verified24+72 development trajectories; never train."""
from pathlib import Path
import json,collections
import pandas as pd
from .experiment_state import fingerprint
from .model_registry import sha256_file,atomic_json
from .experiment_logger import atomic_csv
def read(p):return json.loads(p.read_text(encoding='utf8'))
def run(root):
    root=Path(root).resolve();base=root/'results/metrics/closed_loop_general'
    portions=[base/'partial15_deit24',base/'partial15_architectures72'];reports=[];frames=[];keys=set();ids=set();sources={};environments={}
    for folder,count in zip(portions,[24,72]):
        report=read(folder/'matrix_report.json')
        assert report['status']=='complete' and report['paired_trajectories']==count and report['observations']==48*count
        assert len(report['runs'])==count
        sources[str((folder/'matrix_report.json').relative_to(root))]=sha256_file(folder/'matrix_report.json')
        if report.get('cycles_sha256'):assert sha256_file(folder/'cycles.csv')==report['cycles_sha256']
        for item in report['runs']:
            key=tuple(item[k] for k in ['architecture','initial_seed','stream_seed','mode','scenario'])
            assert key not in keys and item['run_id'] not in ids,'Duplicate logical experiment'
            assert item['initial_seed']==item['stream_seed'] and item['stream_seed'] in (7,17,27)
            keys.add(key);ids.add(item['run_id']);run_folder=root/'results/metrics/closed_loop_v1'/item['run_id']
            protocol=read(run_folder/'protocol.json');completion=read(run_folder/'completion.json')
            assert completion['status']=='complete' and completion['observations']==48 and completion['protocol_sha256']==fingerprint(protocol)
            assert sha256_file(run_folder/'cycles.csv')==completion['cycles_sha256']==item['cycles_sha256']
            assert protocol['initial_seed']==item['initial_seed'] and protocol['stream_seed']==item['stream_seed']
            assert protocol['scenario']==item['scenario'] and protocol['mode']==item['mode'] and protocol['training']['lr']==1e-5
            assert protocol['training']['epochs']==2 and protocol['training']['replay'] is False
            assert protocol['thresholds']==dict(clean_tolerance=.01,macro_f1_tolerance=.01,min_shift_gain=.01)
            for name,digest in protocol['modules'].items():assert sha256_file(root/'src'/name)==digest
            for policy in ['no_gate','local_gate','initial_reference_gate']:
                j=read(run_folder/(policy+'_journal.json'));assert j['pending'] is None and len(j['completed'])==12
            df=pd.read_csv(run_folder/'cycles.csv');assert len(df)==48
            assert set(df.policy)=={'no_gate','local_gate','initial_reference_gate','frozen_model'}
            for k in ('architecture','initial_seed','stream_seed','mode','scenario','run_id'):df[k]=item[k]
            frames.append(df);reports.append(item)
            env=protocol.get('execution_environment') or report['execution_environment']
            environments.setdefault(item['architecture'],[])
            if env not in environments[item['architecture']]:environments[item['architecture']].append(env)
    expected={(arch,s,s,mode,scenario) for arch in ['deit_tiny','mobilevit_xs','efficientformer_l1','research_microvitv2_s2'] for s in (7,17,27) for mode in ('triggered','scheduled') for scenario in ('no_drift','abrupt','gradual','recurring')}
    assert keys==expected and len(ids)==96
    assert all(len(values)==1 for values in environments.values()),'Runtime environment changed within an architecture cohort'
    out=base/'aggregate15';out.mkdir(parents=True,exist_ok=True);data=pd.concat(frames,ignore_index=True);assert len(data)==4608
    atomic_csv(data,out/'cycles.csv')
    result=dict(status='complete',paired_trajectories=96,observations=4608,architectures=['deit_tiny','mobilevit_xs','efficientformer_l1','research_microvitv2_s2'],official_test_evaluated=False,
        runs=reports,cycles_sha256=sha256_file(out/'cycles.csv'),partial_reports=sources,merge_source_sha256=sha256_file(__file__),execution_environments_by_architecture=environments,
        hardware_limitation='DeiT trajectories and other architectures may execute on different declared GPUs; initial-model hardware is recorded in classifier configs. No hardware-matched throughput comparison across architectures; no cross-GPU bit-identity assumption. Scientific settings unchanged. No duplicate trajectory counted.')
    atomic_json(out/'matrix_report.json',result);return result
