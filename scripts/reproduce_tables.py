from pathlib import Path
import json,sys
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.prediction_metrics import flip_metrics
points=pd.read_csv(ROOT/'results/analysis/terminal_policy_endpoints.csv')
assert len(points)==480 and points.run_id.nunique()==120
memory={}
def prediction(key):
    if key not in memory:
        f=pd.read_csv(ROOT/'results/official_primary/predictions'/(key+'.csv'),usecols=['image_id','true_label','predicted_label'],dtype={'image_id':str}).sort_values('image_id').reset_index(drop=True)
        assert len(f)==12630 and f.image_id.is_unique
        memory[key]=f
    return memory[key]
rows=[]
for rid,g in points.groupby('run_id'):
    frozen=g[g.policy=='frozen_model'].iloc[0]
    for item in g.itertuples():
        for domain,old,new in [('clean',item.initial_packet_id,item.clean_packet_id),('terminal_current',frozen.current_packet_id,item.current_packet_id)]:
            a,b=prediction(old),prediction(new)
            assert a.image_id.tolist()==b.image_id.tolist() and a.true_label.tolist()==b.true_label.tolist()
            m=flip_metrics(a.true_label.to_numpy(),a.predicted_label.to_numpy(),b.predicted_label.to_numpy())
            rows.append(dict(run_id=rid,policy=item.policy,domain=domain,**m))
actual=pd.DataFrame(rows).sort_values(['run_id','policy','domain']).reset_index(drop=True)
expected=pd.read_csv(ROOT/'results/analysis/enhancement/prediction_regressions_per_run.csv').sort_values(['run_id','policy','domain']).reset_index(drop=True)
for col in ['negative_flips','positive_flips','images','baseline_correct','final_correct']:assert np.array_equal(actual[col],expected[col]),col
for col in ['negative_flip_rate','positive_flip_rate','accuracy_delta_pp']:assert np.allclose(actual[col],expected[col],rtol=0,atol=1e-12),col
summary=points[points.cohort=='paired_initial_stream_seeds_15'].groupby(['model_label','policy'])[['final_clean_accuracy','final_current_accuracy','terminal_clean_change_pp']].mean().reset_index()
print(summary.to_string(index=False))
print('Verified 960 paired-domain rows and all negative/positive flip counts. No training or model inference.')
