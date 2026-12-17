"""Descriptive sensitivity checks on existing tables; no model or image inference."""
import csv,json,collections,statistics,hashlib,datetime
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
PUB=parser.parse_args().root.resolve();AN=PUB/'results/analysis'
OUT=AN/'robustness_audit';OUT.mkdir(exist_ok=True)
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,data):
    assert data
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def group(data,fields):
    g=collections.defaultdict(list)
    for row in data:g[tuple(row[k] for k in fields)].append(row)
    return g
def truth(row,k):return row[k]=='True'
endpoints=rows(AN/'terminal_policy_endpoints.csv');primary=[r for r in endpoints if r['cohort']=='paired_initial_stream_seeds_15']
assert len(primary)==384
byrun={r['run_id']:r for r in primary if r['policy']=='frozen_model'}
contrasts=rows(AN/'paired_run_contrasts.csv')
contrasts=[dict(r,initial_seed=byrun[r['run_id']]['initial_seed']) for r in contrasts if r['run_id'] in byrun]
assert len(contrasts)==288
seed_rows=[]
for key,data in sorted(group(contrasts,['model','model_label','mode','scenario','comparator']).items()):
    assert len(data)==3 and {r['initial_seed'] for r in data}=={'7','17','27'}
    for metric in ['clean_accuracy_delta_pp','current_accuracy_delta_pp','clean_macro_f1_delta_pp','current_macro_f1_delta_pp']:
        for omitted in ['none','7','17','27']:
            kept=[r for r in data if r['initial_seed']!=omitted]
            vals=[float(r[metric]) for r in kept]
            seed_rows.append(dict(zip(['model','model_label','mode','scenario','comparator'],key),metric=metric,omitted_joint_seed=omitted,n_joint_seeds=len(vals),mean_delta_pp=statistics.mean(vals),min_delta_pp=min(vals),max_delta_pp=max(vals),positive_seed_deltas=sum(v>1e-10 for v in vals),negative_seed_deltas=sum(v< -1e-10 for v in vals)))
write('leave_one_joint_seed_out.csv',seed_rows)
seed_overview=[]
for key,data in sorted(group(primary,['model','model_label','policy','initial_seed']).items()):
    vals=[float(r['terminal_clean_change_pp']) for r in data]
    assert len(vals)==8
    seed_overview.append(dict(zip(['model','model_label','policy','joint_seed'],key),design_cells=len(vals),mean_clean_change_pp=statistics.mean(vals),min_clean_change_pp=min(vals),max_clean_change_pp=max(vals)))
write('architecture_seed_clean_changes.csv',seed_overview)
clean_classes=rows(AN/'per_class_terminal_clean.csv')
clean_classes=[r for r in clean_classes if r['run_id'] in byrun]
frozen={(r['run_id'],r['class_id']):r for r in clean_classes if r['policy']=='frozen_model'}
class_deltas=[]
for row in clean_classes:
    base=frozen[(row['run_id'],row['class_id'])]
    assert row['support']==base['support']
    class_deltas.append({k:row[k] for k in ['run_id','model','model_label','mode','scenario','initial_seed','policy','class_id','support']}|{'baseline_recall':float(base['final_clean_recall']),'final_recall':float(row['final_clean_recall']),'baseline_class_f1':float(base['final_clean_f1']),'final_class_f1':float(row['final_clean_f1']),'recall_change_pp':100*(float(row['final_clean_recall'])-float(base['final_clean_recall'])),'class_f1_change_pp':100*(float(row['final_clean_f1'])-float(base['final_clean_f1']))})
write('primary15_class_changes.csv',class_deltas)
class_runs=[]
for key,data in sorted(group(class_deltas,['run_id','model','model_label','mode','scenario','initial_seed','policy']).items()):
    assert len(data)==43
    recall=[r['recall_change_pp'] for r in data];f1=[r['class_f1_change_pp'] for r in data]
    class_runs.append(dict(zip(['run_id','model','model_label','mode','scenario','joint_seed','policy'],key),classes=43,classes_lower_recall=sum(v< -1e-10 for v in recall),classes_higher_recall=sum(v>1e-10 for v in recall),classes_lower_f1=sum(v< -1e-10 for v in f1),worst_class_recall_change_pp=min(recall),worst_class_f1_change_pp=min(f1),mean_class_recall_change_pp=statistics.mean(recall),mean_class_f1_change_pp=statistics.mean(f1)))
write('class_regressions_per_run.csv',class_runs)
class_summary=[]
for key,data in sorted(group(class_runs,['model','model_label','policy']).items()):
    assert len(data)==24
    class_summary.append(dict(zip(['model','model_label','policy'],key),design_trajectories=24,joint_seeds=3,trajectories_with_any_class_recall_drop=sum(r['classes_lower_recall']>0 for r in data),mean_classes_lower_recall=statistics.mean(r['classes_lower_recall'] for r in data),worst_observed_class_recall_change_pp=min(r['worst_class_recall_change_pp'] for r in data),worst_observed_class_f1_change_pp=min(r['worst_class_f1_change_pp'] for r in data),balanced_recall_change_pp=statistics.mean(r['mean_class_recall_change_pp'] for r in data),macro_f1_change_pp=statistics.mean(r['mean_class_f1_change_pp'] for r in data)))
write('class_regression_summary.csv',class_summary)
# Confirm equal-class F1 arithmetic agrees with the already frozen macro-F1 endpoints.
macro_by={(r['run_id'],r['policy']):r['mean_class_f1_change_pp'] for r in class_runs}
ep_by={(r['run_id'],r['policy']):r for r in primary}
for r in primary:
    base=ep_by[(r['run_id'],'frozen_model')]
    expected=100*(float(r['final_clean_macro_f1'])-float(base['final_clean_macro_f1']))
    assert abs(macro_by[(r['run_id'],r['policy'])]-expected)<1e-8
decisions=rows(AN/'enhancement/paired_gate_decisions.csv')
shared=[r for r in decisions if truth(r,'same_parent') and truth(r,'same_candidate')]
assert len(shared)==989
for r in shared:
    assert truth(r,'local_gain_pass')==truth(r,'ir_gain_pass')
    actual=truth(r,'local_accepted')!=truth(r,'ir_accepted')
    predicted=truth(r,'local_gain_pass') and (truth(r,'local_clean_pass')!=truth(r,'ir_clean_pass'))
    assert actual==predicted
decision_summary=[]
for key,data in [('all',shared)]+[(model,ds) for (model,),ds in sorted(group(shared,['model']).items())]:
    gain=sum(truth(r,'local_gain_pass') for r in data)
    diff=sum(truth(r,'local_clean_pass')!=truth(r,'ir_clean_pass') for r in data)
    observed=sum(truth(r,'local_accepted')!=truth(r,'ir_accepted') for r in data)
    decision_summary.append(dict(model=key,shared_candidate_attempts=len(data),common_gain_passes=gain,clean_decisions_differ=diff,release_decisions_differ=observed,masked_clean_differences=diff-observed,gain_pass_fraction=gain/len(data),different_release_fraction=observed/len(data)))
write('gate_distinguishing_cases.csv',decision_summary)
observations=rows(AN/'primary_official_observations.csv')
units={'logical_observations':len(observations),'unique_prediction_packets':len({r['packet_id'] for r in observations}),'unique_checkpoint_sha256':len({r['checkpoint_sha256'] for r in observations}),'unique_official_images_per_case':12630,'primary15_joint_training_stream_seeds_per_architecture':3,'historical14_initial_models':1,'independent_training_replicates_not_equal_to_trajectories':True}
(OUT/'evidence_units.json').write_text(json.dumps(units,indent=2)+'\n',encoding='utf-8')
different=[r for r in seed_rows if r['comparator']=='local_gate' and r['metric']=='clean_accuracy_delta_pp' and abs(r['mean_delta_pp'])>1e-10]
summary={'status':'passed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'analysis_kind':'posthoc descriptive robustness audit on saved evidence','training_performed':False,'inference_performed':False,'new_independent_replicates':0,'thresholds_selected':False,'leave_one_seed_rows':len(seed_rows),'class_rows':len(class_deltas),'shared_candidate_decision_identity_verified':True,'gate_summary':decision_summary[0],'nonzero_local_contrasts_by_seed_omission':different,'no_gate_seed_changes':[r for r in seed_overview if r['policy']=='no_gate'],'class_summary':class_summary}
(OUT/'audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
write('worst_class_examples.csv',[min((r for r in class_deltas if r['model']==model and r['policy']==policy),key=lambda r:r['recall_change_pp']) for model in sorted({r['model'] for r in class_deltas}) for policy in ['initial_reference_gate','local_gate','no_gate']])
sources=['terminal_policy_endpoints.csv','paired_run_contrasts.csv','per_class_terminal_clean.csv','enhancement/paired_gate_decisions.csv','primary_official_observations.csv']
receipt={'input_files':{},'output_files':{},'scope':'posthoc descriptive analyses only; not inferential claims or new trajectories'}
for name in sources:
    with (AN/name).open('rb') as f:receipt['input_files'][name]=hashlib.file_digest(f,'sha256').hexdigest()
for p in OUT.iterdir():
    if p.is_file() and p.name!='analysis_manifest.json':
        with p.open('rb') as f:receipt['output_files'][p.name]=hashlib.file_digest(f,'sha256').hexdigest()
(OUT/'analysis_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'status':summary['status'],'class_rows':len(class_deltas),'leave_one_seed_rows':len(seed_rows)},indent=2))
