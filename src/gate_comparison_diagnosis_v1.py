"""Read-only explanation of equal or divergent gate trajectories in stage16."""
from pathlib import Path
import json,csv
from collections import Counter
from .validation_gates import decide_gate
from .model_registry import sha256_file,atomic_json
from .experiment_state import fingerprint

def read(path):return json.loads(path.read_text(encoding='utf8'))
def pair(local,initial,thresholds):
    lm,im=local['metrics'],initial['metrics']
    same_candidate=lm['candidate_sha256']==im['candidate_sha256']
    checks=[m['decision']['checks'] for m in (lm,im)]
    clean=[bool(c['clean_accuracy'] and c['clean_macro_f1']) for c in checks]
    gain=[bool(c['shifted_accuracy_gain']) for c in checks]
    anchors_equal=all(lm['current_clean'][k]==lm['initial_clean'][k] for k in ('accuracy','macro_f1'))
    same_parent=local['registry_event']['before']['sha256']==initial['registry_event']['before']['sha256']
    different=local['accepted']!=initial['accepted']
    if different:reason='different_deployment_decisions'
    elif same_candidate and clean[0]!=clean[1] and not any(gain):reason='common_gain_rejection_masks_clean_anchor_difference'
    elif not any(gain):reason='both_fail_common_gain_requirement'
    elif local['accepted'] and initial['accepted']:reason='both_pass_all_requirements'
    elif anchors_equal:reason='same_initial_and_current_clean_reference'
    elif clean[0]==clean[1]:reason='different_anchor_values_same_clean_decision'
    else:reason='different_candidates_or_other_checks_require_individual_inspection'
    row=dict(batch_id=local['event']['batch_id'],same_candidate=same_candidate,same_parent=same_parent,
        same_deployed=local['deployed']['sha256']==initial['deployed']['sha256'],decisions_differ=different,
        local_accepted=local['accepted'],ir_accepted=initial['accepted'],anchors_equal=anchors_equal,
        clean_checks_differ=any(checks[0][k]!=checks[1][k] for k in ('clean_accuracy','clean_macro_f1')),local_clean_pass=clean[0],ir_clean_pass=clean[1],
        local_gain_pass=gain[0],ir_gain_pass=gain[1],
        anchor_difference_can_change_decision=same_candidate and clean[0]!=clean[1] and all(gain),explanation=reason)
    for name,record in [('local',local),('ir',initial)]:
        m=record['metrics'];d=m['decision']['deltas']
        row.update({name+'_candidate_sha256':m['candidate_sha256'],name+'_deployed_sha256':record['deployed']['sha256'],
            name+'_clean_accuracy_margin_pp':100*(d['clean_accuracy_vs_reference']+thresholds['clean_tolerance']),
            name+'_clean_f1_margin_pp':100*(d['clean_macro_f1_vs_reference']+thresholds['macro_f1_tolerance']),
            name+'_bank_gain_margin_pp':100*(d['shifted_accuracy_vs_current']-thresholds['min_shift_gain']),
            name+'_candidate_clean_drop_from_m0_pp':-100*d['clean_accuracy_vs_initial'],
            name+'_candidate_f1_drop_from_m0_pp':-100*d['clean_macro_f1_vs_initial']})
    return row

def run(root,registrations,out):
    root=Path(root).resolve();out=Path(out);rows=[];runs=[];protected={}
    for item in registrations:
        folder=(root/item['out']).resolve();folder.relative_to(root)
        protocol=read(folder/'protocol.json');complete=read(folder/'completion.json')
        assert complete['status']=='complete' and complete['protocol_sha256']==fingerprint(protocol)
        assert complete['cycles_sha256']==sha256_file(folder/'cycles.csv')
        if item['case']=='stress_lr1e4':assert protocol['training']['lr']==1e-4 and protocol['training']['epochs']==2
        for name in ['protocol.json','completion.json','cycles.csv','local_gate_journal.json','initial_reference_gate_journal.json']:
            path=folder/name;protected[str(path.relative_to(root))]=sha256_file(path)
        local=read(folder/'local_gate_journal.json');initial=read(folder/'initial_reference_gate_journal.json')
        assert local['pending'] is None and initial['pending'] is None
        assert len(local['completed'])==len(initial['completed'])==12
        pairs=[]
        for l,i in zip(local['completed'],initial['completed']):
            assert l['event']==i['event']
            if l['status']=='decision' and i['status']=='decision':
                for policy,record in [('local_gate',l),('initial_reference_gate',i)]:
                    m=record['metrics'];expected=decide_gate(policy,m['candidate_clean'],m['current_clean'],m['initial_clean'],m['candidate_bank'],m['current_bank'],**protocol['thresholds'])
                    assert expected==m['decision'] and expected['accepted']==record['accepted']
                row=pair(l,i,protocol['thresholds']);row.update(case=item['case'],seed=item['seed'],run_id=folder.name,lr=protocol['training']['lr'])
                pairs.append(row);rows.append(row)
        sequence_equal=all(l['deployed']['sha256']==i['deployed']['sha256'] for l,i in zip(local['completed'],initial['completed']))
        runs.append(dict(case=item['case'],seed=item['seed'],run_id=folder.name,lr=protocol['training']['lr'],identical_deployed_sequence=sequence_equal,
            first_different_decision=next((r['batch_id'] for r in pairs if r['decisions_differ']),None),
            local_accepts=sum(r['local_accepted'] for r in pairs),ir_accepts=sum(r['ir_accepted'] for r in pairs),
            anchor_difference_opportunities=sum(r['anchor_difference_can_change_decision'] for r in pairs),
            reasons=dict(Counter(r['explanation'] for r in pairs))))
    stress=[r for r in runs if r['case']=='stress_lr1e4']
    assert len(stress)==3 and {r['seed'] for r in stress}=={7,17,27}
    result=dict(status='complete',official_test_evaluated=False,training_or_thresholds_changed_by_analysis=False,
        stress=dict(lr=1e-4,lr_multiplier_vs_primary=10,epochs=2,runs=stress,any_deployment_difference=any(not r['identical_deployed_sequence'] for r in stress)),
        interpretation='Inspect per-case actual parent/candidate identities and signed threshold margins. Equal trajectories with no anchor-difference opportunity do not establish method equivalence. More aggressive updates can be rejected by both gates; do not select a favorable setting post hoc.',
        no_difference_next_step='Report the observed binding requirements, accepted-update counts, anchor movement and available disagreement opportunities; retain the predefined sensitivity results and all negative outcomes. Twelve windows do not test long-horizon retention.',
        runs=runs,source_sha256=sha256_file(__file__),protected=protected)
    target=out/'gate_comparison_steps.csv'
    with target.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(out/'gate_comparison_diagnosis.json',result)
    return result
