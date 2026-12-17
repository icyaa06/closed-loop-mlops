"""Predeclared development-only severity recommendation, not a protocol freeze.
Uses only training-corruption metrics from the dedicated calibration role.
No gate outcomes or official test metrics enter the rule.
"""
import math
TRAIN=('blur','brightness','gaussian_noise')
RULE=dict(target_drop_pp=15., min_drop_pp=5., max_drop_pp=25., max_macro_drop_pp=30., max_training_severity=3)

def recommend(rows):
    rows=list(rows); lookup={}
    for r in rows:
        key=(r['corruption'],int(r['severity']))
        if key in lookup: raise ValueError('Duplicate condition')
        for k in ('accuracy','macro_f1'):
            if not math.isfinite(r[k]) or not 0<=r[k]<=1: raise ValueError('Invalid metric')
        lookup[key]=r
    clean=lookup[('clean',0)]; result={}
    for kind in TRAIN:
        options=[]; prefix_safe=True; eligible=[]; safe_cap=0
        for level in range(1,RULE['max_training_severity']+1):
            m=lookup[(kind,level)]; d=100*(clean['accuracy']-m['accuracy']); f=100*(clean['macro_f1']-m['macro_f1'])
            # Require all preceding levels to satisfy upper limits, not just an isolated safe level.
            prefix_safe=prefix_safe and d<=RULE['max_drop_pp']+1e-9 and f<=RULE['max_macro_drop_pp']+1e-9
            if prefix_safe: safe_cap=level
            good=prefix_safe and RULE['min_drop_pp']-1e-9<=d
            item=dict(severity=level,accuracy_drop_pp=d,macro_f1_drop_pp=f,within_upper_limits=prefix_safe,eligible=good)
            options.append(item)
            if good: eligible.append(item)
        selected=min(eligible,key=lambda x:(abs(x['accuracy_drop_pp']-RULE['target_drop_pp']),x['severity']))['severity'] if eligible else None
        result[kind]=dict(recommended_severity=selected,safe_cap=safe_cap,levels=options,
                          status='review_required' if selected is None else 'proposed')
    # A gradual scenario requires at least two distinguishable positive severity levels.
    ready=all(r['recommended_severity'] is not None for r in result.values()) and result['blur']['safe_cap']>=2
    return dict(rule=RULE.copy(),training_corruptions=result,proposal_available=ready,
                status='draft_requires_visual_review_and_agreement')

def proposed_schedule(original, recommendation):
    if not recommendation['proposal_available']: return None
    import math
    r=recommendation['training_corruptions']; out={}
    for scenario,events in original.items():
        new=[]; pos=0
        for event in events:
            e=dict(event); kind=e['corruption']
            if kind!='clean':
                if kind not in TRAIN: raise ValueError('Unseen corruption cannot enter training')
                if scenario=='gradual':
                    pos+=1
                    # 9 positive windows, monotone from 1 to the proposed safe cap.
                    cap=r['blur']['safe_cap']; e['severity']=1+math.floor((pos-1)*(cap-1)/8)
                else: e['severity']=r[kind]['recommended_severity']
            new.append(e)
        out[scenario]=new
    return out
