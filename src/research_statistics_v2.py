"""Paired trajectory endpoints and reproducible conditional uncertainty. No fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .model_registry import sha256_file,atomic_json
from .experiment_logger import atomic_csv

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def metrics(y,p,weights=None,classes=43):
    y=np.asarray(y);p=np.asarray(p)
    if y.ndim!=1 or y.shape!=p.shape or not len(y):raise ValueError('Prediction shape mismatch')
    if y.dtype.kind not in 'iu' or p.dtype.kind not in 'iu' or y.min()<0 or p.min()<0 or y.max()>=classes or p.max()>=classes:raise ValueError('Invalid labels')
    w=np.ones(len(y)) if weights is None else np.asarray(weights,dtype=float)
    if w.shape!=y.shape or not np.isfinite(w).all() or w.min()<0 or w.sum()<=0:raise ValueError('Invalid weights')
    cm=np.bincount(classes*y+p,weights=w,minlength=classes*classes).reshape(classes,classes)
    denominator=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*cm.diagonal(),denominator,out=np.zeros(classes),where=denominator>0)
    return dict(accuracy=float(cm.trace()/cm.sum()),macro_f1=float(f1.mean()))

def endpoints(initial_accuracy,clean,shifted):
    c=np.asarray(clean,dtype=float);s=np.asarray(shifted,dtype=float)
    if c.shape!=(12,) or s.ndim!=1 or not np.isfinite(c).all() or not np.isfinite(s).all() or not 0<=initial_accuracy<=1:raise ValueError('Incomplete trajectory')
    if (c<0).any() or (c>1).any() or (s<0).any() or (s>1).any():raise ValueError('Metric outside0..1')
    return dict(worst_clean_degradation_pp=100*max(0.,initial_accuracy-float(c.min())),
        mean_positive_degradation_pp=100*float(np.maximum(0.,initial_accuracy-c).mean()),
        final_clean_accuracy=float(c[-1]),mean_shifted_accuracy=None if not len(s) else float(s.mean()))

def paired_bootstrap(y,initial,left_clean,right_clean,left_shift,right_shift,*,groups=None,resamples=2000,seed=2027):
    """One shared image/group draw across policies, cycles and conditions per resample."""
    y=np.asarray(y,dtype=int);initial=np.asarray(initial);lc=np.asarray(left_clean);rc=np.asarray(right_clean)
    ls=np.asarray(left_shift);rs=np.asarray(right_shift)
    if lc.shape!=rc.shape or lc.shape!=(12,len(y)) or ls.shape!=rs.shape or ls.ndim!=2 or ls.shape[1]!=len(y) or initial.shape!=y.shape or type(resamples) is not int or resamples<1:raise ValueError('Pair mismatch')
    rng=np.random.default_rng(seed);values=[]
    group_indices=None;strata=None
    if groups is not None:
        groups=np.asarray(groups)
        if groups.shape!=y.shape:raise ValueError('Group metadata shape mismatch')
        unique,inverse=np.unique(groups,return_inverse=True)
        labels=[]
        for index in range(len(unique)):
            observed=np.unique(y[inverse==index])
            if len(observed)!=1:raise ValueError('Bootstrap groups must be class-pure')
            labels.append(observed[0])
        labels=np.asarray(labels);strata=[np.flatnonzero(labels==c) for c in np.unique(labels)];group_indices=inverse
    lc_ok=(lc==y);rc_ok=(rc==y);initial_ok=(initial==y)
    ls_ok=None if not len(ls) else (ls==y).mean(0);rs_ok=None if not len(rs) else (rs==y).mean(0)
    for _ in range(resamples):
        if strata is None:w=np.bincount(rng.integers(0,len(y),len(y)),minlength=len(y))
        else:
            drawn=np.concatenate([rng.choice(s,size=len(s),replace=True) for s in strata])
            counts=np.bincount(drawn,minlength=len(unique));w=counts[group_indices]
        n=w.sum();base=initial_ok@w/n
        left=lc_ok@w/n;right=rc_ok@w/n
        worst=100*(max(0.,base-left.min())-max(0.,base-right.min()))
        shifted=np.nan if ls_ok is None else 100*((ls_ok-rs_ok)@w/n)
        final_accuracy=100*(left[-1]-right[-1])
        final_f1=100*(metrics(y,lc[-1],w)['macro_f1']-metrics(y,rc[-1],w)['macro_f1'])
        values.append([worst,shifted,final_accuracy,final_f1])
    array=np.asarray(values);result={}
    for i,name in enumerate(['worst_degradation_delta_pp','mean_shifted_delta_pp','final_clean_accuracy_delta_pp','final_macro_f1_delta_pp']):
        valid=array[:,i][np.isfinite(array[:,i])]
        result[name]=None if not len(valid) else dict(low=float(np.quantile(valid,.025,method='linear')),high=float(np.quantile(valid,.975,method='linear')))
    return result

def run(root):
    root=Path(root).resolve()
    protocol=read(root/'configs/final_evaluation_protocol_v3.json')
    folder=root/'results/metrics/independent_evaluation_v3'/protocol['approved_protocol_sha256'][:24]
    official=read(folder/'official_test_report.json');assert official['status']=='complete'
    assert sha256_file(folder/'official_observations.csv')==official['observations_sha256']
    obs=pd.read_csv(folder/'official_observations.csv')
    matrix14=read(root/'results/metrics/closed_loop_v1/aggregate_matrix14/matrix_report.json')
    ids14={r['run_id'] for r in matrix14['runs']}
    out=root/'results/publication_artifacts/verified_results_v2';out.mkdir(parents=True,exist_ok=True)
    points=[];intervals=[];memory={};compute=[];per_class=[];official_cost=[];gate_cache_cost=[]
    for relative,checksum in protocol['protected'].items():
        path=root/relative
        assert sha256_file(path)==checksum
        if path.name.startswith(('execution_cache_v','gate_cache_events_v','evaluation_execution_v','evaluation_events_v')) or (path.name=='equivalence_proof.json' and 'exact_gate_execution_cache_' in relative) or path.parent.name=='development_execution_proofs_v1':
            exported='gate_execution_'+path.parent.name+'_'+path.name
            (out/exported).write_bytes(path.read_bytes())
            if path.name.startswith('gate_cache_events_v'):
                events=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
                gate_cache_cost.append(dict(run_id=path.parent.name,version=path.stem.removeprefix('gate_cache_events_'),requests=len(events),hits=sum(e['cache_hit'] for e in events),fresh_equivalence_checks=sum(e['verified_against_original'] for e in events),actual_request_seconds=sum(e['actual_request_seconds'] for e in events),scope='Gate-bank requests across policies, including interrupted attempts; exact tensor/input/source identity. Not a policy-specific or end-to-end speedup.'))
    if gate_cache_cost:atomic_csv(pd.DataFrame(gate_cache_cost),out/'gate_execution_cache_cost.csv')
    evaluation_cost=[]
    for relative in protocol['protected']:
        path=root/relative
        if path.name=='evaluation_events_v1.jsonl':
            for line in path.read_text(encoding='utf8').splitlines():
                if line.strip():evaluation_cost.append(dict(run_id=path.parent.name,**json.loads(line)))
    if evaluation_cost:atomic_csv(pd.DataFrame(evaluation_cost),out/'development_execution_cost.csv')
    assert len(obs)==official['logical_observations'] and not obs.duplicated(['run_id','policy','batch_id','evaluation_kind','case_id']).any()
    for key in sorted(obs.packet_id.unique()):
        packet=read(folder/'predictions'/(key+'.json'));path=folder/'predictions'/(key+'.csv')
        assert sha256_file(path)==packet['predictions_sha256']
        frame=pd.read_csv(path);assert len(frame)==12630 and frame.image_id.is_unique
        checked=metrics(frame.true_label.to_numpy(dtype=int),frame.predicted_label.to_numpy(dtype=int))
        assert all(abs(checked[name]-packet['metrics'][name])<1e-12 for name in checked)
        identity=packet['identity'];cfg=identity['model_config']
        official_cost.append(dict(packet_id=key,model=cfg['model'],batch_size=cfg['batch_size'],checkpoint_sha256=identity['checkpoint_sha256'],images=packet['metrics']['images'],recorded_request_seconds=packet['seconds'],recorded_cached_evaluation_seconds=packet['metrics']['validation_seconds'],timing_scope=packet['timing_scope']))
    atomic_csv(pd.DataFrame(official_cost),out/'official_unique_inference_cost.csv')
    snapshot=read(folder/'official_pixel_snapshot.json');assert snapshot['official_pixels_sha256']==official['official_pixels_sha256']
    atomic_json(out/'official_pixel_snapshot.json',snapshot)
    events=folder/'normalized_tensor_cache/generation_events.jsonl'
    if events.exists():
        atomic_csv(pd.DataFrame([json.loads(line) for line in events.read_text(encoding='utf8').splitlines() if line.strip()]),out/'official_input_preprocessing_cost.csv')
    for path in sorted((folder/'normalized_tensor_cache').glob('*.json')):
        atomic_json(out/('official_input_cache_'+path.name),read(path))
    def prediction(row):
        key=row.packet_id
        if key not in memory:
            packet=read(folder/'predictions'/(key+'.json'));path=root/row.predictions_path
            assert sha256_file(path)==packet['predictions_sha256']
            memory[key]=pd.read_csv(path).sort_values('image_id').reset_index(drop=True)
        return memory[key]
    for rid,g in obs.groupby('run_id',sort=True):
        cohort='fixed_initial_streams' if rid in ids14 else 'paired_initial_streams'
        summary={};arrays={};reference=None;truth=None
        meta=g.iloc[0]
        for policy,h in g.groupby('policy'):
            clean=h[h.evaluation_kind=='trajectory_clean'].sort_values('batch_id')
            shifted=h[(h.evaluation_kind=='trajectory_current')&(h.corruption!='clean')].sort_values('batch_id')
            initial=h[h.evaluation_kind=='initial_clean'].iloc[0]
            assert len(clean)==12 and clean.batch_id.tolist()==list(range(1,13))
            point=endpoints(float(initial.accuracy),clean.accuracy.to_numpy(),shifted.accuracy.to_numpy())
            point.update(cohort=cohort,run_id=rid,model=meta.model,mode=meta['mode'],scenario=meta.scenario,initial_seed=int(meta.initial_seed),stream_seed=int(meta.stream_seed),policy=policy,final_clean_macro_f1=float(clean.macro_f1.iloc[-1]),shared_tuning_exposed_seed7=bool(meta.initial_seed==7 and meta.stream_seed==7))
            point['initial_checkpoint_sha256']=str(initial.checkpoint_sha256)
            held=h[h.evaluation_kind=='adaptation_held_out_final'];assert len(held)==4 and set(held.severity)=={3}
            point['mean_held_out_accuracy']=float(held.accuracy.mean());point['mean_held_out_macro_f1']=float(held.macro_f1.mean())
            points.append(point);summary[policy]=point
            base=prediction(initial);frames=[prediction(r) for _,r in clean.iterrows()]
            for frame in frames:
                assert frame.image_id.tolist()==base.image_id.tolist() and frame.true_label.tolist()==base.true_label.tolist()
            labels=base.true_label.to_numpy(dtype=int);support=np.bincount(labels,minlength=43)
            base_recall=np.bincount(labels[base.predicted_label.to_numpy()==labels],minlength=43)/support
            recalls=np.stack([np.bincount(labels[f.predicted_label.to_numpy()==labels],minlength=43)/support for f in frames])
            final_pred=frames[-1].predicted_label.to_numpy(dtype=int)
            cm=np.bincount(43*labels+final_pred,minlength=43*43).reshape(43,43)
            denominator=cm.sum(0)+cm.sum(1)
            f1=np.divide(2*cm.diagonal(),denominator,out=np.zeros(43),where=denominator>0)
            for cls in range(43):
                per_class.append(dict(cohort=cohort,model=meta.model,mode=meta['mode'],scenario=meta.scenario,run_id=rid,initial_seed=int(meta.initial_seed),stream_seed=int(meta.stream_seed),policy=policy,class_id=cls,support=int(support[cls]),initial_clean_recall=float(base_recall[cls]),final_clean_recall=float(recalls[-1,cls]),final_clean_f1=float(f1[cls]),worst_positive_clean_recall_loss_pp=float(100*max(0.,base_recall[cls]-recalls[:,cls].min()))))
            if policy in ['local_gate','initial_reference_gate']:
                shifts=[prediction(r) for _,r in shifted.iterrows()]
                for frame in frames+shifts:
                    assert frame.image_id.tolist()==base.image_id.tolist() and frame.true_label.tolist()==base.true_label.tolist()
                if truth is not None:assert np.array_equal(truth,base.true_label.to_numpy())
                truth=base.true_label.to_numpy(dtype=int);reference=base.predicted_label.to_numpy(dtype=int)
                arrays[policy]=(np.stack([f.predicted_label.to_numpy(dtype=int) for f in frames]),np.stack([f.predicted_label.to_numpy(dtype=int) for f in shifts]) if shifts else np.empty((0,len(truth)),dtype=int))
        left,right=arrays['initial_reference_gate'],arrays['local_gate']
        ci=paired_bootstrap(truth,reference,left[0],right[0],left[1],right[1])
        for endpoint,bounds in ci.items():
            intervals.append(dict(run_id=rid,cohort=cohort,endpoint=endpoint,low=None if bounds is None else bounds['low'],high=None if bounds is None else bounds['high'],resamples=2000,unit='paired_test_images',limitations='Unknown test tracks: frame dependence can narrow intervals; conditional test-sample uncertainty, not training uncertainty'))
        run_folder=root/'results/metrics/closed_loop_v1'/rid
        development=pd.read_csv(run_folder/'cycles.csv')
        def dev_frame(tag):
            path=run_folder/'diagnostics'/(tag+'.csv');meta=read(path.with_suffix('.json'))
            assert sha256_file(path)==meta['predictions_sha256']
            return pd.read_csv(path,dtype={'image_id':str,'group_id':str}).sort_values('image_id').reset_index(drop=True)
        initial_dev=dev_frame(development[development.policy=='frozen_model'].iloc[0].clean_tag)
        shifted_batches=g[(g.policy=='local_gate')&(g.evaluation_kind=='trajectory_current')&(g.corruption!='clean')].batch_id.tolist()
        dev_arrays={}
        for policy in ['local_gate','initial_reference_gate']:
            h=development[development.policy==policy].sort_values('batch_id')
            clean_frames=[dev_frame(r.clean_tag) for _,r in h.iterrows()]
            shifted_frames=[dev_frame(r.shifted_tag) for _,r in h[h.batch_id.isin(shifted_batches)].iterrows()]
            for frame in clean_frames+shifted_frames:
                assert frame.image_id.tolist()==initial_dev.image_id.tolist() and frame.group_id.tolist()==initial_dev.group_id.tolist()
            dev_arrays[policy]=(np.stack([f.predicted_label.to_numpy(dtype=int) for f in clean_frames]),np.stack([f.predicted_label.to_numpy(dtype=int) for f in shifted_frames]) if shifted_frames else np.empty((0,len(initial_dev)),dtype=int))
        l,r=dev_arrays['initial_reference_gate'],dev_arrays['local_gate']
        ci=paired_bootstrap(initial_dev.true_label.to_numpy(dtype=int),initial_dev.predicted_label.to_numpy(dtype=int),l[0],r[0],l[1],r[1],groups=initial_dev.group_id.to_numpy())
        for endpoint,bounds in ci.items():
            intervals.append(dict(run_id=rid,cohort=cohort,endpoint=endpoint,low=None if bounds is None else bounds['low'],high=None if bounds is None else bounds['high'],resamples=2000,unit='paired_class_stratified_development_groups',limitations='Conditional development-sample uncertainty; initial_val was used for checkpoint selection'))
        for jp in run_folder.glob('*_journal.json'):
            j=read(jp);records=j['completed']
            compute.append(dict(run_id=rid,policy=jp.name.removesuffix('_journal.json'),attempts=sum(x['status']=='decision' for x in records),accepted=sum(x['accepted'] is True for x in records),
                recorded_training_seconds=sum(x['timings'].get('training_seconds') or 0 for x in records),recorded_validation_seconds=sum(x['timings'].get('validation_seconds') or 0 for x in records),
                cache_hits=sum(x['metrics'].get('validation_cache_hit') is True for x in records),
                peak_training_allocated_vram_mib=max((h['peak_allocated_vram_mib'] for x in records for h in x['metrics'].get('history',[]) if h.get('peak_allocated_vram_mib') is not None),default=None),
                peak_training_reserved_vram_mib=max((h['peak_reserved_vram_mib'] for x in records for h in x['metrics'].get('history',[]) if h.get('peak_reserved_vram_mib') is not None),default=None),
                peak_training_process_rss_mib=max((h['observed_process_rss_mib'] for x in records for h in x['metrics'].get('history',[]) if h.get('observed_process_rss_mib') is not None),default=None),
                timing_scope='v1 excludes prior-bank cache misses; not full validation/e2e latency; execution-cache events exported separately where present' if 'closed_loop_general.py' not in read(run_folder/'protocol.json')['modules'] else 'validation includes prior and candidate bank work; measured actual cache behavior'))
        memory.clear()
        print('STATISTICS',rid,'complete',flush=True)
    P=pd.DataFrame(points);I=pd.DataFrame(intervals)
    atomic_csv(P,out/'trajectory_endpoints.csv');atomic_csv(I,out/'paired_conditional_bootstrap.csv')
    C=pd.DataFrame(per_class);atomic_csv(C,out/'per_class_clean_retention.csv')
    atomic_csv(pd.DataFrame(compute),out/'recorded_computational_cost.csv')
    group=['cohort','model','mode','scenario','policy']
    numeric=['worst_clean_degradation_pp','mean_positive_degradation_pp','final_clean_accuracy','final_clean_macro_f1','mean_shifted_accuracy','mean_held_out_accuracy']
    S=P.groupby(group)[numeric].agg(['count','mean','std','median','min','max']);S.columns=['_'.join(c) for c in S.columns];atomic_csv(S.reset_index(),out/'descriptive_seed_summary.csv')
    deltas=[]
    for rid,g in P.groupby('run_id'):
        indexed=g.set_index('policy');left=indexed.loc['initial_reference_gate']
        for comparator in ['local_gate','no_gate','frozen_model']:
            for metric in numeric:
                value=left[metric]-indexed.loc[comparator,metric]
                deltas.append(dict(run_id=rid,cohort=left.cohort,model=left.model,mode=left['mode'],scenario=left.scenario,comparison='initial_reference_minus_'+comparator,metric=metric,delta=None if pd.isna(value) else float(value)))
    atomic_csv(pd.DataFrame(deltas),out/'paired_point_contrasts.csv')
    atomic_csv(obs[obs.evaluation_kind=='adaptation_held_out_final'],out/'held_out_type_severity_results.csv')
    sensitivity=read(root/'results/metrics/closed_loop_general/aggregate16/matrix_report.json');assert sensitivity['status']=='complete'
    interaction_folder=root/'results/metrics/closed_loop_general/aggregate16b'
    if (root/'configs/diagnostic_interaction16b_v1.json').exists():
        interaction=read(interaction_folder/'matrix_report.json');assert interaction['status']=='complete'
        for name,checksum in interaction['files'].items():
            path=interaction_folder/name;assert sha256_file(path)==checksum
            (out/('exploratory_interaction16b_'+name)).write_bytes(path.read_bytes())
        atomic_json(out/'exploratory_interaction16b_design.json',interaction)
    for name,checksum in sensitivity.get('gate_diagnosis_files',{}).items():
        path=root/'results/metrics/closed_loop_general/aggregate16'/name
        assert sha256_file(path)==checksum
        (out/('development_'+name)).write_bytes(path.read_bytes())
    atomic_csv(pd.read_csv(root/'results/metrics/closed_loop_general/aggregate16/sensitivity_cycles.csv'),out/'development_sensitivity_cycles.csv')
    import matplotlib.pyplot as plt
    for keys,h in C.groupby(['cohort','model','mode','scenario']):
        table=h.groupby(['policy','class_id']).worst_positive_clean_recall_loss_pp.mean().unstack('class_id').reindex(['frozen_model','no_gate','local_gate','initial_reference_gate'])
        fig,ax=plt.subplots(figsize=(14,3.5));im=ax.imshow(table.to_numpy(),aspect='auto',vmin=0,cmap='magma')
        ax.set(yticks=range(len(table)),yticklabels=table.index,xticks=range(0,43,2),xticklabels=range(0,43,2),xlabel='True class ID',title=' | '.join(keys)+' | mean worst recall loss over three paired streams')
        fig.colorbar(im,ax=ax,label='Recall loss (pp)');fig.tight_layout()
        tag='_'.join(keys).replace('.','_');fig.savefig(out/(tag+'_class_retention.png'),dpi=300);fig.savefig(out/(tag+'_class_retention.svg'));plt.close(fig)
    for (cohort,model,mode,scenario),h in P.groupby(['cohort','model','mode','scenario']):
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for policy,a in h.groupby('policy'):
            axes[0].scatter(a.worst_clean_degradation_pp,a.mean_shifted_accuracy*100,label=policy,alpha=.75)
            axes[1].scatter(a.final_clean_accuracy*100,a.mean_held_out_accuracy*100,label=policy,alpha=.75)
        axes[0].set(xlabel='Worst clean degradation (pp)',ylabel='Mean shifted accuracy (%)')
        axes[1].set(xlabel='Final clean accuracy (%)',ylabel='Mean adaptation-held-out accuracy (%)')
        if not h.mean_shifted_accuracy.notna().any():
            axes[0].text(.5,.5,'No imposed visual shift:\nadaptation endpoint undefined',ha='center',va='center',transform=axes[0].transAxes)
        for ax in axes:
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7)
            ax.grid(alpha=.25)
        fig.suptitle(' | '.join([cohort,model,mode,scenario])+' — descriptive seed points, official test');fig.tight_layout()
        tag='_'.join([cohort,model,mode,scenario]).replace('.','_')
        fig.savefig(out/(tag+'_tradeoffs.png'),dpi=300);fig.savefig(out/(tag+'_tradeoffs.svg'));plt.close(fig)
    curves=obs[obs.evaluation_kind.isin(['trajectory_clean','trajectory_current'])].copy()
    curves['cohort']=curves.run_id.map(lambda rid:'fixed_initial_streams' if rid in ids14 else 'paired_initial_streams')
    for keys,h in curves.groupby(['cohort','model','mode','scenario']):
        cohort,model,mode,scenario=keys
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharex=True)
        for ax,kind in zip(axes,['trajectory_clean','trajectory_current']):
            for policy,g in h[h.evaluation_kind==kind].groupby('policy'):
                line=g.groupby('batch_id').accuracy.mean()*100
                handle=ax.plot(line.index,line.values,marker='.',label=policy,zorder=3)[0]
                for _,individual in g.groupby('run_id'):
                    individual=individual.sort_values('batch_id');ax.plot(individual.batch_id,individual.accuracy*100,color=handle.get_color(),alpha=.2,lw=.8)
            title='Clean after each window' if kind=='trajectory_clean' else 'Current condition after update'
            ax.set(xlabel='Window',ylabel='Official-test accuracy (%)',title=title);ax.grid(alpha=.25)
        axes[0].legend(fontsize=7);fig.suptitle(' | '.join(keys)+' | thin: individual streams; thick: descriptive mean (n=3)');fig.tight_layout()
        tag='_'.join(keys).replace('.','_')
        fig.savefig(out/(tag+'_trajectories.png'),dpi=300);fig.savefig(out/(tag+'_trajectories.svg'));plt.close(fig)
    from .research_supplement_v2 import export
    export(root,out,obs,P)
    report=dict(status='complete',official_test_evaluated=True,primary_run_count=P.run_id.nunique(),policy_endpoints=len(P),bootstrap_resamples=2000,
        protocol_sha256=protocol['approved_protocol_sha256'],article_written=False,
        limitations=protocol.get('limitations',[])+['Fixed-M0 stream runs are not independent initial models','Initial/stream seeds jointly vary in paired matrix','Shared seed7 is tuning-exposed and is not pooled twice across cohorts','Three initial seeds provide very limited run-level inference','Test track IDs unavailable: image bootstrap may underestimate uncertainty','Held-out corruptions seen in calibration but excluded from adaptation','No formal noninferiority or decisive significance claims','Twelve-window study does not prove100+window retention','Strict backend baseline differs by one development image from historical backend'],
        files={p.name:sha256_file(p) for p in out.iterdir() if p.is_file() and p.name!='results_manifest.json'})
    atomic_json(out/'results_manifest.json',report)
    return out,report
