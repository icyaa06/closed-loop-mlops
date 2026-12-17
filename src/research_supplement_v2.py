"""Read-only supporting tables and figures from completed, hashed local runs."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
from .model_registry import sha256_file
from .experiment_logger import atomic_csv
from . import drift_evaluation as ev

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def export(root,out,obs,points):
    import matplotlib.pyplot as plt
    root=Path(root);out=Path(out)
    matrix14=read(root/'results/metrics/closed_loop_v1/aggregate_matrix14/matrix_report.json')
    matrix15=read(root/'results/metrics/closed_loop_general/aggregate15/matrix_report.json')
    assert len(matrix14['runs'])==24 and len(matrix15['runs'])==96
    manifest=pd.read_csv(root/'data/splits/gtsrb_manifest.csv')
    role=manifest.groupby(['role','label']).agg(images=('image_id','size'),groups=('group_id','nunique')).reset_index()
    role['group_count_interpretation']=np.where(role.role=='official_test','track identities not established','verified development track IDs')
    role.loc[role.role=='official_test','groups']=np.nan
    atomic_csv(role,out/'dataset_roles_and_class_support.csv')
    from . import run_experiments as runner
    from .retraining import stable_seed
    import hashlib
    ctx=runner.context(root);composition=[]
    reference=manifest[manifest.role=='initial_train']
    for seed in [7,17,27]:
        for scenario,events in ctx['events'][seed].items():
            for event in events:
                b=event['batch_id'];window=ctx['windows'][seed].query('batch_id == @b')
                for sample,frame in [('adaptation_window',window),('monitor_query',ev.select_window(window,seed,b))]:
                    fraction=event['mix_high_fraction'];realized=None
                    if fraction is not None:
                        assignments=[int.from_bytes(hashlib.sha256(f'mixture|{stable_seed(seed,i,event["event_id"])}'.encode()).digest()[:8],'big')/2**64<fraction for i in frame.image_id]
                        realized=float(np.mean(assignments))
                    composition.append(dict(stream_seed=seed,scenario=scenario,batch_id=b,sample=sample,images=len(frame),groups=frame.group_id.nunique(),corruption=event['corruption'],severity=event['severity'],declared_high_fraction=fraction,realized_high_fraction=realized,class_mix_reference='initial_train population; not detector kernel reference',**ev.class_mix(frame,reference)))
    atomic_csv(pd.DataFrame(composition),out/'window_composition_and_realized_corruption.csv')
    records=[];matrices=[];timeline=[];monitor=[];cost=[]
    for phase,matrix in [('14',matrix14),('15',matrix15)]:
        for r in matrix['runs']:
            folder=root/'results/metrics/closed_loop_v1'/r['run_id'];protocol=read(folder/'protocol.json')
            complete=read(folder/'completion.json')
            assert complete['status']=='complete' and complete['cycles_sha256']==sha256_file(folder/'cycles.csv')
            cohort='fixed_initial_streams' if phase=='14' else 'paired_initial_streams'
            meta=dict(cohort=cohort,run_id=r['run_id'],model=protocol.get('classifier_config',{}).get('model','deit_tiny_patch16_224.fb_in1k'),mode=protocol['mode'],scenario=protocol['scenario'],stream_seed=protocol['stream_seed'],initial_seed=protocol['initial_seed'])
            meta['initial_checkpoint_sha256']=read(folder/'no_gate_journal.json')['initial']['sha256']
            matrices.append(dict(**meta,status='complete',observations=complete['observations'],attempts=complete['attempts'],cycles_sha256=complete['cycles_sha256']))
            cycles=pd.read_csv(folder/'cycles.csv')
            for row in cycles.to_dict('records'):timeline.append(dict(**meta,**row))
            for t in read(folder/'triggers.json'):
                monitor.append(dict(**meta,**{k:v for k,v in t.items() if k not in ['ids']},query_ids_sha256=__import__('hashlib').sha256(json.dumps(t['ids']).encode()).hexdigest()))
    atomic_csv(pd.DataFrame(matrices),out/'primary_matrix_completion.csv')
    frozen=read(root/'configs/final_evaluation_protocol_v3.json')
    (out/'development_cache_evidence_gaps.json').write_text(json.dumps(frozen.get('development_cache_evidence_gaps',[]),ensure_ascii=False,indent=2),encoding='utf8')
    if matrix15.get('execution_origins'):
        (out/'stage15_execution_provenance.json').write_text(json.dumps({k:matrix15[k] for k in ['execution_origins','limitations','numerical_execution_adjustment','groups']},ensure_ascii=False,indent=2),encoding='utf8')
        atomic_csv(pd.DataFrame(matrix15['runs']),out/'stage15_trajectory_origins.csv')
    T=pd.DataFrame(timeline);atomic_csv(T,out/'development_acceptance_and_trajectories.csv')
    for keys,h in T.groupby(['cohort','model','mode','scenario']):
        fig,ax=plt.subplots(figsize=(10,4));labels=[]
        for i,((policy,seed),g) in enumerate(h[h.policy!='frozen_model'].groupby(['policy','stream_seed'])):
            labels.append(f'{policy} / stream {seed}');g=g.sort_values('batch_id')
            color=np.where(~g.attempted,'#999999',np.where(g.accepted.eq(True),'#228833','#cc6677'))
            ax.scatter(g.batch_id,np.full(len(g),i),c=color,marker='s',s=75)
        ax.set(yticks=range(len(labels)),yticklabels=labels,xticks=range(1,13),xlabel='Window',title=' | '.join(keys)+' | green accept; red reject; gray no attempt')
        fig.tight_layout();tag='_'.join(keys).replace('.','_');fig.savefig(out/(tag+'_acceptance.png'),dpi=300);fig.savefig(out/(tag+'_acceptance.svg'));plt.close(fig)
    M=pd.DataFrame(monitor);atomic_csv(M,out/'all_logical_monitoring_observations.csv')
    # The shared external monitor is not an independent replicate per classifier/mode.
    D=M[(M.cohort=='fixed_initial_streams')&(M['mode']=='triggered')].copy()
    assert len(D)==144 and not D.duplicated(['stream_seed','scenario','batch_id']).any()
    atomic_csv(D,out/'detector_unique_development_windows.csv')
    E=ev.episode_metrics(D);atomic_csv(E,out/'detector_episode_delays.csv')
    confusion=[]
    for (seed,scenario),g in D.groupby(['stream_seed','scenario']):
        confusion.append(dict(stream_seed=seed,scenario=scenario,**ev.confusion_metrics(g.visual_positive,g.detected)))
    atomic_csv(pd.DataFrame(confusion),out/'detector_descriptive_confusion.csv')
    for seed,g in D.groupby('stream_seed'):
        fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
        for ax,(scenario,h) in zip(axes.flat,g.groupby('scenario')):
            h=h.sort_values('batch_id');ax.plot(h.batch_id,h.score,marker='.',label='Visual MMD score');ax.plot(h.batch_id,h.threshold,linestyle='--',label='Frozen threshold')
            for b in h.loc[h.visual_positive,'batch_id']:ax.axvspan(b-.45,b+.45,color='orange',alpha=.12)
            ax.set(title=scenario,xlabel='Window',ylabel='MMD score');ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=8);fig.suptitle(f'Fixed external monitor | stream seed {seed} | development; orange: imposed visual shift')
        fig.tight_layout();fig.savefig(out/f'detector_seed{seed}.png',dpi=300);fig.savefig(out/f'detector_seed{seed}.svg');plt.close(fig)
    for keys,h in points.groupby(['cohort','model','mode','scenario']):
        fig,ax=plt.subplots(figsize=(7,4.5))
        policies=['frozen_model','no_gate','local_gate','initial_reference_gate']
        for i,policy in enumerate(policies):
            a=h[h.policy==policy].sort_values('stream_seed');ax.scatter(np.full(len(a),i),a.final_clean_accuracy*100)
            for row in a.itertuples():ax.annotate(str(row.stream_seed),(i,row.final_clean_accuracy*100),fontsize=7,xytext=(4,1),textcoords='offset points')
        ax.set(xticks=range(4),xticklabels=['Frozen','No Gate','Local Gate','Initial-reference'],ylabel='Final official clean accuracy (%)',title=' | '.join(keys));ax.grid(axis='y',alpha=.2)
        fig.tight_layout();tag='_'.join(keys).replace('.','_');fig.savefig(out/(tag+'_paired_seed_points.png'),dpi=300);fig.savefig(out/(tag+'_paired_seed_points.svg'));plt.close(fig)
    initial_paths=[root/'checkpoints/initial/deit_tiny_initial_seed7_v2.json']
    initial_paths += [root/f'checkpoints/initial/deit_tiny_initial_seed{s}_independent_v3.json' for s in [7,17,27]]
    initial_paths += [root/f'checkpoints/initial/{a}_initial_seed{s}_architecture_v1.json' for a in ['mobilevit_xs','efficientformer_l1','research_microvitv2_s2'] for s in [7,17,27]]
    initial=[]
    for p in initial_paths:
        info=read(p);cfg=info['config'];weights=p.with_suffix('.safetensors')
        assert info['status']=='complete' and sha256_file(weights)==info['checkpoint_sha256']
        summary_path=root/'results/metrics'/(weights.stem+'_summary.json')
        params=read(summary_path)['parameters'] if summary_path.exists() else None
        initial.append(dict(model=cfg['model'],seed=cfg['seed'],checkpoint=str(weights.relative_to(root)),checkpoint_sha256=info['checkpoint_sha256'],checkpoint_bytes=weights.stat().st_size,parameters=params,pretrained_sha256=cfg['pretrained_sha256'],pretrained_repo=cfg['pretrained_repo'],pretrained_revision=cfg.get('pretrained_revision'),code_version='timm '+cfg['timm'],pretrained_source='https://huggingface.co/'+cfg['pretrained_repo'],image_size=cfg['image_size'],mean=json.dumps(cfg['mean']),std=json.dumps(cfg['std']),interpolation=cfg['interpolation'],batch_size=cfg['batch_size'],best_epoch=info['epoch'],initial_val_accuracy=info['val_accuracy'],initial_val_macro_f1=info['val_macro_f1']))
        initial[-1]['experiment_role']='historical_fixed_M0_and_monitor' if p.name=='deit_tiny_initial_seed7_v2.json' else 'paired_initial_classifier'
        initial[-1].update(architecture_source_commit=cfg.get('architecture_source_commit'),pretrained_original_sha256=cfg.get('pretrained_original_sha256'),implementation='pinned author source and local factory adapter' if cfg['model']=='research_microvitv2_s2' else 'installed timm model')
    atomic_csv(pd.DataFrame(initial),out/'initial_model_inventory.csv')
    columns=['run_id','policy','batch_id','case_id']
    before=obs[obs.evaluation_kind=='pre_update_current'][columns+['accuracy','macro_f1']].rename(columns={'accuracy':'pre_accuracy','macro_f1':'pre_macro_f1'})
    after=obs[obs.evaluation_kind=='trajectory_current'][columns+['accuracy','macro_f1']].rename(columns={'accuracy':'post_accuracy','macro_f1':'post_macro_f1'})
    gain=before.merge(after,on=columns,validate='one_to_one');assert len(gain)==120*4*12
    gain['accuracy_gain_pp']=100*(gain.post_accuracy-gain.pre_accuracy);gain['macro_f1_gain_pp']=100*(gain.post_macro_f1-gain.pre_macro_f1)
    atomic_csv(gain,out/'paired_window_pre_post_adaptation.csv')
    held=obs[obs.evaluation_kind=='adaptation_held_out_final'].copy()
    cohort_map=points.set_index('run_id').cohort.to_dict();held['cohort']=held.run_id.map(cohort_map)
    for keys,h in held.groupby(['cohort','model','mode','scenario']):
        assert set(h.severity)=={3}
        table=h.groupby(['corruption','policy']).accuracy.mean().unstack('policy').reindex(index=['fog','frost','contrast','pixelation'],columns=['frozen_model','no_gate','local_gate','initial_reference_gate'])*100
        fig,ax=plt.subplots(figsize=(11,5));table.plot.bar(ax=ax)
        ax.set(xlabel='Adaptation-held-out type (fixed severity3)',ylabel='Official accuracy (%)',title=' | '.join(keys)+' | descriptive mean of three paired streams')
        ax.tick_params(axis='x',rotation=0);ax.grid(axis='y',alpha=.2);fig.tight_layout()
        tag='_'.join(keys).replace('.','_');fig.savefig(out/(tag+'_held_out_fixed_severity3.png'),dpi=300);fig.savefig(out/(tag+'_held_out_fixed_severity3.svg'));plt.close(fig)
    blocked=pd.DataFrame([
        dict(model='EdgeViT-XXS',status='blocked_not_executed',source='https://github.com/saic-fi/edgevit',reason='Absent from installed timm1.0.31; official source targets timm0.3.2/Linux; publisher-origin pretrained XXS checkpoint and compatible versioned adapter not verified. No unrelated weights substituted.'),
        dict(model='MicroViT',status='blocked_published_weight_links_mismatch',source='https://github.com/novendrastywn/MicroViT/tree/b394e42765701115347e9ff55e4831d2a450e222',reason='Family identified: arXiv2502.05800. Official README S1/S2/S3 weight links point to ysj9909/SHViT checkpoints. SHViT is not substituted for MicroViT.'),
        dict(model='MicroViTv2-S1',status='variant_blocked_compatible_S2_used',source='https://github.com/novendrastywn/MicroViT/tree/b394e42765701115347e9ff55e4831d2a450e222',reason='S1 author weights fail strict loading: builder depths[2,6,5] include a block absent from checkpoint. Compatible S2 (official microvitv2_2, dims[128,308,448],depths[2,7,5]) was verified and selected before GTSRB training. No missing weights invented.')])
    atomic_csv(blocked,out/'architecture_blockers.csv')
    # Retain upstream reports as evidence, with their own explicit exploratory scope.
    upstream=root/'results/metrics'
    provenance=[]
    for rel in ['mmd_calibration_v1/1861358d1a8121e60fc4a6dd','mmd_evaluation_v1/ecad27940395f8c9532776de','mmd_robustness_v1/e7b94bbd73f68014725e5918','conference_controlled_v1/aggregate_recurring_01ebb4b8be11892f']:
        for p in sorted((upstream/rel).glob('*')):
            if not p.is_file() or p.suffix not in ['.csv','.json']:continue
            dest=out/('upstream_'+Path(rel).parts[0]+'_'+p.name)
            shutil.copy2(p,dest);provenance.append(dict(source=str(p.relative_to(root)),export=dest.name,sha256=sha256_file(p)))
    atomic_csv(pd.DataFrame(provenance),out/'upstream_export_provenance.csv')
    confusion=ev.confusion_metrics(D.visual_positive,D.detected)
    lines=[
        'Технические результаты Closed-Loop MLOps — фактические завершённые эксперименты.',
        f'Основная матрица: {len(matrix14["runs"])} траекторий с историческим M0 и {len(matrix15["runs"])} траекторий с новыми независимыми начальными моделями. В каждой12 окон и4 политики. Архитектуры: DeiT-Tiny, MobileViT-XS, EfficientFormer-L1, MicroViTv2-S2.',
        'В парной матрице все новые начальные модели обучены в одном строгом режиме; исторический M0 сохранён отдельно. Initial/stream seeds меняются совместно. Когорты не объединены в одно n. Seed7 потока использовался в разработке.',
        f'Фиксированный visual-MMD на144 известных development-окнах: TP={confusion["tp"]}, FP={confusion["fp"]}, FN={confusion["fn"]}, TN={confusion["tn"]}; recall={100*confusion["recall"]:.2f}%, FPR={100*confusion["fpr"]:.2f}%. Это исследовательская интеграция после выбора детектора на development, независимое подтверждение детектора не заявляется.',
        'Official test использован после завершения development и фиксации протокола. Настройки по нему не подбирались. По согласованной до открытия теста сокращённой версииv3 оценены четыре adaptation-held-out типа при фиксированной severity3. Эти типы встречались при калибровке и не являются полностью невиданными. Кривые поseverity1–5 не измерялись; выводы на весь диапазон силы искажений не распространяются.',
        'Ниже средние парные различия Initial-reference минус Local по трём траекториям внутри каждого отдельного режима/сценария. Отрицательная Δworst означает меньшую потерю clean accuracy; положительная Δshift — большую точность на сдвиге. Единицы — процентные пункты. NA: искусственный визуальный сдвиг отсутствует. Это описательные результаты, без заявления значимости или noninferiority.',
    ]
    for keys,h in points.groupby(['cohort','model','mode','scenario']):
        left=h[h.policy=='initial_reference_gate'].set_index('run_id');right=h[h.policy=='local_gate'].set_index('run_id')
        assert len(left)==len(right)==3 and set(left.index)==set(right.index)
        drop=float((left.worst_clean_degradation_pp-right.worst_clean_degradation_pp).mean())
        shifted=100*(left.mean_shifted_accuracy-right.mean_shifted_accuracy).mean()
        shift='NA' if pd.isna(shifted) else f'{shifted:+.4f}'
        lines.append(' | '.join(keys)+f': Δworst={drop:+.4f} п.п.; Δshift={shift} п.п.')
    lines += [
        'Ограничения: три начальных seed дают слабую основу для статистических обобщений. Bootstrap2000 является условной неопределённостью выборки; для development используются целые class-pure группы, для official test — изображения, поскольку track IDs не установлены. Зависимость кадров может сужать интервалы. Двенадцать окон не доказывают удержание качества на100+ окнах.',
        'EdgeViT и MicroViT-v1 не исполнены в основной матрице; причины и источники находятся в architecture_blockers.csv. MicroViTv2 представлен совместимым S2. Ошибка строгой загрузки S1 сохранена; случайные недостающие веса не подставлялись.',
        'Времена имеют записанную область измерения и учитывают реальные cache hits. Старый v1 исключает часть prior-bank work. Внешние паузы охлаждения могут входить в wall-clock время; журнал температур прилагается при сборке пакета. Это не сопоставимый универсальный benchmark latency.',
        'Полные значения, все seeds, доверительные интервалы, результаты по классам, sensitivity/stress, решения gate и SHA артефактов находятся в CSV/JSON. Статья IEEE не написана.',
    ]
    if matrix15.get('limitations'):
        lines += ['Происхождение15: 13траекторий GTX1650 безcuDNN и83траектории RTX4050 сcuDNN. Начальные модели15a/b обучены наGTX1650. Сравнения между архитектурами/режимами частично смешаны с аппаратным происхождением; время обучения не является сопоставимым аппаратным benchmark. Все финальные модели оценены на однойRTX4050. В15c 34кандидата восстановлены с меньшимAMP scale и полным повтором/транзакционным replay переполненных batches; завершённые журналы подтверждают отсутствие пропущенных optimizer updates. Это поправка численного исполнения, сохранённая в provenance; исходные настройки primary не подбирались по тесту.']
    if frozen.get('development_cache_evidence_gaps'):
        lines += ['Старый экспорт13траекторий GTX1650 не включал служебные input/prediction cache-пакеты. Эта часть cache-provenance неполная; отсутствующие пакеты не реконструировались. Сохранены equivalence proofs, per-run события, исходные CSV development-предсказаний сSHA, журналы, исходные протоколы и все веса. Официальные предсказания вычислены заново из проверенных весов на общем evaluator. Перечень пробелов находится вdevelopment_cache_evidence_gaps.json.']
    (out/'technical_results_ru.txt').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
