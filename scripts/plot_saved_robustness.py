import csv,json,os
from pathlib import Path
os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
parser=argparse.ArgumentParser(description='Plot saved-result seed and class sensitivity')
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
PUB=parser.parse_args().root.resolve();OUT=PUB/'results/analysis/robustness_audit'
def rows(name):
    with (OUT/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
plt.rcParams.update({'font.size':9,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11,3.6),gridspec_kw={'width_ratios':[1,1.6]})
data=[r for r in rows('leave_one_joint_seed_out.csv') if r['model_label']=='MobileViT-XS' and r['mode']=='scheduled' and r['scenario']=='no_drift' and r['comparator']=='local_gate' and r['metric']=='clean_accuracy_delta_pp']
order=['none','7','17','27'];values=[float(next(r for r in data if r['omitted_joint_seed']==s)['mean_delta_pp']) for s in order]
axes[0].bar(range(4),values,color=['#334e68','#8093a5','#8093a5','#d97706'])
axes[0].set_xticks(range(4),['All three','Omit 7','Omit 17','Omit 27']);axes[0].set_ylim(-.005,.125)
axes[0].set_ylabel('IR minus Local clean accuracy (pp)');axes[0].set_title('(a) Descriptive seed sensitivity')
for i,v in enumerate(values):axes[0].text(i,v+.003,f'{v:.3f}',ha='center',fontsize=8)
classes=[r for r in rows('primary15_class_changes.csv') if r['run_id']=='1fa65456dfc4b4bd3b376d82' and r['policy'] in ['initial_reference_gate','local_gate']]
for policy,label,color in [('initial_reference_gate','Initial-reference','#d97706'),('local_gate','Local','#196e89')]:
    ds=sorted((r for r in classes if r['policy']==policy),key=lambda r:int(r['class_id']))
    axes[1].plot([int(r['class_id']) for r in ds],[float(r['recall_change_pp']) for r in ds],label=label,color=color,marker='o',markersize=2.5,linewidth=1)
axes[1].axhline(0,color='#777777',linewidth=.6);axes[1].set_xticks([0,7,14,21,28,35,42]);axes[1].set_xlabel('GTSRB class ID');axes[1].set_ylabel('Recall change from M0 (pp)');axes[1].set_title('(b) Class outcomes in the differing run');axes[1].legend(frameon=False,loc='lower left',fontsize=8)
axes[1].annotate('Class 42: 85/90 → 53/90',xy=(42,-35.5555555556),xytext=(16,-33),arrowprops={'arrowstyle':'->','color':'#555555'},fontsize=8)
fig.text(.5,.005,'MobileViT-XS, scheduled/no_drift; (b) joint seed27. Post-hoc descriptions; no significance or generalization claim.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.035,1,1))
for ext in ['svg','png']:fig.savefig(OUT/('seed_and_class_sensitivity.'+ext),dpi=220,bbox_inches='tight',metadata={'Creator':'Research results analysis'} if ext=='svg' else {'Software':'Research results analysis'})
plt.close(fig)
print('Saved seed_and_class_sensitivity.svg and .png')
