import re, csv, yaml
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
d=yaml.safe_load((root/'stress_benchmark_results.yaml').read_text())
names=['flat','wave','slope_fd','slope_bd','stairs_fd','stairs_bd','obstacle']
score=np.full((7,9),np.nan)
level=score.copy()
for k,v in d.items():
    if '_baseMass' not in k: continue
    terrain,lv=k.split('_baseMass')[0].rsplit('_',1)
    i=names.index(terrain)
    j=round(10*float(k.split('_friction')[1]))-2
    assert 0<=j<9 and np.isnan(score[i,j])
    score[i,j]=0 if v is None else float(str(v['summary']['terrain_quality_score']['mean@50']).split()[0])
    if i: level[i,j]=int(lv)
assert np.isfinite(score).all() and np.isfinite(level[1:]).all()
np.testing.assert_allclose(score.mean(1),[d['scores'][n] for n in names],atol=1e-8)
assert abs(score.mean()-d['benchmark_score'])<1e-8
with (root/'results.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['terrain','friction','level','quality_mean@50'])
    for i,j in np.ndindex(score.shape):
        w.writerow([names[i],(j+2)/10,int(level[i,j]) if i else '',score[i,j]])
print('score, non-flat level',score.mean(),level[1:].mean())
print('friction',score.mean(0))
for i,n in enumerate(names):
    print(n,score[i].mean(),level[i].mean(),level[i])
fig,axs=plt.subplots(2,1,figsize=(12,9))
fig.subplots_adjust(left=.14,right=.97,top=.84,bottom=.09,hspace=.42)
fig.text(.055,.94,'Go2   /   MoE-CTS 31k     |     RoboGauge stress benchmark',fontsize=20,color='#173848')
fig.text(.055,.895,f'go2_lab_1.3.1      /      63 scenarios      /      Score  {score.mean():.4f}      /      Non-flat mean level  {level[1:].mean():.2f}',fontsize=13,color='#137769')
for a,m,labels,cap,title in zip(axs,[score,level[1:]],[names,names[1:]],[1,10],['Terrain quality   /   mean@50','Level search   /   flat excluded']):
    a.set_title(title,loc='left',pad=10)
    a.imshow(m,vmin=0,vmax=cap,aspect='auto',cmap='BuGn')
    a.set_xticks(range(9),[f'{j/10:.1f}' for j in range(2,11)])
    a.set_yticks(range(len(labels)),labels)
    a.tick_params(length=0,pad=7)
    for (i,j),val in np.ndenumerate(m):
        a.text(j,i,f'{val:.3f}' if cap==1 else f'{val:.0f}',ha='center',va='center',color='white' if val>cap*.62 else '#163342')
    for sp in a.spines.values(): sp.set_visible(False)
axs[-1].set_xlabel('Friction coefficient')
for ext in ['png','pdf']: fig.savefig(root/('RoboGauge_31k.'+ext),dpi=170)
