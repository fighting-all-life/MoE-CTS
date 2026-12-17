import csv
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
names=['flat','wave','slope_fd','slope_bd','stairs_fd','stairs_bd','obstacle']
def scores(folder):
    doc=yaml.safe_load((folder/'stress_benchmark_results.yaml').read_text())
    s=np.full((7,9),np.nan)
    l=s.copy()
    for key,run in doc.items():
        if '_baseMass' not in key:continue
        label,lv=key.split('_baseMass')[0].rsplit('_',1)
        i=names.index(label)
        j=round(float(key.split('_friction')[1])*10)-2
        assert 0<=j<9 and np.isnan(s[i,j])
        if i:l[i,j]=int(lv)
        if run is None:assert lv=='0'
        s[i,j]=float(str(run['summary']['terrain_quality_score']['mean@50']).split()[0]) if run else 0
    assert np.isfinite(s).all() and np.isfinite(l[1:]).all()
    np.testing.assert_allclose(s.mean(1),[doc['scores'][n] for n in names])
    assert abs(s.mean()-doc['benchmark_score'])<1e-8
    print(doc['model_path'],s.mean(),l[1:].mean())
    return s,l
a,la=scores(out.parent)
b,lb=scores(out)
with (out/'results.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['terrain','friction','score31','score43','change','level31','level43'])
    for i,j in np.ndindex(b.shape):
        w.writerow([names[i],(j+2)/10,a[i,j],b[i,j],round(b[i,j]-a[i,j],5),la[i,j] if i else '',lb[i,j] if i else ''])
for i,n in enumerate(names):
    print(n,*np.round([a[i].mean(),b[i].mean(),(b-a)[i].mean(),la[i].mean(),lb[i].mean()],5))
print('friction',a.mean(0),b.mean(0),'improved',int((b>a).sum()),'declined',int((b<a).sum()))
fig,axs=plt.subplots(3,1,figsize=(12,12))
fig.subplots_adjust(left=.14,right=.97,top=.89,bottom=.06,hspace=.39)
fig.text(.06,.95,'RoboGauge    /    Go2 MoE-CTS    /    31k vs 43k',fontsize=21,weight='bold',color='#163848')
fig.text(.06,.914,f'Score   {a.mean():.4f}  to  {b.mean():.4f}        |        Non-flat mean level   {la[1:].mean():.2f}  to  {lb[1:].mean():.2f}        |        63 paired settings',fontsize=13)
for ax,values,title,cmap,lo,hi in zip(axs,[b,b-a,lb[1:]],['43k    /    Terrain quality   (mean@50)','Change in quality   /   43k minus 31k','43k    /    Level search'],['BuGn','RdBu','BuGn'],[0,-.4,0],[1,.4,10]):
    ax.imshow(values,cmap=cmap,vmin=lo,vmax=hi,aspect='auto')
    ax.set_title(title,loc='left',pad=8)
    ax.set_xticks(range(9),[str(i/10) for i in range(2,11)])
    ax.set_yticks(range(len(values)),names[-len(values):])
    ax.tick_params(length=0,pad=6)
    for (i,j),v in np.ndenumerate(values):
        text=f'{v:.3f}' if hi==1 else f'{v:+.3f}' if lo<0 else str(int(v))
        ax.text(j,i,text,ha='center',va='center',color='white' if abs(v)>hi*.62 else '#112d38')
    for sp in ax.spines.values():sp.set_visible(False)
axs[-1].set_xlabel('Friction coefficient')
for ext in ['png','pdf']:fig.savefig(out/('comparison.'+ext),dpi=170)
