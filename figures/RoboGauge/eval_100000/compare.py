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
labels=['31K','75K','82.5K','100K']
folders=[out.parent,out.parent/'eval_75000',out.parent/'eval_82500',out]
s,l=map(np.stack,zip(*(scores(folder) for folder in folders)))
with (out/'results.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['step','terrain','friction','score','level'])
    for k,i,j in np.ndindex(s.shape):
        w.writerow([labels[k],names[i],(j+2)/10,s[k,i,j],int(l[k,i,j]) if i else ''])
print(s.mean(2))
fig,axs=plt.subplots(2,2,figsize=(14,9),layout='constrained')
fig.suptitle('Go2 MoE-CTS    /    RoboGauge    /    Terrain quality by friction',size=18)
for k,ax in enumerate(axs.flat):
    ax.imshow(s[k],cmap='BuGn',vmin=0,vmax=1,aspect='auto')
    ax.set_title(f'{labels[k]}    |    Score {s[k].mean():.4f}    |    Mean level {l[k,1:].mean():.2f}',loc='left',pad=12)
    ax.set_xticks(range(9),[str(i/10) for i in range(2,11)])
    ax.set_yticks(range(7),names)
    ax.tick_params(length=0,pad=6)
    for (i,j),v in np.ndenumerate(s[k]):
        ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.62 else '#112d38')
    for sp in ax.spines.values():sp.set_visible(False)
for ext in ['png','pdf']:fig.savefig(out/('comparison.'+ext),dpi=170)
