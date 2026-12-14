import csv
import numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
names=['mujoco_torch','physx_torch','mujoco_onnx','physx_onnx']
labels=['MuJoCo\nPyTorch','PhysX\nPyTorch','MuJoCo\nONNX','PhysX\nONNX']
rows=[]
scenes=['stairs','cross_slope','cross_stairs']
for name in names:
    with (out/f'{name}.csv').open() as f: r=list(csv.DictReader(f))
    assert len({(a['case'],a['offset']) for a in r})==50
    flat=[a for a in r if not a['passed']]
    terr=[a for a in r if a['passed']]
    assert len(flat)==35 and len(terr)==15 and all(int(a['upright']) for a in flat)
    xy,yaw=np.sqrt(np.mean([[float(a['rmse_x'])**2+float(a['rmse_y'])**2,float(a['rmse_wz'])**2] for a in flat],0))
    p=[sum(int(a['passed']) for a in terr if a['case']==c) for c in scenes]
    u=sum(int(a['upright']) for a in terr)
    rows.append([name,xy,yaw,*p,sum(p),u-sum(p),15-u])
with (out/'comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['runtime','xy_rmse','yaw_rmse',*scenes,'passed','short','fell'])
    w.writerows(rows)
m=np.array([x[1:] for x in rows])
print(m)
colors=['#108578','#3266AC','#108578','#3266AC']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c9d8de','text.color':'#163746','xtick.color':'#375668','ytick.color':'#375668','axes.axisbelow':True,'font.size':11})
fig,axs=plt.subplots(2,2,figsize=(13,8))
fig.subplots_adjust(top=.83,bottom=.13,hspace=.55,wspace=.25)
fig.text(.08,.93,'Go2   /   31k student     |     Zero-shot transfer',fontsize=21,weight='bold')
fig.text(.08,.876,'200 rollouts    /    4 configurations    /    5 paired initial states per command and terrain',color='#375668')
for j,a in enumerate(axs[0]):
    a.grid(axis='y',color='#e6ecef')
    a.bar_label(a.bar(labels,m[:,j],color=colors,width=.62),fmt='%.4f',padding=3)
    a.set_ylim(0,m[:,j].max()*1.26)
    a.set_title(['Planar velocity RMSE   (m/s)','Yaw rate RMSE   (rad/s)'][j],loc='left')
a=axs[1,0]
a.set_title('Terrain passes   /   5 per cell',loc='left')
a.imshow(m[:,2:5].T,aspect='auto',cmap='BuGn',vmin=0,vmax=6)
a.set_xticks(range(4),labels)
a.set_yticks(range(3),['Stairs','Slope','High steps'])
for (i,j),v in np.ndenumerate(m[:,2:5].T):
    a.text(j,i,f'{v:.0f}/5',color='white' if v>=4 else '#163746',ha='center',va='center',weight='bold')
a=axs[1,1]
a.set_title('Terrain outcomes   /   15 per configuration',loc='left')
base=np.zeros(4)
for v,c,n in zip(m[:,5:].T,['#108578','#3266AC','#c54632'],['Pass','Short','Fall']):
    bars=a.bar(labels,v,bottom=base,color=c,label=n,width=.6)
    a.bar_label(bars,labels=[str(int(t)) if t else '' for t in v],label_type='center',color='white')
    base+=v
a.set_ylim(0,19)
a.legend(ncol=3,loc='upper center',frameon=False)
fig.text(.08,.028,'Pass: x >= 9 m after 12 s without tilt > 65 degrees.   Short: upright but below target.   Not a RoboGauge score.',color='#375668')
fig.savefig(out/'comparison.png',dpi=180)
fig.savefig(out/'comparison.pdf')
