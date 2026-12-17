"""Regenerate a training snapshot and MuJoCo performance figures."""
from pathlib import Path
import argparse
from datetime import datetime, timedelta, timezone
import csv
import os
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

out = Path(__file__).resolve().parent
run = out.parent/'go2_rl_lab/logs/rsl_rl/rss_lab3_moe/2026-12-12_17-51-41_scratch_4096_s0'
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=out)
parser.add_argument('--resume-dir',type=Path)
args = parser.parse_args()
out = args.out
with (out/'trials.csv').open() as f:
    checkpoints=sorted({int(r['step']) for r in csv.DictReader(f) if r['step']!='ref'})
steps=[str(i) for i in checkpoints]+['ref']
names=[f'{i/1000:g}k' for i in checkpoints]+['作者 82.5k']
log = EventAccumulator(str(run),size_guidance={'scalars':0}).Reload()
events = {k:log.Scalars(k) for k in log.Tags()['scalars'] if not k.endswith('/time')}
if args.resume_dir:
    continued = EventAccumulator(str(args.resume_dir),size_guidance={'scalars':0}).Reload()
    for key, history in events.items():
        new = continued.Scalars(key)
        events[key] = [e for e in history if e.step < new[0].step] + new
ev = events['Train/mean_reward']
step = np.array([e.step for e in ev])
for key, values in events.items():
    assert np.array_equal(step,[v.step for v in values]), key
vals = {k:np.array([e.value for e in events[k]]) for k in events}
assert np.all(np.diff(step)==10)
assert all(np.isfinite(v).all() for v in vals.values())
dt = datetime.fromtimestamp(ev[-1].wall_time,timezone(timedelta(hours=8)))
speed = (ev[-1].wall_time-ev[-51].wall_time)/500
print('step, time, sec/iter, ETA:',step[-1],dt,speed,dt+timedelta(seconds=float((100000-step[-1])*speed)))
with (out/'scalars.csv').open('w') as f:
    w = csv.writer(f)
    w.writerow(['step','unix_time',*vals])
    w.writerows(zip(step,[e.wall_time for e in ev],*vals.values()))

font = Path(os.getenv('CJK_FONT','/tmp/rss_zxm_fonts/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'))
fm.fontManager.addfont(font)
navy,teal,blue,coral,purple,muted = '#172F39','#008273','#2466BE','#D05032','#7B51A3','#506B78'
mpl.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':11,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#D2DDE1',
    'axes.unicode_minus':False,'axes.titlepad':11,'axes.titlesize':14,'axes.titlelocation':'left',
    'axes.axisbelow':True,'text.color':navy,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
    'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'legend.fontsize':10,
    'grid.color':'#DEE7EB','pdf.fonttype':42,'axes.formatter.use_mathtext':False})
pdf = PdfPages(out/'Go2_report.pdf')
def page(n,title,desc,shape=(2,2)):
    fig,ax=plt.subplots(*shape,figsize=(14,8.5),squeeze=False)
    fig.subplots_adjust(left=.077,right=.963,top=.79,bottom=.12,hspace=.52,wspace=.23)
    fig.text(.055,.947,'GO2    /    MOE-CTS      +      ISAAC LAB 3.0',color=teal,fontsize=11)
    fig.text(.955,.947,f'RSS   /   {dt:%Y.%m.%d}         {n:02d}    /    06',ha='right',color=muted)
    fig.text(.055,.89,title,fontsize=24)
    fig.text(.055,.844,desc,color=muted,fontsize=12)
    for a in ax.flat:
        a.grid(axis='y',lw=.7)
    return fig,ax.flatten()
def save(fig,name,note):
    fig.text(.055,.031,note,fontsize=10,color=muted)
    fig.savefig(out/(name+'.png'),dpi=180)
    pdf.savefig(fig)
    plt.close(fig)
x=step/1000
def curves(a,title,series,scale=1,logy=False):
    a.set_title(title)
    for k,label,color in series:
        v=vals[k]*scale
        avg=np.convolve(v,np.ones(20)/20,'valid')
        a.plot(x,v,color=color,alpha=.18,lw=.7)
        a.plot(x[19:],avg,color=color,lw=1.9,label=label)
        print(k,'prior/latest',round(v[-100:-50].mean(),6),round(v[-50:].mean(),6))
    a.set_xlim(0,x[-1])
    if logy: a.set_yscale('log')
    a.set_xlabel('训练轮数（千轮）')
    a.legend(ncol=len(series),loc='best',borderaxespad=.25,handlelength=1.5,columnspacing=.9)
def pair(tag):
    return [('Train/mean_teacher_'+tag,'教师',blue),('Train/mean_student_'+tag,'学生',teal)]
note=f'浅色为每 10 轮记录的原始值，实线为最近 200 轮的滑动平均。竖虚线标记独立评测使用的 {checkpoints[-1]:,} 轮检查点。'
snap=f'{dt:%m 月 %d 日 %H:%M}   /   第 {step[-1]:,} 轮   /   目标 100,000 轮   /   4,096 个并行环境   /   seed 0'
fig,A=page(1,'训练收敛曲线   |   教师与学生',snap)
curves(A[0],'平均回报',pair('reward'))
curves(A[1],'回合长度（控制步）',pair('episode_length'))
curves(A[2],'混合地形课程难度',[('Terrain_Levels/mean_level','平均等级',purple)])
curves(A[3],'回合结束原因（%）',[('Episode_Termination/'+k,l,c) for k,l,c in
        [('time_out','达到时限',teal),('illegal_contact','非法接触',coral),('bad_orientation','姿态异常',purple)]],100)
for a in A:a.axvline(checkpoints[-1]/1000,color=muted,lw=.9,ls='--')
save(fig,'01_convergence',note+'  课程难度不是 RoboGauge Level。')

fig,A=page(2,'优化诊断   |   蒸馏、价值估计与采样速度',snap)
curves(A[0],'学生隐变量均方误差（对数轴）',[('Loss/mean_latent_loss','蒸馏损失',teal)],logy=True)
curves(A[1],'专家负载均衡损失（对数轴）',[('Loss/mean_load_balance_loss','门控分布偏差',purple)],logy=True)
curves(A[2],'PPO 价值损失',[('Loss/value','价值损失',blue)])
curves(A[3],'每轮耗时（秒）',[('Perf/collection_time','采集',blue),('Perf/learning_time','学习',teal)])
A[3].set_ylim(0,6)
save(fig,'02_optimization','耗时图只显示 0 到 6 秒以便比较常态速度。低负载均衡损失不意味着所有专家都已学到有效的独立技能。')

terr=['stairs','cross_slope','cross_stairs']
tn=['普通阶梯','陡坡','高台阶']
flat=['forward','fast','reverse','left','right','turn','arc']
labels=['前进','快跑','后退','左移','右移','转向','弧线']
data=np.genfromtxt(out/'trials.csv',delimiter=',',names=True,
                   dtype=['U8','U18',float,int,int]+[float]*11,encoding='utf8')
def rows(s,c):
    group=data[(data['step']==s)&np.isin(data['case'],c)]
    assert len(group)==(5 if isinstance(c,str) else 5*len(c))
    return group
def rmse(d):
    return np.sqrt(np.mean(d['rmse_x']**2+d['rmse_y']**2)),np.sqrt(np.mean(d['rmse_wz']**2))
assert all(rows(s,flat)['upright'].all() for s in steps)
with (out/'comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['step','flat_xy_rmse','flat_yaw_rmse','upright_flat',*terr,'upright_terrain'])
    for s in steps:
        d=rows(s,flat)
        row=[s,*rmse(d),sum(d['upright']),*[sum(rows(s,c)['passed'].astype(int)) for c in terr],sum(rows(s,terr)['upright'])]
        print(row)
        w.writerow(row)
for c in flat:
    print(c,[np.round([rows(s,c)[k].mean() for k in ('vx','vy','wz')],3) for s in steps[-2:]])
fig,A=page(3,'平地跟踪   |   不同训练阶段的误差','7 组速度指令，每组 5 个配对初始条件，每次 6 秒。剔除第 1 秒起步段，误差越低越好。')
for idx,unit in enumerate(['平面速度 RMSE（m/s）','偏航角速度 RMSE（rad/s）']):
    a=A[idx]
    a.set_title('整体  /  '+unit)
    v=[rmse(rows(s,flat))[idx] for s in steps]
    bars=a.bar(names,v,color=['#A5BCBF']*(len(steps)-2)+[teal,blue],width=.62)
    a.bar_label(bars,fmt='%.3f',padding=3)
    a.set_ylim(0,max(v)*1.25)
    a=A[idx+2]
    a.set_title('分指令  /  '+unit)
    for s,name,dx,color in zip(steps[-2:],names[-2:],[-.19,.19],[teal,blue]):
        a.bar(np.arange(7)+dx,[rmse(rows(s,c))[idx] for c in flat],.35,label=name,color=color)
    a.set_xticks(range(7),labels)
    a.set_ylim(0,a.get_ylim()[1]*1.28)
    a.legend(ncol=2,loc='upper right')
save(fig,'03_tracking','平面误差按机身坐标系的前后、左右速度误差平方和取均方根；偏航误差含步态引起的瞬时波动。作者模型是独立对照，并非本次训练的未来检查点。')

traces=np.load(out/'traces.npz')
fig,A=page(4,'复杂地形   |   达标次数与前进距离','正向 1 m/s，限时 12 秒。达标要求结束时 x 至少为 9 m，且全程机身倾角未超过 65 度。每格共 5 次试验。')
a=A[0]
grid=np.array([[sum(rows(s,c)['passed'].astype(int)) for s in steps] for c in terr])
a.set_title('达标次数  /  5 次')
a.grid(False)
a.imshow(grid,cmap=LinearSegmentedColormap.from_list('pass',['#F1F4F4','#9BD8CA',teal]),vmin=0,vmax=5,aspect='auto')
a.set_xticks(range(len(names)),names)
a.set_yticks(range(3),tn)
for (i,j),v in np.ndenumerate(grid):
    a.text(j,i,f'{v} / 5',ha='center',va='center',color='white' if v>=4 else navy,fontsize=13)
for a,c,l in zip(A[1:],terr,tn):
    a.set_title(l+'   /   前进距离（m）')
    for s,name,color in zip(steps[-2:],names[-2:],[teal,blue]):
        for k in range(-2,3):
            z=traces[f'{s}_{c}_{k}']
            a.plot(z[:,0],z[:,4],color=color,alpha=.77,lw=1.2,label=name if k==0 else None)
            if z[-1,-1]>65:a.scatter(z[-1,0],z[-1,4],marker='x',s=48,color=coral,zorder=6)
    a.axhline(9,color=muted,linestyle='--',lw=1)
    a.set(xlim=(0,12.1),ylim=(0,12),xlabel='仿真时间（秒）')
    a.legend(ncol=2,loc='upper left')
save(fig,'04_terrain','每条轨迹对应一个初始条件；红叉表示倾倒，虚线为 9 m 目标。仅考察正向进度，不代表完成整条赛道，也不是官方 RoboGauge 测试。')

fig,A=page(5,'速度响应   |   从起步到稳态','展示无初始扰动的单次试验。曲线为 0.2 秒滑动均值，虚线为速度指令。')
for a,(c,channel,target,title) in zip(A,[('forward',1,1,'前进  /  m/s'),('fast',1,2,'快跑  /  m/s'),('left',2,.75,'左移  /  m/s'),('turn',3,1.5,'原地转向  /  rad/s')]):
    a.set_title(title)
    for s,name,color in zip(steps[-2:],names[-2:],[teal,blue]):
        z=traces[f'{s}_{c}_0']
        a.plot(z[9:,0],np.convolve(z[:,channel],np.ones(10)/10,'valid'),lw=1.6,color=color,label=name)
    a.axhline(target,ls='--',color=coral)
    a.set(xlim=(0,6),xlabel='仿真时间（秒）')
    a.set_ylim(min(0,a.get_ylim()[0]),a.get_ylim()[1]*1.25)
    a.legend(ncol=2,loc='upper right')
save(fig,'05_response','MuJoCo 物理步长 5 ms，控制频率 50 Hz。每次试验重置机器人与策略的观测历史。响应曲线只展示单次过程，汇总指标见第 3 页。')
fig,A=page(6,'地形试验   |   终点距离和失效原因','各场景 5 次配对初态。绿色为达标，蓝色为直立但未达标，红叉为倾倒时的位置。')
for a,c,l in zip(A,terr,tn):
    a.set_title(l+'  /  终点位置 x（m）')
    for j,s in enumerate(steps):
        for dx,row in zip(np.linspace(-.19,.19,5),rows(s,c)):
            color=coral if not row['upright'] else (teal if row['passed'] else blue)
            a.scatter(j+dx,row['x'],color=color,marker='o' if row['upright'] else 'x',s=32)
    a.axhline(9,ls='--',lw=1,color=muted)
    a.set_xticks(range(len(names)),names)
    endpoints = data['x'][np.isin(data['case'],terr)]
    a.set_ylim(min(4,endpoints.min()-.5),max(11.5,endpoints.max()+.5))
a=A[3]
a.set_title('复杂地形合计  /  15 次')
passed=grid.sum(axis=0)
upright=np.array([rows(s,terr)['upright'].sum() for s in steps])
bottom=np.zeros(len(names))
for count,label,col in [(passed,'达标',teal),(upright-passed,'距离不足',blue),(15-upright,'倾倒',coral)]:
    bars=a.bar(names,count,bottom=bottom,color=col,width=.6,label=label)
    a.bar_label(bars,labels=[str(i) if i else '' for i in count],label_type='center',color='white')
    bottom+=count
a.set_ylim(0,18.5)
a.legend(ncol=3,loc='upper center')
save(fig,'06_endpoints','水平虚线为 9 m 阈值。每组散点横向略作错开以防重叠。这里的达标次数受时间和距离门槛影响，不能直接理解为无跌倒次数。')
pdf.close()
