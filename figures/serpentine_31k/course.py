"""A single snake course inspired by all 10 mixed-task terrain families."""
from pathlib import Path
import sys, math, csv
import xml.etree.ElementTree as ET
import numpy as np
import torch
import mujoco as mj
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from evaluate import DEP,u,cfg
rng=np.random.default_rng(31)
L=16
R=2.5
S=L+math.pi*R
end=2*S+L
sections=[(0,'平地'),(4,'波浪'),(9,'离散障碍'),(S,'上坡'),(S+4,'下坡'),
          (S+8,'上台阶'),(S+12,'下台阶'),(2*S,'粗糙坡'),(2*S+6,'轮胎阵'),(2*S+11,'小方块')]
colors=['347e88','327dbe','b47636','448676','518999','c68138','a46639','7f7f9c','3c5769','428e98']
def rgb(h):
    return np.array([int(h[i:i+2],16)/255 for i in [0,2,4]])
def vec(v):
    return ' '.join(f'{a:.7g}' for a in v)
def route(s):
    if s<L:return s,0,0
    if s<S:
        a=(s-L)/R
        return L+R*math.sin(a),R*(1-math.cos(a)),a
    if s<S+L:return L-(s-S),2*R,math.pi
    if s<2*S:
        a=(s-S-L)/R
        return -R*math.sin(a),3*R-R*math.cos(a),math.pi-a
    return s-2*S,4*R,0
def build():
    tree=ET.parse(DEP/'assets/go2.xml')
    xml=tree.getroot()
    xml.find('compiler').set('meshdir',str(DEP/'assets/go2'))
    xml.find('statistic').set('extent','4')
    vis=ET.SubElement(xml,'visual')
    ET.SubElement(vis,'headlight',diffuse='.5 .5 .5',ambient='.5 .5 .5',specular='.1 .1 .1')
    ET.SubElement(vis,'map',znear='.01',zfar='50')
    ET.SubElement(vis,'global',offwidth='1280',offheight='720')
    asset=xml.find('asset')
    ET.SubElement(asset,'texture',type='skybox',builtin='gradient',rgb1='.18 .33 .42',rgb2='.64 .75 .8',width='256',height='1536')
    ET.SubElement(asset,'texture',name='grid',type='2d',builtin='checker',rgb1='.19 .24 .29',rgb2='.17 .22 .27',width='256',height='256')
    ET.SubElement(asset,'material',name='grid',texture='grid',texuniform='true',texrepeat='1 1',reflectance='0')
    w=xml.find('worldbody')
    ET.SubElement(w,'light',pos='7 6 12',dir='.3 .3 -1',directional='true',diffuse='.55 .55 .55',castshadow='false')
    ET.SubElement(w,'geom',type='plane',size='0 0 .1',pos='0 0 -.095',material='grid')
    def box(x,y,z,dx,dy,dz,c,angle=0,yaw=0,decor=False):
        ET.SubElement(w,'geom',type='box',pos=vec([x,y,z]),size=vec(np.array([dx,dy,dz])/2),
          euler=vec([0,angle,yaw]),rgba=vec([*c,1]),**({'conaffinity':'0','contype':'0'} if decor else {}))
    for r in range(3):
        x=8
        box(x,r*5,-.052,18,2.6,.10,rgb('476176'))
    for x,y in [(16,2.5),(0,7.5)]:
        box(x+(1.5 if x else -1.5),y,-.053,5,7.6,.1,rgb('42596f'))
    for i in range(0,604):
        s=i*.1
        if s>end:break
        x,y,a=route(s)
        if i%3==0:
            for sign in (-1,1):
                box(x-sign*1.22*np.sin(a),y+sign*1.22*np.cos(a),.002,.20,.045,.008,
                    rgb('e8d994'),yaw=a,decor=True)
    def patch(index,x0,x1,y):
        box((x0+x1)/2,y,-.025,x1-x0,2.35,.05,rgb(colors[index]))
    patch(0,-.7,4,0)
    patch(2,9,16,0)
    patch(8,6,11,10)
    patch(9,11,16.7,10)
    def field(index,x,y,length,h):
        H=h.max()
        name='hf'+str(index)
        ET.SubElement(asset,'hfield',name=name,nrow=str(len(h)),ncol=str(h.shape[1]),
            size=vec([length/2,1.175,H,.05]),elevation=vec(h.ravel()))
        ET.SubElement(w,'geom',type='hfield',hfield=name,pos=vec([x,y,0]),rgba=vec([*rgb(colors[index]),1]))
    Y,X=np.mgrid[0:1:25j,0:1:51j]
    field(1,6.5,0,5,np.sin(X*math.pi*5)**2*(.13+.025*np.cos(Y*math.pi*3)+rng.uniform(-.012,.012,X.shape)))
    for i in range(5):
        for j in [-1,1]:
            h=rng.uniform(.06,.105)
            box(9.85+i*1.28,j*.56+rng.uniform(-.1,.1),h/2,1.03,1.1,h,rgb(colors[2])*(.85+.12*(i%2)))
    for k in range(2):
        theta=math.atan(.25)
        box(14-4*k,5,.5-.05/math.cos(theta),4/math.cos(theta),2.35,.1,
            rgb(colors[3+k]),theta*(1-2*k))
    for k in range(10):
        for v in [0,1]:
            h=(k+1)*.14
            box(7.45-k*.3 if v==0 else .55+k*.3,5,h/2,.30,2.35,h,
                rgb(colors[5+v])*(.85+.15*(k%2)))
    box(4,5,.7,1.2,2.35,1.4,rgb('db9b52'))
    Y,X=np.mgrid[0:1:25j,0:1:61j]
    field(7,3,10,6,np.maximum(0,.63*(1-np.abs(2*X-1))+rng.uniform(-.035,.035,X.shape)))
    for i in range(8):
        for j in range(4):
            h=rng.uniform(.045,.065)
            for a in np.arange(12)*math.pi/6:
                box(6.4+i*.6+.208*np.cos(a),9.1+j*.6+.208*np.sin(a),h/2,
                    .176,.113,h,rgb('253342') if i%2 else rgb('2c3843'),yaw=a)
    for i in range(44):
        for j in range(22):
            h=rng.uniform(.003,.082)
            box(11.15+i*.1,8.95+j*.1,h/2,.1,.1,h,rgb(colors[9])*(.62+5*h))
    tree.write(out/'course.xml',encoding='unicode')
    return model()

def model():
    m=mj.MjModel.from_xml_path(str(out/'course.xml'))
    u.configure_mujoco(m,cfg)
    return m

def drive(m):
    p=torch.jit.load(str(out.parent/'RoboGauge/go2_31k.pt'),map_location='cpu').eval()
    p.reset()
    d=mj.MjData(m)
    assert cfg['mujoco_joint_names']==cfg['policy_joint_names']
    qi,vi,ai=u.get_joint_indices(m,cfg['mujoco_joint_names'])
    q0,kp,kd=[np.array(cfg[k],np.float32) for k in ('default_angles','kps','kds')]
    d.qpos[qi]=q0
    mj.mj_forward(m,d)
    samples=np.arange(0,end+.01,.01)
    points=np.array([route(s) for s in samples])
    target=q0.copy()
    action=np.zeros(12,np.float32)
    poses=[]; metrics=[]
    idx=0
    for i in range(5000):
        for _ in range(4):
            v=d.qvel[vi]
            tau=u.pd_control(target,d.qpos[qi],kp,v,kd)
            d.ctrl[ai]=u.clip_torque_speed(tau,v,cfg['motor'])
            mj.mj_step(m,d)
        poses.append(d.qpos.copy())
        x,y,z=d.qpos[:3]
        qw,qx,qy,qz=q=d.qpos[3:7]
        yaw=math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
        tilt=math.degrees(math.acos(np.clip(1-2*(qx*qx+qy*qy),-1,1)))
        low=max(idx-30,0)
        idx=low+np.argmin(np.sum((points[low:idx+80,:2]-[x,y])**2,axis=1))
        s=samples[idx]
        xx,yy,a=points[idx]
        err=math.sin(a)*(x-xx)-math.cos(a)*(y-yy)
        turn=any(b<s<b+R*math.pi for b in (L,S+L))
        speed=.90 if turn or S+8<s<S+16 else 1.1
        angle=route(s+.38)[2]-yaw
        rot=math.atan2(math.sin(angle),math.cos(angle))
        cmd=np.array([speed,np.clip(err*.8,-.45,.45),np.clip(2.6*rot+.45*err,-1.6,1.6)],np.float32)
        metrics.append([d.time,s,x,y,z,yaw,tilt,*cmd,u.quat_rotate_inverse(q,d.qvel[:3])[0]])
        obs=np.concatenate((d.qvel[3:6]*cfg['ang_vel_scale'],u.get_gravity_orientation(q),
            cmd*cfg['command_scale'],(d.qpos[qi]-q0)*cfg['dof_pos_scale'],d.qvel[vi]*cfg['dof_vel_scale'],action)).astype(np.float32)
        action=p(torch.from_numpy(obs)[None]).numpy()[0].clip(-cfg['action_clip'],cfg['action_clip'])
        target=q0+action*cfg['action_scale']
        if i%250==0:print(i,round(s,2),np.round(d.qpos[:3],2),round(tilt,1))
        if s>end-.1 or tilt>65:break
    np.savez(out/'rollout.npz',poses=poses,metrics=metrics)
    np.savetxt(out/'trace.csv',metrics,delimiter=',',fmt='%.5f',comments='',header='time,s,x,y,z,yaw,tilt_deg,cmd_x,cmd_y,cmd_yaw,body_vx')
    print('finish',metrics[-1],np.max(np.array(metrics)[:,6]))
if __name__=='__main__':
    with torch.inference_mode():drive(build())
