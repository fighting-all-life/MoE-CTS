"""Go2: graduated 15-riser flight, landing and mirrored return flight."""
from pathlib import Path
import sys, math, csv
import xml.etree.ElementTree as ET
import numpy as np
import torch
import mujoco as mj
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from evaluate import DEP,u,cfg
rise=np.linspace(.15,.18,15)
depth=np.linspace(.30,.28,15)
start=1.6
edges=start+np.r_[0,np.cumsum(depth)]
top=rise.sum()
mirror=2*edges[-1]+1.8
end=mirror-start+1.6
def route(s):
    return s,0.,0.
def rgb(h):
    return np.array([int(h[i:i+2],16)/255 for i in [0,2,4]])
def vec(v):
    return ' '.join(f'{a:.7g}' for a in v)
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
    box(mirror/2,0,-.1,mirror+6,3,.20,rgb('45647c'))
    box(mirror/2,0,top/2,1.8,2.1,top,rgb('35877e'))
    for k,h in enumerate(np.cumsum(rise)):
        mid=edges[k]+depth[k]/2
        for pos,sign in [(mid,-1),(mirror-mid,1)]:
            box(pos,0,h/2,depth[k],2.1,h,rgb('ba713d') if k%2 else rgb('d89251'))
            box(pos+sign*(depth[k]/2-.014),0,h+.0008,.028,2.1,.001,rgb('ffdf89'),decor=True)
    np.savetxt(out/'steps.csv',np.c_[np.arange(1,16),rise*100,depth*100,np.cumsum(rise)],header='step,rise_cm,depth_cm,cumulative_height_m',comments='',delimiter=',',fmt='%.5f')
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
        speed=.95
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

