"""Export and validate the four Go2 student policies on CPU."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import yaml

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path[:0] = [str(ROOT/'figures/physx_31k'), str(ROOT/'go2_rl_lab/source/rsl_rl')]
import policy as p

FIRST = p.e.RUN
RESUME = FIRST.parent/'2026-12-15_16-04-14_resume_43k_gpu3'
STEPS = {'31K':31000, '75K':75000, '82.5K':82500, '100K':99999}


def parameters():
    cfg = p.e.cfg
    scales = dict(base_ang_vel=[cfg['ang_vel_scale']]*3, projected_gravity=[1.0]*3,
                  velocity_commands=list(map(float,cfg['command_scale'])),
                  joint_pos_rel=[cfg['dof_pos_scale']]*12,
                  joint_vel_rel=[cfg['dof_vel_scale']]*12, last_action=[1.0]*12)
    observations = {}
    for name, scale in scales.items():
        params = {'command_name':'base_velocity'} if name=='velocity_commands' else {}
        observations[name] = dict(params=params, clip=[-100.,100.], scale=scale, history_length=10)
    ranges = {k:[-float(v),float(v)] for k,v in zip(
        ['lin_vel_x','lin_vel_y','ang_vel_z'],cfg['max_velocity_command'])}
    default = list(map(float,cfg['default_angles']))
    lim = float(cfg['action_clip'])
    action = dict(clip=[[-lim,lim] for _ in default], joint_names=['.*'],
                  scale=[float(cfg['action_scale'])]*12, offset=default.copy(), joint_ids=None)
    return dict(joint_ids_map=[3,4,5,0,1,2,9,10,11,6,7,8],
                step_dt=float(cfg['simulation_dt']*cfg['control_decimation']),
                stiffness=list(map(float,cfg['kps'])), damping=list(map(float,cfg['kds'])),
                default_joint_pos=default, commands=dict(base_velocity=dict(ranges=dict(ranges,heading=None))),
                actions=dict(JointPositionAction=action), observations=observations)


def package(name, step):
    p.e.RUN = FIRST if step==31000 else RESUME
    folder = OUT/name
    source = p.e.RUN/f'model_{step}.pt'
    p.MODEL = folder/'exported/policy.onnx'
    config = folder/'params/deploy.yaml'
    for path in (config,p.MODEL):
        path.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,folder/source.name)
    config.write_text(yaml.safe_dump(parameters(),sort_keys=False))
    net = p.network(str(step))
    net.export(str(p.MODEL.parent),p.MODEL.name)
    ort = p.session()
    assert ort.get_inputs()[0].shape == [1,450] and ort.get_outputs()[0].shape == [1,12]
    stats = {}
    with torch.inference_mode():
        for case in ('mujoco','physx'):
            x = np.load(p.OUT/f'{case}_samples.npz')['x']
            errors = []
            for row in x:
                y = net(torch.from_numpy(row[None])).numpy()
                pred = ort.run(['actions'],{'obs':row[None]})[0]
                errors.append(np.abs(y-pred))
            delta = np.array(errors)
            assert np.isfinite(delta).all() and delta.max()<1e-4
            stats[case]=dict(count=len(x),max_abs=float(delta.max()),mae=float(delta.mean()))
    (folder/'parity.json').write_text(json.dumps(stats,indent=2))
    with (folder/'SHA256SUMS').open('w') as f:
        for path in (folder/source.name,config,p.MODEL):
            print(hashlib.sha256(path.read_bytes()).hexdigest(), ' '+str(path.relative_to(folder)),file=f)
    print(name,stats,flush=True)


def simulate(name,step):
    folder = OUT/name
    p.e.RUN = FIRST if step==31000 else RESUME
    p.MODEL = folder/'exported/policy.onnx'
    with torch.inference_mode(), (folder/'mujoco.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['mode',*p.columns])
        for mode in ('torch','onnx'):
            student = p.Student(mode,str(step))
            rows = []
            for case,offset in p.cases:
                row,_ = p.e.trial(student,case,offset)
                w.writerow([mode,case,offset,*row])
                rows.append(row)
            print(name,mode,sum(r[0] for r in rows[:35]),sum(r[1] for r in rows[35:]),flush=True)


if __name__=='__main__':
    for name,step in STEPS.items():
        package(name,step)
    for name,step in STEPS.items():
        simulate(name,step)
