"""CPU Sim2Sim diagnostic, using the Lab deployment scene, motor model and policy interface."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
import mujoco as mj

OUT = Path(__file__).resolve().parent
LAB = OUT.parent / "go2_rl_lab"
RUN = LAB / "logs/rsl_rl/rss_lab3_moe/2026-12-12_17-51-41_scratch_4096_s0"
DEP = LAB / "deploy/deploy_mujoco"
sys.path.insert(0, str(DEP))
from utils import mujoco as u

torch.set_num_threads(1)
cfg = u.load_config(DEP/"config.yaml")
ref = DEP / "exported/mixed1.3.2resume_82.5k_0.6929.pt"
commands = dict(forward=(1,0,0), fast=(2,0,0), reverse=(-1,0,0),
                left=(0,0.75,0), right=(0,-0.75,0), turn=(0,0,1.5),
                arc=(1,0,1), stairs=(1,0,0), cross_slope=(1,0,0), cross_stairs=(1,0,0))
terrains = ['stairs', 'cross_slope', 'cross_stairs']
models = {}
for t in ['flat'] + terrains:
    m = mj.MjModel.from_xml_path(str(u.resolve_model_path(cfg,t,None)))
    u.configure_mujoco(m,cfg)
    models[t] = m

def load(step):
    if step in (31000, 41000):
        return torch.jit.load(str(OUT.parent / 'models' / f'go2_{step//1000}k.pt'), map_location='cpu').eval()
    p = torch.jit.load(str(ref),map_location='cpu').eval()
    if step != 'ref':
        ck = torch.load(RUN/f'model_{step}.pt',map_location='cpu',weights_only=True)
        assert ck['iter']==step
        state = ck['model_state_dict']
        keys = set(p.state_dict())-{'obs_history'}
        assert keys == {k for k in state if k.startswith(('student_moe_encoder.', 'actor.'))}
        assert all(torch.isfinite(state[k]).all() for k in state)
        p.load_state_dict({**{k:state[k] for k in keys}, 'obs_history':torch.zeros_like(p.obs_history)},strict=True)
        assert all(torch.equal(p.state_dict()[k],state[k]) for k in keys)
    p.reset()
    return p

def trial(p, case, offset, *, poses=None):
    m = models[case if case in terrains else 'flat']
    d = mj.MjData(m)
    joints = cfg['mujoco_joint_names']
    order = [joints.index(n) for n in cfg['policy_joint_names']]
    qi, vi, ai = [np.asarray(idx)[order] for idx in u.get_joint_indices(m,joints)]
    q0,kp,kd = [np.array(cfg[k],dtype=np.float32) for k in ('default_angles','kps','kds')]
    d.qpos[qi] = q0
    d.qpos[1] += offset
    d.qvel[1] = offset*2
    mj.mj_forward(m,d)
    p.reset()
    cmd = np.array(commands[case],dtype=np.float32)
    target = q0.copy()
    a = np.zeros(12,dtype=np.float32)
    dec = cfg['control_decimation']
    dt = m.opt.timestep*dec
    duration = 12 if case in terrains else 6
    trace = []
    for i in range(round(duration/dt)):
        for _ in range(dec):
            v = d.qvel[vi]
            tau = u.pd_control(target,d.qpos[qi],kp,v,kd)
            d.ctrl[ai] = u.clip_torque_speed(tau,v,cfg['motor'])
            mj.mj_step(m,d)
        if poses is not None:
            poses.append(d.qpos.copy())
        q = d.qpos[3:7]
        obs = np.concatenate((d.qvel[3:6]*cfg['ang_vel_scale'],u.get_gravity_orientation(q),
            cmd*cfg['command_scale'],(d.qpos[qi]-q0)*cfg['dof_pos_scale'],
            d.qvel[vi]*cfg['dof_vel_scale'],a)).astype(np.float32)
        a = p(torch.from_numpy(obs)[None]).numpy()[0].clip(-cfg['action_clip'],cfg['action_clip'])
        target = q0 + a*cfg['action_scale']
        vel = u.quat_rotate_inverse(q,d.qvel[:3])
        tilt = np.degrees(np.arccos(np.clip(1-2*(q[1]**2+q[2]**2),-1,1)))
        trace.append([(i+1)*dt,*vel[:2],d.qvel[5],*d.qpos[:3],tilt])
        if tilt>65:
            break
    z = np.array(trace)
    assert np.isfinite(z).all() and np.isfinite(a).all()
    ok = tilt<=65
    err = z[z[:,0]>1,1:4]-cmd
    means = err.mean(0)+cmd if len(err) else [np.nan]*3
    rmse = np.sqrt(np.mean(err**2,axis=0)) if len(err) else [np.nan]*3
    return [int(ok), int(ok and d.qpos[0]>=9) if case in terrains else '', z[-1,0],
            *means, *rmse, *d.qpos[:3], z[:,-1].max()], z

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', nargs='+', type=int, default=[31000,41000])
    parser.add_argument('--with-ref', action='store_true', help='Also run the separately downloaded author checkpoint.')
    parser.add_argument('--out', type=Path, default=OUT.parent / 'runs' / 'mujoco')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode(), (args.out/'trials.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow('step case offset upright passed seconds vx vy wz rmse_x rmse_y rmse_wz x y z tilt_max'.split())
        traces = {}
        steps = sorted(set(args.steps),reverse=True)
        if args.with_ref:
            steps.append('ref')
        for step in steps:
            policy = load(step)
            for case in commands:
                values = []
                for k in [0,-1,1,-2,2]:
                    row,z = trial(policy,case,k*0.06)
                    w.writerow([step,case,k*0.06,*row])
                    traces[f'{step}_{case}_{k}'] = z
                    values.append(row[1] if case in terrains else row[0])
                f.flush()
                print(step,case,sum(values),flush=True)
            np.savez_compressed(args.out/'traces.npz',**traces)
