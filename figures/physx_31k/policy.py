import sys, csv, json
from pathlib import Path
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(OUT.parent))
import evaluate as e
MODEL=ROOT/'models/go2_31000.onnx'
cases=[(case,k*.06) for case in e.commands for k in (0,-1,1,-2,2)]
columns='case offset upright passed seconds vx vy wz rmse_x rmse_y rmse_wz x y z tilt_max'.split()

def network(checkpoint="31000"):
    from rsl_rl.moe_cts.modules.actor_critic import ActorCriticMoECTS
    from rsl_rl.moe_cts.exporter import OnnxMoeCtsExporter
    from tensordict import TensorDict
    step=31000 if checkpoint=="ref" else int(checkpoint)
    path=ROOT/'models'/f'model_{step}.pt' if step in (31000,41000) else e.RUN/f'model_{step}.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['iter']==step
    state=ck['model_state_dict']
    nc=state['teacher_encoder.0.network.0.weight'].shape[1]
    dims=dict(policy=450,critic=nc,single_obs=45)
    obs=TensorDict({k:torch.zeros(1,v) for k,v in dims.items()},batch_size=[1])
    net=ActorCriticMoECTS(obs,{k:[k] for k in dims},12,actor_hidden_dims=[512,256,128],
            critic_hidden_dims=[512,256,128],student_encoder_hidden_dims=[512,256,256])
    net.load_state_dict(state,strict=True)
    if checkpoint=="ref":
        reference=torch.jit.load(str(e.ref),map_location="cpu").state_dict()
        for key in ("actor","student_moe_encoder"):
            getattr(net,key).load_state_dict({k.removeprefix(key+'.'):v for k,v in reference.items()
                                              if k.startswith(key+'.')},strict=True)
    net.eval()
    return OnnxMoeCtsExporter(net,net.actor_obs_normalizer,net.single_obs_normalizer).eval()

def session():
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    return ort.InferenceSession(str(MODEL),opts,providers=['CPUExecutionProvider'])

class Student:
    def __init__(self,mode,checkpoint="31000"):
        self.mode=mode
        self.net=network(checkpoint) if mode=='torch' else session()
        self.samples=[]
        self.reset()
    def reset(self):
        self.h=torch.zeros(10,45)
        self.count=0
    def __call__(self,x):
        self.h=torch.cat([self.h[1:],x])
        v=torch.cat([t.reshape(-1) for t in self.h.split([3,3,3,12,12,12],dim=1)])[None]
        self.count+=1
        if self.mode=='torch':
            a=self.net(v)
            if self.count%40==1:
                self.samples.append((v.numpy().copy(),a.numpy().copy()))
            return a
        return torch.from_numpy(self.net.run(None,{'obs':v.numpy()})[0])

def save(engine,mode,rows,traces,samples):
    name=f'{engine}_{mode}'
    assert len(rows)==50
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)
    np.savez_compressed(OUT/(name+'.npz'),**traces)
    if samples:
        x,a=zip(*samples)
        np.savez_compressed(OUT/(engine+'_samples.npz'),x=np.vstack(x),a=np.vstack(a))
    print(name,'upright',sum(r[2] for r in rows),'passed',sum(r[3] for r in rows if r[3]!=''))

def export():
    net=network()
    net.export(str(MODEL.parent),MODEL.name)
    ort=session()
    stats={}
    for engine in ['mujoco','physx']:
        data=np.load(OUT/(engine+'_samples.npz'))
        actual=np.vstack([ort.run(None,{'obs':x[None]})[0] for x in data['x']])
        delta=np.abs(actual-data['a'])
        assert np.isfinite(delta).all() and delta.max()<1e-4
        stats[engine]=dict(count=len(actual),max_abs=float(delta.max()),mae=float(delta.mean()))
    print(stats)
    (OUT/'parity.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='export':
        export()
    else:
        with torch.inference_mode():
            p=Student(mode)
            rows,traces=[],{}
            for case,offset in cases:
                row,z=e.trial(p,case,offset)
                rows.append([case,offset,*row])
                traces[f'{case}_{offset}']=z
            save('mujoco',mode,rows,traces,p.samples)
