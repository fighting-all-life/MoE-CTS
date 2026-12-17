"""Local SDK2 lockstep harness. Run with the project's Python environment."""
import argparse
import json
from pathlib import Path
import secrets
import subprocess
import sys
import sysconfig
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEP = ROOT / 'go2_rl_lab/deploy/deploy_mujoco'
sys.path.insert(0, str(DEP))
from utils import mujoco as u

def build():
    libs = Path(sysconfig.get_paths()['purelib'])
    deps = ROOT.parent / 'go2-sim-deps'
    sdk = deps / 'git-sdk'
    subprocess.run(['git','-C',str(sdk),'rev-parse','HEAD'],check=True)
    dds = sdk / 'thirdparty/lib/x86_64'
    ort = next((libs / 'onnxruntime/capi').glob('libonnxruntime.so.*'))
    mj = libs / 'mujoco'
    build_dir = HERE / 'build'
    build_dir.mkdir(exist_ok=True)
    link = build_dir / 'libonnxruntime.so.1'
    link.unlink(missing_ok=True)
    link.symlink_to(ort)
    includes = [deps, sdk/'include', sdk/'thirdparty/include', sdk/'thirdparty/include/ddscxx',
                HERE.parent/'unitree_cpp_deploy/deploy/thirdparty', mj/'include']
    subprocess.run(['g++','-std=c++17','-O1','-pthread',*[f'-I{i}' for i in includes],
                    str(HERE/'sim.cpp'),str(sdk/'lib/x86_64/libunitree_sdk2.a'),
                    f'-L{dds}', '-lddscxx','-lddsc',str(ort),str(next(mj.glob('libmujoco.so.*'))),
                    f'-Wl,--disable-new-dtags,-rpath,{dds}:{build_dir}:{mj}',
                    '-o',str(build_dir/'go2_sim')], check=True)

def run(args):
    model = ROOT/'models'/args.model
    cfg = yaml.safe_load((model/'params/deploy.yaml').read_text())
    scene = u.load_config(DEP/'config.yaml')
    terms = cfg['observations']
    order = ['base_ang_vel','projected_gravity','velocity_commands','joint_pos_rel','joint_vel_rel','last_action']
    if list(terms)!=order or any(t['history_length']!=10 for t in terms.values()):
        raise ValueError('Expected 6 term-major histories of length 10')
    if cfg['joint_ids_map']!=[3,4,5,0,1,2,9,10,11,6,7,8] or cfg['step_dt']!=0.02:
        raise ValueError('Unexpected Go2 mapping or timing')
    cfg.update(scene=scene,token=secrets.token_hex(8),steps=args.steps,fault=args.fault,
               scales=sum([terms[k]['scale'] for k in order],[]),
               xml=str(u.resolve_model_path(scene,args.terrain,None)),
               model=str(model/'exported/policy.onnx'))
    out = HERE/'results'/args.model/(args.terrain+('_fault' if args.fault else ''))
    out.mkdir(parents=True,exist_ok=True)
    cmd = [str(HERE/'build/go2_sim')]
    print('model:',cfg['model'],'scene:',cfg['xml'],flush=True)
    data = json.dumps(cfg)
    ctrl = subprocess.Popen(cmd+['controller'],cwd=out,stdin=subprocess.PIPE,text=True)
    try:
        ctrl.stdin.write(data)
        ctrl.stdin.close()
        sim = subprocess.run(cmd+['mujoco'],cwd=out,input=data,text=True,timeout=60)
        if sim.returncode != (3 if args.fault else 0) or ctrl.wait(timeout=10)!=0:
            raise RuntimeError('Unexpected simulator or controller exit')
    finally:
        if ctrl.poll() is None:
            ctrl.kill()
            ctrl.wait()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    parser.add_argument('--model',choices=['31K','75K','82.5K','100K'],default='75K')
    parser.add_argument('--terrain',choices=['flat','stairs','cross_slope','cross_stairs'],default='flat')
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--fault',action='store_true')
    args=parser.parse_args()
    if not 20<=args.steps<=5000:
        parser.error('steps must be 20..5000')
    if args.build:
        build()
    run(args)
