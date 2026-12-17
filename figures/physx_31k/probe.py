import sys,argparse
sys.path.insert(0,"go2_rl_lab/scripts/rsl_rl")
from isaaclab.app import add_launcher_args
import runtime_args
parser=argparse.ArgumentParser()
parser.add_argument("--physics",default="isaacsim_physx")
parser.add_argument("--video",action="store_true")
add_launcher_args(parser)
args=parser.parse_args(["--viz","none","--device","cpu"])
runtime_args.bootstrap_runtime(args)
import omni.physx,omni.physics.tensors as tensors
from pxr import Usd, UsdPhysics, PhysxSchema, UsdGeom,Gf,UsdUtils
print("KIT READY")
s=Usd.Stage.Open("go2_rl_lab/source/go2_rl_lab/go2_rl_lab/assets/usd/go2.usd")
print(s.GetDefaultPrim(),[str(p.GetPath()) for p in s.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)])
print([str(p.GetPath()) for p in s.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)])
for p in s.Traverse():
 if p.IsA(UsdPhysics.RevoluteJoint):
  print(p.GetPath(),[(a.GetName(),a.Get()) for a in p.GetAttributes() if a.HasAuthoredValueOpinion()])
  break
