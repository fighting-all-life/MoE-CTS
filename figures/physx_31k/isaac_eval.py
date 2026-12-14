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
from pxr import UsdShade
from policy import e, Student, save, cases, ROOT, np, torch
import os
mode=os.environ.get("POLICY","torch")
checkpoint=os.environ.get("CHECKPOINT","31000")
assert mode in ("torch","onnx") and (mode=="torch" or checkpoint=="31000")
out_name="physx" if checkpoint=="31000" else f"physx_{checkpoint}"
cfg=e.cfg
stage=Usd.Stage.CreateInMemory()
UsdGeom.SetStageMetersPerUnit(stage,1.)
UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
scene=UsdPhysics.Scene.Define(stage,"/physics")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
scene.CreateGravityMagnitudeAttr(9.81)
ps=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
ps.CreateEnableGPUDynamicsAttr(False)
ps.CreateBroadphaseTypeAttr("SAP")
ps.CreateSolverTypeAttr("TGS")
ps.CreateTimeStepsPerSecondAttr(200)
mat=UsdShade.Material.Define(stage,"/material")
pm=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr(1.)
pm.CreateDynamicFrictionAttr(1.)
pm.CreateRestitutionAttr(0.)

def bind(prim):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,UsdShade.Tokens.strongerThanDescendants,"physics")
    api=PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(0.005)
    api.CreateRestOffsetAttr(0.)

def box(path,pos,half,quat):
    cube=UsdGeom.Cube.Define(stage,path)
    cube.CreateSizeAttr(2.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    cube.AddOrientOp().Set(Gf.Quatf(*map(float,quat)))
    cube.AddScaleOp().Set(Gf.Vec3f(*map(float,half)))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    bind(cube.GetPrim())

box('/ground',(0,0,-.1),(130,130,.1),(1,0,0,0))
origins=[]
pitch=30.
removed=0
for i,(c,offset) in enumerate(cases):
    origin=np.array([pitch*(i%7-3),pitch*(i//7-3),0.])
    origins.append(origin)
    if c in e.terrains:
        m=e.models[c]
        for j in range(m.ngeom):
            if m.geom_bodyid[j]!=0 or not (m.geom_contype[j] or m.geom_conaffinity[j]): continue
            if m.geom_type[j]==e.mj.mjtGeom.mjGEOM_PLANE: continue
            assert m.geom_type[j]==e.mj.mjtGeom.mjGEOM_BOX
            # stairs.xml extends 68 m: never let its later flights enter adjacent trials.
            rotation=np.empty(9)
            e.mj.mju_quat2Mat(rotation,m.geom_quat[j])
            radius=np.abs(rotation.reshape(3,3))@m.geom_size[j]
            if c=='stairs' and m.geom_pos[j,0]-radius[0]>=14.:
                removed+=1
                continue
            assert np.all(np.abs(m.geom_pos[j,:2])+radius[:2]<pitch/2), (c,j)
            box(f'/t{i}_{j}',m.geom_pos[j]+origin,m.geom_size[j],m.geom_quat[j])
    robot=UsdGeom.Xform.Define(stage,f'/R{i:02d}')
    robot.GetPrim().GetReferences().AddReference(str(ROOT/'go2_rl_lab/source/go2_rl_lab/go2_rl_lab/assets/usd/go2.usd'))
    robot.ClearXformOpOrder()
    robot.AddTranslateOp(opSuffix="place").Set(Gf.Vec3d(*map(float,origin+[0,offset,.445])))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            bind(prim)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(.01)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rb=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateLinearDampingAttr(0.)
            rb.CreateAngularDampingAttr(0.)
            rb.CreateSolverPositionIterationCountAttr(8)
            rb.CreateSolverVelocityIterationCountAttr(2)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            ar=PhysxSchema.PhysxArticulationAPI.Apply(prim)
            ar.CreateEnabledSelfCollisionsAttr(False)
            ar.CreateSolverPositionIterationCountAttr(8)
            ar.CreateSolverVelocityIterationCountAttr(2)

print("Excluded stair boxes",removed)
cache=UsdUtils.StageCache.Get()
sid=cache.Insert(stage).ToLongInt()
sim=omni.physx.get_physx_simulation_interface()
sim.attach_stage(sid)
sim.simulate(.005,0.)
sim.fetch_results()
view=tensors.create_simulation_view('numpy',stage_id=sid)
art=view.create_articulation_view('/R*/base')
print('physx',art.count,art.prim_paths[:3],art.shared_metatype.dof_names)
assert art.count==len(cases)
ids=np.arange(art.count,dtype=np.uint32)
ix=[int(s.split('/')[1][1:]) for s in art.prim_paths]
assert sorted(ix)==list(range(len(cases)))
origin=np.array(origins)[ix]
tasks=[cases[j] for j in ix]
order=[list(art.shared_metatype.dof_names).index(k) for k in cfg['policy_joint_names']]
inv=np.argsort(order)
q0,kp,kd=[np.array(cfg[k],np.float32) for k in ('default_angles','kps','kds')]
start=np.zeros((len(ix),7),np.float32)
start[:,:3]=origin
start[:,2]=.445
start[:,1]+=[offset for c,offset in tasks]
start[:,6]=1.
vel=np.zeros((len(ix),6),np.float32)
vel[:,1]=[offset*2 for c,offset in tasks]
pos=np.tile(q0[inv],(len(ix),1))
art.set_root_transforms(start,ids)
art.set_root_velocities(vel,ids)
art.set_dof_positions(pos,ids)
art.set_dof_velocities(np.zeros_like(pos),ids)
print("initial",art.get_root_transforms()[0],art.get_dof_positions()[0])

def local(q,v):
    w=q[:,3:4]
    xyz=q[:,:3]
    return v*(2*w*w-1)-2*w*np.cross(xyz,v)+2*xyz*(xyz*v).sum(1,keepdims=True)

def read_dof():
    return art.get_dof_positions()[:,order],art.get_dof_velocities()[:,order]

with torch.inference_mode():
    p=Student(mode,checkpoint)
    histories=[p.h.clone() for _ in tasks]
    cmd=np.array([e.commands[c] for c,o in tasks],np.float32)
    target=np.tile(q0,(len(ix),1))
    action=np.zeros_like(target)
    logs=[[] for _ in tasks]
    active=set(range(len(ix)))
    for i in range(600):
        for j in range(4):
            q,v=read_dof()
            tau=e.u.clip_torque_speed((target-q)*kp-v*kd,v,cfg['motor'])
            art.set_dof_actuation_forces(np.ascontiguousarray(tau[:,inv],dtype=np.float32),ids)
            sim.simulate(.005,(4*i+j)*.005)
            sim.fetch_results()
        tr=art.get_root_transforms()
        root=tr[:,:3]-origin
        quat=tr[:,3:]
        twist=art.get_root_velocities()
        ang=local(quat,twist[:,3:])
        lin=local(quat,twist[:,:3])
        gravity=local(quat,np.broadcast_to(np.array([0,0,-1],np.float32),lin.shape))
        tilt=np.degrees(np.arccos(np.clip(-gravity[:,2],-1,1)))
        q,v=read_dof()
        obs=torch.from_numpy(np.concatenate((ang*cfg['ang_vel_scale'],gravity,
            cmd*cfg['command_scale'],(q-q0)*cfg['dof_pos_scale'],v*cfg['dof_vel_scale'],action),axis=1).astype(np.float32))
        for b in sorted(active):
            logs[b].append([.02*(i+1),*lin[b,:2],ang[b,2],*root[b],tilt[b]])
            p.h=histories[b]
            p.count=i
            action[b]=p(obs[b:b+1]).numpy()[0].clip(-cfg['action_clip'],cfg['action_clip'])
            histories[b]=p.h
            if tilt[b]>65 or (i==299 and tasks[b][0] not in e.terrains):
                active.remove(b)
                action[b]=0.
        target=q0+action*cfg['action_scale']
        if i%100==99: print(i+1,len(active),root[0],root[-1])
        if not active: break
    rows,traces=[],{}
    for b,(case,off) in enumerate(tasks):
        z=np.array(logs[b])
        assert np.isfinite(z).all()
        traces[f'{case}_{off}']=z
        ok=z[-1,-1]<=65
        err=z[z[:,0]>1,1:4]-cmd[b]
        means=err.mean(0)+cmd[b] if len(err) else [np.nan]*3
        rmse=np.sqrt((err**2).mean(0)) if len(err) else [np.nan]*3
        rows.append([case,off,int(ok),int(ok and z[-1,4]>=9) if case in e.terrains else '',
            z[-1,0],*means,*rmse,*z[-1,4:7],z[:,-1].max()])
    assert max(np.abs(z[:,4:6]).max() for z in traces.values())<13
    save(out_name,mode,rows,traces,p.samples)
sim.detach_stage()
cache.Erase(stage)

