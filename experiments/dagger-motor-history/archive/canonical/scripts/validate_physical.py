"""Canonical follower-frame evaluation in the frozen physical servo and RGB simulator."""
import numpy as np
import json, duckdb, cv2, inspect, gc, sys
from scripts import replay_ta_fixed as ref
from scripts.replay_motor_response import recording, start_scene
from so101.simulator.motor_physics import prepare_station
from so101.simulator.motor_driver import SimDriver
from so101.simulator.aligned import PROFILE
from so101.actuator.ta import demo_degrees
from console.mt06_b import dummy_eval as mt
from so101.policy.scripted.kinematics import GRASP_OFFSET
import argparse, os, time, importlib.util, torch
from pathlib import Path
from collections import deque
HERE=Path(__file__).resolve().parents[1]
DATA=Path(os.environ['RUN_DATA'])
# The simulator owns the top-level 'scripts' package on this entry point.
common_path=HERE/'scripts'
if str(common_path) not in sys.path:sys.path.insert(0,str(common_path))
import common
from protocol import CONFIG, CASES, LIMIT, BASE, validate, verify_trace
SIM=Path(os.environ['D1_SIM'])
COMMIT=os.environ['D1_COMMIT']
RELEASE=Path(os.environ['NEW'])/'runs/mt06/ec79519d'
assert PROFILE==CONFIG['visual'] and COMMIT==CONFIG['sim_commit']
for fn in (prepare_station,SimDriver.step,mt.DummyPolicy.get_action,ref.replay_env):
    assert Path(inspect.getfile(inspect.unwrap(fn))).resolve().is_relative_to(SIM.resolve()), (fn, inspect.getfile(inspect.unwrap(fn)), SIM)
ref.ROOT=Path(os.environ['REAL']).parents[2]
duckdb.execute("SET threads=1")
cv2.setNumThreads(1)
def scene(task,k,case,limit):
    env=ref.replay_env(task,k,'station_8490',wrist_fit=True)
    prepare_station(env)
    env.station.cameras.visual_profile=PROFILE
    env.config.max_steps=limit
    data,ids=recording(task,k)
    initial=demo_degrees(data['observation.state'][ids[0]],env.station.arm)
    start_scene(env,case,initial)
    assert env.substeps==8 and env.config.control_hz==30
    return env

def load_module(name,src):
    spec=importlib.util.spec_from_file_location(name,str(src))
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj
policy=load_module('d1policy',HERE/'src/so101/policy/multitask.py')
def save_json(path,s):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(s,indent=1))
    tmp.replace(path)

class Single:
    def __init__(self,actor,check=None,*,sensitivity=False):
        self.actor=actor
        self.check=check
        self.sensitivity=sensitivity
        self.verified=0
    def start_episode(self,slot,seed):
        self.deltas=[]
        self.history=np.zeros((0,16,11),np.float32)
        self.frames=deque(maxlen=4);self.states=deque(maxlen=4)
    def update_history(self,command,reading):
        if not len(self.history):
            self.history=np.zeros((len(reading),16,11),np.float32)
        if command is not None:
            self.history[:,:-1]=self.history[:,1:].copy()
            self.history[:,-1,:5]=command[:,:5]
            self.history[:,-1,5:10]=reading[:,:5]
            self.history[:,-1,10]=1
    @torch.inference_mode()
    def __call__(self,requests):
        (slot,t,step,frames,q),=requests
        if not self.frames:
            self.frames.extend([frames]*3);self.states.extend([q]*3)
        self.frames.append(frames);self.states.append(q)
        rgb=torch.from_numpy(np.stack(self.frames))[None]
        states=torch.from_numpy(np.stack(self.states))[None]
        task=torch.tensor([t])
        features=self.actor.images(rgb)
        pairs=torch.from_numpy(self.history)[None]
        y=self.actor.decode(features,states,task,motor=pairs,aux=False)
        # Diagnostics only. Keep the same frames, joint state, and actor, then
        # mask its new input on a subset of decisions. Never execute this output.
        if self.sensitivity and step%25==5:
            masked=self.actor.decode(features,states,task,motor=torch.zeros_like(pairs),aux=False)
            change=abs(y[:,:5,:,:5]-masked[:,:5,:,:5])
            flips=((y[:,:5,:,5]>0)!=(masked[:,:5,:,5]>0))
            self.deltas.append((int(step),float(change.mean()),float(change.max()),int(flips.sum()),int(flips.numel())))
        if self.check is not None:
            old=self.check.decode(self.check.images(rgb),states,task,aux=False)
            torch.testing.assert_close(y,old,atol=0,rtol=0)
            self.verified+=y.numel()
            y=old  # Execute the original round-82 actor itself.
        return y[:,:5].cpu().numpy()

def load_actor(r):
    p=common.ckpt(r)
    sha=common.digest(p)
    d=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    net=policy.MultitaskPolicy()
    if r:
        assert d['round']==r and d['actor_index']==0 and d['run']==common.run_id(r)
        report=common.read(p.parents[1]/'reports'/f'train-{r:04d}.json')
        assert report['sha256']==sha and report['run']==common.run_id(r)
    else:
        assert sha==common.read(DATA/'run.json')['initialized']
        assert common.digest(DATA/'init/actor0.pt')==common.read(DATA/'init/source.json')['sha256']
    net.load_state_dict(d if not r else d['model'])
    net.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    check=None
    if not r:
        initial=load_module('unmodified_round82',HERE/'src/so101/policy/round82.py')
        check=initial.MultitaskPolicy(pretrained=False)
        check.load_state_dict(torch.load(DATA/'init/actor0.pt',weights_only=True,map_location='cpu'))
        check.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    return net,check,sha

def wrapper(single,task):
    cfg=json.loads((RELEASE/'config.json').read_text())
    gripper=load_module('training_jaw',HERE/'src/so101/actuator/gripper.py')
    def load():return single,gripper.CalibratedGripper(),cfg
    kind='dual_arm' if task=='sort' else 'single_arm'
    model=mt.DummyPolicy(mt.DummyPolicyConfig(kind,9000000),load=load,alignment=None)
    assert model.stride==5 and not model.normalized and model.alignment is None
    model.offset.fill(0)
    assert model.seed==CONFIG['episode_seed'] and model.gripper.open_pct==48 and model.gripper.closed_pct==10
    model.slew=model.slew.astype(float)
    assert model.slew.shape==(6,)
    model.slew[:5]=np.inf
    return model

def evaluate(e,model,single,task,k,limit):
    model.reset();e.capture_images=True;obs=e.observe()
    drive=SimDriver(e,profile='physical')
    assert drive.profile=='physical' and e.station.cameras.visual_profile==PROFILE
    assert tuple(s+'_arm' for s in e.drives)==model.sides
    drives=list(e.drives.values())
    bits=[]
    def jaw(arm,previous,measured,close):
        bits.append(bool(close))
        return model.gripper.follower_target(drives[arm],previous,measured,close=close,step=model.step)
    model._jaw_target=jaw
    assert not model.offset.any() and np.isinf(model.slew[:5]).all()
    links=[next(link for link in d.arm.links if link.name=='gripper_frame_link') for d in e.drives.values()]
    def distances():
        gaps=[]
        for side,link in zip(e.drives,links):
            mat=link.entity_pose.to_transformation_matrix()
            point=mat[:3,3]+mat[:3,:3]@GRASP_OFFSET
            obj=e.cubes['green' if side=='left' else 'red'].pose.p
            gaps.append(float(np.linalg.norm(point-obj)*1000))
        return gaps
    grasp={'red':0,'green':0};placed={'red':False,'green':False}
    def observe(m,tick):
        if task=='sort':
            for role in grasp:
                if m['objects'][role]['held_by']:grasp[role]=grasp[role] or tick
                placed[role]=bool(m['objects'][role]['placed'])
        elif m['grasped']:grasp['red']=grasp['red'] or tick
    cmds=[];states=[];raw=[];dist=[distances()]
    previous=None
    start=time.monotonic();reason='timeout'
    for i in range(limit):
        q=np.stack([obs['state'][s] for s in model.sides]).copy()
        single.update_history(previous,q)
        try: u=model.get_action(obs).reshape(-1,6)
        except ValueError as err:
            if 'No target within both joint and slew limits' not in str(err): raise
            reason='wrapper_rejected';break
        raw.append(u.copy().ravel())
        assert np.isfinite(u).all()
        previous=u.copy()
        cmds.append(u.ravel());states.append(q.ravel())
        e.capture_images=(i+1)%5==0
        obs,_,done,trunc,info=drive.step(u.ravel(),observe_tick=observe)
        dist.append(distances())
        if done or trunc:
            reason=info['reason'];break
    result=dict(task=task,case=k,steps=e.steps,limit=limit,reason=reason,success=int(reason=='success'),
                grasp_ticks=grasp,placed=placed,closest_mm=np.min(dist,axis=0).round(3).tolist(),
                wall_s=round(time.monotonic()-start,2))
    assert reason!='wrapper_rejected' and len(bits)==e.steps*len(drives)
    result.update(wrapper_offsets=model.offset.tolist(),jaw_limits=np.asarray([d.limits[5] for d in drives]).tolist(),
                  drive_offsets=np.asarray([d.offset_deg for d in drives]).tolist())
    e.close()
    del model._jaw_target  # Release the per-scene drive references.
    return result,dict(bits=np.asarray(bits).reshape(-1,len(drives)),action=cmds,q=states,policy=raw,gap_mm=dist,q_final=np.stack([obs['state'][s] for s in model.sides]))

def run(r):
    mode='physical'
    torch.set_num_threads(3)
    actor,check,sha=load_actor(r)
    single=Single(actor,check,sensitivity=(r>0))
    rows=ref.cases('station_8490')
    out=BASE/'validation'/f'{mode}-{r:04d}'
    out.mkdir(exist_ok=True,parents=True)
    (BASE/'reports').mkdir(exist_ok=True,parents=True)
    meta=dict(CONFIG,round=r,sha256=sha,source_run=common.run_id(r) if r else 'round82',source_round=r or 82)
    if not r:meta['source_sha256']=common.read(DATA/'init/source.json')['source_sha256']
    results=[]
    rendered=0
    for task,cases in CASES.items():
        model=wrapper(single,task)
        for k in cases:
            f=out/f'{task}-{k}.json'
            if (DATA/'STOP').exists():raise SystemExit(75)
            if f.exists():
                assert f.with_suffix('.npz').is_file()
                rec=json.loads(f.read_text())
                validate(rec,r,sha)
                with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:verify_trace(rec,z)
                assert rec['case']==k and rec['task']==task
            else:
                if rendered >= 3:
                    # SAPIEN/Vulkan may retain per-scene device allocations. Restart
                    # only this process, verifying and keeping the completed trials.
                    os.execv(sys.executable,[sys.executable,'-u',*sys.argv])
                e=scene(task,k,rows[task,k],LIMIT[task])
                before=single.verified
                rec,arr=evaluate(e,model,single,task,k,LIMIT[task])
                rec.update(**meta,parity_values=single.verified-before)
                validate(rec,r,sha)
                verify_trace(rec,arr)
                if r>0:
                    rec['history_sensitivity']=single.deltas
                np.savez_compressed(f.with_suffix('.npz'),**arr)
                save_json(f,rec)
                rendered+=1
                del e,arr
                gc.collect()
            print('round',r,task,k,rec['reason'],rec['steps'],rec['grasp_ticks'],rec['wall_s'],flush=True)
            results.append(rec)
    report=dict(**meta,cases=CASES,limits=LIMIT,
                total=sum(x['success'] for x in results),episodes=len(results),
                parity_values=sum(x['parity_values'] for x in results),by_task={})
    for t in CASES:
        group=[x for x in results if x['task']==t]
        report['by_task'][t]=dict(episodes=len(group),success=sum(x['success'] for x in group),
                                 grasp_red=sum(bool(x['grasp_ticks']['red']) for x in group),
                                 grasp_green=sum(bool(x['grasp_ticks']['green']) for x in group))
    if r>0:
        differences=[z for x in results for z in x.get('history_sensitivity',[])]
        if differences:
            report['history_sensitivity']=dict(
                plans=len(differences),mean_deg=float(np.mean([z[1] for z in differences])),
                max_deg=float(max(z[2] for z in differences)),gripper_flips=sum(z[3] for z in differences),
                gripper_total=sum(z[4] for z in differences))
    validate(report,r,sha)
    print(json.dumps(report),flush=True)
    save_json(out/'summary.json',report)
    save_json(BASE/'reports'/f'eval-{mode}-{r:04d}.json',report)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('round',type=int)
    run(ap.parse_args().round)
