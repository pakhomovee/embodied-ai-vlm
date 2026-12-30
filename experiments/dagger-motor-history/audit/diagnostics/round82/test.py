"""Paired test on the physical simulator. Never import optimizers or write to the run."""
import os,sys,json,importlib.util,gc,fcntl
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
# Frozen evaluator shared by the two branches before the follower protocol.
spec=importlib.util.spec_from_file_location('val82',Path(os.environ['RUN_CODE']).parent/'dagger2/scripts/validate_physical.py')
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
mt82=v.load_module('release82',Path(os.environ['NEW'])/'console/team/mt82.py')
actor,_,cfg=mt82.load()
assert len(actor.models)==3 and actor.seed==cfg['switch_seed']
alias=Path(os.environ['R82'])
manifest=json.loads((alias.parents[2]/'publish-82/manifest.json').read_text())
assert (v.RELEASE/'runs'/manifest['run_id']/'round-000082/checkpoint.pt').samefile(alias)
assert manifest['round']==82 and v.COMMIT.startswith("256cc90")
controller=v.load_module('native82jaw',Path(os.environ['OLD'])/'src/so101/actuator/gripper.py').CalibratedGripper()
assert controller.open_pct==48 and controller.closed_pct==10
actor.update_history=lambda *args: None # Round 82 uses the four frames in EnsemblePolicy.
mode,tag,*tasks=sys.argv[1:]
assert mode in ('released','actor0') and tag in ('B','direct')
if mode=='actor0': actor.models=actor.models[:1]
rows=v.ref.cases('station_8490')
out=base/mode/tag
out.mkdir(exist_ok=True,parents=True)
count=0
print('Ready',mode,tag,manifest['checkpoint_sha256'],actor.seed,flush=True)
for task in tasks or v.CASES:
    order=v.CASES[task]
    if os.environ.get('REVERSE_TRIALS')=='1':
        order=order[::-1]
    for k in order:
        f=out/f'{task}-{k}.json'
        guard=f.with_suffix('.lock').open('a')
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        if f.exists():
            old=json.loads(f.read_text())
            assert old['sha256']==manifest['checkpoint_sha256'] and old['mode']==mode and old['offset_mode']==tag
            continue
        if (v.DATA/'STOP').exists(): raise SystemExit(75)
        if count>=3: os.execv(sys.executable,[sys.executable,'-u',*sys.argv])
        model=v.wrapper(actor,task)
        if tag=='direct':model.offset.fill(0)
        assert model.seed==9000000 and np.isinf(model.slew[:5]).all()
        print('Start',mode,tag,task,k,flush=True)
        env=v.scene(task,k,rows[task,k],v.LIMIT[task])
        drives=list(env.drives.values())
        limits=np.asarray([d.limits[5] for d in drives])
        offsets=np.asarray([d.offset_deg for d in drives])
        bits=[]
        def jaw(arm,previous,measured,close):
            bits.append(bool(close))
            return controller.follower_target(drives[arm],previous,measured,close=close,step=model.step)
        model._jaw_target=jaw
        rec,arr=v.evaluate(env,model,actor,task,k,v.LIMIT[task])
        assert rec['reason']!='wrapper_rejected'
        arr['bits']=np.asarray(bits).reshape(-1,len(drives))
        arr['members']=np.asarray(actor.choices[0])
        assert len(arr['bits'])==rec['steps'] and len(arr['members'])==(rec['steps']+4)//5
        rec.update(round=82,mode=mode,sha256=manifest['checkpoint_sha256'],offset_mode=tag,sim_commit=v.COMMIT,visual=v.PROFILE,simulation='physical',jaw='CalibratedGripper',arm_rate_limit=None,correction=False,jaw_limits=limits.tolist(),drive_offsets=offsets.tolist(),wrapper_offsets=model.offset.tolist(),episode_seed=model.seed,switch_seed=actor.seed)
        np.savez_compressed(f.with_suffix('.npz'),**arr)
        v.save_json(f,rec)
        print('Done',mode,tag,task,k,rec['reason'],rec['steps'],rec['grasp_ticks'],rec['wall_s'],flush=True)
        del env,drives,model,arr
        gc.collect()
        count+=1
