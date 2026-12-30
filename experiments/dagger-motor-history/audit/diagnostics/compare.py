"""Paired diagnostic only. Reads the frozen actor and writes to this folder."""
from pathlib import Path
import importlib.util, os, sys, json, gc
import numpy as np
base = Path(__file__).resolve().parent
# Frozen evaluator shared by the two branches before the follower protocol.
spec = importlib.util.spec_from_file_location("active",Path(os.environ["RUN_CODE"]).parent/"dagger2/scripts/validate_physical.py")
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
v.torch.set_num_threads(3)
r=int(os.environ.get("AUDIT_ROUND","10"))
assert r in (9,10)
actor,check,sha=v.load_actor(r)
single=v.Single(actor,check,sensitivity=True)
rows=v.ref.cases('station_8490')
controller=v.load_module('trainjaw',v.HERE/'src/so101/actuator/gripper.py').CalibratedGripper()
count=0
for variant in sys.argv[1:]:
    tag,_,which=variant.partition('/')
    assert tag in ('both','jaw','angles','standard')
    out=base/('cases' if r==10 else 'cases-r9')/tag
    out.mkdir(exist_ok=True,parents=True)
    for task,cases in v.CASES.items():
        model=v.wrapper(single,task)
        if tag in ('angles','both'):
            model.offset.fill(0)
        for k in cases:
            if which and f'{task}-{k}' not in which.split(','):continue
            f=out/f'{task}-{k}.json'
            if f.exists():
                assert json.loads(f.read_text())['sha256']==sha
                continue
            if count>=3:os.execv(sys.executable,[sys.executable,'-u',*sys.argv])
            e=v.scene(task,k,rows[task,k],v.LIMIT[task])
            drives=list(e.drives.values())
            lim=np.array([d.limits[5] for d in drives])
            offsets=np.array([d.offset_deg for d in drives])
            print(tag,task,k,'jaw range',lim,'drive offsets',offsets,'wrapper offsets',model.offset,flush=True)
            if tag in ('jaw','both'):
                model._jaw_target=lambda arm,previous,measured,close: controller.follower_target(drives[arm],previous,measured,close=close,step=model.step)
            rec,arr=v.evaluate(e,model,single,task,k,v.LIMIT[task])
            rec.update(round=r,sha256=sha,variant=tag,simulation='physical',sim_commit=v.COMMIT,visual=v.PROFILE,
                       jaw_limits=lim.tolist(),offsets=offsets.tolist(),wrapper_offsets=model.offset.tolist())
            np.savez_compressed(f.with_suffix('.npz'),**arr)
            v.save_json(f,rec)
            print(tag,task,k,rec['reason'],rec['steps'],rec['grasp_ticks'],rec['wall_s'],flush=True)
            count+=1
            del drives,e,arr
            gc.collect()
