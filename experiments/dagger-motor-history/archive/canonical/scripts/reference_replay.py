"""Replay issued student commands in the latest servos. This never writes training data."""
from pathlib import Path
import argparse,os,json,time,sys,hashlib,gc
import numpy as np
from scripts.replay_motor_response import start_scene
from so101.simulator.motor_physics import make_physical_env
from so101.simulator.aligned import PROFILE
from so101.simulator.motor_driver import SimDriver

ROOT=Path(os.environ['RUN_DATA'])
LIMIT={'lift':300,'stack':390,'sort':1350}
COMMIT=os.environ['D1_COMMIT']
assert COMMIT=='256cc90f64cde6bc86ef34b2b0f1ac2162949dc4' and PROFILE=='ta-rgb-v1'
def sample(folder,row,out,task,env):
    path=(folder/row['file']).with_suffix('.npz')
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(str(z['row']))
        assert row['condition']==m['motor']['condition']=='stress' and m['seed']==row['seed'] and row['base']==row['seed']
        inputs=z['issued'][:LIMIT[task]].copy()
        stock=z['observations'][:len(inputs)]*z['a']+z['b']
    objects={'red':m['spawn']} if task=='lift' else m['spawn']['objects']
    start={}
    for role,o in objects.items():
        for k,v in zip(('x_m','y_m','yaw_rad'),(*o['pose'][:2],o['yaw_rad'])):start[role+'_'+k]=v
    init=np.array(m['motor']['initial'])
    env.config.max_steps=len(inputs)
    env.station.cameras.visual_profile=PROFILE
    start_scene(env,start,init)
    driver=SimDriver(env,profile='physical')
    before=np.stack([d.read() for d in env.drives.values()])
    new=[]
    for u in inputs:
        obs,_,done,timeout,_=driver.step(u.ravel())
        new.append(np.stack([obs['state'][s+'_arm'] for s in env.arms]))
        if done or timeout:break
    length=len(new)
    assert np.isfinite(new).all() and length>4
    tmp=out.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,initial=init,reset=before,issued=inputs[:length],original=stock[:length],
                    physical=np.asarray(new),task=task,seed=row['seed'],sim_commit=COMMIT,initial_steps=len(inputs),
                    source_sha=hashlib.sha256(path.read_bytes()).hexdigest())
    tmp.replace(out)
    return length,float(np.max(abs(before[:,:5]-init[:,:5])))

def main(r,blocks):
    dest=ROOT/'validation'/f'identical-commands-{r:04d}'
    dest.mkdir(exist_ok=True)
    done=0
    for b in range(blocks):
        folder=ROOT/f'buffer/round-{r:04d}/block-{b}'
        manifest=json.loads((folder/'manifest.json').read_text())
        for task in LIMIT:
            rows=[z for z in manifest['episodes'] if z['task']==task and z['condition']=='stress' and z['seed']==z['base']]
            assert len(rows)==8
            todo=[(row,dest/f"{task}-{row['seed']}.npz") for row in rows if not (dest/f"{task}-{row['seed']}.npz").exists()]
            if not todo:continue
            if done>=24:
                os.execv(sys.executable,[sys.executable,'-u',*sys.argv])
            env=make_physical_env(task,capture_images=False)
            for row,out in todo:
                if (ROOT/'STOP').exists() or time.time()>=1798532310:raise SystemExit(75)
                start=time.monotonic()
                n,err=sample(folder,row,out,task,env)
                print('replayed',b,task,row['seed'],n,'ticks','initial max error',round(err,4),'s',round(time.monotonic()-start,2),flush=True)
                done+=1
            env.close()
            del env
            gc.collect()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('round',type=int)
    ap.add_argument('--blocks',type=int,default=5)
    a=ap.parse_args()
    main(a.round,a.blocks)
