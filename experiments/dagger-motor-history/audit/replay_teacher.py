"""CPU replay of frozen student prefixes. Re-query both teachers from identical states."""
import os, sys, csv, time, importlib.util, json, multiprocessing as mp
from pathlib import Path
import numpy as np
from scripts.common import CODE,ROOT,PARENT_ROOT,FORK,block,read,digest,run_id,TASKS
from so101.trainer import parallel as p
from so101.trainer.motor import disable_builtin_queue,reconstruct
from so101.config import compose_run
from so101.expert.branches import EXPERTS
from so101.trainer.fast_env import setup
from so101.data.expert_bc import feasible_command

HERE=Path(__file__).resolve().parent
def old_module(name):
    file=CODE.parent/'dagger1'/name
    assert digest(file)==read(PARENT_ROOT/'run.json')['code'][name]
    spec=importlib.util.spec_from_file_location('prior_'+file.stem,file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
OldTargets=old_module('src/so101/actuator/targets.py').JointTargets
old_feasible=old_module('src/so101/data/expert_bc.py').feasible_command
def query(env,anchor,a,b,queue,capped):
    n=len(env.arms)
    targets=OldTargets(**compose_run('training').targets) if capped else p._targets()
    expert=EXPERTS[env.task](targets,binary_gripper=True)
    action=np.zeros((30,n,5),np.float32)
    close=np.zeros((30,n),bool)
    phases=np.full((30,n),'',dtype='U12')
    mask=np.zeros(30,bool)
    p.feasible_command=old_feasible if capped else feasible_command
    try:
        p._branch(env,expert,anchor,a,b,action,close,phases,mask,queue)
    finally:p.feasible_command=feasible_command
    return action,close,mask,phases
def compare(arg):
    r,bid,row=arg
    task,seed=row['task'],row['seed']
    fn=block(r,bid)/row['file']
    assert digest(fn)==row['sha256']
    x=np.load(fn,allow_pickle=False)
    with np.load(fn.with_suffix('.npz'),allow_pickle=False) as z:
        meta=json.loads(str(z['row']))
        steps=z['steps']
        commands,issued,initial=z['commands'],z['issued'],z['initial']
        saved_phases=z['phases']
        env,a,b,_=setup(task,seed,physics=True,profile='sim2real_only',station_setup='ta_refined')
        assert np.array_equal(a,z['a']) and np.array_equal(b,z['b'])
    disable_builtin_queue(env)
    delay,queue=reconstruct(meta['motor'],issued,commands)
    targets=p._targets()
    records=[]
    try:
        obs,_=env.reset(seed=seed)
        assert np.array_equal(initial,p.initial_command(np.stack(list(obs['state'].values())),targets,a,b))
        assert len(os.listdir('/proc/self/task'))==1
        for i,t in enumerate(steps):
            t=int(t)
            while env.steps<t:
                u=commands[env.steps]
                assert np.array_equal(u,env.step(u)[-1]['applied_action'])
            assert env.steps==t and not env.done
            prev=issued[t-1] if t else initial
            assert np.array_equal(prev[:,:5],x['previous'][i])
            modes=[query(env,prev,a,b,queue[t:t+delay],c) for c in [False,True]]
            ar,jaw,mask,phases=modes[int(r<=FORK)]
            assert np.array_equal(mask,x['mask'][i]) and np.array_equal(phases,saved_phases[i]),(seed,t,'mask/phase')
            assert np.array_equal(ar,x['target'][i,...,:5]) and np.array_equal(jaw,x['target'][i,...,5]),(seed,t,'labels',np.max(abs(ar-x['target'][i,...,:5])))
            new,old=modes
            valid=old[2]&new[2]
            valid[:delay]=False
            diff=np.abs((new[0]-old[0])*a)
            lo,hi=x['limits'][i,...,0],x['limits'][i,...,1]
            lower=np.maximum(np.maximum(targets.lower[:5],targets.lower[:5]*a+b),lo)
            upper=np.minimum(np.minimum(targets.upper[:5],targets.upper[:5]*a+b),hi)
            def required(y):return np.clip(y[0]*a+b-x['bias'][i],lower,upper)
            delta=abs(required(new)-required(old))
            active=delta[valid]
            records.append(dict(round=r,task=task,condition=row['condition'],seed=seed,step=t,delay=delay,
                teacher_first_change=float(diff[0].max()),first_valid=int(valid[delay]),
                first_effective_change=float(delta[delay].max()) if valid[delay] else 0.,
                applied5_change=float(delta[delay:delay+5][valid[delay:delay+5]].max(initial=0)),
                effective_max=float(active.max(initial=0)),joint_targets=active.size,changed=int((active>.001).sum()),
                different_mask=int(not np.array_equal(new[2][delay:],old[2][delay:])),
                different_gripper=int(np.any((new[1]!=old[1])[new[2]&old[2]])),
                old_first=old[0][0].tolist(),new_first=new[0][0].tolist()))
    finally:env.close()
    return records
def cases():
    for r in range(1,11):
        groups={(t,m):[] for t in TASKS for m in ['clean','moderate','stress']}
        for b in range(5):
            manifest=read(block(r,b)/'manifest.json')
            assert manifest['run']==run_id(r)
            for row in manifest['episodes']:
                if row['n']==20:groups[row['task'],row['condition']].append((r,b,row))
        rng=np.random.default_rng([r,629])
        for group in groups.values():
            for i in rng.choice(len(group),size=1 if r<=9 else 6,replace=False):yield group[i]
if __name__=='__main__':
    args=list(cases())
    trial='--trial' in sys.argv
    if trial:args=[args[i] for i in [0,4,8,-1,-24,-40]]
    t=time.monotonic()
    dest=HERE/('trial.csv' if trial else 'replayed.csv')
    with mp.get_context('spawn').Pool(4) as pool,dest.open('w',newline='') as f:
        for i,rows in enumerate(pool.imap(compare,args)):
            if i==0:
                out=csv.DictWriter(f,fieldnames=list(rows[0]))
                out.writeheader()
            out.writerows(rows)
            f.flush()
            if i%9==0 or i+1==len(args):print(i+1,len(args),time.monotonic()-t,flush=True)
