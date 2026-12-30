"""Replay frozen student traces and verify each stored teacher branch, recording terminal reasons and jaw commands."""
import os, numpy as np, multiprocessing as mp, traceback, csv, json, time, sys
from collections import Counter
from pathlib import Path
from scripts.common import ROOT, block, read, digest, ckpt
from so101.trainer import parallel as p
from so101.trainer.motor import reconstruct,disable_builtin_queue
BASE=Path(__file__).resolve().parent

class Observer:
    def __init__(self,env,prev,close,task):
        self.env=env
        self.commands=[]
        self.is_lift=task=='lift'
        self.held=[]
        self.reason=None
    def __getattr__(self,key):return getattr(self.env,key)
    def step(self,u):
        self.commands.append(u.reshape(-1,6)[:,5].copy())
        ret=self.env.step(u)
        self.reason=ret[-1]['reason']
        if self.is_lift:self.held.append(bool(self.env.grasp(self.env.contacts())[1]))
        return ret

def query(env,task,prev,a,b,queue,x,phases):
    receive,send=mp.get_context('fork').Pipe(duplex=False)
    pid=os.fork()
    if pid==0:
        try:
            receive.close()
            expert=p.EXPERTS[task](p._targets(),binary_gripper=True)
            arm=np.zeros_like(x['target'][...,:5]);close=np.zeros_like(x['target'][...,5],dtype=bool)
            mask=np.zeros_like(x['mask']);phase=np.full_like(phases,'')
            obs=Observer(env,prev,close,task)
            p._teacher(obs,expert,prev,a,b,arm,close,phase,mask,queue)
            assert np.array_equal(mask,x['mask']) and np.array_equal(phase[mask],phases[mask])
            assert np.array_equal(arm[mask],x['target'][mask,...,:5]) and np.array_equal(close[mask],x['target'][mask,...,5])
            jaws=np.asarray(obs.commands)
            prior=np.r_[prev[None,:,5],jaws[:-1]]
            lim=np.stack([d.limits[5] for d in env.drives.values()])
            low,high=lim[:,0],lim[:,1]
            scale=(high-low)/100
            ref=np.where(close[mask],np.maximum(low+10*scale,prior-10*scale),np.minimum(low+48*scale,prior+10*scale))
            err=np.abs(jaws-ref)
            send.send(dict(n=len(jaws),reason=obs.reason,jaw_mismatch=int((err>.001).sum()),max_jaw_error=float(err.max()),end_held=int(obs.held[-1]) if obs.held else -1))
        except BaseException:send.send(traceback.format_exc())
        finally:os._exit(0)
    send.close()
    try:result=receive.recv()
    finally:
        receive.close()
        _,status=os.waitpid(pid,0)
    if status or isinstance(result,str):raise RuntimeError(str(result))
    return result

def replay(job):
    r,bid,z=job
    path=block(r,bid)/z['file']
    assert digest(path)==z['sha256']
    x=np.load(path,allow_pickle=False)
    task=z['task']
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as y:
        meta=json.loads(str(y['row']))
        commands,issued,initial=y['commands'],y['issued'],y['initial']
        steps,saved=y['steps'],y['phases']
        env,a,b,_=p.setup(task,z['seed'],physics=True,profile='sim2real_only',station_setup='ta_refined')
        assert np.array_equal(a,y['a']) and np.array_equal(b,y['b'])
    disable_builtin_queue(env)
    d,scheduled=reconstruct(meta['motor'],issued,commands)
    records=[]
    try:
        env.reset(seed=z['seed'])
        assert len(os.listdir('/proc/self/task'))==1 and os.getenv("SO101_CPU_MESH")
        for i,t in enumerate(steps):
            while env.steps<t:
                u=commands[env.steps]
                assert np.array_equal(u,env.step(u)[-1]['applied_action'])
            assert env.steps==t and not env.done
            prev=issued[t-1] if t else initial
            data=dict(task=task,seed=z['seed'],step=t,condition=meta['motor']['condition'],lag=d,start_held=int(env.grasp(env.contacts())[1]) if task=='lift' else -1)
            data.update(query(env,task,prev,a,b,scheduled[t:t+d],x[i],saved[i]))
            records.append(data)
    finally:env.close()
    return records

if __name__=='__main__':
    r=int(sys.argv[1])
    parent=digest(ckpt(r-1))
    jobs=[]
    for b in range(5):
        manifest=block(r,b)/'manifest.json'
        if not manifest.exists():continue
        m=read(manifest)
        assert m['parent']==parent
        jobs.extend((r,b,z) for z in m['episodes'])
    start=time.monotonic()
    records=[]
    with mp.get_context('spawn').Pool(4) as pool,(BASE/f'handoff-{r}.csv').open('w',newline='') as f:
        for i,rows in enumerate(pool.imap(replay,jobs)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            records.extend(rows);writer.writerows(rows);f.flush()
            if i%50==0:print(i,len(jobs),time.monotonic()-start,flush=True)
    print(len(records),Counter((z['task'],z['reason']) for z in records),sum(z['jaw_mismatch'] for z in records))
    print(Counter((z['start_held'],z['end_held']) for z in records if z['task']=='lift'))
