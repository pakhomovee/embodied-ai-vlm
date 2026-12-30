"""Check both expert continuations on every Lift decision with a >90 degree jump."""
import argparse
import csv, numpy as np, os, json, time, traceback
from collections import Counter, defaultdict
from replay_teacher import (HERE,p,EXPERTS,OldTargets,compose_run,old_feasible,feasible_command,
                            read,digest,block,setup,disable_builtin_queue,reconstruct,mp)
class Observer:
    def __init__(self, env):
        self.env=env
        self.held=[]
        self.why=[]
    def __getattr__(self,key):
        return getattr(self.env,key)
    def step(self,*args,**kwargs):
        ret=self.env.step(*args,**kwargs)
        self.held.append(bool(self.env.grasp(self.env.contacts())[1]))
        self.why.append(ret[-1]['reason'])
        return ret

def query(env,anchor,a,b,queue,capped):
    receive,send=mp.get_context('fork').Pipe(duplex=False)
    pid=os.fork()
    if pid==0:
        try:
            receive.close()
            targets=OldTargets(**compose_run('training').targets) if capped else p._targets()
            expert=EXPERTS['lift'](targets,binary_gripper=True)
            action=np.zeros((30,1,5),np.float32)
            close=np.zeros((30,1),bool)
            phases=np.full((30,1),'',dtype='U12')
            mask=np.zeros(30,bool)
            p.feasible_command=old_feasible if capped else feasible_command
            obs=Observer(env)
            p._teacher(obs,expert,anchor,a,b,action,close,phases,mask,queue)
            send.send((action,close,mask,phases,obs.held,obs.why[-1]))
        except BaseException:send.send(traceback.format_exc())
        finally:os._exit(0)
    send.close()
    try:result=receive.recv()
    finally:
        receive.close()
        _,status=os.waitpid(pid,0)
    if status or isinstance(result,str):raise RuntimeError(str(result))
    return result

def compare(arg):
    r,bid,z,chosen=arg
    path=block(r,bid)/z['file']
    assert digest(path)==z['sha256']
    x=np.load(path,allow_pickle=False)
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as y:
        meta=json.loads(str(y['row']))
        commands,issued,initial=y['commands'],y['issued'],y['initial']
        steps=y['steps']
        saved=y['phases']
        env,a,b,_=setup('lift',z['seed'],physics=True,profile='sim2real_only',station_setup='ta_refined')
        assert np.array_equal(a,y['a']) and np.array_equal(b,y['b'])
    disable_builtin_queue(env)
    d,scheduled=reconstruct(meta['motor'],issued,commands)
    records=[]
    try:
        env.reset(seed=z['seed'])
        assert len(os.listdir('/proc/self/task'))==1
        for i,t in enumerate(steps):
            if t not in chosen:continue
            while env.steps<t:
                u=commands[env.steps]
                assert np.array_equal(u,env.step(u)[-1]['applied_action'])
            assert env.steps==t and not env.done
            prev=issued[t-1] if t else initial
            data=dict(seed=z['seed'],step=t,draws=chosen[t],lag=d,start_held=int(env.grasp(env.contacts())[1]))
            for mode in ('new','old'):
                ar,jaw,mask,phases,held,why=query(env,prev,a,b,scheduled[t:t+d],mode=='old')
                if mode=='new':
                    assert np.array_equal(mask,x['mask'][i]) and np.array_equal(phases,saved[i])
                    assert np.array_equal(ar,x['target'][i,...,:5]) and np.array_equal(jaw,x['target'][i,...,5])
                data[mode+'_last']=int(held[-1])
                data[mode+'_ever_lost']=int(not all(held))
                data[mode+'_n']=len(held)
                data[mode+'_reason']=why
                data[mode+'_wrist']=ar[d,0,3]*a[0,3]+b[0,3]
            records.append(data)
    finally:env.close()
    return records
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('round',type=int,nargs='?',default=10)
    r=parser.parse_args().round
    dest='lift-followup.csv' if r==10 else f'lift-followup-{r}.csv'
    chosen=defaultdict(dict)
    for row in csv.DictReader((HERE/f'large-{r}.csv').open()):
        if row['task']=='lift':
            chosen[int(row['seed'])][int(row['step'])]=int(row['draws']) if row['draws'] else None
    jobs=[(r,b,z,chosen[z['seed']]) for b in range(5) for z in read(block(r,b)/'manifest.json')['episodes'] if z['seed'] in chosen]
    start=time.monotonic()
    records=[]
    with mp.get_context('spawn').Pool(4) as pool,(HERE/dest).open('w',newline='') as f:
        for i,rows in enumerate(pool.imap(compare,jobs)):
            if i==0:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            records.extend(rows)
            writer.writerows(rows)
            f.flush()
            if i%20==0:print(i,len(jobs),time.monotonic()-start,flush=True)
    assert len(records)==sum(map(len,chosen.values()))
    for k in records[0]:
        if k not in ('seed','step','old_wrist','new_wrist'):print(k,Counter(row[k] for row in records))
    print('pairs old,new',Counter((z['old_last'],z['new_last']) for z in records))
