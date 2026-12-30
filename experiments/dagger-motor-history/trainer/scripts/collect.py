"""One round of fresh student rollouts. The parent replay is read-only through round 9."""
import argparse,json,os,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scripts.common import FORK, run_id, ROOT, TASKS, RUN, block, digest, guard, ckpt, log, read, write, now
from so101.data import domain
from so101.trainer.motor import reconstruct
from so101.expert import refined_sampling
from so101.data.expert_bc import report
PROFILE='sim2real_only'
MIX=('clean',)*12+('moderate',)*20+('stress',)*8

def seeds(r,b,t):
    start=100_000_000+200_000*r+TASKS.index(t)*40_000+b*4_000
    return start,np.random.default_rng([42,start,807]).permutation(MIX).tolist()

def base_jobs(r,b):
    for i in range(40):
        for t in TASKS:
            start,choices=seeds(r,b,t)
            yield t,start+i,choices[i],start+i,20

def job(root,item):
    task,seed,mode,_,_=item
    d=root/task
    return (task,seed,d/f'{seed}.npy',True,None,48,PROFILE,'ta_refined',mode)

def metadata(path):
    source=path.with_suffix('.npz') if path.exists() else path.with_suffix('.pool')
    if not path.exists() and not path.with_suffix('.pending').exists():return None
    if not source.exists():return None
    with np.load(source,allow_pickle=False) as z:return json.loads(str(z['row']))

def check_meta(row,item):
    task,seed,mode,base,_=item
    assert row['seed']==seed and row['task']==task and row['motor']['condition']==mode
    assert row['motor'].get('range_version',1)==(2 if seed>=100_400_000 else 1)
    assert row['version']==9 and row['sampler']==refined_sampling.VERSION
    assert row['domain']['profile']==PROFILE and row['domain']['ranges_version']==6
    assert row['domain']['front_model']=='console-70b41d3'
    assert row['domain']['tier']==domain.tier(base,PROFILE)==domain.tier(seed,PROFILE)
    assert row['domain']['latency']==0 and 0<=row['motor']['delay']<=4
    assert row['queries']==min(48,(row['steps']+4)//5) and row['queries']>=1
    assert row.get('lift_clearance') and row.get('lift_retry')
    assert 'member_ids' not in row

def audit_episode(path,item,n):
    task,seed,mode,base,_=item
    if not path.exists():refined_sampling.finalize(path,n)
    data=np.load(path,allow_pickle=False)
    assert len(data)==n and data['mask'][:,0].all()
    for key in data.dtype.names:
        assert np.isfinite(data[key]).all(),(path,key)
    raw=path.with_suffix('.rgb')
    assert raw.stat().st_size==(data['frame'].max()+1)*(data['states'].shape[2]+1)*144*192*3
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
        row=json.loads(str(z['row']))
        check_meta(row,item)
        assert row['saved']==n
        steps=z['steps']
        assert len(np.unique(steps))==n and np.all(steps%5==0)
        if n>=4:assert len(z['reserved'])==4 and np.isin(z['reserved'],steps//5).all()
        issued,observation=z['issued'],z['observations']
        a,b=z['a'],z['b']
        delay,_=reconstruct(row['motor'],issued,z['commands'])
        reported=issued[:,:,:5].copy()
        reported[:]=(reported-b)/a
        # Rebuild every selected history with strictly pre-decision commands.
        for i,j in enumerate(steps):
            m=min(16,j)
            hist=data['motor'][i]
            assert not hist[:,:16-m].any() and data['delay'][i]==delay
            if m:
                assert hist[:,-m:,10].all()
                np.testing.assert_array_equal(hist[:,-m:,:5],reported[j-m:j].transpose(1,0,2))
                np.testing.assert_array_equal(hist[:,-m:,5:10],observation[j-m:j].transpose(1,0,2))
                np.testing.assert_array_equal(hist[:,-1,5:10],data['states'][i,-1,:,:5])
        assert np.all(data['bias']==np.array(row['motor']['bias'],np.float32))
        kinds=Counter(z['categories'].tolist())
    return dict(task=task,seed=seed,base=base,condition=mode,tier=row['domain']['tier'],
                file=f'{task}/{path.name}',n=n,steps=row['steps'],decisions=steps.tolist(),
                outcome=row['reason'],candidates=row['queries'],delay=delay,clipped=row['motor']['clipped'],
                targets=row['motor']['targets'],categories=kinds,sha256=digest(path),rgb_size=raw.stat().st_size)

def check_block(m,r,b,parent):
    assert (m['run'],m['round'],m['block'],m['parent'],m['actor_index'])==(run_id(r),r,b,parent,0)
    items=m['episodes']
    assert len(set(z['seed'] for z in items))==len(items)
    for t in TASKS:
        tt=[z for z in items if z['task']==t]
        assert Counter(z['condition'] for z in tt for _ in range(z['n']))==Counter(clean=240,moderate=400,stress=160)
        assert Counter(z['tier'] for z in tt for _ in range(z['n']))==Counter(dict(zip(domain.TIERS,[c*20 for c in domain.MIXES[PROFILE]])))
        counts=Counter(z['base'] for z in tt for _ in range(z['n']))
        assert len(counts)==40 and set(counts.values())=={20}
        assert all(len(set(z['decisions']))==z['n'] for z in tt)
        assert sum(z['n'] for z in tt)==800

def collect(collector,predict,r,b,parent):
    guard()
    assert r>FORK
    base=block(r,b)
    manifest=base/'manifest.json'
    if manifest.is_file():
        check_block(read(manifest),r,b,parent)
        log('resuming past complete block',r,b)
        return
    base.mkdir(parents=True,exist_ok=True)
    for t in TASKS:(base/t).mkdir(exist_ok=True)
    identity=dict(round=r,block=b,actor_index=0,parent=parent,run=RUN)
    if (base/'identity.json').exists():assert read(base/'identity.json')==identity
    else:write(base/'identity.json',identity)
    log('COLLECT',r,b,'parent',parent[:12])
    tic=time.time()
    selected=[]
    seen=set()
    group=list(base_jobs(r,b))
    done=0
    def progress(row):
        nonlocal done
        done+=1
        if done==1 or done%5==0:
            log('rollouts',r,b,done,'this process',round(time.time()-tic,2),'s',row['task'],row['seed'],row['reason'],row['steps'])
        if (ROOT/'STOP').is_file():raise SystemExit(75)
    while group:
        batch=[job(base,it) for it in group if metadata(job(base,it)[2]) is None]
        if batch:collector.collect(batch,predict,finished=progress)
        more=[]
        for item in group:
            t,seed,condition,source,remain=item
            assert seed not in seen
            seen.add(seed)
            path=job(base,item)[2]
            row=metadata(path)
            check_meta(row,item)
            n=min(remain,row['queries'])
            selected.append((path,item,n))
            if n<remain:
                start,_=seeds(r,b,t)
                extra=next(i for i in range(start+40,start+4000) if i not in seen and domain.tier(i,PROFILE)==row['domain']['tier'] and all(z[1]!=i for z in more) and all(z[1]!=i for z in group))
                more.append((t,extra,condition,source,remain-n))
        group=more
    with ThreadPoolExecutor(4) as pool:
        episodes=list(pool.map(lambda entry:audit_episode(*entry),selected))
    m=dict(**identity,episodes=episodes,completed=now(),seconds=round(time.time()-tic,1))
    check_block(m,r,b,parent)
    write(manifest,m)
    log('COLLECTED',r,b,len(episodes),'episodes, 2400 fresh windows,',m['seconds'],'s',dict(Counter(z['outcome'] for z in episodes)))

def main(r):
    assert r>FORK
    guard()
    from scripts.common import model_for_round
    from so101.trainer.parallel import ParallelCollector
    from so101.trainer.multitask import BatchPolicy
    import torch
    assert torch.cuda.is_available() and '4090' in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.manual_seed(42+r)
    streams=int(os.environ.get('STREAMS','7'))
    workers=int(os.environ.get('WORKERS','7'))
    parent=digest(ckpt(r-1))
    if all((block(r,b)/'manifest.json').exists() for b in range(5)):
        for b in range(5):check_block(read(block(r,b)/'manifest.json'),r,b,parent)
        return
    model,_=model_for_round(r-1,'cuda:0')
    predict=BatchPolicy(model,graphs=os.getenv('D1_GRAPHS','1')=='1')
    log('single actor',r-1, 'device',torch.cuda.get_device_name(0),'streams',streams,'replayers',workers)
    with ParallelCollector(streams=streams,workers=workers,wait_ms=.45,recycle_after=120) as collector:
        for b in range(5):collect(collector,predict,r,b,parent)
    log('all five blocks finished',r,predict.counts)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('round',type=int);main(ap.parse_args().round)
