"""Single actor updates. Five resumable blocks, chronologically isolated replay."""
from collections import Counter
import os,json,time
import numpy as np
import torch
from scripts.common import FORK, replay_root, ROOT, TASKS, RUN, block, ckpt, log, guard, digest, read, write, now, model_for_round
from scripts.collect import check_block
from scripts.learner import learn_block
from so101.trainer.multitask import WindowPool, optimizer
from so101.trainer.replay_schedule import heavy_replay_plan

def get_pools(r,blocks):
    parent=digest(ckpt(r-1))
    paths={t:[] for t in TASKS};ids={t:[] for t in TASKS}
    for b in blocks:
        folder=block(r,b)
        m=read(folder/'manifest.json')
        check_block(m,r,b,parent)
        for z in m['episodes']:
            t=z['task']
            p=folder/z['file']
            assert p==folder/t/(str(z['seed'])+'.npy') and p.resolve().is_relative_to(replay_root(r).resolve())
            assert digest(p)==z['sha256'] and p.with_suffix('.rgb').stat().st_size==z['rgb_size']
            paths[t].append(p)
            ids[t].extend((r,b,z['seed'],step) for step in z['decisions'])
    result=[]
    for t in TASKS:
        pool=WindowPool(paths[t],prioritize_corrections=True)
        pool.ids=ids[t]
        assert len(set(pool.ids))==len(pool.rows)==800*len(blocks)
        result.append(pool)
    return result

def stream(order,r,source,t):
    # Independent shuffles make block-level restart exact.
    rng=np.random.default_rng([42,r,source,t,505])
    while True:yield from rng.permutation(order)

def checkpoint(path,model,opt,r,b,updates,parent,summary):
    temp=path.with_suffix('.pending')
    d=dict(run=RUN,round=r,block=b,updates=updates,parent=parent,actor_index=0,
           model=model.state_dict(),opt=opt.state_dict(),cpu_rng=torch.get_rng_state(),
           cuda_rng=torch.cuda.get_rng_state(),time=now(),gate=float(model.motor.gate.detach()),summary=summary)
    with temp.open('wb') as f:
        torch.save(d,f);f.flush();os.fsync(f.fileno())
    saved=torch.load(temp,map_location='cpu',weights_only=True)
    assert saved['updates']==updates and saved['round']==r and saved['parent']==parent
    if any(not torch.isfinite(v).all() for v in saved['model'].values()):
        raise RuntimeError('Non-finite actor state')
    assert all(int(s['step'].item())==updates for s in saved['opt']['state'].values())
    temp.replace(path)
    return digest(path)

def run(r):
    assert r>FORK
    guard()
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and '4090' in torch.cuda.get_device_name()
    if ckpt(r).exists():return
    plan=heavy_replay_plan(r,1)
    assert len(plan.blocks)==5 and all(q[0]==4800 and sum(q)%64==0 for q in plan.blocks)
    parent=digest(ckpt(r-1))
    model,prev=model_for_round(r-1,'cuda:0')
    opt=optimizer(model)
    torch.manual_seed(42)
    start=0;updates=0;summary=[]
    if prev is not None:
        opt.load_state_dict(prev['opt'])
        updates=prev['updates']
        assert all(int(s['step'])==updates for s in opt.state.values())
        log('RESTORED',r-1,parent,'optimizer updates',updates)
        torch.set_rng_state(prev['cpu_rng']);torch.cuda.set_rng_state(prev['cuda_rng'])
    partial=ROOT/'checkpoints'/f'partial-{r:04d}.pt'
    if partial.exists():
        resume=torch.load(partial,map_location='cpu',weights_only=True)
        assert resume['parent']==parent and resume['run']==RUN and resume['round']==r
        model.load_state_dict(resume['model']);opt.load_state_dict(resume['opt'])
        start=resume['block']+1;updates=resume['updates'];summary=resume['summary']
        torch.set_rng_state(resume['cpu_rng']);torch.cuda.set_rng_state(resume['cuda_rng'])
        del resume
    log('LEARN',r,'start block',start,'GPU',torch.cuda.get_device_name(),'draws',plan.steps*64,'updates',plan.steps)
    past=[get_pools(old,range(5)) for old in range(r-1,0,-1)]
    cursors=[[stream(pool.order,r,r-i-1,t) for t,pool in enumerate(pools)] for i,pools in enumerate(past)]
    for rec in summary:
        for i,task_counts in enumerate(rec['replay_cursors']):
            for t,n in enumerate(task_counts):
                for _ in range(n):next(cursors[i][t])
    for b in range(start,5):
        guard()
        current=get_pools(r,[b])
        draw=[]
        seed=42+100*r+b
        tic=time.monotonic()
        reports=learn_block(model,opt,current,past,plan.blocks[b],seed,offset=(b+r-1)%3,cursors=cursors,draw_log=draw)
        counts=Counter(z[5] for z in draw)
        assert counts['guaranteed']==counts['priority']==2400
        assert len({z[:4] for z in draw if z[5]=='guaranteed'})==2400
        assert Counter(z[0] for z in draw)==Counter(dict(zip(range(r,0,-1),plan.blocks[b],strict=True)))
        cursor_counts=[[0]*3 for _ in cursors]
        for src,bi,ep,step,t,kind in draw:
            if kind=='history':cursor_counts[r-src-1][t]+=1
        assert sum(rep['steps'] for rep in reports)*64==len(draw)
        updates+=len(draw)//64
        trace=np.array([(*z[:5],{'guaranteed':0,'priority':1,'history':2}[z[5]]) for z in draw],dtype=np.int64)
        trace_path=ROOT/'reports'/f'draws-{r:04d}-{b}.npy'
        np.save(trace_path,trace,allow_pickle=False)
        meta=dict(block=b,steps=len(draw)//64,updates=updates,draws=len(draw),counts=dict(counts),replay_cursors=cursor_counts,
                  gate=float(model.motor.gate.detach()),seconds=round(time.monotonic()-tic,1),losses=[rep['losses'] for rep in reports],
                  lr=[g['lr'] for g in opt.param_groups],trace=digest(trace_path),peak_mb=int(torch.cuda.max_memory_allocated()/2**20))
        summary.append(meta)
        sha=checkpoint(partial,model,opt,r,b,updates,parent,summary)
        write(ROOT/'reports'/f'train-{r:04d}-block-{b}.json',dict(**meta,sha256=sha))
        log('TRAINED',r,b,'updates',updates,'seconds',meta['seconds'],'gate',round(meta['gate'],6),
            'losses',np.round(meta['losses'][-1],5).tolist(),'GPU MiB',meta['peak_mb'])
    assert len(summary)==5 and sum(z['steps'] for z in summary)==plan.steps
    assert sum(z['counts']['guaranteed'] for z in summary)==12000
    assert sum(z['counts']['priority'] for z in summary)==12000
    sha=digest(partial)
    write(ROOT/'reports'/f'train-{r:04d}.json',dict(run=RUN,round=r,steps=plan.steps,updates=updates,
            unique=12000,current=24000,replay=plan.steps*64-24000,blocks=summary,sha256=sha))
    partial.replace(ckpt(r))
    log('CHECKPOINT',ckpt(r),sha)

if __name__=='__main__':
    import sys
    run(int(sys.argv[1]))
