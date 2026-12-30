"""Synthetic arrays only. Test disk layout, collation, gradients, and draw quotas without taking an optimizer step."""
import tempfile, torch, numpy as np, json
from types import SimpleNamespace
from scripts.common import *
from scripts.collect import audit_episode, PROFILE
from scripts import learner
from scripts.train import checkpoint
from so101.trainer import multitask as mt
from so101.trainer.motor import Execution, update_history
from so101.trainer.replay_schedule import heavy_replay_plan
from so101.expert import refined_sampling as rs
from so101.data import domain
from so101.data.expert_bc import report
from so101.data.multitask_windows import window_dtype
def test_storage(folder,task):
    idx=TASKS.index(task)
    rng=np.random.default_rng([900+idx])
    n=2 if task=='sort' else 1
    count=32
    ticks=count*5
    seed=1122+idx
    mode='stress'
    path=folder/task/f'{seed}.npy'
    path.parent.mkdir()
    a=rng.uniform(.93,1.07,(n,5))
    b=rng.uniform(-4.,4.,(n,5))
    initial=np.zeros((n,6),np.float32)
    limits=np.broadcast_to(np.array([-94.,94.]), (n,6,2))
    m=Execution(seed,mode,limits,initial,ticks)
    cmd=np.stack([m.apply(i,rng.normal(0.,5.,(n,6))) for i in range(ticks)])
    sensor=rng.normal(0.,3.,(ticks,n,6)).astype(np.float32)
    obs=np.stack([report(q,a,b) for q in sensor])
    h=np.zeros((n,16,11),np.float32)
    pairs=[];states=[]
    for i in range(ticks):
        if i%5==0:
            pairs.append(h.copy())
            states.append(np.column_stack((obs[i-1] if i else initial,np.zeros(n,np.float32))))
        update_history(h,report(m.issued[i],a,b),obs[i])
    ids=np.arange(count)
    desc=dict(profile=PROFILE,tier=domain.tier(seed,PROFILE),ranges_version=6,
              latency=0,front_model='console-70b41d3')
    meta=dict(task=task,seed=seed,reason='timeout',domain=desc,motor=m.summary(),version=9,
        sampler=rs.VERSION,lift_clearance=True,lift_retry=True,queries=count,steps=ticks)
    hist=np.maximum(0,ids[:,None]-np.arange(3,-1,-1))
    with path.with_suffix('.pool').open('wb') as f:
        np.savez(f,row=json.dumps(meta),ids=ids,reserved=np.arange(4)*8,
           student=np.full((ticks,n),'hold'),history=hist,states=states,commands=cmd,pairs=pairs,
           issued=m.issued,observations=obs[:,:,:5],initial=initial,xy=np.zeros((count,n+1,2,2)),
           vis=np.ones((count,n+1,2),bool),held=np.zeros((count,n,2)),actions=rng.normal(0,2,(count,30,n,5)),
           close=np.zeros((count,30,n),bool),mask=np.ones((count,30),bool),phases=np.full((count,30,n),'hold'),
           tags=np.full((count,n),''),a=a,b=b,scores=rng.random(count),stall=np.zeros(count,bool),
           features=rng.random((count,10)))
    pixels=np.broadcast_to(np.arange(count,dtype='u1')[:,None,None,None,None],(count,n+1,144,192,3)).copy()
    pixels.tofile(path.with_suffix('.pending'))
    rec=audit_episode(path,(task,seed,mode,seed,20),20)
    assert rec==audit_episode(path,(task,seed,mode,seed,20),20)
    pool=mt.WindowPool([path],prioritize_corrections=True)
    assert len(pool.order)==40 and len(pool.rows)==20
    return pool
def test_draws():
    def fake_steps(*args,batch_stream,**kwargs):
        n=0
        for pair in batch_stream:
            assert sum(map(len,pair))==64
            assert len(pair[1]) in (21,22)
            n+=1
        assert n==args[3]
        return dict(steps=n)
    def fake_score(model,cur,rng,helper):
        for pool in cur:yield rng.choice(800,800)
    def pool(t,r):
        o=np.arange(800)
        return SimpleNamespace(order=o,rows=o,file=np.zeros(800,int),paths=[None],ids=[(r,0,t,i) for i in o])
    import unittest.mock as mock
    with mock.patch.object(mt,'train_steps',side_effect=fake_steps),mock.patch.object(learner,'rescore',side_effect=fake_score):
        for r in (1,2,3,5,9,16,24):
            current=[pool(t,r) for t in range(3)]
            past=[[pool(t,k) for t in range(3)] for k in range(r-1,0,-1)]
            plan=heavy_replay_plan(r,1);cursors=[]
            for b,quota in enumerate(plan.blocks):
                log=[]
                learner.learn_block(None,None,current,past,quota,42+100*r+b,cursors=cursors,offset=(b+r-1)%3,draw_log=log)
                assert len(log)==sum(quota)
                assert len({x[:4] for x in log if x[5]=='guaranteed'})==2400
                assert len([x for x in log if x[5]=='priority'])==2400
                assert all(sum(1 for x in log if x[0]==r-i)==n for i,n in enumerate(quota))
    print('simulated 35 blocks, all priorities and replay sources passed')
def test_io(folder,device):
    pools=[test_storage(folder,t) for t in TASKS]
    def examples():
        for _ in range(3):
            group=[[learner.item(p,i%20) for i in range(21+(t==2))] for t,p in enumerate(pools)]
            yield group[0]+group[1],group[2]
    actor,_=model_for_round(0,device)
    opt=mt.optimizer(actor)
    actor.train()
    tic=time.monotonic()
    for j,pair in enumerate(mt.prefetch(examples(),torch.device(device))):
        actor.zero_grad(set_to_none=True)
        for k,part in enumerate(pair):
            indices=part['rgb'][:,:,0,0,0,0].detach().cpu().numpy()
            np.testing.assert_array_equal(indices[0],np.zeros(4,dtype=int))
            assert (np.diff(indices,axis=1)>=0).all()
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=True):
                val=actor.losses(part).sum(0)/64
            assert torch.isfinite(val).all()
            val.sum().backward()
        norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
        assert all(p.grad is not None for p in actor.parameters())
        print('synthetic batch',j,'norm',float(norm),'MiB',int(torch.cuda.max_memory_allocated()/2**20))
    assert not opt.state
    weightfile=folder/'check.pt'
    sha=checkpoint(weightfile,actor,opt,0,0,0,'synthetic',[])
    assert digest(weightfile)==sha
    obj=torch.load(weightfile,map_location='cpu',weights_only=True,mmap=True)
    assert not obj['opt']['state'] and obj['gate']==0
    assert not opt.state
    return dict(peak_mb=int(torch.cuda.max_memory_allocated()/2**20),draw_schedule_blocks=35,
            synthetic_samples=192,optimizer_updates=0,collection=False,seconds=round(time.monotonic()-tic,3))
if __name__=='__main__':
    torch.manual_seed(42);torch.set_num_threads(2)
    test_draws()
    with tempfile.TemporaryDirectory(dir=ROOT/'reports') as d:
        info=test_io(Path(d),'cuda:0')
    write(ROOT/'reports'/'pipeline-check.json',info)
    print(info)
