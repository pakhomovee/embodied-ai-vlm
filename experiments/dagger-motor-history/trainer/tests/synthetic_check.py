"""No teacher labels, weight changes, stored trajectories or training data."""
import torch, numpy as np, json
from scripts.common import *
from scripts.collect import base_jobs, domain, PROFILE
from so101.trainer.motor import *
from so101.trainer.replay_schedule import heavy_replay_plan
from so101.trainer.multitask import BatchPolicy, optimizer
from so101.data.multitask_windows import window_dtype
from collections import Counter

def test_schedules():
    seen=set()
    for r in range(1,16):
        plan=heavy_replay_plan(r,1)
        assert sum(q[0] for q in plan.blocks)==24000
        assert sum(map(sum,plan.blocks))==64*plan.steps
        for b in range(5):
            jobs=list(base_jobs(r,b))
            for t in TASKS:
                group=[j for j in jobs if j[0]==t]
                assert Counter(z[2] for z in group)==dict(clean=12,moderate=20,stress=8)
                assert Counter(domain.tier(z[1],PROFILE) for z in group)==Counter(dict(zip(domain.TIERS,domain.MIXES[PROFILE])))
            assert all(j[1] not in seen for j in jobs)
            seen.update(j[1] for j in jobs)
    assert len(seen)==9000
    return len(seen)

def test_motor():
    count=0
    for arms in (1,2):
        initial=np.full((arms,6),.5,np.float32)
        lim=np.broadcast_to(np.array([-70.,70.]),(arms,6,2))
        for condition in CONDITIONS:
            delays=set()
            for seed in range(100):
                ex=Execution(seed,condition,lim,initial,50)
                delays.add(ex.delay)
                commands=np.random.default_rng(seed).uniform(-95,95,(50,arms,6)).astype(np.float32)
                executed=np.stack([ex.apply(t,p) for t,p in enumerate(commands)])
                lag,queue=reconstruct(ex.summary(),ex.issued,executed)
                for t in (0,1,5,17,49):
                    alt=ex.issued.copy();alt[t:]=0
                    prefix=np.concatenate([np.repeat(initial[None],lag,0),alt],axis=0)
                    scheduled=np.clip(prefix[:,:,:5]+ex.bias+ex.error[:len(prefix)],-70,70)
                    np.testing.assert_array_equal(scheduled[t:t+lag],queue[t:t+lag])
                count+=len(commands)
            assert delays==({0} if condition=='clean' else set(range(5)))
    return count

def mock_batch(n,arms,device):
    data=np.zeros(n,window_dtype(arms))
    data['task']=np.arange(n)%2 if arms==1 else 2
    data['states'][:]=0;data['mask']=True
    data['motor'][:,:,:,:10]=np.random.default_rng(42).normal(0.,6.,(n,arms,16,10))
    data['motor'][:,:,:,10]=1.
    data['gain']=1.;data['limits'][...,0]=-70;data['limits'][...,1]=70
    data['delay']=np.arange(n)%5;data['bias']=1.5
    data['visible']=True;data['object_mask']=True
    x={k:torch.from_numpy(data[k].copy()).to(device) for k in data.dtype.names if k!='frame'}
    x['rgb']=torch.randint(0,256,(n,4,arms+1,144,192,3),device=device,dtype=torch.uint8)
    return x

def test_model(device):
    model,_=model_for_round(0,device)
    assert model.motor.gate.item()==0
    opt=optimizer(model)
    assert not opt.state and [g['lr'] for g in opt.param_groups]==[1e-6,1e-5,1e-4]
    for arms in (1,2):
        batch=mock_batch(6,arms,device)
        # Analytical case with 4-tick delay. Command + 1.5 degree bias
        # should hit the reference 4 ticks later. Ignore post-terminal labels.
        batch['delay'][:]=4
        batch['gain'][:]=1.05;batch['cal_offset'][:]=2
        pred=torch.zeros_like(batch['target'])
        pred[..., :5]=torch.arange(30,device=device)[None,:,None,None]*.3
        batch['target'][:,4:,:,:5]=pred[:,:26,:,:5]+1.5/1.05
        batch['target'][:,:4,:,:5]=88
        assert model.execution_loss(pred,batch).max().item()<1e-6
        batch['mask'][:,10:]=False;batch['target'][:,10:,:,:5]=1000
        assert model.execution_loss(pred,batch).max().item()<1e-6
        pred[:,3,:,0]+=1
        assert model.execution_loss(pred,batch).min().item()>0
        batch['delay'][:]=0;batch['target'][:]=0
        assert model.execution_loss(torch.zeros_like(pred),batch).min().item()>0
        batch['bias'][:]=0
        assert model.execution_loss(torch.zeros_like(pred),batch).max().item()<1e-6
        model.eval()
        with torch.no_grad():
            base=model(batch['rgb'],batch['states'],batch['task'],batch['motor'])[0]
            model.motor.gate.fill_(.1)
            active=model(batch['rgb'],batch['states'],batch['task'],batch['motor'])[0]
            assert not torch.equal(active,base)
            model.motor.gate.zero_()
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            loss=model.losses(batch).mean(0)
            assert loss.shape==(6,) and torch.isfinite(loss).all()
        loss.sum().backward()
        assert model.motor.gate.grad.abs()>0
        assert model.motor.cell.weight_ih.grad.abs().sum()>0
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        print('gradient check',arms,'arms gate',float(model.motor.gate.grad),'aux',float(model.motor.cell.weight_ih.grad.norm()))
        model.zero_grad(set_to_none=True)
    assert not opt.state and model.motor.gate.item()==0
    policy=BatchPolicy(model,graphs=device=='cuda')
    for arms in [1,2]:
        for i in range(3):
            requests=[(j,0 if arms==1 else 2,i*5,np.full((arms+1,144,192,3),127,np.uint8),
                       np.zeros((arms,183),np.float32)) for j in range(1 if arms==1 else 3)]
            plans=policy(requests)
            assert plans.shape==(len(requests),5,arms,6) and np.isfinite(plans).all()
    print(device,'history, loss, gradients, and batched inference passed')

if __name__=='__main__':
    import sys
    torch.set_num_threads(3)
    torch.manual_seed(42)
    device=sys.argv[1]
    z=dict(schedule_seeds=test_schedules(),simulated_motor_ticks=test_motor())
    print(z,flush=True)
    test_model(device)
    z.update(device=device,passed=True,optimizer_updates=0)
    write(ROOT/'reports'/f'synthetic-{device}.json',z)
