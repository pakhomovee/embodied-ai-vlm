"""Check arm command limits, bias compensation, optimizer and replay ancestry."""
import numpy as np
import torch
from scripts.common import ROOT, PARENT_ROOT, FORK, FORK_SHA, model_for_round, ckpt, block, digest, write
from scripts.train import get_pools
from so101.trainer.multitask import optimizer
from so101.trainer.replay_schedule import heavy_replay_plan
from so101.trainer.parallel import _targets
from so101.data.expert_bc import feasible_command,student_command

def main():
    model, saved=model_for_round(FORK,'cpu')
    opt=optimizer(model)
    opt.load_state_dict(saved['opt'])
    assert digest(ckpt(FORK))==FORK_SHA and saved['updates']==8016
    assert opt.state and all(int(s['step'])==8016 for s in opt.state.values())
    assert block(9,4).is_relative_to(PARENT_ROOT) and block(10,0).is_relative_to(ROOT)
    limits=_targets()
    previous=np.zeros(6,dtype=np.float32)
    request=np.array([25,7.733,-18,15,-48,35],dtype=np.float32)
    issued=limits.demonstration(request, previous)
    np.testing.assert_allclose(issued[:5],np.clip(request[:5],-limits.slew[:5],limits.slew[:5]),atol=2e-5)
    np.testing.assert_allclose(issued[5], limits.slew[5], atol=2e-5)
    for arms in (1,2):
        one=np.ones((arms,5),dtype=np.float32)
        prop=np.tile(request,(arms,1))
        a=one*1.04
        b=one*2.
        accepted=student_command(prop,np.zeros_like(prop),limits,a,b)
        np.testing.assert_array_equal(prop,accepted)
        expert=feasible_command(np.tile(issued,(arms,1)),np.zeros_like(prop),limits,one*.95,b)
        np.testing.assert_allclose(expert[:,:5],np.sign(prop[:,:5])*limits.slew[:5]*.95,atol=2e-5)
        clipped=student_command(prop*1000,np.zeros_like(prop),limits,a,b)
        assert (clipped[:,:5]<=limits.upper[:5]).all() and (clipped[:,:5]>=limits.lower[:5]).all()
        assert ((clipped[:,:5]-b)/a<=limits.upper[:5]+1e-4).all()
        batch=dict(target=torch.zeros(1,30,arms,6),mask=torch.zeros(1,30,dtype=torch.bool),
                   delay=torch.tensor([2]),gain=torch.ones(1,arms,5),cal_offset=torch.zeros(1,arms,5),
                   bias=torch.zeros(1,arms,5),limits=torch.tensor([-70.,70.]).repeat(1,arms,5,1))
        batch['target'][:,2,:,1]=2.896
        batch['mask'][:,2]=True
        batch['bias'][:,:,1]=-4.837
        def probe(value):
            pred=torch.zeros_like(batch['target'])
            pred[:,0,:,1]=value
            pred.requires_grad_()
            loss=model.execution_loss(pred,batch)
            loss.sum().backward()
            return loss.item(),pred.grad[0,0,0,1].item()
        assert probe(4.)[1]<0 and probe(22.45)[1]>0
        assert probe(7.733)[0]<1.e-8
        batch['target'][:,2,:,1]=69
        assert probe(70.)==(0.,0.) and probe(80.)[1]>0
    print('Checked expert, bounds, loss gradient, actor and optimizer',flush=True)
    counts=[]
    for r in range(1,FORK+1):
        pools=get_pools(r,range(5))
        counts.append(sum(len(pool.rows) for pool in pools))
        assert counts[-1]==12000
    plan=heavy_replay_plan(10,1)
    result=dict(sha256=FORK_SHA,restored_updates=saved['updates'],replay_windows=counts,
                quotas_r10_to_r1=list(map(sum,zip(*plan.blocks))),r10_steps=plan.steps)
    write(ROOT/'reports'/'resume-check.json',result)
    print(result)
if __name__=='__main__':main()
