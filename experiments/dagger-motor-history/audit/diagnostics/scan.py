"""Audit every real buffer entry and the actual training draw IDs on CPU.
Distances use degrees. 'At' is a boundary diagnostic, not proof of clipping.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,csv,json
import numpy as np
import torch
from scripts.common import CODE,ROOT,PARENT_ROOT,FORK,block,read,digest,run_id,TASKS,ckpt,model_for_round
from so101.trainer.motor import reconstruct
from so101.trainer.parallel import _targets
from so101.trainer.replay_schedule import heavy_replay_plan
HERE=Path(__file__).resolve().parent
tol=.001
targets=_targets()
low,high,cap=(x[:5] for x in [targets.lower,targets.upper,targets.slew])
def add(c,items):
    for n,x in items.items():c[n]+=int(x)
def main(last):
    torch.set_num_threads(1)
    groups=defaultdict(Counter)
    actor,_=model_for_round(9,'cpu')
    plan=heavy_replay_plan(10,1)
    trace=Counter()
    for b in range(5):
        log=ROOT/f'reports/draws-0010-{b}.npy'
        assert digest(log)==read(ROOT/f'reports/train-0010-block-{b}.json')['trace']
        draws=np.load(log)
        assert Counter(draws[:,0])==Counter(dict(zip(range(10,0,-1),plan.blocks[b])))
        for r,bi,seed,t,task,kind in draws:
            assert (kind==2)==(r<=9) and (r!=10 or b==bi)
            trace[(r,bi,seed,t,task)]+=1
    loss_max=0.
    new_limits=0
    for r in range(1,last+1):
        expected=digest(ckpt(r-1)) if r>1 else read(PARENT_ROOT/'run.json')['initialized']
        for b in range(5):
            folder=block(r,b)
            meta=read(folder/'manifest.json')
            assert meta['run']==run_id(r) and meta['parent']==expected and meta['actor_index']==0
            for z in meta['episodes']:
                path=folder/z['file']
                assert digest(path)==z['sha256']
                x=np.load(path,allow_pickle=False)
                task=z['task']
                assert len(x)==z['n'] and (x['task']==TASKS.index(task)).all()
                with np.load(path.with_suffix('.npz'),allow_pickle=False) as y:
                    row=json.loads(str(y['row']))
                    t=y['steps']
                    issued=y['issued']
                    prev=np.concatenate([y['initial'][None],issued])
                    assert np.array_equal(x['previous'],prev[t,:,:5])
                    a,o=y['a'],y['b']
                    assert np.array_equal(t,z['decisions'])
                    lag,pending=reconstruct(row['motor'],issued,y['commands'])
                    assert (x['delay']==lag).all() and (x['bias']==row['motor']['bias']).all()
                    assert (x['gain']==a.astype('f')).all() and (x['cal_offset']==o.astype('f')).all()
                    assert (x['limits']==np.array(row['motor']['limits'],dtype='f')[:,:5]).all()
                    obs=y['observations']
                    h=x['motor']
                    idx=t[:,None]+np.arange(-16,0)
                    keep=idx>=0
                    assert np.array_equal(h[...,10].astype(bool),np.broadcast_to(keep[:,None],h.shape[:-1]))
                    assert not np.any(h.transpose(0,2,1,3)[~keep])
                    reported=((issued[:,:,:5]-o)/a).astype('f')
                    assert np.array_equal(h.transpose(0,2,1,3)[keep][:,:,:5],reported[idx[keep]])
                    assert np.array_equal(h.transpose(0,2,1,3)[keep][:,:,5:10],obs[idx[keep]])
                    assert np.array_equal(x['states'][t>0,-1,:,:5],obs[t[t>0]-1])
                assert (a>0).all()
                # Rebuild the exact previous command the teacher used, including queued actions.
                mask=x['mask']
                assert mask[:,0].all() and not ((~mask[:,:-1])&mask[:,1:]).any()
                assert np.isin(x['target'][...,5],[0,1]).all()
                physical=x['target'][...,:5]*a+o
                anchor=np.concatenate([x['previous'][:,None],physical[:,:-1]],axis=1)
                if lag:
                    anchor[:,1:lag+1]=np.clip(pending[t[:,None]+np.arange(lag)],np.maximum(low,a*low+o),np.minimum(high,a*high+o))
                distance=np.abs(physical-anchor)
                margin=distance-np.minimum(cap,cap*a)
                first=margin[:,0]
                # A parent sample can bind either the physical or reported cap.
                issued_diff=np.abs(issued[t,:,:5]-x['previous'])/a
                valid=mask[:,lag:]
                diff=margin[:,lag:]
                lo,hi=x['limits'][0,...,0],x['limits'][0,...,1]
                lower=np.maximum(np.maximum(low,a*low+o),lo)
                upper=np.minimum(np.minimum(high,a*high+o),hi)
                assert (lower<=upper).all()
                assert (issued[:,:,:5]>=lower-tol).all() and (issued[:,:,:5]<=upper+tol).all()
                assert (physical[mask]>=lower-tol).all() and (physical[mask]<=upper+tol).all()
                if r<=9:
                    assert (margin[mask]<=tol).all(),(r,path,margin[mask].max())
                    assert (issued_diff<=cap+tol).all()
                else:
                    assert (margin[mask]<=tol).all(),(r,path,margin[mask].max())
                    new_limits+=int((issued_diff>cap+tol).sum())
                # Independent fixed-lag solution, computed in double precision. Verify using production loss.
                desired=physical[:,lag:]
                required=np.clip(desired-x['bias'][:,None],lower,upper)
                command=(required-o)/a
                v=valid[:,0]
                step=np.abs((required[:,0]-x['previous'])/a)
                too_big=(step>cap+tol)&v[:,None,None]
                stack=np.zeros_like(x['target'])
                stack[:,:30-lag,:,:5]=command
                batch={k:torch.from_numpy(x[k].copy()) for k in ('target','mask','limits','gain','cal_offset','bias','delay')}
                with torch.no_grad():
                    actual=actor.execution_loss(torch.from_numpy(stack),batch)
                    err=actual.max().item()
                    assert err<1e-6,(r,path,err)
                    loss_max=max(err,loss_max)
                drawn=np.array([trace.pop((r,b,z['seed'],int(t0),TASKS.index(task)),0) for t0 in t])
                if r==10:assert (drawn>=1).all()
                c=groups[r,task]
                boundary=(np.abs(diff)<=tol)&valid[:,:,None,None]
                above=(diff>tol)&valid[:,:,None,None]
                add(c,dict(episodes=1,windows=len(x),empty=(~v).sum(),drawn=drawn.sum(),
                    supervised=valid.sum()*a.size,at=boundary.sum(),over=above.sum(),
                    windows_at=boundary.any((1,2,3)).sum(),windows_over=above.any((1,2,3)).sum(),
                    draws_at=drawn@boundary.any((1,2,3)),draws_over=drawn@above.any((1,2,3)),
                    first_total=v.sum()*a.size,first_cmd_over=too_big.sum(),first_issued_over=(issued_diff>cap+tol).sum(),
                    first_at=boundary[:,0].sum(),first_over=above[:,0].sum(),raw0_total=first.size,
                    raw0_at=(abs(first)<=tol).sum(),raw0_over=(first>tol).sum(),
                    blocked=((abs(np.clip(required[:,0]+x['bias'],lo,hi)-desired[:,0])>tol)&v[:,None,None]).sum(),
                    draws_first_cmd_over=drawn@too_big.reshape(len(x),-1).sum(1),draws_first_total=drawn@v*a.size))
        print('verified',r,'max feasible loss',loss_max,flush=True)
    assert not trace
    name=HERE/f'scan-{last}.csv'
    with name.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['round','task',*next(iter(groups.values())).keys()])
        writer.writeheader()
        for (r,t),c in groups.items():writer.writerow(dict(c,round=r,task=t))
    print(name,'new issued over old cap',new_limits)
    for start,end in [(1,9),(10,last)]:
        print(start,end,dict(sum([c for (r,t),c in groups.items() if start<=r<=end],Counter())))
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]))
