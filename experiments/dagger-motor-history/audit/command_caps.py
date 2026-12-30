"""Audit the first command at each recorded decision, offline and on CPU."""
import csv, os
import numpy as np
import yaml
from scripts.common import CODE, ROOT, block, read

OUT=CODE.parents[1]/'outputs'
cfg=yaml.safe_load((CODE/'configs/training.yaml').read_text())['targets']
evaluation=read(CODE.parent/'project/runs/mt06/ec79519d/config.json')['targets']
for field in ('lower','upper','slew'):
    assert cfg[field]==evaluation[field]
low,high,rate=(np.asarray(cfg[k][:5],np.float32) for k in ('lower','upper','slew'))
assert rate.tolist()==[3,4,4,3,3]

def run(r):
    groups={}
    for b in range(5):
        folder=block(r,b)
        for z in read(folder/'manifest.json')['episodes']:
            path=folder/z['file']
            x=np.load(path,allow_pickle=False)
            t=np.asarray(z['decisions'])
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as rec:
                assert np.array_equal(t,rec['steps'])
                issued=rec['issued'][:,:,:5]
                prev=np.concatenate((rec['initial'][None,:,:5],issued))
                np.testing.assert_array_equal(prev[t],x['previous'])
                student=issued[t]
            n,arms=x['gain'].shape[:2]
            # One valid branch start per decision and arm. Preserve the arm ordering.
            for j in range(arms):
                groups.setdefault(z['condition'],[]).append(dict(seed=np.full(n,z['seed']),
                    step=t,arm=np.full(n,'left' if arms==2 and not j else 'right'),
                    task=np.full(n,z['task']),prev=x['previous'][:,j],gain=x['gain'][:,j],
                    offset=x['cal_offset'][:,j],bias=x['bias'][:,j],d=x['delay'],
                    raw=x['target'][:,0,j,:5],student=student[:,j],
                    target=x['target'][np.arange(n),x['delay'],j,:5],
                    ok=x['mask'][np.arange(n),x['delay']],limits=x['limits'][:,j]))
    rows=[]
    for condition in ('clean','moderate','stress'):
        entries=groups[condition]
        v={k:np.concatenate([z[k] for z in entries]) for k in entries[0]}
        a,offset,prev,bias,ok,d=(v[k] for k in ('gain','offset','prev','bias','ok','d'))
        assert np.all(a>0)
        lo,hi=np.moveaxis(v['limits'],-1,0)
        raw=v['raw']*a+offset
        desired=v['target']*a+offset
        # Exact one-step feasible interval of execution_loss, even knowing the motor bias.
        lower=np.maximum(np.maximum(np.maximum(low,low*a+offset),lo),prev-rate*a)
        upper=np.minimum(np.minimum(np.minimum(high,high*a+offset),hi),prev+rate*a)
        assert np.all(lower<=upper+.0001)
        umin=np.clip(lower+bias,lo,hi)
        umax=np.clip(upper+bias,lo,hi)
        error=np.abs(desired-np.clip(desired,umin,umax))
        hit=error>.001
        # These are pre-disturbance target increments in reported degrees.
        teacher_delta=np.abs((raw-prev)/a)
        learner_delta=np.abs((v['student']-prev)/a)
        for j in range(5):
            rows.append(dict(collection=r,actor=r-1,condition=condition,joint=j,
                samples=len(a),teacher_over=int((teacher_delta[:,j]>rate[j]+.001).sum()),
                student_over=int((learner_delta[:,j]>rate[j]+.001).sum()),
                teacher_at_cap=int((np.abs(teacher_delta[:,j]-rate[j])<.001).sum()),
                student_at_cap=int((np.abs(learner_delta[:,j]-rate[j])<.001).sum()),
                valid=int(ok.sum()),unreachable=int(hit[ok,j].sum()),
                unreachable_by_1deg=int((error[ok,j]>1).sum()),
                d0=int((ok&(d==0)).sum()),d0_unreachable=int((hit[:,j]&ok&(d==0)).sum()),
                max_gap=float(error[ok,j].max())))
    return rows

def probe():
    """Hold all outputs except the first shoulder command fixed. Never update weights."""
    import torch
    from scripts.common import model_for_round,ckpt,digest
    from so101.trainer.multitask import _load
    torch.set_num_threads(1)
    assert digest(ckpt(21))==read(ROOT/'reports/train-0021.json')['sha256']
    net,_=model_for_round(21,'cpu')
    net.requires_grad_(False).eval()
    p=block(22,1)/'lift/104404033.npy'
    with np.load(p.with_suffix('.npz')) as z:
        i=int(np.where(z['steps']==0)[0][0])
        u=z['issued'][0,0,1]
    row=np.load(p,allow_pickle=False)[i]
    assert row['delay']==0 and not row['motor'].any()
    b=_load([(p.with_suffix('.rgb'),row)],1,False)
    a,o,prev,bias=[float(row[key][0,1]) for key in ['gain','cal_offset','previous','bias']]
    base=(prev-o)/a
    target=float(row['target'][0,0,1])
    with torch.no_grad():
        pred=net(b['rgb'],b['states'],b['task'],motor=b['motor'])[0]
    print('Reported degree changes',dict(teacher=target-base,bias=bias/a,needed=target-base-bias/a,
          raw=pred[0,0,0,1].item()-base,issued=float((u-prev)/a)))
    results=[]
    for val in (4,8,16,40):
        x=pred.detach().clone()
        x[0,0,0,1]=base+val
        x.requires_grad_(True)
        loss=net.execution_loss(x,b)
        g,=torch.autograd.grad(loss.sum(),x)
        results.append((val,loss.item(),g[0,0,0,1].item()))
    assert all(v[1:]==results[0][1:] and v[2]<0 for v in results)
    print('Delta, loss, gradient',results)

if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    allrows=[]
    for r in [1,10,15,20,21,22]:
        rows=run(r)
        allrows+=rows
        print(r,'teacher/student over cap',sum(z['teacher_over'] for z in rows),
              sum(z['student_over'] for z in rows),'shoulder counts',
              [(x['valid'],x['unreachable'],x['teacher_at_cap'],x['student_at_cap']) for x in rows if x['joint']==1],flush=True)
    probe()
    with (OUT/'DAgger-command-caps.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
