"""Read only completed round-11 blocks. Compare two prior checkpoints and an ablation on the same inputs."""
from scripts.common import block, digest, read, model_for_round, ckpt, TASKS
from scripts.domains import validate_teacher
from scripts.collect import check_block
from so101.trainer.multitask import _load
from so101.trainer.motor import reconstruct
import numpy as np, torch, json, csv, sys
from pathlib import Path
from collections import defaultdict,Counter
torch.set_num_threads(2)
BASE=Path(__file__).resolve().parent
count=int(sys.argv[1])
rng=np.random.default_rng(31011)
records=[]
examples=defaultdict(list)
def slices():
    groups=defaultdict(list)
    seen=set()
    for bid in range(count):
        root=block(11,bid)
        m=read(root/'manifest.json')
        check_block(m,11,bid,digest(ckpt(10)))
        for z in m['episodes']:
            path=root/z['file']
            assert digest(path)==z['sha256']
            assert z['seed'] not in seen
            seen.add(z['seed'])
            x=np.load(path)
            with np.load(path.with_suffix('.npz')) as y:
                meta=json.loads(str(y['row']))
                issued,obs,t=y['issued'],y['observations'],y['steps']
                d,_=reconstruct(meta['motor'],issued,y['commands'])
                assert validate_teacher(path,y,d)==len(x)
                assert np.array_equal(t,z['decisions'])
                assert np.all(x['delay']==d) and np.all(x['bias']==meta['motor']['bias'])
                n=t[:,None]+np.arange(-16,0)
                valid=n>=0
                h=x['motor'].transpose(0,2,1,3)
                assert np.all(h[...,10]==valid[...,None]) and not h[~valid].any()
                reported=((issued[:,:,:5]-y['b'])/y['a']).astype('f')
                assert np.array_equal(h[valid][...,:5],reported[n[valid]])
                assert np.array_equal(h[valid][...,5:10],obs[n[valid]])
                assert np.array_equal(x['states'][t>0,-1,:,:5],obs[t[t>0]-1])
                assert np.array_equal(x['previous'],np.r_[y['initial'][None],issued][t,:,:5])
                # Check the actual student jaw commands against the calibrated decoder at every tick.
                limits=np.asarray(meta['motor']['limits'])
                l,u=limits[:,5,0],limits[:,5,1]
                pct=(u-l)/100
                old=np.r_[y['initial'][None],issued[:-1]][...,5]
                close=np.clip(np.maximum(l+10*pct,old-10*pct),l,u)
                opened=np.clip(np.minimum(l+48*pct,old+10*pct),l,u)
                cmd=issued[...,5]
                assert np.all(np.minimum(abs(cmd-close),abs(cmd-opened))<.001)
                assert np.array_equal(x['states'][t>0,-1,:,6],(abs(cmd-close)<.001)[t[t>0]-1])
            task=z['task']
            groups[task].append((x,z['condition']))
            if z['base']==z['seed']:
                eligible=np.flatnonzero((t>=5)&x['mask'][:,d])
                if len(eligible):
                    i=rng.choice(eligible)
                    examples[task].append((path.with_suffix('.rgb'),x[i],z['condition'],z['seed'],t[i]))
    return groups
@torch.inference_mode()
def run():
    groups=slices()
    print('verified',sum(sum(len(x) for x,c in g) for g in groups.values()),'decisions')
    models={r:model_for_round(r,'cpu')[0].eval() for r in (9,10)}
    aux=[]
    for task,items in groups.items():
        x=np.concatenate([entry for entry,_ in items])
        cond=np.concatenate([[mode]*len(entry) for entry,mode in items])
        ready=x['motor'][:,0,:,10].sum(-1)>=5
        for r,model in models.items():
            history=torch.from_numpy(x['motor'].copy())
            z=model.motor(history)[1]
            bias=model.motor.bias_head(z).numpy()*5
            pred=model.motor.delay_head(z).mean(1).argmax(-1).numpy()
            for i in np.flatnonzero(ready):
                aux.append(dict(r=r,task=task,condition=cond[i],lag=x['delay'][i],pred=pred[i],bias_mae=abs(bias[i]-x['bias'][i]).mean(),baseline=abs(x['bias'][i]).mean()))
    for c in ['clean','moderate','stress']:
        for r in models:
            rows=[row for row in aux if row['condition']==c and row['r']==r]
            print(r,c,len(rows),'bias MAE, zero baseline, delay accuracy, always-zero accuracy',np.round(np.mean([[row['bias_mae'],row['baseline'],row['pred']==row['lag'],row['lag']==0] for row in rows],0),4))
    with (BASE/f'fresh-aux-{count}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(aux[0]));w.writeheader();w.writerows(aux)
    if '--aux-only' in sys.argv:return
    for task,items in examples.items():
        for i in range(0,len(items),8):
            sub=items[i:i+8]
            data=_load([x[:2] for x in sub],2 if task=='sort' else 1,False)
            for r,model in models.items():
                features=model.images(data['rgb'])
                for use in ([True,False] if r==10 else [True]):
                    pred=model.decode(features,data['states'],data['task'],motor=data['motor']*int(use),aux=False)
                    err=model.execution_loss(pred,data).numpy()
                    k=data['mask'][:,:5]
                    mis=(((pred[:,:5,:,5]>0)!=data['target'][:,:5,:,5]).float().mean(-1)*k).sum(-1)/k.sum(-1)
                    a,b=data['gain'],data['cal_offset']
                    lo,hi=data['limits'].unbind(-1)
                    l,h=(model.mid-model.scale)[:5],(model.mid+model.scale)[:5]
                    lower=torch.maximum(lo,torch.maximum(l,l*a+b))
                    upper=torch.minimum(hi,torch.minimum(h,h*a+b))
                    physical=pred[:,:5,:,:5]*a[:,None]+b[:,None]
                    sent=physical.clamp(lower[:,None],upper[:,None])
                    index=torch.arange(5)[None]+data['delay'][:,None]
                    ok=data['mask'].gather(1,index)
                    desired=data['target'][...,:5].gather(1,index[:,:,None,None].expand_as(physical))*a[:,None]+b[:,None]
                    feasible=(desired-data['bias'][:,None]).clamp(lower[:,None],upper[:,None])
                    deg=(abs(sent-feasible).mean((-1,-2))*ok).sum(1)/ok.sum(1)
                    assert torch.isfinite(deg).all()
                    stops=(abs(physical-sent)>.001).float().mean((1,2,3))
                    for e,j,d,v,(_,_,c,s,t) in zip(err,mis.numpy(),deg.numpy(),stops.numpy(),sub):
                        records.append(dict(task=task,r=r,motor=use,condition=c,seed=s,t=t,arm=e,jaw=j,deg=d,stops=v))
        print('compared',task,len(items))
    with (BASE/f'fresh-predictions-{count}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    for task in [*TASKS,'all']:
        for r,use in [(9,True),(10,True),(10,False)]:
            rec=[z for z in records if z['r']==r and z['motor']==use and task in [z['task'],'all']]
            print(task,r,use,len(rec),np.mean([[z['arm'],z['jaw'],z['deg'],z['stops']] for z in rec],axis=0))
run()
