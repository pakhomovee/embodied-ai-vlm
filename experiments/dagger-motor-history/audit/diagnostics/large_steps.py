"""Measure first executable target differences from the last issued command in follower degrees."""
from pathlib import Path
from collections import Counter
import csv,sys
import numpy as np
from scripts.common import ROOT,block,read,TASKS,digest,ckpt
from so101.trainer.parallel import _targets
from so101.trainer.motor import reconstruct
HERE=Path(__file__).resolve().parent
def scan(r):
    bounds=_targets()
    totals=Counter()
    trace=Counter()
    rows=[]
    complete_draws=all((ROOT/f'reports/draws-{r:04}-{b}.npy').exists() for b in range(5))
    for b in range(5):
        source=ROOT/f'reports/draws-{r:04}-{b}.npy'
        if complete_draws:
            for s,bi,seed,t,task,kind in np.load(source):
                if s==r:trace[(bi,seed,t)]+=1
        folder=block(r,b)
        if not (folder/'manifest.json').exists():continue
        meta=read(folder/'manifest.json')
        assert meta['parent']==digest(ckpt(r-1))
        for z in meta['episodes']:
            path=folder/z['file']
            assert digest(path)==z['sha256']
            x=np.load(path,allow_pickle=False)
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as f:
                phases,t=f['phases'],f['steps']
                commands=f['issued'][t,:,:5]
                a,o=f['a'],f['b']
                import json
                lag,scheduled=reconstruct(json.loads(str(f['row']))['motor'],f['issued'],f['commands'])
            n=len(t)
            valid=x['mask'][:,lag]
            assert (x['delay']==lag).all()
            required=x['target'][:,lag,:,:5]*a+o-x['bias']
            lo,hi=x['limits'][0,...,0],x['limits'][0,...,1]
            low,high=bounds.lower[:5],bounds.upper[:5]
            lower=np.maximum(np.maximum(low,a*low+o),lo)
            upper=np.minimum(np.minimum(high,a*high+o),hi)
            goal=np.clip(required,lower,upper)
            absdiff=np.abs(goal-x['previous'])
            task=z['task']
            d=absdiff.max((1,2))
            totals['windows',task]+=n
            totals['valid',task]+=int(valid.sum())
            totals['max student',task]=max(totals['max student',task],float(np.abs(commands-x['previous']).max()))
            totals['max goal',task]=max(totals['max goal',task],float(d[valid].max(initial=0)))
            totals['draws',task]+=sum(trace[b,z['seed'],s] for s in t)
            totals['ep with large',task]+=int(any((d>90)&valid))
            for j in np.flatnonzero((d>90)&valid):
                arm,idx=np.unravel_index(np.argmax(absdiff[j]),absdiff[j].shape)
                draws=trace[b,z['seed'],t[j]]
                totals['large',task]+=1
                totals['large draws',task]+=draws
                totals['by phase',task,idx,phases[j,lag,arm],t[j]+lag>=240]+=1
                rows.append(dict(task=task,seed=z['seed'],condition=z['condition'],step=t[j],lag=lag,phase=phases[j,lag,arm],joint=idx,previous=x['previous'][j,arm,idx],goal=goal[j,arm,idx],issued=commands[j,arm,idx],delta=d[j],draws=draws if complete_draws else None))
    print(r,totals)
    if rows:
        print('max',max(rows,key=lambda q:q['delta']))
        print('example',[z for z in rows if z['seed']==102016029 and z['step']==245])
        with (HERE/f'large-{r}.csv').open('w',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
if __name__=='__main__':
    for s in sys.argv[1:]:scan(int(s))
