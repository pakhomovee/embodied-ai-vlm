"""Independent monitoring of the realized student feedback in each new round."""
from collections import Counter
import sys
import numpy as np
from scripts.common import CODE, ROOT, RUN, TASKS, block, read, write, guard
from so101.trainer.motor import CONDITIONS, reconstruct
from so101.trainer.parallel import _targets
import json

def validate_teacher(path,z,delay):
    """Check both expert step limits after accounting for pending student commands."""
    cap = _targets().slew[:5]
    lo,hi = _targets().lower[:5],_targets().upper[:5]
    a,b = z['a'],z['b']
    x = np.load(path,allow_pickle=False)
    q = x['target'][...,:5]*a+b
    anchor = np.concatenate((x['previous'][:,None],q[:,:-1]),axis=1)
    if delay:
        d,queue = reconstruct(json.loads(str(z['row']))['motor'],z['issued'],z['commands'])
        assert d==delay
        pending = queue[z['steps'][:,None]+np.arange(d)]
        anchor[:,1:d+1] = np.clip(pending,np.maximum(lo,a*lo+b),np.minimum(hi,a*hi+b))
    assert (np.abs(q-anchor)[x['mask']]<=np.minimum(cap,cap*a)+.001).all(),path
    return len(x)


def stats(r):
    by_slice={}
    checked=0
    for mode in CONDITIONS:
        for t in TASKS:
            by_slice[mode,t]=dict(tracking=[],bias=[],change=[],aligned=[],clips=0,targets=0,episodes=0,wins=0,base_wins=0,bases=0,windows=0)
    for b in range(5):
        folder=block(r,b)
        m=read(folder/'manifest.json')
        assert m['run']==RUN and m['round']==r and m['block']==b
        for row in m['episodes']:
            a=by_slice[row['condition'],row['task']]
            a['episodes']+=1
            a['wins']+=int(row['outcome']=='success')
            if row['base']==row['seed']:
                a['bases']+=1
                a['base_wins']+=int(row['outcome']=='success')
            a['clips']+=row['clipped'];a['targets']+=row['targets'];a['windows']+=row['n']
            with np.load((folder/row['file']).with_suffix('.npz'),allow_pickle=False) as z:
                checked+=validate_teacher(folder/row['file'],z,row['delay'])
                # obs[i] is q[i+1]. Convert to physical degrees, including sensor error.
                q=z['observations']*z['a']+z['b']
                sent=z['issued'][:,:,:5]
                if len(sent)<5:continue
                gap=q[3:]-sent[:-3]
                lag=row['delay']
                ref=q[lag:]-sent[:len(q)-lag]
                for k,y in [('tracking',gap),('change',np.diff(gap,axis=0)),('bias',np.median(gap,axis=0)),('aligned',ref)]:
                    a[k].append(y.reshape(-1,5))
    metrics=['tracking','change','bias','aligned']
    out={}
    for mode in CONDITIONS:
        tasks=out[mode]={}
        for t in TASKS:
            a=by_slice[mode,t]
            dest=tasks[t]={k:v for k,v in a.items() if k not in metrics}
            dest['saturation']=round(a['clips']/a['targets'],7)
            for k in metrics:
                dest[k]=np.round(np.percentile(abs(np.concatenate(a[k])),95,axis=0),4).tolist() if a[k] else None
    for mode,group in out.items():
        print(mode,{k:(d['base_wins'],d['bases'],d['episodes'],d['saturation']) for k,d in group.items()})
    assert checked==12000
    print('Verified original teacher limits at',checked,'decisions')
    write(ROOT/'reports'/f'domains-{r:04d}.json',dict(round=r,run=RUN,teacher_windows_checked=checked,metrics=out))
if __name__=='__main__':
    guard()
    stats(int(sys.argv[1]))
