"""Verify the identities of control and paired checks, then export the paired outcomes."""
from pathlib import Path
import csv, numpy as np
from scripts.common import ROOT,read,ckpt,digest
from scripts.coverage_physical import COMMIT, LIMIT, gaps, rollout, observed, compare, counts
from collections import defaultdict
BASE=Path(__file__).resolve().parent
cases={'lift':[0,13,16,28,35],'stack':[22,37,75],'sort':[4,36,93]}

def save(name,rows):
    with (BASE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def check():
    a=BASE/'cases/standard/lift-0.npz'
    b=ROOT/'validation/physical-0010/lift-0.npz'
    with np.load(a) as x,np.load(b) as y:
        assert set(x.files)==set(y.files)
        assert all(np.array_equal(x[k],y[k]) for k in x.files)
        print('bitwise control',x.files)
    assert read(a.with_suffix('.json'))['sha256']==digest(ckpt(10))
    results=[]
    alt=defaultdict(list)
    for r in [9,10]:
        ref=ROOT/f'validation/physical-{r:04d}'
        side=BASE/('cases' if r==10 else 'cases-r9')
        sha=digest(ckpt(r))
        for variant in (['standard','both'] if r==9 else ['standard','angles','jaw','both']):
            root=ref if variant=='standard' else side/variant
            score=defaultdict(int)
            for task,starts in cases.items():
                if task=='sort' and variant in ['angles','jaw']:continue
                for k in starts:
                    path=root/f'{task}-{k}.json'
                    z=read(path)
                    assert z['round']==r and z['case']==k and z['task']==task and z['limit']==LIMIT[task]
                    assert z['sha256']==sha and z['sim_commit']==COMMIT and z['visual']=='ta-rgb-v1'
                    assert z['simulation']=='physical' and z['success']==int(z['reason']=='success')
                    if variant=='standard':
                        assert z['arm_rate_limit'] is None and not z['correction'] and z['actor_index']==0
                    else:
                        assert z['variant']==variant
                        assert np.any(z['wrapper_offsets'])==(variant=='jaw')
                    score[task]+=z['success']
                    row=dict(actor=r,interface=variant,task=task,case=k,steps=z['steps'],reason=z['reason'],
                             red=z['grasp_ticks']['red'],green=z['grasp_ticks']['green'],
                             placed_red=z['placed']['red'],placed_green=z['placed']['green'],
                             left_gap_mm=None,left_jaw_at_min=None,left_gap_at_jaw_below30=None,sha256=sha)
                    with np.load(path.with_suffix('.npz')) as trace:
                        u=trace['action'].reshape(z['steps'],-1,6)
                        if task=='sort':
                            g=trace['gap_mm'][:-1,0]
                            j=u[:,0,5]
                            row.update(left_gap_mm=g.min(),left_jaw_at_min=j[g.argmin()],
                                       left_gap_at_jaw_below30=np.min(g[j<30],initial=np.inf))
                            print(r,variant,k,z['placed'],z['grasp_ticks'],g.min().round(1),j[g.argmin()].round(1))
                        if r==10 and variant=='both':
                            q=np.concatenate((trace['q'][1:].reshape(len(u)-1,-1,6),trace['q_final'][None]))
                            for m,v in gaps(q[:,:,:5],u[:,:,:5]).items():alt[task,m].append(v)
                    results.append(row)
            print(r,variant,dict(score),sum(score.values()))
    save('paired-scores.csv',results)
    data,_,frac=rollout(11)
    print('drive stops',frac)
    for tag,target in [('standard',observed(10)),('both',{k:np.concatenate(v) for k,v in alt.items()})]:
        rows=compare(data,target)
        save('coverage-11-'+tag+'.csv',rows)
        print(tag,counts(rows))
if __name__=='__main__':check()
