"""Condition tracking-error changes on command range over the preceding 8 intervals."""
import csv,sys,numpy as np
from robust import data,ROOT,COMMIT,TASKS,JOINTS,OUT,write

def parts(u,q):
    assert len(u)==len(q) and u.shape==q[:,0].shape
    # q[i] is measured one tick after u[i]. A four-tick residual uses u[i-3].
    ds=(q[8:]-q[7:-1])-(u[5:-3]-u[4:-4])[:,None]
    np.testing.assert_allclose(ds,np.diff(q[3:]-u[:-3,None],axis=0)[4:],atol=1e-4)
    span=np.ptp(np.lib.stride_tricks.sliding_window_view(u,9,axis=0),axis=-1)
    assert ds[:,0].shape==span.shape
    return span,ds

def run(first,last):
    rows=[]
    for t in TASKS:
        a=[parts(u.astype(float),q.astype(float)) for u,q in data(t,first,last) if len(u)>=9]
        ids=np.repeat(np.arange(len(a)),[len(p[0]) for p in a])
        x,y=[np.concatenate(p) for p in zip(*a)]
        for i,arm in enumerate(('left','right') if t=='sort' else ('right',)):
            for j,joint in enumerate(JOINTS):
                for cond,m in [('steady',x[:,i,j]<=1),('moving',x[:,i,j]>1)]:
                    count=int(m.sum())
                    episodes=int(len(np.unique(ids[m])))
                    if not count:continue
                    pair=np.percentile(np.abs(y[m,:,i,j]),95,axis=0)
                    rows.append(dict(first=first,last=last,task=t,arm=arm,joint=joint,commands=cond,
                        episodes=episodes,ticks=count,substantial=bool(episodes>=10 and count>=300),
                        p95_change_training_deg=float(pair[0]),p95_change_latest_deg=float(pair[1]),
                        ratio=float(pair[0]/max(pair[1],1.e-8))))
    summary={}
    for cond in ('steady','moving'):
        values=[r for r in rows if r['commands']==cond and r['substantial']]
        w=min(values,key=lambda x:x['ratio'])
        summary[cond]=dict(n=len(values),covered=sum(r['ratio']>=1 for r in values),
            twice=sum(r['ratio']>=2 for r in values),minimum=w['ratio'],
            limiting=' '.join(w[k] for k in ['task','arm','joint']))
        print(cond,summary[cond])
    write(ROOT/'reports'/f'slew-{first:04d}-{last:04d}.json',dict(summary=summary,rows=rows,sim_commit=COMMIT))
    with (OUT/'DAgger-command-variation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
