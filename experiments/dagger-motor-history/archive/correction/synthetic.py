"""Known response tests. No computer-vision policy, simulator state or task data."""
from correction.compensation import Align
from scripts.common import ROOT,write
import numpy as np
def probe(delay,mode,n,seed=234):
    rng=np.random.default_rng([seed,delay,n])
    # Piecewise-smooth random velocities, one or two arms.
    speed=rng.uniform(-1.8,1.8,(36,n,5)).repeat(5,0)
    nominal=np.concatenate([np.zeros((1,n,5)),np.cumsum(speed,axis=0)])
    y=nominal[np.maximum(0,np.arange(len(nominal))-delay)]
    bias=np.array([2.,-3.,1.,-.8,4.])[None]
    if mode=='bias':y[1:]+=bias
    if mode=='noise':y[1:]+=rng.normal(0,.15,y[1:].shape)
    if mode=='stall':y[61:]=y[60]
    if mode=='backlash':
        for i in range(1,len(y)):y[i]=np.clip(y[i-1],y[i]-1,y[i]+1)
    if mode=='slow':
        for i in range(1,len(y)):y[i]=.60*y[i-1]+.4*y[i]
    if mode=='varying':
        for i in range(1,len(y)):
            alpha=.65+.3*np.cos(.2*i)
            y[i]=alpha*y[i-1]+(1-alpha)*y[i]
    reg=Align(nominal[0])
    update=[];lags=[]
    for i in range(1,len(y)):
        update.append(reg.update(nominal[i],y[i]))
        lags.append(-1 if reg.lag is None else reg.lag)
    x=np.stack(update)
    err=np.abs(x[40:]+(bias if mode=='bias' else 0))
    assert np.isfinite(x).all() and np.max(np.abs(x))<=5.
    return dict(mean=float(err.mean()),p95=float(np.quantile(err,.95)),max=float(np.max(np.abs(x))),
                correct=float(np.mean(np.asarray(lags[40:])==delay)))
if __name__=='__main__':
    output={}
    for mode in ['pure','bias','noise','backlash','slow','varying','stall']:
        rows=[probe(d,mode,n) for d in range(9) for n in (1,2)]
        result={k:round(float(np.mean([r[k] for r in rows])),5) for k in rows[0]}
        result['peak']=round(max(r['max'] for r in rows),5)
        output[mode]=result
        print(mode,result)
    write(ROOT/'reports/correction-synthetic.json',output)
