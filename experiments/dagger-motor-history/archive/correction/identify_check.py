"""Closed-loop probes on independently generated first-order actuators."""
from scripts.common import write,ROOT
from correction.identify import Online
import numpy as np,time
def simulate(kind,delay,n,seed=734):
    rng=np.random.default_rng([seed,delay,n])
    N=140
    c=Online([5]*5)
    start=np.zeros((n,6),np.float32)
    speed=rng.uniform(-1.4,1.4,(N//4,n,5)).repeat(4,axis=0)
    u=np.zeros((N,n,6),np.float32)
    u[:,:,:5]=np.cumsum(speed,axis=0)
    u[:,:,5]=50.
    q=start.copy()
    sent=[]
    a=rng.uniform(.24,.85,(n,5)) if kind not in ['instant','lag'] else 1.
    b=rng.choice([-3.,-1.5,1.5,3.],(n,5)) if kind=='bias' else np.zeros((n,5))
    err=[];actual=[];base=q.copy()
    for i in range(N):
        obs=q.copy()
        if kind=='noise':obs[:,:5]+=rng.normal(0,.1,(n,5))
        cmd=c.apply(obs,u[i])
        sent.append(cmd)
        delayed=sent[i-delay] if i>=delay else start
        if kind=='varying':a=.43+.25*np.sin(i*.2)
        if kind=='backlash':
            q[:,:5]=np.clip(q[:,:5],delayed[:,:5]-1.,delayed[:,:5]+1.)
        elif kind!='stall' or i<55:
            q[:,:5]+=a*(delayed[:,:5]+b-q[:,:5])
        uncomp=u[i-delay] if i>=delay else start
        base[:,:5]+=a*(uncomp[:,:5]-base[:,:5])
        err.append(abs(q[:,:5]-base[:,:5]))
        actual.append(cmd[:,:5]-u[i,:,:5])
    control=np.stack(actual)
    window=control[50:]
    return [np.mean(abs(window)),abs(control).max(),np.mean(np.stack(err)[50:]),
            np.mean(abs(window+b)),float(np.mean([x['lag']==delay for x in c.trace[50:]]))]
if __name__=='__main__':
    report={}
    tic=time.monotonic()
    for k in ['instant','lag','first_order','bias','noise','varying','backlash','stall']:
        runs=[simulate(k,d,n) for n in (1,2) for d in ([0] if k=='instant' else range(9))]
        vals=np.array(runs).mean(axis=0)
        vals[1]=np.array(runs)[:,1].max()
        row=dict(zip(['mean_command_change','max_command_change','mean_tracking_error','mean_residual','fraction_delay_identified'],np.round(vals,6).tolist()))
        print(k,row,flush=True)
        report[k]=row
    print('seconds',time.monotonic()-tic)
    write(ROOT/'reports/online-synthetic.json',report)
