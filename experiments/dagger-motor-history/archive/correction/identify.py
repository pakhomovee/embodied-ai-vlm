"""Simulator-independent per-joint identification using completed 30 Hz samples.

No policy internals, object observations, physics model, or task-specific logic.
The gripper is passed through. All angles are follower degrees.
"""
import numpy as np
from collections import deque

def fit(x,y,intercept):
    # Robust slope for each candidate delay and joint. Preserve the sample axis.
    w=np.ones_like(x)
    for _ in range(3):
        den=w.sum(axis=1,keepdims=True)
        mx=(x*w).sum(axis=1,keepdims=True)/den if intercept else 0.
        my=(y*w).sum(axis=1,keepdims=True)/den if intercept else 0.
        dx=x-mx
        # A weak speed prior keeps static samples from yielding a zero denominator.
        a=np.clip((((y-my)*dx*w).sum(axis=1,keepdims=True)+.16)/((dx*dx*w).sum(axis=1,keepdims=True)+.4),.12,1.)
        c=my-a*mx
        error=y-a*x-c
        w=np.minimum(1.,.25/np.maximum(np.abs(error),1e-6))
    return a,c,np.mean(abs(error),axis=1)

class Online:
    lower=np.array([-110.,-100.,-97.,-95.,-158.])
    upper=np.array([110.,100.,97.,95.,163.])
    max_lag=8
    steps=32
    test=4
    def __init__(self,slew):
        self.slew=np.array(slew)[:5]
        self.prev=None;self.trace=[]
        self.seen=deque(maxlen=self.steps+1)
        self.sent=deque(maxlen=self.steps+self.max_lag)
    def update(self):
        if len(self.seen)<13:return
        q=np.array(self.seen,float)
        u=np.array(self.sent,float)
        n=len(q)-1
        idx=np.arange(self.max_lag,-1,-1)[:,None]+np.arange(n)[None]
        x=u[idx]-q[None,:-1]
        y=np.diff(q,axis=0)[None]
        s=n-self.test
        a,c,errors=fit(x[:,:s],y[:,:s],True)
        plain,_,uncorrected=fit(x[:,:s],y[:,:s],False)
        fitted=abs(a*x[:,s:]+c-y[:,s:]).mean(1)
        baseline=abs(plain*x[:,s:]-y[:,s:]).mean(1)
        # One common lag over the bus. Bias and speed are joint-specific.
        quality=(errors+.5*fitted).mean((1,2))
        best=int(np.argmin(quality))
        plaus=quality<=quality[best]*1.15+.015
        self.lag=best
        b=(c/a)[:,0]
        signs=(b[plaus].min(0)*b[plaus].max(0))>0.
        stationary=(np.ptp(u[-6:],axis=0)<.3)&(np.ptp(q[-6:],axis=0)<.3)
        excited=np.ptp(x[best,:s],axis=0)>.6
        good=(fitted[best]+.02<.9*baseline.min(0))&(errors[best]<uncorrected.min(0)+.05)
        credible=signs&good&(excited|stationary)&(abs(b[best])>.15)&(abs(b[best])<8.)
        motion=np.ptp(q[-6:],axis=0)
        self.stall=((np.ptp(u[idx[best,-6:]],axis=0)>1.)&(motion<.08))|(self.stall&(motion<.25))
        saturated=(self.prev<self.lower+1e-3)|(self.prev>self.upper-1e-3)
        credible &= ~(self.stall|saturated)
        self.hits=np.where(credible,self.hits+1,0)
        accepted=self.hits>=2
        target=np.clip(-b[best],-5.,5.)
        self.c=np.where(accepted,.75*self.c+.25*target,.94*self.c)
        self.c=np.where(self.stall|saturated,.75*self.c,self.c)
        self.ready=accepted
    def apply(self,q,u):
        if q.shape!=u.shape or not np.isfinite(q).all() or not np.isfinite(u).all():raise ValueError('Invalid joint signal')
        if self.prev is None:
            self.prev=q[:,:5].copy()
            self.c=np.zeros_like(self.prev,dtype=float)
            self.lag=-1
            self.stall=np.zeros_like(self.prev,bool)
            self.hits=np.zeros_like(self.prev,int)
            self.ready=np.zeros_like(self.prev,bool)
            self.sent.extend([self.prev.copy()]*self.max_lag)
        self.seen.append(q[:,:5].copy())
        self.update()
        lo=np.maximum(self.lower,self.prev-self.slew)
        hi=np.minimum(self.upper,self.prev+self.slew)
        if np.any(lo>hi):raise ValueError('No reachable target')
        want=u[:,:5]+self.c
        out=u.copy()
        out[:,:5]=np.clip(want,lo,hi)
        assert np.array_equal(out[:,5],u[:,5]) and np.isfinite(out).all()
        assert np.all(np.abs(out[:,:5]-self.prev)<=self.slew+1e-4)
        self.prev=out[:,:5].copy()
        self.sent.append(self.prev.copy())
        self.trace.append(dict(c=self.c.copy(),lag=self.lag,stall=self.stall.copy(),ready=self.ready.copy(),limited=abs(want-self.prev)>1.e-4))
        return out
