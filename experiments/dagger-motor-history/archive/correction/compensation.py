"""Standalone 30 Hz feedback. No scene, object, task, reward or delayed actuator state."""
import numpy as np
import subprocess,os
from pathlib import Path
from collections import deque
from multiprocessing import Pipe

class Reference:
    def __init__(self,training_profile):
        self.conn,child=Pipe()
        root=Path(os.environ['RUN_CODE'])
        env=dict(os.environ,PYTHONPATH=f'{root}/src:{root}',CUDA_VISIBLE_DEVICES='',VK_DRIVER_FILES='/dev/null',VK_ICD_FILENAMES='/dev/null')
        self.worker=subprocess.Popen([env['D1_PY'],'-u',str(root/'correction/reference.py'),str(child.fileno()),training_profile],
                           env=env,pass_fds=(child.fileno(),),cwd=root)
        child.close()
    def call(self,op,q):
        self.conn.send_bytes(op+np.asarray(q,dtype=np.float32).tobytes())
        if not self.conn.poll(timeout=20):raise TimeoutError('Nominal reference worker')
        return np.frombuffer(self.conn.recv_bytes(),np.float32).copy().reshape(len(q),5)
    def reset(self,q):return self.call(b'I',q)
    def next(self,u):return self.call(b'A',u)
    def close(self):
        if self.worker.poll() is None:
            try:self.conn.send_bytes(b'X')
            except (BrokenPipeError,OSError):pass
        self.conn.close()
        try:self.worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.worker.terminate();self.worker.wait()

class Align:
    """Infer one common time shift from velocities. Estimate excess offset at that shift."""
    max_lag=8
    lookback=24
    def __init__(self,initial):
        self.lag=self.idx=None
        self.speed=np.array([0.,.33,.60,.80,.90])[:,None,None]
        self.filtered=np.broadcast_to(initial,(len(self.speed),*initial.shape)).astype(float)
        self.scores=np.zeros((self.max_lag+1)*len(self.speed))
        self.target=np.zeros_like(initial,dtype=float)
        self.c=self.target.copy()
        self.ref=deque([self.filtered.copy()]*(self.max_lag+1),maxlen=self.lookback+self.max_lag+1)
        self.seen=deque([initial.copy()],maxlen=self.lookback+1)
        self.stalled=np.zeros_like(initial,dtype=bool)
    def update(self,pred,obs):
        self.filtered=self.speed*self.filtered+(1-self.speed)*pred
        self.ref.append(self.filtered.copy())
        self.seen.append(obs.copy())
        if len(self.seen)<7:return self.c
        x,y=np.asarray(self.ref,dtype=float),np.asarray(self.seen,dtype=float)
        # Score only completed transitions. A bias has zero velocity.
        windows=x[np.arange(len(y))[None,:]+np.arange(self.max_lag,-1,-1)[:,None]]
        # Test response speed independently of a pure time shift, using all joints.
        windows=windows.transpose(0,2,1,3,4).reshape(-1,len(y),*y.shape[1:])
        delta=np.diff(windows,axis=1)-np.diff(y,axis=0)[None]
        mag=np.abs(delta)
        self.scores=np.mean(np.where(mag<.5,mag*mag,mag-.25),axis=(1,2,3))
        best=int(np.argmin(self.scores))
        if self.idx is None or self.scores[best]+.005<.92*self.scores[self.idx]:
            self.idx=best
            self.lag=best//len(self.speed)
        # Suppress transient mismatches using a median, then a 4-tick low-pass.
        residual=windows[:,-5:]-y[None,-5:]
        offset=np.median(residual,axis=1)
        plausible=self.scores<=self.scores[best]*1.10+.01
        plausible[self.idx]=True
        low=offset[plausible].min(axis=0);high=offset[plausible].max(axis=0)
        err=offset[self.idx]
        agree=low*high>0
        # Near a mechanical stop, a stalled arm cannot track increasing commands.
        activity=np.ptp(windows[self.idx,-6:],axis=0)
        feedback=np.ptp(y[-6:],axis=0)
        self.stalled=((activity>1.)&(feedback<.06))|(self.stalled&(feedback<.25))
        # Demand sign persistence in the most recent transitions and suppress
        # motion-only transients when no response hypothesis predicts well.
        agree &= (np.sign(residual[self.idx,-3:])==np.sign(err)).all(axis=0)
        agree &= self.scores[best]<.30
        confident=agree&(~self.stalled)&(np.abs(err)>.1)
        self.target=np.where(confident,np.clip(err,-5.,5.),0.)
        self.c=.75*self.c+.25*self.target
        return self.c

class Controller:
    lower=np.array([-110,-100,-97,-95,-158])
    upper=np.array([110,100,97,95,163])
    def __init__(self,method,slew,ref=None):
        self.method=method
        self.slew=np.array(slew)[:5]
        self.ref=ref
        self.prev=None
        self.raw=deque(maxlen=4)
        self.trace=[]
    def apply(self,q,u):
        assert q.shape==u.shape and np.isfinite(q).all() and np.isfinite(u).all()
        if self.prev is None:
            self.prev=q[:,:5].copy()
            self.c=np.zeros_like(self.prev,dtype=np.float64)
            self.estimate=Align(self.prev)
            if self.ref is not None:self.forecast=self.ref.reset(q)
        elif self.method=='fixed':
            if len(self.raw)==4:
                self.c=.75*self.c+.25*np.clip(self.raw[0]-q[:,:5],-5.,5.)
        elif self.method=='nominal':
            self.c=self.estimate.update(self.forecast,q[:,:5])
        else:raise ValueError(self.method)
        lo=np.maximum(self.lower,self.prev-self.slew)
        hi=np.minimum(self.upper,self.prev+self.slew)
        assert np.all(lo<=hi)
        result=u.copy()
        want=u[:,:5]+self.c
        result[:,:5]=np.clip(want,lo,hi)
        assert np.array_equal(result[:,5],u[:,5])
        assert np.all(np.abs(result[:,:5]-self.prev)<=self.slew+1e-4)
        assert np.all(result[:,:5]>=self.lower) and np.all(result[:,:5]<=self.upper)
        self.prev=result[:,:5].copy()
        self.raw.append(self.prev.copy())
        self.trace.append(dict(c=self.c.copy(),lag=-1 if self.estimate.lag is None else self.estimate.lag,
                        stall=self.estimate.stalled.copy(),limited=abs(want-self.prev)>1e-4,
                        forecast=getattr(self,'forecast',q[:,:5]).copy()))
        if self.ref is not None:self.forecast=self.ref.next(result)
        return result
