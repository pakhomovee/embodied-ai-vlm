"""Causal execution perturbations. All commands use physical follower degrees."""
import numpy as np

CONDITIONS=("clean","moderate","stress")
BMAX = np.asarray([3.,5.,8.,3.,6.])
# The round ranges are disjoint (see scripts.collect.seeds). Preserve exact
# reconstruction of R1 logs even after widening the stress shoulder range.
STRESS_V2_FIRST_SEED = 100_000_000 + 2 * 200_000
BMAX_V2 = np.asarray([3.,10.,8.,3.,6.])
SD = np.asarray([1.5,5.,5.,3.,5.])

def draw(seed, arms, condition, n):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    prng=np.random.default_rng([seed, 314, 42])
    rng=np.random.default_rng([seed, 271, 42])
    d=0 if condition=="clean" else int(prng.integers(0,5))
    stress_bounds=BMAX_V2 if seed>=STRESS_V2_FIRST_SEED else BMAX
    scale=0 if condition=="clean" else 5 if condition=="moderate" else stress_bounds
    b=(prng.uniform(-1.,1.,(arms,5))*scale).astype(np.float32)
    err=np.zeros((n,arms,5),np.float32)
    if condition=="moderate":
        err[:]=rng.normal(0,.1,size=err.shape)
    elif condition=="stress":
        err[:]=rng.normal(size=err.shape)*SD
        # Independent streams on every joint. Keep the initial draw stationary.
        for t in range(1,n):err[t]=.8*err[t-1]+.6*err[t]
    return d,b,err

def disable_builtin_queue(env):
    # The arm gets exactly one delay. Gripper targets are always immediate.
    env.domain['latency']=0
    env.station.arm['domain']['latency']=0

def update_history(history,issued,measured):
    history[:,:-1]=history[:,1:].copy()
    history[:,-1,:5]=issued[:,:5]
    history[:,-1,5:10]=measured[:,:5]
    history[:,-1,10]=1

class Execution:
    def __init__(self,seed,condition,limits,reset,n):
        self.seed=seed
        self.mode=condition
        self.low,self.high=limits[...,0],limits[...,1]
        self.initial=np.clip(reset,self.low,self.high).astype(np.float32)
        self.issued=np.empty((n,*reset.shape),np.float32)
        self.delay,self.bias,self.error=draw(seed,len(reset),condition,n+5)
        self.hits=0
        self.total=0

    def apply(self,t,requested):
        self.issued[t]=np.clip(requested,self.low,self.high)
        past=self.issued[t-self.delay] if t>=self.delay else self.initial
        noisy=past[:,:5]+self.bias+self.error[t]
        output=self.issued[t].copy()
        output[:,:5]=np.clip(noisy,self.low[:,:5],self.high[:,:5])
        self.hits+=int(np.count_nonzero(noisy!=output[:,:5]))
        self.total+=noisy.size
        return output

    def summary(self):
        return dict(condition=self.mode,seed=int(self.seed),delay=self.delay,
                    range_version=2 if self.seed>=STRESS_V2_FIRST_SEED else 1,
                    bias=self.bias.tolist(),clipped=self.hits,targets=self.total,
                    initial=self.initial.tolist(),limits=np.stack((self.low,self.high),-1).tolist())

def reconstruct(record,issued,executed):
    """Rebuild pending arm targets from acknowledged pre-disturbance commands.
    At a branch, scheduled[t:t+d] depends on issued[:t] and the RNG stream only.
    It also covers branches within the last d ticks before student termination.
    """
    limits=np.asarray(record['limits'],dtype=np.float64)
    low,high=limits[:,:5,0],limits[:,:5,1]
    delay,bias,error=draw(record['seed'],issued.shape[1],record['condition'],len(issued)+5)
    assert record['delay']==delay and np.array_equal(record['bias'],bias)
    initial=np.asarray(record['initial'],dtype=np.float32)
    queue=np.concatenate([np.repeat(initial[None],delay,axis=0),issued],axis=0)
    scheduled=np.clip(queue[:,:,:5]+bias+error[:len(queue)],low,high).astype(np.float32)
    actual=executed.reshape(issued.shape)
    if not np.array_equal(scheduled[:len(actual)],actual[:,:,:5]) or not np.array_equal(issued[:,:,5],actual[:,:,5]):
        raise ValueError('Recorded commands do not reconstruct the exact physical trajectory')
    return delay,scheduled
