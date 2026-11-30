"""Internal policies and exact-match HUD readout; return unknown for unverified glyphs."""
import json
import sys
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from ..bc import ROOT as CHECKPOINT, initial, sequences
from .settings import ROOT

JOBS={"B1":("cnn","cnn"),"B2":("gru","gru-10epochs"),"B3":("cnn","cnn"),
      "B2-count":("gru","gru-10epochs"),"stone-CNN":("cnn","late-wood-defer")}
TEMPLATES=np.load(CHECKPOINT/"metrics/wood-templates.npy")[:4]


def count_of(rgb):
    same=np.all(TEMPLATES==np.asarray(rgb)[49:56,35:42],axis=(1,2,3))
    return int(same.argmax()) if same.any() else 4


class Local:
    def __init__(self,method,fit=False):
        kind,name=JOBS[method]
        path=CHECKPOINT/"jobs"/name/"state.msgpack"
        net=serialization.from_bytes(initial(kind,7),path.read_bytes())
        self.forward=jax.jit(lambda rgb,prev,task,h:net.apply_fn(net.params,rgb[None],prev[None],
                                  task[None],jnp.zeros(1,int),h))
        self.w=np.zeros((5,17)) if fit or method not in ("B3","B2-count") else np.load(ROOT/f"{method}.npy")
        self.reset()
    def reset(self):
        self.h=jnp.zeros((1,128))
    def logits(self,rgb,prev,task,count):
        lp,self.h=self.forward(np.asarray(rgb),np.int32(prev),np.int32(task),self.h)
        return np.asarray(lp[0])+self.w[count]


def fit(method):
    start=time.monotonic()
    policy=Local(method,True)
    data=[]
    for ep in sequences("train"):
        if ep["task"][0]:continue
        policy.reset()
        for im,prev,a in zip(ep["rgb"],ep["previous"],ep["action"],strict=True):
            c=count_of(im)
            data.append((policy.logits(im,prev,0,c),c,int(a)))
    base,c,a=map(np.asarray,zip(*data))
    w=np.zeros((5,17))
    rng=np.random.default_rng(30)
    for _ in range(256):
        idx=rng.choice(len(a),64)
        logits=base[idx]+w[c[idx]]
        p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        p[np.arange(len(idx)),a[idx]]-=1
        np.add.at(w,c[idx],-0.2*p/64)
    np.save(ROOT/f"{method}.npy",w.astype(np.float32))
    (ROOT/f"{method}-fit.json").write_text(json.dumps(dict(rows=len(a),updates=256,batch=64,
            seconds=time.monotonic()-start,counts=np.bincount(c,minlength=5).tolist())))


def public_agent(env):
    from os import environ
    repo=Path(environ.get("REMDM_REPO",".runtime/night-remdm")).resolve()
    sys.path[:0]=[str(repo),str(repo/"Craftax_Baselines")]
    from src.planners.ppo import load_ppo_agent
    weights=Path(environ.get("REMDM_WEIGHTS",".runtime/night-public")).resolve()
    obs=env.observation_space(env.default_params)
    assert env.num_actions==17
    return load_ppo_agent(str(weights),17,obs.shape[0],512,"ppo_rnn",{"LAYER_SIZE":512,"SEED":0})


if __name__=="__main__":
    for name in ("B3","B2-count"):fit(name)
