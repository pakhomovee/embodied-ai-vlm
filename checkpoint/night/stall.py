"""Reproduce the former warm-up sequence and isolate JAX input signature changes."""
import json
from time import perf_counter
import jax
import numpy as np
from ..paired_decision import with_wood
from .settings import envs,ROOT

def main():
    env,_=envs(); p=env.default_params
    _,s=env.reset(jax.random.key(2000),p)
    key=jax.random.key(42)
    out=[]
    for label,state in (("old-warmup",s),("ordinary-with-wood-0",with_wood(s,0)),("same-signature-again",with_wood(s,0))):
        for t in range(2):
            w=state.inventory.wood
            begin=perf_counter()
            before=env.step._cache_size()
            result=jax.block_until_ready(env.step(key,state,0,p))
            elapsed=perf_counter()-begin
            out.append(dict(label=label,t=t,weak=bool(getattr(w,"weak_type",isinstance(w,int))),type=type(w).__name__,
                            compile_entries=env.step._cache_size()-before,seconds=elapsed))
            state=result[1]
    (ROOT/"stall.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":main()
