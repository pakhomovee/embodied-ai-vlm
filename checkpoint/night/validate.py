"""Audit saved resets, local views, historical map IDs and paired initialization."""
import json
import hashlib
from collections import defaultdict
import jax
import numpy as np
from flax import serialization
from .settings import ROOT,envs
from .policies import count_of
from ..tasks import image_of

def identities(obj):
    if isinstance(obj,list):
        for item in obj:yield from identities(item)
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k.lower() in ("seed","map_seed","train_seeds","confirm","map_seeds") and isinstance(v,(int,list)):
                for n in (v if isinstance(v,list) else [v]):
                    if isinstance(n,int):yield n
            elif isinstance(v,(list,dict)):yield from identities(v)

def main():
    cases=json.loads((ROOT/"cases.json").read_text())
    all_seeds={r["seed"] for r in cases}
    hist=set();inputs=0
    for folder in (ROOT.parent/"metrics",ROOT.parent/"jobs"):
        for path in folder.rglob("*"):
            if path.suffix not in (".json",".jsonl") or path.stat().st_size>15_000_000 or "night-ledger" in path.name:continue
            if any("t4-" in p and p[3:].isdigit() and int(p[3:])>16 for p in path.parts):continue
            try:
                raw=path.read_text()
                docs=[json.loads(raw)] if path.suffix==".json" else map(json.loads,raw.splitlines())
                for doc in docs:hist.update(identities(doc))
                inputs+=1
            except (ValueError,UnicodeError):continue
    assert not all_seeds.intersection(hist|set(range(4000,4040)))
    env,sym=envs();_,template=env.reset(jax.random.PRNGKey(0),env.default_params)
    view=jax.jit(env.get_obs);symbolic=jax.jit(sym.get_obs)
    groups=defaultdict(list);by_seed=defaultdict(set)
    for c in cases:
        blob=(ROOT/"states"/(c["id"]+".msgpack")).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==c["state_sha"]
        s=serialization.from_bytes(template,blob)
        image=image_of(view(s))
        assert count_of(image)==int(s.inventory.wood)
        assert not np.asarray(s.achievements).any()
        groups[c["family"],c["seed"]].append((c["variant"],hashlib.sha256(image.tobytes()).hexdigest()))
        by_seed[c["seed"]].add(c["split"])
    assert all(len(v)==1 for v in by_seed.values())
    matched={}
    for fam in ("S2","S3"):
        pairs=[len({h for _,h in v}) for (f,k),v in groups.items() if f==fam]
        matched[fam]=dict(pairs=len(pairs),identical_reset_views=pairs.count(1))
    sample=symbolic(template)
    (ROOT/"validation.json").write_text(json.dumps(dict(states=len(cases),base_maps=len(by_seed),
        exclusions=sum(not c["eligible"] for c in cases),historical_json_checked=inputs,historical_named_seed_ids=len(hist),
        matches=sorted(all_seeds.intersection(hist)),symbolic_shape=list(sample.shape),symbolic_dtype=str(sample.dtype),
        reset_view_pairs=matched),indent=2))
if __name__=="__main__":main()
