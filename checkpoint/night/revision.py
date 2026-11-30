"""Continue adapted37 on development routes and refit the action readout on causal prefixes."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
import torch
from flax import serialization
from PIL import Image
from torch.nn import functional as F

from .settings import ROOT, envs, params_for, transition_key
from .policies import Local, count_of
from ..schedule_adapter import ScheduledPlanner, long_prompt, short_prompt, fit_projection
from ..schedule_data import DATA, STEPS, SHORT
from ..tasks import Action, decide, image_of


def training_data(family):
    raw=np.load(DATA/"train.npz")
    rows=json.loads((DATA/"segments.json").read_text())
    frames=list(raw["frames"]);base=list(raw["base"])
    original=len(rows)
    env,_=envs();render=jax.jit(env.get_obs)
    _,template=env.reset(jax.random.PRNGKey(0),env.default_params)
    policy=Local("B1")
    for c in json.loads((ROOT/"cases.json").read_text()):
        if c["split"]!="dev" or c["family"]!=family:continue
        blob=(ROOT/"states"/(c["id"]+".msgpack")).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==c["state_sha"]
        state=serialization.from_bytes(template,blob)
        previous=0
        for t,expected in enumerate(c["teacher"]):
            im=image_of(render(state))
            stage,action=decide(state,0)
            assert action.name==expected
            text=SHORT[stage]
            if family=="S2" and stage==0 and action.value in (1,2,3,4):
                # Supervise direction only while the resource is in the local viewport.
                assert np.all(abs(np.asarray(c["meta"]["tree"])-np.asarray(state.player_position))<=[3,4])
                text="move "+action.name.lower()
            count=count_of(im)
            rows.append(dict(seed=c["seed"],group=c["variant"],tick=t,stage=stage,action=action.value,
                             previous=previous,count=count,budget=(3,3,1)[t%3],short=text))
            frames.append(np.asarray(im));base.append(policy.logits(im,previous,0,count))
            _,state,*_=env.step(transition_key(c["seed"],t),state,action.value,params_for(env,family))
            previous=action.value
    assert original<len(rows)
    return rows,frames,base,original


def fit(family,out):
    begin=perf_counter();out.mkdir(exist_ok=True,parents=True)
    rows,frames,bases,original=training_data(family)
    torch.manual_seed(30);rng=np.random.default_rng(30)
    model=ScheduledPlanner(Image.fromarray(frames[0]))
    params=model.enable_adapter()
    seed_model=ROOT.parent/"jobs/t4-15/results/adapted37/lora.pt"
    weights=torch.load(seed_model,map_location="cpu",weights_only=True)
    assert weights.keys()==params.keys()
    with torch.no_grad():
        for k,v in params.items():v.copy_(weights[k])
    visuals=[];cache={}
    for frame in frames:
        sha=hashlib.sha256(frame.tobytes()).digest()
        if sha not in cache:cache[sha]=model.see(Image.fromarray(frame)).cpu()
        visuals.append(cache[sha])
    starts={(r["seed"],r["group"]):r["stage"] for r in rows if r["tick"]==0}
    opt=torch.optim.AdamW(params.values(),lr=0.00015)
    losses=[]
    for step in range(240):
        i=int(rng.integers(original,len(rows)) if step%3 else rng.integers(original))
        r=rows[i]
        target=r.get("short",SHORT[r["stage"]])
        prompt=short_prompt(r["count"],r["previous"],"; ".join(STEPS[starts[r["seed"],r["group"]]:]))
        if step%5==0:
            prompt=long_prompt(r["count"]);target="; ".join(STEPS[r["stage"]:])
        ids=model.tokens(" "+target)+[model.eos]
        h=model.hidden(visuals[i].cuda(),prompt,ids[:-1])
        ce=F.cross_entropy(model.net.lm_head(h).float(),torch.tensor(ids,device="cuda"),reduction="none")
        loss=(ce.mean()+ce[:r["budget"]].mean())/2
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True);opt.step()
        losses.append(float(loss.detach()))
    torch.save({k:v.detach().cpu() for k,v in params.items()},out/"lora.pt")
    h=[];b=[];a=[]
    with torch.no_grad():
        for i,r in enumerate(rows):
            vis=visuals[i].cuda()
            if r["tick"]==0:plan=model.decode(model.greedy(vis,long_prompt(r["count"]),32)[0])
            prompt=short_prompt(r["count"],r["previous"],plan)
            ids=model.tokens(" "+r.get("short",SHORT[r["stage"]]))+[model.eos]
            teacher=model.hidden(vis,prompt,ids[:r["budget"]]).float().cpu().numpy()
            _,generated,_=model.greedy(vis,prompt,r["budget"])
            for vectors in (teacher,generated):
                vs=[*vectors,vectors[-1]]
                h.extend(vs);b.extend([bases[i]]*len(vs));a.extend([r["action"]]*len(vs))
    fit_projection(tuple(torch.as_tensor(np.asarray(v),device="cuda",dtype=d) for v,d in
                         ((h,torch.float32),(b,torch.float32),(a,torch.int64))),out,30)
    (out/"fit.json").write_text(json.dumps(dict(family=family,parent_sha256=hashlib.sha256(seed_model.read_bytes()).hexdigest(),
        original_rows=original,new_rows=len(rows)-original,training_seeds=sorted({r["seed"] for r in rows}),
        updates=240,projection_rows=len(h),first30=float(np.mean(losses[:30])),last30=float(np.mean(losses[-30:])),
        seconds=perf_counter()-begin),indent=2))
    shutil.copytree(out,ROOT/"revision-model",dirs_exist_ok=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--family",choices=["S1","S2"],required=True)
    fit(parser.parse_args().family,Path(os.environ["CRAFTAX_OUTPUT_DIR"])/"revision-model")
