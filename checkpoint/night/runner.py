"""Serial closed-loop benchmark. One atomic gzip per method, restored state and policy PRNG."""
import argparse
import gzip
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from ..tasks import FLAGS, Action, decide, image_of
from .policies import Local, count_of, public_agent
from .settings import ROOT, envs, params_for, transition_key

SCHEDULES={"B4":(0,), "M":(3,3,1), "TATA":(1,), "TAA":(1,-1),"TTAA":(2,-1)}
def hash_rgb(rgb):
    return hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest()


class Language:
    def __init__(self,frame,cache_size):
        import torch
        from ..schedule_adapter import ScheduledPlanner
        self.model=ScheduledPlanner(frame)
        self.params=self.model.enable_adapter()
        self.current=None
        self.vis=OrderedDict()
        self.cache_size=cache_size
        self.torch=torch
        self.weights={}
    def select(self,adapter):
        if self.current==adapter:return
        if adapter not in self.weights:
            folder=(ROOT/"revision-model" if adapter=="revision" else
                    ROOT.parent/f"jobs/t4-15/results/adapted{adapter}")
            self.weights[adapter]=(self.torch.load(folder/"lora.pt",map_location="cpu",weights_only=True),
                                   np.load(folder/"projection.npy"))
        p,self.w=self.weights[adapter]
        assert p.keys()==self.params.keys()
        for k,v in self.params.items():
            v.requires_grad_(False)
            v.copy_(p[k])
        self.current=adapter
    def synchronize(self):
        begin=perf_counter()
        self.torch.cuda.synchronize()
        self.sync_s+=perf_counter()-begin

    def see(self,frame,sha):
        self.input_s=0.
        if sha in self.vis:
            self.vis.move_to_end(sha)
            return self.vis[sha].cuda(),True
        begin=perf_counter()
        inputs=self.model.prompt(frame, "Make a wooden pickaxe.")
        self.synchronize()
        self.input_s=perf_counter()-begin
        vis=self.model.net.get_image_features(inputs.pixel_values,inputs.pixel_attention_mask)
        if self.cache_size:
            self.vis[sha]=vis.cpu()
            if len(self.vis)>self.cache_size:self.vis.popitem(last=False)
        return vis,False


def episode(c,initial,env,sym,policy,public,language,method,adapter,sample,overlap=False):
    from concurrent.futures import ThreadPoolExecutor
    s=initial
    task=int(c["family"]=="S4");cap=256 if task else 128
    p=params_for(env,c["family"])
    if policy:policy.reset()
    if public:
        agent,act=public
        hidden=agent.init_hidden(1)
    if language:
        from ..schedule_adapter import short_prompt,long_prompt
        language.select(adapter)
        model=language.model
    prev=0;events=[];first={};seen_wall=None;entered=False;retreated=False;recovered=False
    original=np.asarray(s.player_position)
    meta=c["meta"]
    axis=np.asarray(meta["forward"])-original if "wall" in meta else None
    desc="";lastsha=None;ids=[];startup=0;last_bad=False
    pool=ThreadPoolExecutor(max_workers=1) if overlap else None
    start=last=perf_counter()
    obs=env.get_obs(s)
    for t in range(cap):
        frame=image_of(obs)
        sha=hash_rgb(frame)
        count=count_of(frame);reading="unknown" if count==4 else count
        pos=np.asarray(s.player_position)
        stage,teacher=decide(s,task)
        near=np.asarray(s.map)[pos[0]-1:pos[0]+2,pos[1]-1:pos[1]+2]
        if task and s.inventory.wood_pickaxe and s.inventory.stone>=1 and s.inventory.wood>=1 and (near==11).any():
            first.setdefault("stone-ready",t)
        if axis is not None:
            visible=np.all(np.abs(np.asarray(meta["wall"])-pos)<=[3,4])
            if visible and seen_wall is None:seen_wall=t
            along=int((pos-original)@axis)
            lateral=np.count_nonzero(pos-original-along*axis)>0
            if along>=1 and not lateral:entered=True
            if entered and seen_wall is not None and along<=0:retreated=True
        pre=perf_counter()
        times={"preprocess":pre-last,"vision":0.,"prefill":0.,"decode":0.,"cpu":0.,"sync":0.}
        h0_move=None;zero=None;cache=False;generated=0
        if language:
            # See and consume real tokens on T, holding the vector between adjacent As.
            language.sync_s=0.
            slots=SCHEDULES[method][t%len(SCHEDULES[method])]
            def cpu():
                begin=perf_counter()
                result=policy.logits(frame,prev,task,count)
                return result,perf_counter()-begin
            future=pool.submit(cpu) if pool else None
            if slots>=0:
                begin=perf_counter()
                vis,cache=language.see(frame,sha)
                language.synchronize()
                times["vision"]=perf_counter()-begin-language.input_s
                times["image_preprocess"]=language.input_s
                if t==0:
                    begin=perf_counter()
                    plan_ids,_,_=model.greedy(vis,long_prompt(reading),32)
                    desc=model.decode(plan_ids)
                    startup=perf_counter()-begin+times["vision"]+language.input_s
                text=short_prompt(reading,prev,desc)
                begin=perf_counter()
                vec=model.hidden(vis,text,[])[-1]
                h0=vec.float().cpu().numpy()
                times["prefill"]=perf_counter()-begin
                begin=perf_counter()
                ids=[]
                for _ in range(slots):
                    token=int(model.net.lm_head(vec).argmax())
                    ids.append(token)
                    vec=model.hidden(vis,text,ids)[-1]
                    if token==model.eos:break
                h=vec.float().cpu().numpy()
                times["decode"]=perf_counter()-begin
                generated=len(ids)
                lastsha=sha
            times["sync"]=language.sync_s
            times["explicit_sync_measured"]=True
            lp,times["cpu"]=future.result() if future else cpu()
            action=int((lp+h@language.w).argmax())
            zero=int(lp.argmax())
            if slots>=0:h0_move=int((lp+h0@language.w).argmax())
        elif public:
            a,hidden=act(sym.get_obs(s)[None],jnp.zeros(1,bool),hidden,
                         jax.random.fold_in(jax.random.PRNGKey(sample),t))
            action=int(a[0])
        else:
            action=int(policy.logits(frame,prev,task,count).argmax())
        dispatch=perf_counter()
        row=dict(t=t,sha=sha,prev=prev,count=reading,truth=int(s.inventory.wood),stage=stage,
                 teacher=teacher.name,action=action,pos=pos.tolist(),wait=dispatch-last,timing=times)
        if language:
            row.update(ids=ids,new_tokens=generated,thought=lastsha,word=model.decode(ids),
                       zero=zero,h0=h0_move,cache=cache)
        old=s;begin=perf_counter()
        obs,s,reward,done,_=env.step(transition_key(c["seed"],t),s,action,p)
        jax.block_until_ready(obs)
        times["game"]=perf_counter()-begin
        wall=action in (1,2,3,4) and np.array_equal(pos,s.player_position)
        row["blocked"]=bool(wall and int(old.player_direction)==int(s.player_direction))
        row["turned"]=bool(wall and not row["blocked"])
        # Conservative unproductive resource interactions: unchanged faced tile, inventory and reward.
        bad=action==Action.DO.value and float(reward)==0 and np.array_equal(old.map,s.map) and all(
            int(a)==int(b) for a,b in zip(jax.tree.leaves(old.inventory),jax.tree.leaves(s.inventory))) and int(old.player_drink)==int(s.player_drink)
        row["repeat_do"]=bool(bad and last_bad)
        last_bad=bad
        events.append(row)
        for flag in FLAGS:
            if s.achievements[flag.value]:first.setdefault(flag.name,t+1)
        if retreated and s.achievements[FLAGS[0].value]:recovered=True
        success=bool(s.achievements[FLAGS[4 if task else 2].value])
        if success or done:break
        prev,last=action,dispatch
    if pool:pool.shutdown()
    return dict(id=c["id"],family=c["family"],variant=c["variant"],split=c["split"],seed=c["seed"],
                method=method,adapter=adapter,sample=sample,state=c["state_sha"],overlap=overlap,
                plan=desc,plan_ids=plan_ids if language else [],startup=startup,events=events,
                first=first,success=success,death=bool(int(s.player_health)<=0),timeout=not success and not bool(done),
                done=bool(done),actions=len(events),seconds=perf_counter()-start,wall_seen=seen_wall,
                entered=entered,retreated=retreated,recovered=recovered)


def run(out,split,methods,families,limit=0,cache_size=0,offset=0,profile=False):
    out.mkdir(exist_ok=True,parents=True)
    env,sym=envs()
    _,template=env.reset(jax.random.PRNGKey(0),env.default_params)
    env.get_obs=jax.jit(env.get_obs)
    sym.get_obs=jax.jit(sym.get_obs)
    policies={};language=None;public=None
    records=json.loads((ROOT/"cases.json").read_text())
    warmed=set()
    for c in records:
        if c["split"]!=split or c["family"] not in families or not c["eligible"]:continue
        index=c["seed"]%100
        if index<offset or limit and index>=offset+limit:continue
        blob=(ROOT/"states"/(c["id"]+".msgpack")).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==c["state_sha"]
        state=serialization.from_bytes(template,blob)
        if c["family"] not in warmed:
            warm_state=state
            durations=[]
            for i in range(3):
                begin=perf_counter()
                warm_obs,warm_state,*_=env.step(transition_key(c["seed"],i),warm_state,0,params_for(env,c["family"]))
                jax.block_until_ready(warm_obs)
                durations.append(perf_counter()-begin)
            with (out/"warmup.jsonl").open("a") as fp:print(json.dumps({"family":c["family"],"three_steps_s":durations}),file=fp)
            warmed.add(c["family"])
        for name in methods:
            method,_,adapter=name.partition(":")
            is_lang=method in SCHEDULES
            if c["family"]=="S4" and (is_lang or method in ("B3","B2-count")):continue
            if method=="stone-CNN" and c["family"]!="S4":continue
            for sample in ((30,31,32) if method=="PPO" and index<3 else (30,)):
                modes=([True,False] if index%2 else [False,True]) if profile else [False]
                for overlap in modes:
                    dest=out/f"{c['id']}-{name.replace(':','_')}-{sample}{'-overlap' if overlap else ''}.json.gz"
                    if dest.exists():continue
                    if is_lang and language is None:
                        import torch
                        torch.set_grad_enabled(False)
                        language=Language(image_of(env.get_obs(state)),cache_size)
                    pn="B1" if is_lang else method
                    if pn!="PPO" and pn not in policies:policies[pn]=Local(pn)
                    if pn=="PPO" and public is None:
                        agent=public_agent(sym)
                        public=(agent,jax.jit(agent.act))
                    r=episode(c,state,env,sym,policies.get(pn),public if pn=="PPO" else None,
                              language if is_lang else None,method,adapter or None,sample,overlap)
                    tmp=dest.with_suffix(".tmp")
                    with gzip.open(tmp,"wt") as f:json.dump(r,f)
                    os.replace(tmp,dest)
                    print(dest.name,r["actions"],r["success"],round(r["seconds"],2),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,required=True);a.add_argument("--split",required=True)
    a.add_argument("--methods",nargs="+",required=True);a.add_argument("--families",nargs="+",default=["S0","S1","S2","S3","S4"])
    a.add_argument("--limit",type=int,default=0);a.add_argument("--offset",type=int,default=0)
    a.add_argument("--cache-size",type=int,default=0);a.add_argument("--profile",action="store_true")
    run(**vars(a.parse_args()))
