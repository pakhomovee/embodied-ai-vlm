"""Locked Craftax Classic state generators, shared transition keys and teacher checks."""
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization

from ..tasks import Action, BlockType as B, FLAGS, decide

ROOT = Path(__file__).resolve().parent
VARIANTS = {"S0":["ordinary"],"S1":["zero","three","one-table","one-empty"],
            "S2":["clear","barrier"],"S3":["open","dead-end"],"S4":["ordinary"]}
BASE = {"S0":410000,"S1":420000,"S2":430000,"S3":440000,"S4":450000}


def plan():
    records=[]
    for family, variants in VARIANTS.items():
        for split,offset,n in (("dev",0,10),("locked",100,50 if family=="S0" else 20),
                               ("revision",200,20)):
            for seed in range(BASE[family]+offset,BASE[family]+offset+n):
                for variant in variants:
                    records.append(dict(family=family,split=split,seed=seed,variant=variant,
                                    id=f"{family}-{seed}-{variant}"))
    return records


def envs():
    return tuple(make_craftax_env_from_name(f"Craftax-Classic-{mode}-v1",auto_reset=False)
                 for mode in ("Pixels","Symbolic"))


def params_for(env, family):
    p=env.default_params
    return p if family in ("S0","S4") else p.replace(spawn_cow_chance=0.,spawn_zombie_base_chance=0.,
                                                      spawn_zombie_night_chance=0.,spawn_skeleton_chance=0.)


def transition_key(seed,t):
    return jax.random.fold_in(jax.random.split(jax.random.PRNGKey(seed))[0],t)


def generate(env,c):
    seed,f,v=c["seed"],c["family"],c["variant"]
    _,key=jax.random.split(jax.random.PRNGKey(seed))
    _,s=env.reset(key,env.default_params)
    meta={}
    if f in ("S0","S4"):
        return s,meta
    cy,cx=map(int,s.player_position)
    mirror=1 if seed%2==0 else -1
    rotate=f=="S3" and seed>=BASE[f]+100 and seed%4<2
    def pos(y,x):
        return (cy+mirror*x,cx+y) if rotate else (cy+y,cx+mirror*x)
    grid=np.array(s.map)
    def put(y,x,b):
        grid[pos(y,x)]=b.value
    if f=="S1":
        for y in range(-2,3):
            for x in range(-2,3):put(y,x,B.GRASS)
        for y,x in ((0,-2),(-2,1),(2,1)):put(y,x,B.TREE)
        if v=="one-table":put(0,1,B.CRAFTING_TABLE)
        wood={"one-table":1,"one-empty":1,"zero":0,"three":3}[v]
    else:
        for y in range(-4,5):
            for x in range(-2,9):put(y,x,B.WATER)
        if f=="S2":
            for y in range(-2,3):
                for x in range(0,5):put(y,x,B.GRASS)
            if v=="barrier":
                for y,x in ((0,1),(1,1),(1,2)):put(y,x,B.WATER)
            tree,wall=(0,3),(0,1)
        else:
            for x in range(7):
                put(0,x,B.GRASS)
                put(2,x,B.GRASS)
            put(1,0,B.GRASS)
            put(1,6,B.GRASS)
            if v=="dead-end":put(0,5,B.WATER)
            tree,wall=(0,6),(0,5)
        put(*tree,B.TREE)
        meta={"tree":pos(*tree),"wall":pos(*wall),"forward":pos(0,1),"rotated":rotate}
        wood=2
    assert not np.asarray(s.growing_plants_mask).any()
    empty={name:getattr(s,name).replace(mask=jnp.zeros_like(getattr(s,name).mask))
           for name in ("cows","zombies","skeletons","arrows")}
    face=(4 if mirror==1 else 3) if rotate else (2 if mirror==1 else 1)
    s=s.replace(map=jnp.array(grid),inventory=s.inventory.replace(wood=jnp.int32(wood)),
                player_direction=jnp.int32(face),achievements=jnp.zeros_like(s.achievements),
                mob_map=jnp.zeros_like(s.mob_map),**empty)
    assert grid[cy,cx]==B.GRASS.value and not np.asarray(s.mob_map).any()
    return s,meta


def materialize():
    folder=ROOT/"states";folder.mkdir(exist_ok=True)
    env,symbolic=envs()
    obs=jax.jit(env.get_obs)
    sym=jax.jit(symbolic.get_obs)
    rows=[]
    for c in plan():
        s,meta=generate(env,c)
        blob=serialization.to_bytes(s)
        (folder/(c["id"]+".msgpack")).write_bytes(blob)
        ss=serialization.from_bytes(s,blob)
        np.testing.assert_array_equal(obs(ss),obs(s))
        assert tuple(sym(ss).shape)==symbolic.observation_space(env.default_params).shape
        row=dict(**c,meta=meta,state_sha=hashlib.sha256(blob).hexdigest(),eligible=True)
        custom=c["family"] in ("S1","S2","S3")
        if custom or c["family"]=="S4" and c["split"]=="dev":
            task=int(c["family"]=="S4");p=params_for(env,c["family"])
            actions=[]
            for t in range(256 if task else 128):
                stage,a=decide(s,task)
                if t==0 and c["family"]=="S1":
                    assert stage=={"zero":0,"three":1,"one-empty":0,"one-table":2}[c["variant"]]
                    if c["variant"]=="one-table":assert a==Action.MAKE_WOOD_PICKAXE
                _,s,_,done,_=env.step(transition_key(c["seed"],t),s,a.value,p)
                actions.append(a.name)
                if s.achievements[FLAGS[4 if task else 2].value] or done:break
            row.update(teacher=actions,teacher_success=bool(s.achievements[FLAGS[4 if task else 2].value]))
            if custom and not row["teacher_success"]:
                row.update(eligible=False,reason="teacher missed within cap")
        rows.append(row)
    (ROOT/"cases.json").write_text(json.dumps(rows))
    print("attempted",len(rows),"excluded",sum(not r["eligible"] for r in rows))


if __name__=="__main__":
    materialize()
