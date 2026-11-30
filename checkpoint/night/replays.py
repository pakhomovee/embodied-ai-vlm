"""Render predeclared examples from the restored simulator, checking every frame."""
import csv
import gzip
import json
import textwrap
from pathlib import Path

import jax
from flax import serialization
from PIL import Image, ImageDraw

from .runner import hash_rgb
from .settings import ROOT, envs, params_for, transition_key
from ..tasks import Action, image_of


def main():
    rows=list(csv.DictReader((ROOT/"tables/episodes.csv").open()))
    cases={c["id"]:c for c in json.loads((ROOT/"cases.json").read_text())}
    out=ROOT/"replays";out.mkdir(exist_ok=True)
    rows=[r for r in rows if r["split"]=="locked" and r["method"] in ("M37","B437","B2")]
    rows.sort(key=lambda r:(r["seed"],("M37","B437","B2").index(r["method"])))
    ordinary=[r for r in rows if r["family"]=="S0"]
    dead=[r for r in rows if r["variant"]=="dead-end"]
    fail=[r for r in rows if r["variant"]=="barrier" and r["success"]=="0"]
    recovered=[r for r in dead if r["recovered"]=="1"]
    fallback=[r for r in dead if r["retreated"]=="1"] or [r for r in dead if r["success"]=="0"]
    env,_=envs()
    env.get_obs=jax.jit(env.get_obs)
    _,template=env.reset(jax.random.PRNGKey(0),env.default_params)
    choices=[("ordinary",ordinary),("recovery" if recovered else "dead-end-attempt",recovered or fallback),("barrier-failure",fail)]
    index=[]
    for name,candidates in choices:
        if not candidates:continue
        row=candidates[0]
        with gzip.open(ROOT.parent.parent/row["path"]) as stream:r=json.load(stream)
        c=cases[r["id"]]
        state=serialization.from_bytes(template,(ROOT/"states"/(r["id"]+".msgpack")).read_bytes())
        obs=env.get_obs(state);frames=[]
        for e in r["events"]:
            frame=image_of(obs)
            assert hash_rgb(frame)==e["sha"]
            obs,state,*_=env.step(transition_key(c["seed"],e["t"]),state,e["action"],params_for(env,c["family"]))
            panel=Image.new("RGB",(510,260),"#181a21")
            panel.paste(frame.resize((252,252),Image.Resampling.NEAREST),(4,4))
            labels=[r["id"],row["method"],f"Action {e['t']+1}/{r['actions']}",Action(e["action"]).name,
                    f"Pixel wood {e['count']}",f"Teacher {e['teacher']}",*textwrap.wrap(r["plan"],30),
                    f"Thought {e.get('word','')}",f"Tokens {e.get('ids',[])}"]
            ImageDraw.Draw(panel).multiline_text((264,10),"\n".join(labels),fill="white",spacing=3)
            frames.append(panel)
        last=panel.copy();last.paste(image_of(obs).resize((252,252),Image.Resampling.NEAREST),(4,4))
        ImageDraw.Draw(last).text((264,230),"Final frame",fill="white");frames.append(last)
        frames[0].save(out/(name+".gif"),save_all=True,append_images=frames[1:],duration=280,loop=0)
        index.append(dict(replay=name,source=row["path"],verified_pre_action_frames=len(r["events"]),success=r["success"]))
    (out/"index.json").write_text(json.dumps(index,indent=2))

if __name__=="__main__":main()
