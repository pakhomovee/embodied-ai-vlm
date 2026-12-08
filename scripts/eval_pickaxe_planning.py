"""Compare a wood-budget thought with an unassisted three-action replay after collecting the second wood."""
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CASES = [(174,12),(168,50),(166,49),(165,14),(153,19),(151,12)]
FACING_TREE = os.environ.get("CRAFTAX_PLANNING_CASES") == "facing_tree"
HORIZON = 1 if FACING_TREE else 3
if FACING_TREE:
    # Each index precedes an awake, two-wood turn facing an unobstructed tree.
    CASES = [(168,54),(165,35),(108,19),(104,37)]
IDEA = "I have two wood. A table would use both. If I collect one more wood first, I can place the table and still have enough to craft a wooden pickaxe beside it. "
def sim(work):
    from craftax_rl import env
    from craftax_rl.prompts import feedback
    from craftax_rl.reward import shaping
    from craftax.craftax_classic.constants import Action
    import numpy as np
    game=env.Craftax(32)
    trials=json.loads((work/"actions.json").read_text())
    out=[]
    for gid,failed in CASES:
        ep=ROOT/f"runs/vl-001/g{gid:06}"
        meta=json.loads((ep/"meta.json").read_text())
        rows=[json.loads(l) for l in (ep/"steps.jsonl").read_text().splitlines()]
        row=rows[failed]
        if not FACING_TREE: assert row["action"]=="DO" and row["inventory"]["wood"] == 1 and "wood +1" in row["result"]
        key,state=game.reset(meta["seed"])
        for row in rows[:failed+1]:
            key,state,_,_=game.step(key,state,row["action"])
        nxt=rows[failed+1]
        assert int(state.inventory.wood) == nxt["inventory"]["wood"] == 2
        assert "PLACE_TABLE" not in env.unlocked(state)
        if FACING_TREE:
            _, probe, _, _ = game.step(key,state,"DO")
            assert int(probe.inventory.wood) == 3
        for assisted in [False,True]:
            tid=f"{gid}-{int(assisted)}"; k,st=key,state
            texts=[nxt["user_text"]]; images=[str(ep/"frames"/nxt["frame"])]; success=False; effects=[]; done=False
            for turn,a in enumerate(trials.get(tid,[])):
                valid=a in env.ACTIONS
                before=st
                k,st,native,done=game.step(k,st,a if valid else "NOOP")
                used=a if valid else "NOOP"
                result=env.outcome(used,before,st);effects.append(result)
                success |= int(st.inventory.wood) >= 3 and "PLACE_TABLE" not in env.unlocked(st)
                new=[ach for ach in env.unlocked(st) if ach not in env.unlocked(before)]
                parts=dict(reward=native,shaping=shaping(before,st),no_effect_penalty=-.1 if valid and env.no_effect(used,before,st) else 0,invalid_penalty=0 if valid else -.1)
                texts.append(feedback(failed+2+turn,used,valid,result,sum(parts.values()),new,len(env.unlocked(st)),parts=parts,think_cap=96))
                file=work/f"{tid}-{turn}.png";file.write_bytes(game.png(st));images.append(str(file))
            # The endpoint requires reaching three wood before the first table.
            # With one action left, only DO can add wood. Probe that action on a
            # copy of the exact RNG/state to avoid decoding impossible outcomes.
            done = done or "PLACE_TABLE" in env.unlocked(st)
            if not done and not success and len(effects) == HORIZON - 1:
                _, probe, _, _ = game.step(k,st,"DO")
                done = int(probe.inventory.wood) < 3
            out.append(dict(id=tid,game=gid,failed=failed,assisted=assisted,texts=texts,images=images,success=success,done=bool(done),effects=effects,system=meta["system"]))
    (work/"states.json").write_text(json.dumps(out))

def model_eval(version):
    import os
    from PIL import Image
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,LogitsProcessor
    from safetensors import safe_open
    import re
    torch.set_num_threads(12)
    work=Path(tempfile.mkdtemp(prefix="pickaxe-planning-"))
    # Pin this specific export before its pathname is pruned by the trainer.
    weights=safe_open(version,framework="pt",device="cpu")
    with weights as f:
        base="/data/models/Qwen3-VL-8B-Thinking"
        proc=AutoProcessor.from_pretrained(base);proc.tokenizer.padding_side="left"
        model=Qwen3VLForConditionalGeneration.from_pretrained(base,dtype=torch.bfloat16,attn_implementation="sdpa").eval()
        names={n.removeprefix("model.language_model.").removeprefix("model."):p for n,p in model.named_parameters()}
        assert names.keys()==set(f.keys())
        with torch.no_grad():
            for n,p in names.items():p.copy_(f.get_tensor(n))
    turns={}; hist={}; template=(ROOT/"templates/qwen3_vl_keep_thinking.jinja").read_text()
    end=proc.tokenizer.convert_tokens_to_ids("</think>")
    print("checkpoint",version,"work",work,flush=True)
    for step in range(HORIZON+1):
        (work/"actions.json").write_text(json.dumps(turns))
        subprocess.run(["taskset","-c","12-15","/data/envs/harness/bin/python",__file__,"--sim",str(work)],check=True,env=dict(os.environ,JAX_PLATFORMS="cpu"))
        states=json.loads((work/"states.json").read_text())
        if step==HORIZON:break
        jobs=[];prompts=[];imgs=[]
        for s in states:
            if s["success"] or s["done"]:continue
            k=s["id"]; messages=[{"role":"system","content":s["system"]}]
            for i,(text,image) in enumerate(zip(s["texts"],s["images"])):
                messages.append({"role":"user","content":[{"type":"text","text":text},{"type":"image","image":image}]})
                imgs.append(Image.open(image).convert("RGB"))
                if i<step:
                    think,answer=hist[k][i]
                    messages.append({"role":"assistant","content":answer,"reasoning_content":think})
            pre=IDEA if step==0 and s["assisted"] else ""
            prompt=proc.apply_chat_template(messages,chat_template=template,tokenize=False,add_generation_prompt=True)
            assert prompt.endswith("<think>\n")
            prompts.append(prompt+pre);jobs.append((k,pre))
        if not jobs:break
        inputs=proc(text=prompts,images=imgs,padding=True,return_tensors="pt"); initial=inputs.input_ids.shape[1]
        class Cap(LogitsProcessor):
            def __call__(self,ids,logits):
                if ids.shape[1]-initial==96:
                    active=(ids[:,initial:]!=end).all(dim=1);logits[active]=-float("inf");logits[active,end]=0
                return logits
        with torch.inference_mode():
            output=model.generate(**inputs,do_sample=False,max_new_tokens=117,logits_processor=[Cap()])
        for (k,pre),ids in zip(jobs,output):
            text=proc.tokenizer.decode(ids[initial:],skip_special_tokens=False).split("<|im_end|>")[0]
            think,sep,answer=text.partition("</think>")
            found=re.search(r'\{[^{}]*\}',answer)
            try:a=json.loads(found.group())["action"].strip().upper() if found else ""
            except (ValueError,TypeError,KeyError):a=""
            hist.setdefault(k,[]).append((pre+think,answer));turns.setdefault(k,[]).append(a)
        print("decision",step+1,turns,flush=True)
    result=[dict(game=s["game"],start_step=s["failed"]+1,assisted=s["assisted"],actions=turns.get(s["id"],[]),effects=s["effects"],three_wood_before_table=s["success"]) for s in states]
    (work/"results.json").write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--sim":sim(Path(sys.argv[2]))
    else:model_eval(sys.argv[1])
