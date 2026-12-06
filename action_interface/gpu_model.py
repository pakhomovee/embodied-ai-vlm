"""One local, greedy HF generation per decision; protocol uses the reference RoPE increment."""
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL=Path(os.environ["INTERNVL_MODEL_DIR"]).resolve()


class Generator:
    def __init__(self):
        self.processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForImageTextToText.from_pretrained(
            MODEL,local_files_only=True,trust_remote_code=False,use_safetensors=True,
            device_map={"":"cuda:0"},dtype=torch.bfloat16,attn_implementation="sdpa").eval()
        self.calls=0

    def ask(self,prompt,image=None,legal=None,vocabulary=()):
        start=time.monotonic()
        processor,model=self.processor,self.model
        content=[{"type":"text","text":prompt}]
        if image is not None:
            content.append({"type":"image"})
        chat=[{"role":"user","content":content}]
        text=processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        batch=processor(text=text,images=[image] if image is not None else None,return_tensors="pt").to(model.device,dtype=torch.bfloat16)
        n=batch.input_ids.shape[1]
        mask=batch.input_ids[0]==model.config.image_token_id
        hook=None
        if mask.any():
            inc=torch.where(mask,0.25,1.0).float()
            pos=torch.cat((inc,inc.new_ones(384))).cumsum(0)-1
            def rotary(mod,args):
                hidden,ids=args
                return hidden,pos[ids]
            hook=model.model.language_model.rotary_emb.register_forward_pre_hook(rotary)
        options={}
        if legal:
            trie={}
            for name in legal:
                command=json.dumps({"action":name},separators=(",",":"))
                tokens=processor.tokenizer.encode(command,add_special_tokens=False)
                assert processor.tokenizer.decode(tokens)==command
                node=trie
                for token in tokens:
                    node=node.setdefault(token,{})
                node[processor.tokenizer.eos_token_id]={}
            def allowed(batch_id,input_ids):
                node=trie
                for tok in input_ids[n:].tolist():
                    node=node[tok]
                return list(node)
            options["prefix_allowed_tokens_fn"]=allowed
        class Timing:
            def __init__(self):
                self.prompt=True
                self.events=[]
            def put(self,tokens):
                if self.prompt:
                    self.prompt=False
                else:
                    self.events.append(time.monotonic())
            def end(self):
                pass
        timer=Timing()
        torch.cuda.synchronize()
        ready=time.monotonic()
        try:
            self.calls+=1
            with torch.inference_mode():
                out=model.generate(**batch,do_sample=False,max_new_tokens=384,streamer=timer,**options)
            torch.cuda.synchronize()
        finally:
            if hook is not None:
                hook.remove()
        end=time.monotonic()
        tail=out[0,n:].tolist()
        decoded=processor.decode(tail,skip_special_tokens=True).strip()
        normalized=decoded
        if normalized.startswith("```") and normalized.endswith("```"):
            normalized=normalized.partition("\n")[2][:-3].strip()
        executable=None
        # First complete object is a diagnostic only; strict/recovery dispatch wait for final generation.
        for i in range(len(tail)):
            prefix=processor.decode(tail[:i+1],skip_special_tokens=True).strip()
            try:
                obj=json.loads(prefix)
            except ValueError:
                continue
            if isinstance(obj,dict) and obj.get("action") in (legal or vocabulary):
                executable=timer.events[i]
                break
        return dict(model="OpenGVLab/InternVL3_5-8B-HF",request_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    raw=decoded,answer=normalized,prompt_tokens=n,visual_tokens=int(mask.sum()),
                    tokens=len(tail),finish="length" if len(tail)==384 else "eos",
                    times=dict(start=start,ready=ready,first_token=timer.events[0] if timer.events else None,
                               first_complete=executable,generated=end,returned=time.monotonic()))


def append(path,row):
    with open(path,"a") as out:
        print(json.dumps(row),file=out)
