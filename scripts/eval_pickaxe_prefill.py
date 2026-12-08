"""Paired CPU replay with frozen rollout weights, a real frame and its original feedback."""
import json
from pathlib import Path
import sys
import torch
from safetensors import safe_open
from transformers import AutoProcessor, LogitsProcessor, Qwen3VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from craftax_rl.qwen3vl.model import checkpoint_name
from craftax_rl.pickaxe_prefill import IDEA

def main():
    run = ROOT / "runs/vl-001"
    model_dir = "/data/models/Qwen3-VL-8B-Thinking"
    version = Path(sys.argv[1])
    torch.set_num_threads(10)
    proc = AutoProcessor.from_pretrained(model_dir)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    with safe_open(version, framework="pt", device="cpu") as f, torch.no_grad():
        names = {checkpoint_name(k): p for k,p in model.named_parameters()}
        assert names.keys() == set(f.keys())
        for k,p in names.items():
            p.copy_(f.get_tensor(k))
    print("Frozen", version.name,flush=True)
    records = []
    for gid, step in [(48,85),(25,73),(33,106),(24,30)]:
        episode = run / f"g{gid:06}"
        meta = json.loads((episode / "meta.json").read_text())
        row = json.loads((episode / "steps.jsonl").read_text().splitlines()[step])
        parts = [{"type":"text","text":row["user_text"]},{"type":"image","image":str(episode/"frames"/row["frame"])}]
        msgs = [{"role":"system","content":meta["system"]},{"role":"user","content":parts}]
        text = proc.apply_chat_template(msgs,chat_template=(ROOT/"templates/qwen3_vl_keep_thinking.jinja").read_text(),tokenize=False,add_generation_prompt=True)
        assert text.endswith("<think>\n")
        for assisted in ([False,True] if gid!=24 else [False]):
            records.append((gid,step,assisted,text+(IDEA if assisted else ""),parts[1]["image"]))
    from PIL import Image
    inputs=proc(text=[r[3] for r in records],images=[Image.open(r[4]).convert("RGB") for r in records],padding=True,return_tensors="pt")
    initial=inputs.input_ids.shape[1]
    end=proc.tokenizer.convert_tokens_to_ids("</think>")
    class CapThinking(LogitsProcessor):
        def __call__(self,ids,logits):
            if ids.shape[1]-initial==192:
                active=(ids[:,initial:]!=end).all(dim=1)
                logits[active]=-float("inf")
                logits[active,end]=0
            return logits
    with torch.inference_mode():
        out=model.generate(**inputs,do_sample=False,max_new_tokens=216,logits_processor=[CapThinking()])
    for row,ids in zip(records,out):
        result=proc.tokenizer.decode(ids[initial:],skip_special_tokens=False)
        reply=result.split("</think>")[-1].split("<|im_end|>")[0]
        print(json.dumps(dict(game=row[0],step=row[1],assisted=row[2],reply=reply,continuation=result)),flush=True)

if __name__=="__main__":
    main()
