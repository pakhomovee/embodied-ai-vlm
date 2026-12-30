"""Numerical initialization check on synthetic observations, no training data."""
import os,json,torch,hashlib,sys
from pathlib import Path
from so101.policy.round82 import MultitaskPolicy as Original
from so101.policy.multitask import MultitaskPolicy
torch.set_num_threads(3)
torch.manual_seed(42)
root=Path(os.environ['RUN_DATA'])
initial=root/'init'/'actor0.pt'
assert hashlib.sha256(initial.read_bytes()).hexdigest()==json.loads(initial.with_name('source.json').read_text())['sha256']
sd=torch.load(initial,map_location='cpu',weights_only=True)
device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
model=MultitaskPolicy().initialize_actor(sd).eval()
for key,v in sd.items():assert torch.equal(model.state_dict()[key],v)
state=model.state_dict()
dest=root/'init'/'initialized.pt'
if not dest.exists():
    torch.save(state,dest)
verify=torch.load(dest,map_location='cpu',weights_only=True)
assert state.keys()==verify.keys() and all(torch.equal(v,verify[k]) for k,v in state.items())
orig=Original(pretrained=False)
orig.load_state_dict(sd,strict=True)
orig=orig.eval().to(device=device,memory_format=torch.channels_last)
model=model.to(device=device,memory_format=torch.channels_last)
rows=[]
with torch.inference_mode():
    for amp in ([False,True] if device=='cuda' else [False]):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
            for task,arms in enumerate((1,1,2)):
                n=4
                rgb=torch.randint(256,(n,4,arms+1,144,192,3),dtype=torch.uint8,device=device)
                q=torch.rand(n,4,arms,7,device=device)*120-60
                q[...,6]=q[...,6]>0
                tags=torch.full((n,),task,dtype=torch.int64,device=device)
                history=torch.randn(n,arms,16,11,device=device)*10
                history[...,10]=1
                history[0]=0
                history[1,:,:11]=0
                packed=torch.cat((q,history.flatten(2)[:,None].expand(-1,4,-1,-1)),dim=-1)
                a=orig.decode(orig.images(rgb),q,tags,aux=False)
                f=model.images(rgb)
                b=model.decode(f,packed,tags,aux=False)
                c=model.decode(f,q,tags,motor=history,aux=False)
                assert torch.isfinite(a).all() and torch.equal(a,b) and torch.equal(a,c), (a-b).abs().max()
                rows.append(dict(task=task,amp=amp,scalar_outputs=a.numel(),max_error=(a-b).abs().max().item()))
                print(rows[-1], flush=True)
result=dict(device=device,rows=rows,gate=model.motor.gate.item(),inherited_keys=len(sd),new=sum(p.numel() for p in model.motor.parameters()))
(root/'reports'/f'parity-{device}.json').write_text(json.dumps(result,indent=2))
