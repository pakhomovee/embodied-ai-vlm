"""Synthetic console observations, no simulator data or real rollouts."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['RUN_CODE'])/'scripts'))
from validate_paired import torch,mt,tr,load_actor,Single,np,wrapper
torch.set_num_threads(3)
actor,_,sha=load_actor(0)
cfg=__import__('json').loads((tr.mt82.RELEASE/'config.json').read_text())
runtime=mt._module('modeling_so101',tr.mt82.RELEASE)
base=runtime.MultitaskPolicy(cfg['targets'])
base.load_state_dict(torch.load(Path(os.environ['RUN_DATA'])/'init/actor0.pt',weights_only=True,map_location='cpu'))
base.to(memory_format=torch.channels_last).eval().requires_grad_(False)
policy=Single(actor,base,sensitivity=True)
rng=np.random.default_rng(44)
for i,t in enumerate(('lift','stack','sort')):
    model=wrapper(policy,t)
    model.reset()
    n=len(model.sides)
    prev=None
    q=np.zeros((n,6),np.float32)
    for tick in range(32):
        q[:,5]=50.
        obs=dict(state=dict(zip(model.sides,q.copy())),images={v:rng.integers(0,256,(480,640,3),np.uint8) for v in model.views},
                  prompt=next(k for k,v in mt.PROMPTS.items() if v==t))
        policy.update_history(prev,q+model.offset)
        raw=model.get_action(obs).reshape(-1,6)
        prev=raw+model.offset
        q=.5*q+.5*raw
    assert len(policy.deltas)==2 and all(z[1]==z[2]==z[3]==0. for z in policy.deltas)
    print(t,policy.deltas)
# Only on a disposable in-memory copy. Confirm the sensitivity probe can see a change.
with torch.no_grad():actor.motor.gate.fill_(.1)
actor.eval()
policy.update_history(prev,q+model.offset)
for tick in range(32,56):
    policy.update_history(prev,q+model.offset)
    raw=model.get_action(obs).reshape(-1,6)
    prev=raw+model.offset
assert len(policy.deltas)==3 and policy.deltas[-1][1]>0
print('Original Hub runtime parity',policy.verified,'joint and gripper outputs. History probe responds to a nonzero test gate.')
