"""Import just the frozen starting weights, never the previous optimizer or data."""
import os, hashlib, json
from pathlib import Path
import torch
from so101.policy.round82 import MultitaskPolicy
source = Path(os.environ['R82'])
root = Path(os.environ['RUN_DATA'])/'init'
expected = '5b5f2977cbd7b2feb2c7709456a8e95cd2d29b03a95b25bb25786643b27b8ae0'
with source.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest() == expected
old = torch.load(source, map_location='cpu', mmap=True, weights_only=True)
assert old['round']==82 and len(old['actors'])==3
model = MultitaskPolicy(pretrained=False)
model.load_state_dict(old['actors'][0], strict=True)
weights = {key:value.contiguous().clone() for key,value in model.state_dict().items()}
saved = root/'actor0.pt'
if not saved.exists():
    torch.save(weights, saved)
verified = torch.load(saved, map_location='cpu', weights_only=True)
assert verified.keys() == weights.keys() and all(torch.equal(verified[k],v) for k,v in weights.items())
with saved.open('rb') as f:
    digest=hashlib.file_digest(f,'sha256').hexdigest()
record = dict(source=str(source),source_sha256=expected,actor=0,parameters=sum(p.numel() for p in model.parameters()),sha256=digest)
(root/'source.json').write_text(json.dumps(record,indent=2))
print(record, 'bytes', saved.stat().st_size)
