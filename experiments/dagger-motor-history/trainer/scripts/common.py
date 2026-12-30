"""Run-scoped local checkpoint and replay paths. The parent actor lives under init/."""
import hashlib,os,time,json,shutil
from datetime import datetime,timezone
from pathlib import Path

CODE=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ['RUN_DATA'])
RUN='SO101-single82-capped-expert-r9'
PARENT_RUN='SO101-single82-20261227'
PARENT_ROOT=ROOT.parent/'so101-dagger1-20261227'
ROLLOUT_ROOT=ROOT.parent/'so101-dagger2-uncapped-r9'
ROLLOUT_RUN='SO101-single82-uncapped-r9'
FORK=9
FORK_SHA=os.environ.get('SO101_FORK_SHA') or 'a2c90bffc57636b9a7c8c7f8c7f5cc9bdb9efde073f3fd0d08aa655b3bc73994'
assert ROOT.name=='so101-dagger3-capped-expert-r9' and ROOT.resolve()!=PARENT_ROOT.resolve()
def run_id(r):return PARENT_RUN if r<=FORK else RUN
def replay_root(r):
    assert r>=1
    return (PARENT_ROOT if r<=FORK else ROOT)/'buffer'

INIT=ROOT/'init/initialized.pt'
TASKS=('lift','stack','sort')

def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def log(*args):print(now(),*args,flush=True)
def read(p):return json.loads(p.read_text())
def write(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_name(p.name+'.part')
    with t.open('w') as f:
        json.dump(d,f,sort_keys=True,indent=1,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    t.replace(p)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ckpt(r):
    assert r>=0
    root=PARENT_ROOT if r<FORK else ROOT
    return INIT if r==0 else root/f'checkpoints/round-{r:04d}.pt'
def block(r,b):return replay_root(r)/f'round-{r:04d}/block-{b}'
def guard():
    if (ROOT/'STOP').exists() or not os.getenv('CUDA_VISIBLE_DEVICES'):raise SystemExit(75)
    if not ROOT.is_dir() or not (ROOT.parent/'.so101-recipe').is_file():raise OSError('Missing run directory or storage marker')
    free=shutil.disk_usage(ROOT).free
    if free<12*2**30:raise OSError('Not enough free space for next block')
    for k in ['SO101_FORK_REPLAY','SO101_ROBUST_EXPERT','SO101_HIGH_CLEARANCE','SO101_UNWEDGE','SO101_HEAVY_REPLAY','SO101_CONSOLE']:
        assert os.environ.get(k)=='1', k

def model_for_round(r,device):
    import torch
    from so101.policy.multitask import MultitaskPolicy
    path=ckpt(r)
    data=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    if r:
        assert data['run']==run_id(r) and data['round']==r and data['actor_index']==0
    model=MultitaskPolicy()
    model.load_state_dict(data if r==0 else data['model'])
    return model.to(device=device,memory_format=torch.channels_last), data if r else None
