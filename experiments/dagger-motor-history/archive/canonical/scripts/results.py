"""Publish verified, protocol-matched rounds in both the training log and spec."""
import fcntl,os
from scripts.common import CODE,ROOT,TASKS,read,ckpt,run_id,digest
from scripts.protocol import BASE,CASES,validate,verify_trace

PROJECT=CODE.parents[1]
OUT=PROJECT/'outputs/DAgger-canonical.md'
SPEC=PROJECT/'spec.md'
BEGIN='<!-- canonical-eval:begin -->'
END='<!-- canonical-eval:end -->'

def replace(path,s):
    if path.exists() and path.read_text()==s:return
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(s)
    tmp.replace(path)

def training(r):
    if not r:
        return dict(sha256=read(ROOT/'run.json')['initialized'],unique=0,replay=0,steps=0)
    t=read(ckpt(r).parents[1]/'reports'/f'train-{r:04d}.json')
    assert t['run']==run_id(r) and t['round']==r and t['unique']==12000 and t['current']==24000
    return t

def checked(r,*,verify_file=False):
    t=training(r)
    sha=t['sha256']
    if verify_file:assert digest(ckpt(r))==sha
    d=read(BASE/'reports'/f'eval-physical-{r:04d}.json')
    validate(d,r,sha)
    if r:assert d['source_run']==run_id(r) and d['source_round']==r
    else:assert d['source_sha256']==read(ROOT/'init/source.json')['source_sha256']
    if verify_file:
        import numpy as np
        out=BASE/'validation'/f'physical-{r:04d}'
        assert d==read(out/'summary.json')
        for task,ids in CASES.items():
            hits=0
            for k in ids:
                f=out/f'{task}-{k}.json'
                rec=read(f)
                validate(rec,r,sha)
                assert rec['task']==task and rec['case']==k and f.with_suffix('.npz').is_file()
                with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:verify_trace(rec,z)
                hits+=rec['success']
            assert d['by_task'][task]['success']==hits
    return d,t

def render():
    BASE.mkdir(exist_ok=True)
    with (BASE/'.results.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        status=read(ROOT/'status.json') if (ROOT/'status.json').exists() else None
        stage=(f"{status['stage']} · since {status['when']}" if status else 'Ready')
        if (ROOT/'STOP').exists():stage='Stop requested'
        live=['# Canonical DAgger results','',f'**{stage}**','',
              'The same 11 recorded starts use actor 0, direct follower angles, the training gripper and physical servos at `256cc90`. The student has absolute joint limits and no arm step cap. Round 0 is the original checkpoint 82 actor 0. Rounds 1–9 are inherited. Round 10 resumes from round 9 using the relabeled rollouts. All subsequent rounds use fresh rollouts from the corrected branch.','',
              '| Round | Lift | Stack | Sort | Total | Fresh windows | Replay draws | Updates this round |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
        table=['| Round | Lift | Stack | Sort | Total |','|---|---:|---:|---:|---:|']
        for f in sorted((BASE/'reports').glob('eval-physical-*.json')):
            r=int(f.stem.split('-')[-1])
            d,t=checked(r)
            scores=[f"{x['success']}/{x['episodes']}" for x in (d['by_task'][task] for task in TASKS)]+[f"**{d['total']}/11**"]
            label={0:'0 · checkpoint 82 actor 0',9:'9 · fork'}.get(r,str(r))
            table.append('| '+' | '.join([f'[{label}]({f})',*scores])+' |')
            weights=ckpt(r) if r else ROOT/'init/actor0.pt'
            live.append('| '+' | '.join([f'[{label}]({weights})',*scores,*(f"{t[k]:,}" for k in ('unique','replay','steps'))])+' |')
        live+=['',f"[Evaluation specification](../spec.md#evaluation-protocol) · [Reports]({BASE/'reports'}) · [Episode traces]({BASE/'validation'}) · [Logs]({ROOT/'logs'}) · [Historical scores](DAgger-capped-expert.md)",'']
        if (OUT.parent/'DAgger-canonical-coverage.md').exists():
            live+=['[Measured motor coverage](DAgger-canonical-coverage.md)','']
        replace(OUT,'\n'.join(live))
        if SPEC.is_file():
            text=SPEC.read_text()
            if text.count(BEGIN)!=1 or text.count(END)!=1 or text.index(BEGIN)>text.index(END):
                print('Missing or ambiguous evaluation markers in spec.md. Preserving the document.',flush=True)
                return
            before,after=text.split(BEGIN)[0],text.split(END)[1]
            replace(SPEC,before+BEGIN+'\n'+'\n'.join(table)+'\n'+END+after)

if __name__=='__main__':render()
