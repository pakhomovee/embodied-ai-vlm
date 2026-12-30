"""Reproducible local source bundle. Single actor, branch from round 9."""
from scripts.protocol import CONFIG, CASES, LIMIT, BASE as EVAL_BASE
import os,platform,sys,subprocess,json,tarfile,io,stat,time
from importlib.metadata import version
from pathlib import Path
from scripts.common import ROLLOUT_ROOT,ROLLOUT_RUN,FORK, FORK_SHA, PARENT_ROOT, PARENT_RUN, ckpt, CODE,ROOT,RUN,INIT,digest,read,write,now
BASE='5b5f2977cbd7b2feb2c7709456a8e95cd2d29b03a95b25bb25786643b27b8ae0'
WEIGHT='2998c943d9c0bd66e44a24c5aa791bb423840bb28e902167cd0d158c42a2ca80'
INIT_SHA='e05ee6b64c2ca7b5af6adff5a00c3538734f77bcdddf09428c16497ce5dd17dd'
def check_seed():
    source=read(ROOT/'init/source.json')
    assert source['source_sha256']==BASE and source['actor']==0 and source['sha256']==WEIGHT
    assert digest(ROOT/'init/actor0.pt')==WEIGHT and digest(INIT)==INIT_SHA
    verify=read(ROOT/'reports/parity-cuda.json')
    assert verify['gate']==0 and verify['inherited_keys']==196
    assert sum(z['scalar_outputs'] for z in verify['rows'])==5760 and all(z['max_error']==0 for z in verify['rows'])
    assert read(ROOT/'reports/pipeline-check.json')['optimizer_updates']==0
    return source

def snapshot():
    source=check_seed()
    verified=read(ROOT/'reports/verified-0010.json')
    assert verified['parent']==FORK_SHA and verified['report_sha256']==digest(ROOT/'reports/relabel-0010.json')
    assert verified['windows']==12000 and verified['recovery_cases_matched']==590
    relabeled=read(ROOT/'reports/relabel-0010.json')
    assert relabeled['script']==digest(CODE/'scripts/relabel.py')
    assert relabeled['manifests']==[digest(ROOT/f'buffer/round-0010/block-{b}/manifest.json') for b in range(5)]
    assert digest(ckpt(FORK))==FORK_SHA==read(ROOT/'reports/train-0009.json')['sha256']
    files=[f for f in sorted(CODE.rglob('*')) if f.is_file() and (not f.name.startswith('.') or f.name=='.gitkeep') and '__pycache__' not in f.parts and 'correction' not in f.relative_to(CODE).parts]
    checks={str(f.relative_to(CODE)):digest(f) for f in files}
    old={file:h for h,file in (line.split(maxsplit=1) for line in (CODE/'upstream-simulator.sha256').read_text().splitlines())}
    changed=sorted(p for p,h in old.items() if checks.get(p)!=h)
    assert checks['src/so101/policy/round82.py']==old['src/so101/policy/multitask.py']
    assert not any(p.startswith(('configs/','mesh/','assets/','guidance/','src/so101/simulator/')) for p in changed)
    import hashlib
    key=hashlib.sha256(json.dumps(checks,sort_keys=True).encode()).hexdigest()
    path=ROOT/'source'/f'dagger3-{key[:16]}.tar.gz'
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with tarfile.open(path.with_suffix('.tmp'),'w:gz',compresslevel=4) as tar:
            for f in files:tar.add(f,arcname=f.relative_to(CODE))
        path.with_suffix('.tmp').replace(path)
    with tarfile.open(path,'r:gz') as tar:
        members=tar.getmembers()
        assert set(m.name for m in members)==checks.keys()
        for m in members:
            assert m.isfile() and hashlib.sha256(tar.extractfile(m).read()).hexdigest()==checks[m.name]
    sim=Path.home()/'Documents/ChatGPT/embodied AI project/ta-visual-alignment'
    revision=subprocess.check_output(['git','-C',str(sim),'rev-parse','HEAD'],text=True).strip()
    assert revision==CONFIG['sim_commit']
    vfiles=[sim/'src/so101/simulator'/f for f in ('motor_driver.py','motor_contact.py','motor_physics.py','motor_physics.json','aligned.py','cameras.py','sensor.py','station.py','lift_env.py','stack_env.py','sort_env.py')]
    vfiles += [sim/'console/mt06_b/dummy_eval.py',sim/'scripts/replay_ta_fixed.py',sim/'scripts/replay_motor_response.py',CODE.parent/'project/runs/mt06/ec79519d/config.json']
    hold=(ROOT/'STOP').exists() or not os.getenv('CUDA_VISIBLE_DEVICES')
    if hold:
        hardware=read(ROOT/'run.json')['gpu'] if (ROOT/'run.json').exists() else 'unqueried'
    else:
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    doc=dict(run=RUN,source=source,initialized=INIT_SHA,actor_index=0,version=key,time=now(),
            start_utc=read(ROOT/'run.json')['start_utc'] if (ROOT/'run.json').is_file() else now(),
            cutoff_utc=None,manual_hold=hold,seed=42,external_correction=False,
            parent=dict(run=PARENT_RUN,root=str(PARENT_ROOT),round=FORK,sha256=FORK_SHA,updates=8016,replay=[1,FORK]),
            relabel=dict(source=ROLLOUT_RUN,root=str(ROLLOUT_ROOT),round=10,source_actor=FORK_SHA,
                         report=verified['report_sha256'],checked=digest(ROOT/'reports/verified-0010.json'),fixed_selection=True),
            expert_slew_deg=[3,4,4,3,3],expert_reported_slew=True,
            arm_rate_limit=None,command_change_penalty=0,arm_loss='arrival_aligned_absolute_feasible_command_l1',
            train=dict(profile='sim2real_only',setup='ta_console',blocks=5,base_episodes_per_task_block=40,
            extra_placement=dict(first_round=3,eligible_fraction=1/3,arm_half_width_mm=[7,7,5.5],wrist_half_width_mm=2.5),
            extra_home=dict(first_round=4,eligible='non-nominal calibration',candidate_fraction=1/3,tries=3,
                min_frame_z_mm=25,max_settle_change_deg=3,parked_probability_dual=.125,fallback='unchanged'),
            splits=[12,20,8],stress_bias_deg={'round_1':[3,5,8,3,6],'round_2_onward':[3,10,8,3,6]},
            stress_sd_deg=[1.5,5,5,3,5],stress_rho=.8,delay_ticks=[0,4],unique=12000,draws=24000,earlier_rounds='parent_1_to_9_then_branch_only',batch=64,
            lr=[1e-6,1e-5,1e-4],weight_decay=1e-4,history=16),
            validation=dict(**CONFIG,setup='station_8490 wrist_fit',response='physical',
                            cases=CASES,limits=LIMIT,root=str(EVAL_BASE),
                            baseline=dict(round=0,source_round=82,actor=0,weights=WEIGHT,source_sha256=BASE),
                            files={str(p):digest(p) for p in vfiles}),
            archive=str(path),archive_sha=digest(path),changed=changed,code=checks,
            gpu=hardware,packages={p:version(p) for p in ['torch','torchvision','sapien','numpy']},
            python=platform.python_version(),environment={k:v for k,v in os.environ.items() if k.startswith('SO101_') or k in ('STREAMS','WORKERS','D1_GRAPHS','CUDA_VISIBLE_DEVICES')})
    write(path.with_name('manifest-'+key[:16]+'.json'),doc)
    write(ROOT/'run.json',doc)
    print('Verified',len(checks),'source files',len(changed),'changed from original',hardware,key,flush=True)
    return key
if __name__=='__main__':snapshot()
