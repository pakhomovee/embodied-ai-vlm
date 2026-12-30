"""Rebuild the original closed-loop teacher on the frozen round-9 student's decisions."""
import json
import multiprocessing as mp
import os
import shutil
from collections import Counter
import numpy as np

from scripts.common import (CODE, ROOT, RUN, FORK_SHA, ROLLOUT_ROOT, ROLLOUT_RUN,
                            PARENT_ROOT, block, ckpt, digest, log, read, write, now)
from scripts.collect import audit_episode, check_block
from so101.trainer import parallel as p
from so101.trainer.motor import disable_builtin_queue, reconstruct
from so101.expert.sampling import recovery_signals, STRIDE

R = 10

def replay(src, desc):
    x = np.load(src, allow_pickle=False)
    with np.load(src.with_suffix('.npz'), allow_pickle=False) as z:
        trace = dict(z)
    row = json.loads(str(trace['row']))
    task, seed = desc['task'], desc['seed']
    steps, issued, commands = (trace[k] for k in ('steps', 'issued', 'commands'))
    assert np.array_equal(steps, desc['decisions']) and len(steps) == len(x)
    assert (np.diff(steps)>0).all() and np.all(steps%STRIDE == 0)
    assert len(issued) == len(commands) == row['steps']
    d, queue = reconstruct(row['motor'], issued, commands)
    env, a, b, offsets = p.setup(task, seed, physics=True, profile='sim2real_only', station_setup='ta_refined')
    disable_builtin_queue(env)
    assert p.domain.manifest(env.config,env.domain,a,b,offsets) == row['domain']
    assert np.array_equal(a,trace['a']) and np.array_equal(b,trace['b'])
    targets = p._targets()
    continuous = p.EXPERTS[task](targets, binary_gripper=True)
    teacher = p.EXPERTS[task](targets, binary_gripper=True)
    actions = np.zeros_like(x['target'][...,:5])
    close = np.zeros_like(x['target'][...,5], dtype=bool)
    mask = np.zeros_like(x['mask'])
    phases = np.full_like(trace['phases'], '')
    student = np.full_like(trace['student_phases'], '')
    lookup = {int(t):i for i,t in enumerate(steps)}
    try:
        obs, _ = env.reset(seed=seed)
        prev = p.initial_command(np.stack(list(obs['state'].values())),targets,a,b)
        assert np.array_equal(prev,trace['initial'])
        assert len(os.listdir('/proc/self/task')) == 1 and os.getenv('SO101_CPU_MESH')
        for t,u in enumerate(commands):
            assert env.steps == t and not env.done, (seed,t)
            anchor = p._expert_anchor(env,prev,targets,a,b)
            ref = continuous.act(env,anchor.ravel()).reshape(-1,6)
            student[t] = p.arm_phases(continuous,env.arms)
            if t in lookup:
                i = lookup[t]
                assert np.array_equal(x['previous'][i],prev[:,:5])
                first = p._branch(env,teacher,prev,a,b,actions[i],close[i],phases[i],
                                  mask[i],queue[t:t+d])
                assert np.array_equal(first,p.feasible_command(ref,anchor,targets,a,b)), (seed,t,'ref')
                assert np.array_equal(phases[i,0],student[t]), (seed,t,'phase')
            obs,_,_,_,info = env.step(u)
            assert np.array_equal(u,info['applied_action'])
            feedback = p.report(np.stack(list(obs['state'].values())), a,b)
            feedback[:,:5] += p.domain.sensor_noise(env.domain,env.steps,a.shape)
            assert np.array_equal(feedback[:,:5], trace['observations'][t]), (seed,t,'observation')
            prev = issued[t].copy()
        assert env.done and info['reason'] == row['reason'] == desc['outcome']
    finally:
        env.close()
    # Recovery depends on the full student path and just this decision's first five branch phases.
    windows = np.full(((len(commands)+STRIDE-1)//STRIDE, STRIDE, len(a)), '', dtype=phases.dtype)
    windows[steps//STRIDE] = phases[:,:STRIDE]
    tags = recovery_signals(student,windows)[steps//STRIDE]
    assert mask[:,0].all() and not ((~mask[:,:-1]) & mask[:,1:]).any()
    physical = actions*a+b
    anchors = np.concatenate([x['previous'][:,None],physical[:,:-1]],axis=1)
    lo, hi = targets.lower[:5], targets.upper[:5]
    lower, upper = np.maximum(lo,a*lo+b), np.minimum(hi,a*hi+b)
    if d:
        anchors[:,1:d+1] = np.clip(queue[steps[:,None]+np.arange(d)],lower,upper)
    cap = targets.slew[:5]
    assert (np.abs(physical-anchors)[mask] <= np.minimum(cap,cap*a)+.001).all(), (seed,'slew')
    lower = np.maximum(lower,x['limits'][0,...,0])
    upper = np.minimum(upper,x['limits'][0,...,1])
    assert (physical[mask]>=lower-.001).all() and (physical[mask]<=upper+.001).all()
    common = mask & x['mask']
    common[:,:d] = False
    delta = np.abs((actions-x['target'][...,:5])*a)
    corrected = np.clip(physical[:,d]-x['bias'],lower,upper)
    changes = np.abs(corrected-x['previous'])[mask[:,d]]
    counts = dict(episodes=1, windows=len(x), ticks=len(commands),
        arm_over_1deg=int(np.count_nonzero(((delta>1)&common[:,:,None,None]).any((1,2,3)))),
        jaw_changed=int(np.count_nonzero((close!=x['target'][...,5]).any((1,2)))),
        masks_changed=int(np.count_nonzero((mask!=x['mask']).any(1))),
        phases_changed=int(np.count_nonzero((phases!=trace['phases']).any((1,2)))),
        recovery_changed=int(np.count_nonzero((tags!=trace['recovery']).any(1))),
        over_90deg=int((changes>90).any((1,2)).sum()), no_arm=int((~mask[:,d]).sum()))
    x['target'][...,:5],x['target'][...,5],x['mask'] = actions,close,mask
    # The collection-only fields document the original selection. Training uses
    # only the observed outcome, refreshed recovery tags and current model loss.
    row['selection_priority_original'] = row.pop('priority')
    row['selection_source'] = ROLLOUT_RUN
    row['teacher'] = 'original_follower_and_reported_slew'
    trace['selection_disagreement_original'] = trace.pop('disagreement')
    trace.update(row=json.dumps(row),phases=phases,recovery=tags,student_phases=student)
    return x,trace,counts

def process(item):
    bi,desc = item
    src = ROLLOUT_ROOT/'buffer'/f'round-{R:04d}'/f'block-{bi}'/desc['file']
    dst = block(R,bi)/desc['file']
    assert src.resolve()!=dst.resolve() and digest(src)==desc['sha256']
    assert not (ROOT/'STOP').exists()
    x,z,counts = replay(src,desc)
    dst.parent.mkdir(parents=True,exist_ok=True)
    raw = dst.with_suffix('.rgb')
    shutil.copyfile(src.with_suffix('.rgb'),raw)
    rgb_hash = digest(raw)
    assert rgb_hash==digest(src.with_suffix('.rgb'))
    np.savez(dst.with_suffix('.npz'),**z)
    np.save(dst,x,allow_pickle=False)
    item = tuple(desc[k] for k in ('task','seed','condition','base','n'))
    new = audit_episode(dst,item,desc['n'])
    assert all(new[k]==desc[k] for k in desc if k!='sha256')
    new.update(source_sha256=desc['sha256'],rgb_sha256=rgb_hash,
               trace_sha256=digest(dst.with_suffix('.npz')),source_trace_sha256=digest(src.with_suffix('.npz')))
    return bi,new,counts

def main():
    assert not os.getenv('CUDA_VISIBLE_DEVICES') and not os.getenv('SO101_RENDER_DEVICE')
    assert (ROOT.parent/'.so101-recipe').is_file() and not ckpt(R).exists() and not (ROOT/'checkpoints/partial-0010.pt').exists()
    assert digest(ckpt(9)) == FORK_SHA == digest(ROLLOUT_ROOT/'checkpoints/round-0009.pt')
    original = read(PARENT_ROOT/'run.json')['code']
    for f in ('actuator/targets.py','expert/lift.py','expert/placement.py','expert/path.py','expert/branches.py','expert/pickup.py'):
        name = 'src/so101/'+f
        assert digest(CODE/name)==original[name], name
    jobs,source = [],[]
    for b in range(5):
        path = ROLLOUT_ROOT/f'buffer/round-0010/block-{b}/manifest.json'
        m = read(path)
        assert m['run']==ROLLOUT_RUN
        check_block(dict(m,run=RUN),R,b,FORK_SHA)
        # Interrupted finalization can leave a prefix of manifests. Only rebuild
        # those for this exact source. The checkpoint guards above exclude training.
        previous = block(R,b)/'manifest.json'
        if previous.exists():
            saved = read(previous)
            assert saved['source_manifest_sha256'] == digest(path)
            assert saved['source_run'] == ROLLOUT_RUN
            check_block(saved,R,b,FORK_SHA)
        source.append((m,digest(path)))
        jobs.extend((b,ep) for ep in m['episodes'])
    assert len(jobs)>=600 and len({ep["seed"] for _,ep in jobs})==len(jobs)
    totals = {task:Counter() for task in ('lift','stack','sort')}
    results = {}
    with mp.get_context('spawn').Pool(int(os.getenv('RELABEL_WORKERS',12))) as workers:
        for i,(bi,new,c) in enumerate(workers.imap_unordered(process,jobs),1):
            results[bi,new['seed']] = new
            totals[new['task']].update(c)
            if i%25==0 or i==1 or i==len(jobs):log('RELABELED',i,len(jobs))
    assert len(results)==len(jobs) and all(t['windows']==4000 for t in totals.values())
    manifests=[]
    for b,(m,sha) in enumerate(source):
        identity=dict(run=RUN,round=R,block=b,parent=FORK_SHA,actor_index=0)
        rows=[results[b,ep['seed']] for ep in m['episodes']]
        final=dict(**identity,episodes=rows,source_run=ROLLOUT_RUN,source_manifest_sha256=sha,
                   seconds=m['seconds'],teacher='original_follower_and_reported_slew',relabel_utc=now())
        check_block(final,R,b,FORK_SHA)
        write(block(R,b)/'identity.json',identity)
        write(block(R,b)/'manifest.json',final)
        manifests.append(digest(block(R,b)/'manifest.json'))
    report = dict(source=ROLLOUT_RUN,run=RUN,parent=FORK_SHA,round=R,by_task=totals,
                  totals=sum(totals.values(),Counter()),manifests=manifests,script=digest(CODE/'scripts/relabel.py'))
    write(ROOT/'reports/relabel-0010.json',report)
    log('COMPLETE',report['totals'])
if __name__=='__main__': main()
