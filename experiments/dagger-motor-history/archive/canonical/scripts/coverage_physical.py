"""Compare freshly collected original-simulator feedback with physical-servo checks."""
import sys, csv, json, argparse
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from scripts.common import CODE, TASKS, RUN, read, write, digest, block, ckpt
from so101.trainer.motor import CONDITIONS
from scripts.protocol import BASE, CONFIG, ID, LIMIT, validate
SIM=Path.home()/'Documents/ChatGPT/embodied AI project/ta-visual-alignment'
COMMIT=CONFIG['sim_commit']
JOINTS=('shoulder pan','shoulder lift','elbow','wrist flex','wrist roll')
METRICS=('bias','tracking','change')
OUT=CODE.parents[1]/'outputs'

def gaps(q,a):
    """q[i] follows sent[i]. Pair q[t] with sent[t-4] as in the design audit."""
    assert q.shape==a.shape and q.shape[2]==5 and np.isfinite(q).all() and np.isfinite(a).all()
    if len(a)<5:return {}
    gap=q[3:]-a[:-3]
    return dict(bias=np.median(gap,axis=0),tracking=gap.reshape(-1,5),change=np.diff(gap,axis=0).reshape(-1,5))

def observed(r):
    data=defaultdict(list)
    parent=digest(ckpt(r))
    summary=read(BASE/'reports'/f'eval-physical-{r:04d}.json')
    validate(summary,r,parent)
    for t in TASKS:
        files=list((BASE/'validation'/f'physical-{r:04d}').glob(t+'-*.json'))
        assert len(files)==summary['by_task'][t]['episodes']
        for f in files:
            rec=read(f)
            validate(rec,r,parent)
            assert rec['task']==t
            with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:
                if len(z['action'])<5:continue
                a=z['action'].reshape(len(z['action']),-1,6)[:,:,:5]
                q=np.concatenate((z['q'][1:].reshape(len(a)-1,-1,6),z['q_final'][None]))[:,:,:5]
                for k,v in gaps(q,a).items():data[t,k].append(v)
    return {k:np.concatenate(v) for k,v in data.items()}

def rollout(r,blocks=5):
    raw=defaultdict(list)
    delays=Counter()
    clips=Counter()
    parent=digest(ckpt(r-1))
    for b in range(blocks):
        f=block(r,b)
        manifest=read(f/'manifest.json')
        assert manifest['parent']==parent and manifest['round']==r and manifest['run']==RUN
        for row in manifest['episodes']:
            t,condition=row['task'],row['condition']
            assert row['tier']=='sim2real'
            delays[row['delay']]+=1
            clips['targets']+=row['targets']
            clips['clipped']+=row['clipped']
            with np.load((f/row['file']).with_suffix('.npz'),allow_pickle=False) as z:
                q=(z['observations'][:LIMIT[t]]*z['a']+z['b'])
                sent=z['issued'][:LIMIT[t],:,:5]
                for k,v in gaps(q,sent).items():
                    raw[t,k,condition].append(v)
    return {k:np.concatenate(v) for k,v in raw.items()},dict(delays),clips['clipped']/clips['targets']

def p95(v):
    return np.percentile(np.abs(v),95,axis=0)

def compare(data,target):
    rows=[]
    for t in TASKS:
        for k in METRICS:
            ref=target[t,k]
            conditions=[data[t,k,m] for m in CONDITIONS]
            pooled=np.concatenate(conditions)
            each=np.array([p95(x) for x in conditions])
            reference=p95(ref)
            low,high=pooled.min(0),pooled.max(0)
            fraction=((ref>=low)&(ref<=high)).mean(0)
            combined=p95(pooled)
            for j,joint in enumerate(JOINTS):
                v=reference[j]
                rows.append(dict(task=t,metric=k,joint=joint,physical_p95_deg=v,
                        **{m+'_p95_deg':each[i,j] for i,m in enumerate(CONDITIONS)},
                        pooled_p95_deg=combined[j],stress_ratio=each[-1,j]/max(v,1e-8),
                        pooled_ratio=combined[j]/max(v,1e-8),max_condition_ratio=each[:,j].max()/max(v,1e-8),
                        train_min_deg=low[j],train_max_deg=high[j],physical_min_deg=ref[:,j].min(),physical_max_deg=ref[:,j].max(),
                        fraction_in_range=fraction[j],physical_samples=len(ref),training_samples=len(pooled)))
    return [{k:(float(v) if isinstance(v,np.floating) else v) for k,v in row.items()} for row in rows]

def counts(rows):
    def name(z):return f"{z['task']} {z['joint']} {z['metric']}"
    ret={}
    for ratio in ('stress_ratio','pooled_ratio','max_condition_ratio'):
        small=min(rows,key=lambda z:z[ratio])
        ret[ratio]=dict(n=len(rows),covered=sum(z[ratio]>=1 for z in rows),twice=sum(z[ratio]>=2 for z in rows),
                       smallest=small[ratio],limiting=name(small),missed=[name(z) for z in rows if z[ratio]<1])
    ret['min_fraction']=min(z['fraction_in_range'] for z in rows)
    ret['full_range']=sum(z['fraction_in_range']==1 for z in rows)
    return ret

def describe(r,meta,results):
    lines=['# Measured motor coverage for the original expert and uncapped student','','[Identical-command replay](DAgger-identical-commands.md) tests the stress range on the same inputs in both simulators. The closed-loop measurements below use each simulator’s own policy trajectories.','',
        'Fresh DAgger rollouts use the original training simulator, its moderate domain randomization and three motor conditions. Every reference uses actor 0, direct follower angles, the training gripper and physical servos with calibrated RGB in `256cc90`. The parent checkpoint generates both the training data and the matched reference. The second comparison uses the newly trained checkpoint on the same 11 starts.','',
        'For each task and joint, compare the 95th percentile of absolute residuals in degrees. The residual is the measured joint angle at tick t minus the command issued four ticks earlier. Bias is one median residual per episode and arm. Tracking uses every valid tick. Change uses consecutive residual differences. Durations are capped at 10, 13 and 45 seconds for Lift, Stack and Sort. Both arms contribute to Sort.','',
        '| Round | Reference actor | Stress ≥1× | Stress ≥2× | Pooled ≥1× | Smallest stress ratio | Clipped targets |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    reports=sorted((BASE/'reports').glob('physical-coverage-*.json'))
    for file in reports:
        d=read(file)
        assert d["protocol"]==ID
        for key,ref in d['references'].items():
            if key not in ('parent','trained'):continue
            s=ref['counts']['stress_ratio'];p=ref['counts']['pooled_ratio']
            lines.append(f"| {d['round']} | {ref['actor']} ({key}) | {s['covered']}/45 | {s['twice']}/45 | {p['covered']}/45 | {s['smallest']:.2f}× | {100*d['clipping']:.3f}% |")
    lines.extend(['',f"## Round {r} in detail",'',
         f"The latest arm delays span {meta['min_delay']:.2f}–{meta['max_delay']:.2f} ticks across joints. Training sampled integer delays {sorted(meta['delays'])}. Its shared episode delay cannot reproduce fractional per-joint timing exactly.",''])
    for title,res in results.items():
        s=res['counts']
        lines.extend([f"### Reference from actor {res['actor']} ({title})",'',
             f"Smallest stress margin was {s['stress_ratio']['smallest']:.2f}× for {s['stress_ratio']['limiting']}. Training contained the entire signed range in {s['full_range']}/45 comparisons. The least-covered comparison contained {100*s['min_fraction']:.2f}% of reference samples.",'',
             '| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |',
             '|---|---|---|---:|---:|---:|'])
        for t in TASKS:
            for k in METRICS:
                z=min((z for z in res['rows'] if z['task']==t and z['metric']==k),key=lambda x:x['stress_ratio'])
                lines.append(f"| {t.title()} | {k} | {z['joint']} | {z['physical_p95_deg']:.2f} | {z['stress_p95_deg']:.2f} | {z['stress_ratio']:.2f}× |")
        lines.extend(['',f"[All comparisons for actor {res['actor']}]({res['csv']})",''])
    lines.extend(['The stress condition accounts for 20% of base episodes. The pooled measure also includes the 30% clean and 50% moderate shares, weighted by sample count. A 2× margin is a target for the stress condition. Matching the size of the residuals does not establish a match to their time dependence, contact behavior, gripper response or camera appearance. These are small, repeated simulator checks.',''])
    (OUT/'DAgger-canonical-coverage.md').write_text('\n'.join(lines))

def run(r,blocks=5,pre=False):
    raw,delays,clipping=rollout(r,blocks)
    params=read(SIM/'src/so101/simulator/motor_physics.json')
    lat=[x for side in ('left','right') for x in params[side]['delay_steps']]
    meta=dict(round=r,run=RUN,protocol=ID,blocks=blocks,sim_commit=COMMIT,delays=delays,clipping=clipping,
              min_delay=min(lat),max_delay=max(lat))
    refs={}
    for name,actor in [('parent',r-1)]+([] if pre else [('trained',r)]):
        rows=compare(raw,observed(actor))
        csv_path=BASE/'reports'/f'physical-coverage-{r:04d}-{name}.csv'
        summary=counts(rows)
        print(r,name,actor,summary,'clipping',round(clipping,6),flush=True)
        if blocks==5:
            with csv_path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        refs[name]=dict(actor=actor,rows=rows,counts=summary,csv=str(csv_path))
    if blocks==5:
        assert set(delays)==set(range(5))
        if not pre:write(BASE/'reports'/f'physical-coverage-{r:04d}.json',dict(**meta,references=refs))
        describe(r,meta,refs)
    return refs

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('round',type=int)
    ap.add_argument('--pre',action='store_true')
    ap.add_argument('--blocks',type=int,default=5)
    a=ap.parse_args()
    run(a.round,a.blocks,a.pre)
