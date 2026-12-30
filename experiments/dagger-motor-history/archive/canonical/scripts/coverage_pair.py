"""Same-command comparison on all fresh stress base episodes, with per-joint details."""
from scripts.coverage_physical import *

def summarize(r,blocks=5,save=True):
    folder=ROOT/'validation'/f'identical-commands-{r:04d}'
    pairs=defaultdict(list)
    reset=[];n=0;short=0;length=0;largest={}
    for b in range(blocks):
        source=block(r,b)
        manifest=read(source/'manifest.json')
        for row in manifest['episodes']:
            if row['condition']!='stress' or row['base']!=row['seed']:continue
            t=row['task']
            f=folder/f"{t}-{row['seed']}.npz"
            if not f.exists() and not save:continue
            with np.load(f) as z:
                p=(source/row['file']).with_suffix('.npz')
                assert str(z['source_sha'])==digest(p)
                assert str(z['sim_commit'])==COMMIT and row['seed']==z['seed']
                q1,q2,u=z['original'],z['physical'][:,:,:5],z['issued'][:,:,:5]
                with np.load(p) as src:
                    assert np.array_equal(u,src['issued'][:len(u),:,:5])
                    assert np.array_equal(q1,src['observations'][:len(u)]*src['a']+src['b'])
                n+=1;short+=int(len(u)<z['initial_steps']);length+=len(u)
                reset.append(abs(z['reset'][:,:5]-z['initial'][:,:5]).max())
                for name,q in [('train',q1),('latest',q2)]:
                    for k,x in gaps(q,u).items():
                        pairs[t,k,name].append(x)
    if save:assert n==blocks*24 and max(reset)<.001
    rows=[]
    for t in TASKS:
        for k in METRICS:
            if not pairs[t,k,'train']:continue
            a,b=(np.concatenate(pairs[t,k,s]) for s in ('train','latest'))
            x,y=p95(a),p95(b)
            low,high=a.min(0),a.max(0)
            frac=((b>=low)&(b<=high)).mean(0)
            for j,joint in enumerate(JOINTS):
                rows.append(dict(task=t,metric=k,joint=joint,physical_p95_deg=float(y[j]),
                    training_p95_deg=float(x[j]),ratio=float(x[j]/max(1e-8,y[j])),
                    train_min_deg=float(low[j]),train_max_deg=float(high[j]),physical_min_deg=float(b[:,j].min()),
                    physical_max_deg=float(b[:,j].max()),fraction_in_range=float(frac[j]),samples=len(a)))
    worst=min(rows,key=lambda z:z['ratio'])
    result=dict(round=r,episodes=n,steps=length,max_reset_difference=float(max(reset)),shortened=short,sim_commit=COMMIT,
        n=len(rows),covered=sum(z['ratio']>=1 for z in rows),twice=sum(z['ratio']>=2 for z in rows),
        minimum=worst['ratio'],worst=(worst['task'],worst['metric'],worst['joint']),full_range=sum(z['fraction_in_range']==1 for z in rows),
        min_fraction=min(z['fraction_in_range'] for z in rows))
    print(result)
    for z in sorted(rows,key=lambda z:z['ratio'])[:7]:
        print(z['task'],z['joint'],z['metric'],round(z['ratio'],3),round(z['training_p95_deg'],3),round(z['physical_p95_deg'],3),round(z['fraction_in_range'],5))
    if save:
        dst=ROOT/'reports'/f'identical-commands-{r:04d}'
        with dst.with_suffix('.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        write(dst.with_suffix('.json'),dict(**result,rows=rows))
        render_pairs()
    return rows

def render_pairs():
    lines=['# Identical-command replay','',
           'Each comparison uses all 120 stress starts from one fresh round. The latest physical servos receive the original student’s commands before the extra perturbations. Both simulators start from the same measured five-joint angles and object XY and yaw. Compare only their common prefix, with the 10, 13 and 45 second evaluation limits. The latest simulator runs open loop without rendering. The results never enter the replay buffer.','',
           'P95 means the 95th percentile of absolute error. Each ratio divides the training P95 by the latest physical P95, using the [same four-tick reference](DAgger-physical-coverage.md) in both. A ratio of 1 covers the measured P95. The desired margin is 2.','',
           '| Round | Episodes | Paired commands | ≥1× | ≥2× | Minimum | Entire signed range |','|---:|---:|---:|---:|---:|---:|---:|']
    docs=[read(f) for f in sorted((ROOT/'reports').glob('identical-commands-*.json'))]
    for d in docs:
        lines.append(f"| {d['round']} | {d['episodes']} | {d['steps']:,} | {d['covered']}/45 | {d['twice']}/45 | {d['minimum']:.2f}× | {d['full_range']}/45 |")
    for d in docs:
        lines.extend(['',f"## Round {d['round']}",'',
          f"Maximum initial arm angle discrepancy was {d['max_reset_difference']:.5f}°. The latest simulator terminated early in {d['shortened']} pairs. The smallest fraction of signed latest values inside the measured training range was {d['min_fraction']:.2%}.",'',
          '| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |','|---|---|---|---:|---:|---:|'])
        for t in TASKS:
            for k in METRICS:
                z=min((z for z in d['rows'] if z['task']==t and z['metric']==k),key=lambda a:a['ratio'])
                lines.append(f"| {t.title()} | {k} | {z['joint']} | {z['physical_p95_deg']:.2f} | {z['training_p95_deg']:.2f} | {z['ratio']:.2f}× |")
        path=ROOT/'reports'/f"identical-commands-{d['round']:04d}.csv"
        lines.extend(['',f'[Per-joint data]({path})'])
    lines.extend(['','Both simulations see identical requested movements. Their contact geometry, dynamics, limits and sensor noise can differ. Open-loop replays measure response to those inputs, not the policy’s success rate. Signed extrema are particularly sensitive to the number of episodes.',''])
    (OUT/'DAgger-identical-commands.md').write_text('\n'.join(lines))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('round',type=int)
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--blocks',type=int,default=5)
    a=ap.parse_args()
    summarize(a.round,a.blocks,not a.preview)
