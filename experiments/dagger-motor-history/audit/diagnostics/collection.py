"""Summarize original-simulator outcomes for fixed base seeds and actual draws by motor condition."""
from collections import Counter
from pathlib import Path
import csv
import numpy as np
from scripts.common import TASKS, ROOT, read, block, ckpt, digest

rows=[]
for r in [10,11]:
    parent=digest(ckpt(r-1))
    lookup={}
    states=Counter()
    for b in range(5):
        manifest=read(block(r,b)/'manifest.json')
        assert manifest['parent']==parent
        for z in manifest['episodes']:
            assert z['seed'] not in lookup
            lookup[z['seed']]=z
            states[z['task'],z['condition']]+=z['n']
    draws=Counter()
    if r==10:
        for b in range(5):
            trace=ROOT/f'reports/draws-{r:04d}-{b}.npy'
            assert digest(trace)==read(ROOT/f'reports/train-{r:04d}-block-{b}.json')['trace']
            for source,bi,seed,t,task,kind in np.load(trace):
                if source!=r:continue
                z=lookup[seed]
                assert bi==b and z['task']==TASKS[task] and t in z['decisions']
                draws[z['task'],z['condition'],kind]+=1
    for task in TASKS:
        for c in ('clean','moderate','stress'):
            episodes=[z for z in lookup.values() if z['base']==z['seed'] and z['task']==task and z['condition']==c]
            outcomes=Counter(z['outcome'] for z in episodes)
            row=dict(collect_round=r,actor=r-1,task=task,condition=c,base_episodes=len(episodes),
                     success=outcomes['success'],timeout=outcomes['timeout'],fall=outcomes['fall'],
                     windows=states[task,c],first=draws[task,c,0] if r==10 else None,
                     priority=draws[task,c,1] if r==10 else None)
            if r==10:assert row['first']==row['windows']
            rows.append(row)
            print(*row.values())
with (Path(__file__).resolve().parent/'collection.csv').open('w',newline='') as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
