"""Paired teacher diagnostics. Comparisons are over shared valid ticks only."""
from pathlib import Path
import csv
from collections import Counter
import sys
path=Path(__file__).resolve().parent
rows=list(csv.DictReader((path/'replayed.csv').open()))
for tag,old in [('parent',True),('fork',False)]:
    g=[x for x in rows if (int(x['round'])<=9)==old]
    print(tag, len(g))
    for task in ('all','lift','stack','sort'):
        s=[z for z in g if task=='all' or z['task']==task]
        print(task,'windows',len(s),'first valid',sum(int(z['first_valid']) for z in s))
        for k in ('teacher_first_change','first_effective_change','applied5_change','effective_max'):
            v=[float(z[k]) for z in s]
            print(k,'>.001,>1,>4,max',*[sum(x>t for x in v) for t in (.001,1,4)],max(v))
        print({k:sum(int(z[k]) for z in s) for k in ('joint_targets','changed','different_mask','different_gripper')})
    print('Example',max([z for z in g if z['delay']=='0'],key=lambda z:float(z['first_effective_change'])))
    scan=path/('scan-'+(sys.argv[1] if len(sys.argv)>1 else '10')+'.csv')
    if scan.exists():
        records=[x for x in csv.DictReader(scan.open()) if (int(x['round'])<=9)==old]
        counts=Counter()
        for x in records:
            counts.update({k:int(v) for k,v in x.items() if k not in ('round','task')})
        print(counts)
