"""Offline comparison of archived R0 data. No rendering or robot access."""
import csv
from scripts.common import CODE,ROOT,TASKS,INIT,read,digest
from collections import Counter
out=CODE.parents[1]/'outputs'
cases={'lift':[0,13,16,28,35],'stack':[22,37,75],'sort':[4,36,93]}
times={'lift':300,'stack':390,'sort':1350}
expected=digest(INIT)
rows=[]
for mode in ['stock','learned']:
    for method in ['off','fixed','nominal','online']:
        folder=ROOT/(f'validation/{mode}-0000' if method=='off' else f'separate-correction/{method}-{mode}')
        notes=[]
        if not folder.exists():continue
        for t in TASKS:
            for k in cases[t]:
                f=folder/f'{t}-{k}.json'
                if not f.exists():continue
                z=read(f)
                assert z['sha256']==expected and z['actor_index']==0 and z['round']==0
                assert z['task']==t and z['case']==k and z['limit']==times[t] and z['simulation']==mode
                assert z['steps']<=times[t] and z['success']==int(z['reason']=='success')
                assert f.with_suffix('.npz').exists()
                if method=='off':assert not z['correction']
                else:assert z['method']==method
                row=dict(motors=mode,method={'nominal':'reference_v1','off':'off','fixed':'fixed','online':'online'}[method],
                         task=t,case=k,success=z['success'],reason=z['reason'],control_steps=z['steps'],max_steps=z['limit'],
                         first_red_tick=z['grasp_ticks']['red'],first_green_tick=z['grasp_ticks']['green'],
                         mean_abs_change_deg=z.get('mean_correction_deg',0),reference_issue=int(method=='nominal' and t=='stack'),
                         actor=0,sha256=z['sha256'])
                rows.append(row);notes.append(row)
        if (folder/'summary.json').is_file():
            summary=read(folder/'summary.json')
            assert len(notes)==summary['episodes']==11
            assert sum(z['success'] for z in notes)==summary.get('success',summary.get('total'))
        print(mode,method,len(notes),dict(Counter(z['task'] for z in notes if z['success'])))
assert len({(r['motors'],r['method'],r['task'],r['case']) for r in rows})==len(rows)
def publish(file,items):
    with (out/file).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
publish('DAgger-correction-comparison.csv',rows)
reference=read(ROOT/'reports/reference-audit.json')
assert len(reference['episodes'])==22 and reference['new_policy_rollouts']==0
publish('DAgger-reference-audit.csv',reference['episodes'])
