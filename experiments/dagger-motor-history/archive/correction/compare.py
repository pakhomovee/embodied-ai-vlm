"""Standalone test-time corrections, using the frozen R0 actor only."""
import sys,os,hashlib,json,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from validate_paired import tr,torch,np,load_actor,Single,wrapper,evaluate,save_json,CASES,LIMIT,DATA
from compensation import Reference,Controller
HERE=Path(__file__).resolve().parent
OUT=DATA/'separate-correction'

def key(method):
    if method=='online':return hashlib.sha256((HERE/'identify.py').read_bytes()).hexdigest()
    return hashlib.sha256(''.join((HERE/name).read_text() for name in ('compensation.py','reference.py')).encode()).hexdigest() if method=='profiled' else 'four-tick-0.25-five-degrees-v1'

def run(method,mode,task_filter=None):
    torch.set_num_threads(3)
    actor,_,sha=load_actor(0)
    single=Single(actor)
    rows=tr.ref.cases('station_8490')
    out=OUT/f'{method}-{mode}'
    out.mkdir(exist_ok=True,parents=True)
    settings=key(method)
    ref=None
    results=[]
    try:
        for task,cases in CASES.items():
            if task_filter and task!=task_filter:continue
            if ref is not None:
                ref.close()
                ref=None
            if method=='profiled':
                # Select the static training configuration before creating the test scene.
                ref=Reference(task)
            model=wrapper(single,task)
            for k in cases:
                file=out/f'{task}-{k}.json'
                if file.exists():
                    record=json.loads(file.read_text())
                    assert record['sha256']==sha and record['settings']==settings and record['limit']==LIMIT[task]
                else:
                    env=tr.env_for(task,0 if task=='sort' and k<49 else 50)
                    if method=='online':
                        from identify import Online
                        fb=Online(model.slew)
                    else:fb=Controller('nominal' if method=='profiled' else method,model.slew,ref)
                    record,arr=evaluate(env,model,single,task,k,rows[task,k],LIMIT[task],mode,fb)
                    for name in fb.trace[0]:arr[name]=np.stack([z[name] for z in fb.trace])
                    for name in ('action','policy','q'):arr[name]=np.stack(arr[name])
                    same=DATA/'validation'/f'{mode}-0000'/f'{task}-{k}.npz'
                    with np.load(same) as base:
                        count={'fixed':4,'profiled':6,'online':13}[method]
                        # Changes must be causal, and no action can be changed at reset.
                        for name in ('action','policy','q'):np.testing.assert_array_equal(arr[name][:count],base[name][:count])
                    delta=(arr['action']-arr['policy']).reshape(len(fb.trace),-1,6)
                    assert np.all(delta[...,5]==0) and abs(arr['c']).max()<=5.0001
                    record.update(round=0,actor_index=0,sha256=sha,simulation=mode,method=method,settings=settings,
                        delay_median=float(np.median(arr['lag'][6:])),stall=float(arr['stall'].mean()),
                        mean_correction_deg=round(float(np.mean(abs(delta[...,:5]))),4),
                        peak_correction_deg=round(float(np.max(abs(delta[...,:5]))),4),
                        limited_fraction=round(float(np.mean(arr['limited'])),5))
                    np.savez_compressed(file.with_suffix('.npz'),**arr)
                    save_json(file,record)
                print(method,mode,task,k,record['reason'],record['steps'],record['grasp_ticks'],record['closest_mm'],
                      'lag',record['delay_median'],'change',record['mean_correction_deg'],'limited',record['limited_fraction'],flush=True)
                results.append(record)
    finally:
        if ref is not None:ref.close()
    summary=dict(actor_index=0,round=0,sha256=sha,simulation=mode,method=method,settings=settings,episodes=len(results),
             success=sum(z['success'] for z in results),by_task={})
    for task in CASES:
        if task_filter and task!=task_filter:continue
        group=[z for z in results if z['task']==task]
        summary['by_task'][task]=dict(episodes=len(group),success=sum(z['success'] for z in group),
            red=sum(bool(z['grasp_ticks']['red']) for z in group),green=sum(bool(z['grasp_ticks']['green']) for z in group),
            mean_deg=round(float(np.mean([z['mean_correction_deg'] for z in group])),4))
    print(summary,flush=True)
    save_json(out/('summary.json' if not task_filter else f'subset-{task_filter}.json'),summary)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('setup',choices=['phase3b'])
    ap.add_argument('method',choices=['fixed','profiled','online'])
    ap.add_argument('mode',choices=['learned','stock'])
    ap.add_argument('--task',choices=list(CASES))
    args=ap.parse_args()
    run(args.method,args.mode,args.task)
